#!/usr/bin/env bash
# A RunPod pod's start command for the entities GPU experiments:
#
#   curl -fsSL https://raw.githubusercontent.com/WillWroble/mtg-kernel/COMMIT/scripts/experiments/entities_gpu_v1_pod.sh \
#       | bash -s COMMIT MAX_HOURS STAGE...
#
# Within MAX_HOURS: installs Rust if missing, checks out COMMIT, builds, and
# runs each STAGE in order (a failed stage does not stop the later ones):
#   unit   library tests: those UNIT_TESTS names (default: the native
#          driver's trajectory-bound test);
#   bench  plays a two-game entities smoke for real graphs, dumps them as a
#          parity fixture, checks GPU parity, and benchmarks scoring by batch
#          size (python/tools/entities_gpu_v1/bench.py);
#   wide   collects and trains the first 160 games of block 1 four ways and
#          times each: CPU, 10 games per update (the comparison's recipe);
#          GPU server, 160 games in one update on 160 threads; the same with
#          the CPU scoring while few scores are in flight (hybrid); and GPU,
#          320 games in one update on 320 threads (wide_v1.py; seconds per game
#          in wide.jsonl; the server's timings every 10 s in
#          wide/server.log and, where ptrace is allowed, py-spy profiles of
#          the 320-game run in wide/py-spy-*.txt).
# Results and this log are under /workspace/bench (serve them on port 8000
# to read them). The pod then stays up for reading, after a failure too,
# until MAX_HOURS from the start, and is stopped.
set -euo pipefail
COMMIT=$1
MAX_HOURS=$2
shift 2
STAGES="$*"
OUT=/workspace/bench
REPO=/workspace/mtg-kernel
mkdir -p "$OUT"
exec >> "$OUT/log" 2>&1
echo "== $(date -u) start: commit $COMMIT, $MAX_HOURS h, stages $STAGES"
stop_pod() {
    [ -z "${RUNPOD_POD_ID:-}" ] || timeout 60 runpodctl stop pod "$RUNPOD_POD_ID"
}
trap 'code=$?; echo "== $(date -u) exit $code"; stop_pod; exit "$code"' EXIT
# Seconds from fractional hours, rounded down.
deadline=$(awk -v h="$MAX_HOURS" -v now="$(date +%s)" 'BEGIN { if (!(h + 0 > 0)) exit 1; printf "%d", now + h * 3600 }') || {
    echo "MAX_HOURS must be positive, not $MAX_HOURS"
    exit 2
}
left() { echo "$(( deadline - $(date +%s) ))"; }

unit() {
    CARGO_PROFILE_RELEASE_LTO=off CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16 \
        cargo test --release --locked -p mtg-kernel --lib -- ${UNIT_TESTS:-max_trajectory_batch_mebibytes_preserves_wire_and_validates}
}

bench() {
    rm -rf "$OUT/smoke"
    mkdir -p "$OUT/smoke"
    target/release/entities_init_v1 smoke "$OUT/smoke" 1 > /dev/null
    target/release/entities_init_v1 parity "$OUT/smoke/collect-0/episode-0001.json" "$OUT/fixture" 100000
    cd python/tools/entities_gpu_v1
    python3 parity_check.py "$OUT/fixture" --device cuda | tee "$OUT/parity.json"
    python3 bench.py "$OUT/fixture" --device cuda | tee "$OUT/bench-cuda.jsonl"
    python3 bench.py "$OUT/fixture" --device cpu --batches 1,10,100 --reps 5 | tee "$OUT/bench-cpu.jsonl"
    cd "$REPO"
}

# One timed run of the first 160 (or MERGE * 10) games of block 1 from a
# fresh entities source: NAME MERGE WORKERS UPDATES [ENV...].
wide_run() {
    local name=$1 merge=$2 workers=$3 updates=$4 start
    shift 4
    rm -rf "$OUT/wide/$name"
    python3 python/tools/entities_gpu_v1/wide_v1.py --sources "$OUT/wide/sources.json" --merge "$merge" \
        --workers "$workers" --updates "$updates" --out "$OUT/wide/$name.json" --output-directory "$OUT/wide/$name"
    start=$(date +%s%N)
    env "$@" target/release/native_expanded_training_run_v1 "$OUT/wide/$name.json" > "$OUT/wide/$name.log" 2>&1 || {
        tail -n 20 "$OUT/wide/$name.log"
        return 1
    }
    # Wall time per game, and the updates' own split (summed over updates).
    python3 - "$name" "$(( $(date +%s%N) - start ))" "$(( merge * updates * 10 ))" "$(nproc)" "$OUT/wide/$name" "$*" <<'PY' | tee -a "$OUT/wide.jsonl"
import json, sys
from pathlib import Path
name, ns, games, cpus, root, env = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), Path(sys.argv[5]), sys.argv[6]
keys = ("input_read_seconds", "behavior_replay_seconds", "learner_update_seconds", "checkpoint_io_seconds")
split = dict.fromkeys(keys, 0.0)
for path in root.glob("iterations/*/attempt-*/update/update.json"):
    update = json.loads(path.read_text())
    for key in keys:
        split[key] += update.get(key, 0.0)
s = ns / 1e9
print(json.dumps({"run": name, "env": env, "games": games, "cpus": cpus, "seconds": round(s, 1),
                  "seconds_per_game": round(s / games, 3), "update": {k: round(v, 1) for k, v in split.items()}}))
PY
}

wide() {
    mkdir -p "$OUT/wide"
    [ -s "$OUT/wide/sources.json" ] || target/release/entities_init_v1 sources "$OUT/wide/sources" 1 > "$OUT/wide/sources.json"
    rm -f "$OUT/wide.jsonl" "$OUT/wide/entities.sock"
    python3 python/tools/entities_gpu_v1/server_check.py --device cuda > "$OUT/wide/server_check.json"
    python3 python/tools/entities_gpu_v1/server.py --socket "$OUT/wide/entities.sock" --max-batch 1024 --stats 10 \
        > "$OUT/wide/server.log" 2>&1 &
    local server=$! _
    # However the stage ends, its server goes with it (the stage runs in a
    # subshell, so this trap is the stage's own; the status is kept). The
    # PID is fixed now: the trap runs after this function's locals are gone.
    # shellcheck disable=SC2064
    trap "kill $server 2> /dev/null || true; wait $server 2> /dev/null || true" EXIT
    for _ in $(seq 120); do [ -S "$OUT/wide/entities.sock" ] && break; sleep 1; done
    wide_run cpu-10 1 10 16
    wide_run gpu-160 16 160 1 MTG_ENTITIES_SERVER="$OUT/wide/entities.sock" MTG_ENTITIES_REMOTE_SCORE=1
    # The same with the CPU taking scores while fewer than 16 are in flight
    # (throughput only: the backend then depends on thread timing).
    wide_run gpu-160-hybrid 16 160 1 MTG_ENTITIES_SERVER="$OUT/wide/entities.sock" MTG_ENTITIES_REMOTE_SCORE=1 \
        MTG_ENTITIES_REMOTE_MIN=16
    # A sampling profile of the server during the widest run (optional: the
    # container may not allow ptrace): every thread, then the GIL holder.
    pip install -q py-spy > /dev/null 2>&1 || true
    (sleep 20; py-spy record --nonblocking -d 60 -r 50 -f raw -o "$OUT/wide/py-spy-all.txt" --pid "$server" --idle;
     py-spy record --nonblocking -d 60 -r 50 -f raw -o "$OUT/wide/py-spy-gil.txt" --pid "$server" --gil) \
        > "$OUT/wide/py-spy.log" 2>&1 &
    wide_run gpu-320 32 320 1 MTG_ENTITIES_SERVER="$OUT/wide/entities.sock" MTG_ENTITIES_REMOTE_SCORE=1
}

work() {
    if ! command -v cargo > /dev/null; then
        curl -fsSL https://sh.rustup.rs | sh -s -- -y --profile minimal --default-toolchain none
    fi
    export PATH="$HOME/.cargo/bin:$PATH"
    [ -d "$REPO/.git" ] || git clone https://github.com/WillWroble/mtg-kernel "$REPO"
    git -C "$REPO" fetch origin "$COMMIT"
    git -C "$REPO" checkout --force --detach "$COMMIT"
    cd "$REPO"
    CARGO_PROFILE_RELEASE_LTO=off CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16 \
        cargo build --release --locked -p mtg-kernel --bin entities_init_v1 --bin native_expanded_training_run_v1
    # Each stage runs whatever the others do; the work fails if any did.
    # (Outside a condition, so `set -e` holds inside each stage.)
    local stage status failed=""
    for stage in $STAGES; do
        echo "== $(date -u) stage $stage"
        set +e
        ( set -e; "$stage" )
        status=$?
        set -e
        if [ "$status" != 0 ]; then
            echo "== $(date -u) stage $stage failed with status $status"
            failed="$failed $stage"
        fi
    done
    echo "== $(date -u) done${failed:+; failed:$failed}"
    [ -z "$failed" ]
}
# One reading of the clock: the budget checked is the budget given to
# timeout (which reads 0 as no limit). A lease with no whole second left is
# refused before anything starts.
budget=$(left)
if [ "$budget" -le 0 ]; then
    echo "no time left in a $MAX_HOURS h lease"
    exit 2
fi
status=0
timeout --kill-after=60 "$budget" bash -c "set -euo pipefail; OUT=$OUT REPO=$REPO COMMIT=$COMMIT STAGES='$STAGES'; $(declare -f unit bench wide_run wide work); work" || status=$?
[ "$status" = 0 ] || echo "== $(date -u) failed with status $status; up for reading until the deadline"
[ "$(left)" -le 0 ] || sleep "$(left)"
exit "$status"
