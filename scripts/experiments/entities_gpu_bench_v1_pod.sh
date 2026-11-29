#!/usr/bin/env bash
# A RunPod pod's start command for the entities GPU scoring benchmark:
#
#   curl -fsSL https://raw.githubusercontent.com/WillWroble/mtg-kernel/COMMIT/scripts/experiments/entities_gpu_bench_v1_pod.sh \
#       | bash -s COMMIT MAX_HOURS
#
# Within MAX_HOURS: installs Rust if missing, checks out COMMIT, plays a
# two-game entities smoke for real graphs, dumps them as a parity fixture,
# checks GPU parity, and benchmarks scoring by batch size
# (python/tools/entities_gpu_v1/bench.py). Results and this log are under
# /workspace/bench (serve them on port 8000 to read them). The pod then stays
# up for reading until MAX_HOURS from the start, and is stopped.
set -euo pipefail
COMMIT=$1
MAX_HOURS=$2
OUT=/workspace/bench
REPO=/workspace/mtg-kernel
mkdir -p "$OUT"
exec >> "$OUT/log" 2>&1
echo "== $(date -u) start: commit $COMMIT, $MAX_HOURS h"
stop_pod() {
    [ -z "${RUNPOD_POD_ID:-}" ] || timeout 60 runpodctl stop pod "$RUNPOD_POD_ID"
}
trap 'echo "== $(date -u) exit $?"; stop_pod' EXIT
deadline=$(( $(date +%s) + ${MAX_HOURS%.*} * 3600 ))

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
        cargo build --release --locked -p mtg-kernel --bin entities_init_v1
    rm -rf "$OUT/smoke"
    mkdir -p "$OUT/smoke"
    target/release/entities_init_v1 smoke "$OUT/smoke" 1 > /dev/null
    target/release/entities_init_v1 parity "$OUT/smoke/collect-0/episode-0001.json" "$OUT/fixture" 100000
    cd python/tools/entities_gpu_v1
    python3 parity_check.py "$OUT/fixture" --device cuda | tee "$OUT/parity.json"
    python3 bench.py "$OUT/fixture" --device cuda | tee "$OUT/bench-cuda.jsonl"
    python3 bench.py "$OUT/fixture" --device cpu --batches 1,10,100 --reps 5 | tee "$OUT/bench-cpu.jsonl"
    echo "== $(date -u) done"
}
timeout "$(( deadline - $(date +%s) ))" bash -c "set -euo pipefail; OUT=$OUT REPO=$REPO COMMIT=$COMMIT; $(declare -f work); work"
left=$(( deadline - $(date +%s) ))
[ "$left" -le 0 ] || sleep "$left"
