#!/usr/bin/env bash
# Entities net vs net-8 on one pod (python/tools/entities_compare_v1.py).
#
#   scripts/experiments/entities_compare_v1.sh ROOT BLOCKS [MAX_HOURS]
#
# Builds the binaries, writes both arms' fresh sources once, trains both
# arms concurrently for BLOCKS blocks of 1,620 games (an entities iteration
# costs about five net-8 iterations, so net-8 gets a fifth of the CPUs),
# then, only if both arms finished, plays the final checkpoints against each
# other (ROOT/eval.json). Rerunning resumes. Everything stops after MAX_HOURS
# (default 6); on RunPod the pod is then stopped (set STOP_POD=0 to keep it
# running), so a forgotten run cannot keep billing.
set -euo pipefail

left() { echo "$(( DEADLINE - $(date +%s) ))s"; }

stop_pod() {
    if [ -n "${RUNPOD_POD_ID:-}" ] && [ "${STOP_POD:-1}" = 1 ]; then
        runpodctl stop pod "$RUNPOD_POD_ID" || true
    fi
}

# Runs `COMMAND... --arm ARM --workers W` for both arms in the background
# (W from NET8_WORKERS and ENTITIES_WORKERS), each under the deadline with its
# log in ROOT/ARM.log, and waits for each. Fails, naming every failed arm (a
# timeout included), unless both succeed.
run_arms() {
    local arms=(net8 entities) workers=("$NET8_WORKERS" "$ENTITIES_WORKERS") pids=() i status failed=0
    for i in 0 1; do
        timeout "$(left)" "$@" --arm "${arms[$i]}" --workers "${workers[$i]}" > "$ROOT/${arms[$i]}.log" 2>&1 &
        pids+=("$!")
    done
    for i in 0 1; do
        status=0
        wait "${pids[$i]}" || status=$?
        if [ "$status" != 0 ]; then
            echo "arm ${arms[$i]} failed with status $status; see $ROOT/${arms[$i]}.log" >&2
            failed=1
        fi
    done
    return "$failed"
}

main() {
    ROOT=$(realpath -m "$1")
    local blocks=$2 hours=${3:-6} repo
    repo=$(cd "$(dirname "$0")/../.." && pwd)
    NET8_WORKERS=$(( $(nproc) / 5 > 2 ? $(nproc) / 5 : 2 ))
    ENTITIES_WORKERS=$(( $(nproc) > NET8_WORKERS + 1 ? $(nproc) - NET8_WORKERS : 1 ))
    DEADLINE=$(( $(date +%s) + hours * 3600 ))
    trap stop_pod EXIT

    cd "$repo"
    mkdir -p "$ROOT"
    # His release profile (one codegen unit, LTO) needs more memory than small
    # pods have; these settings change build cost, not results.
    CARGO_PROFILE_RELEASE_LTO=off CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16 \
        cargo build --release --locked -p mtg-kernel \
        --bin native_expanded_training_run_v1 --bin entities_init_v1 --bin expanded_deck_training_v1
    if [ ! -s "$ROOT/sources.json" ]; then
        target/release/entities_init_v1 sources "$ROOT/sources" 1 > "$ROOT/sources.json.partial"
        mv "$ROOT/sources.json.partial" "$ROOT/sources.json"
    fi

    run_arms python3 python/tools/entities_compare_v1.py run \
        --sources "$ROOT/sources.json" --blocks "$blocks" --root "$ROOT" \
        --binary target/release/native_expanded_training_run_v1
    timeout "$(left)" python3 python/tools/entities_compare_v1.py eval \
        --sources "$ROOT/sources.json" --blocks "$blocks" --root "$ROOT" \
        --workers "$(nproc)" --binary target/release/expanded_deck_training_v1 > "$ROOT/eval.json"
}

if [ "${BASH_SOURCE[0]}" = "$0" ]; then
    main "$@"
fi
