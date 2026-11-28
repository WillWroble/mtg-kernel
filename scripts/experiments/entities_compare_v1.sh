#!/usr/bin/env bash
# Entities net vs net-8 on one pod (python/tools/entities_compare_v1.py).
#
#   scripts/experiments/entities_compare_v1.sh ROOT BLOCKS [MAX_HOURS]
#
# Builds the binaries, writes both arms' fresh sources once, trains both
# arms concurrently, each on half the CPUs, for BLOCKS blocks of 1,620 games,
# then plays the final checkpoints against each other (ROOT/eval.json).
# Rerunning resumes. Everything stops after MAX_HOURS (default 6);
# on RunPod the pod is then stopped (set STOP_POD=0 to keep it running), so
# a forgotten run cannot keep billing.
set -euo pipefail
ROOT=$(realpath -m "$1")
BLOCKS=$2
MAX_HOURS=${3:-6}
REPO=$(cd "$(dirname "$0")/../.." && pwd)
WORKERS=$(( $(nproc) / 2 ))
DEADLINE=$(( $(date +%s) + MAX_HOURS * 3600 ))
left() { echo "$(( DEADLINE - $(date +%s) ))s"; }

stop_pod() {
    if [ -n "${RUNPOD_POD_ID:-}" ] && [ "${STOP_POD:-1}" = 1 ]; then
        runpodctl stop pod "$RUNPOD_POD_ID" || true
    fi
}
trap stop_pod EXIT

cd "$REPO"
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

for ARM in net8 entities; do
    timeout "$(left)" python3 python/tools/entities_compare_v1.py run \
        --sources "$ROOT/sources.json" --arm "$ARM" --blocks "$BLOCKS" --root "$ROOT" \
        --workers "$WORKERS" --binary target/release/native_expanded_training_run_v1 \
        > "$ROOT/$ARM.log" 2>&1 &
done
wait
timeout "$(left)" python3 python/tools/entities_compare_v1.py eval \
    --sources "$ROOT/sources.json" --blocks "$BLOCKS" --root "$ROOT" \
    --workers "$(nproc)" --binary target/release/expanded_deck_training_v1 > "$ROOT/eval.json"
