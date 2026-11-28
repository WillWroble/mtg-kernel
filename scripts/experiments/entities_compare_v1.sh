#!/usr/bin/env bash
# Entities net vs net-8 on one pod (python/tools/entities_compare_v1.py).
#
#   scripts/experiments/entities_compare_v1.sh ROOT BLOCKS [MAX_HOURS]
#
# Builds the binaries, writes both arms' fresh sources once, trains both
# arms concurrently for BLOCKS blocks of 1,620 games (an entities iteration
# costs about five net-8 iterations, so net-8 gets a fifth of the CPUs),
# then, only if both arms finished, plays the final checkpoints against each
# other (ROOT/eval.json, written only for the complete panel). Rerunning
# resumes. The whole workflow, setup included, runs under one deadline of
# MAX_HOURS (default 6, must be positive); when it ends, for any reason, the
# pod is stopped on RunPod (set STOP_POD=0 to keep it running), so a
# forgotten run cannot keep billing.
#
# ARMS (default "net8 entities") picks the arms this pod trains; a pod with
# one arm gives it every CPU and skips the evaluation, which needs both.
set -euo pipefail

# Stops this pod on RunPod: runpodctl, else the API with the pod's key.
stop_pod() {
    if [ -z "${RUNPOD_POD_ID:-}" ] || [ "${STOP_POD:-1}" != 1 ]; then
        return 0
    fi
    if command -v runpodctl > /dev/null && runpodctl stop pod "$RUNPOD_POD_ID"; then
        return 0
    fi
    if [ -n "${RUNPOD_API_KEY:-}" ]; then
        curl -fsS -H "Content-Type: application/json" -H "Authorization: Bearer $RUNPOD_API_KEY" \
            -d "{\"query\":\"mutation { podStop(input: {podId: \\\"$RUNPOD_POD_ID\\\"}) { id } }\"}" \
            https://api.runpod.io/graphql || true
    fi
}

# Runs COMMAND... under a positive DURATION (timeout(1) syntax). On expiry
# timeout signals the command's whole process group, background children
# included, and kills it 60 s later if it is still running. A zero or
# negative duration is refused before anything starts (timeout would read
# 0 as no limit).
run_with_deadline() {
    local duration=$1
    shift
    if ! awk -v d="${duration%[smhd]}" 'BEGIN { exit !(d + 0 > 0) }'; then
        echo "the deadline must be positive, not $duration" >&2
        return 2
    fi
    timeout --kill-after=60 "$duration" "$@"
}

# Runs `COMMAND... --arm ARM --workers W` for each arm in ARMS in the
# background (W from ARM_WORKERS), each with its log in ROOT/ARM.log, and
# waits for each. Fails, naming every failed arm, unless all succeed.
run_arms() {
    local arms=($ARMS) pids=() i status failed=0
    for i in "${!arms[@]}"; do
        "$@" --arm "${arms[$i]}" --workers "${ARM_WORKERS[${arms[$i]}]}" > "$ROOT/${arms[$i]}.log" 2>&1 &
        pids+=("$!")
    done
    for i in "${!arms[@]}"; do
        status=0
        wait "${pids[$i]}" || status=$?
        if [ "$status" != 0 ]; then
            echo "arm ${arms[$i]} failed with status $status; see $ROOT/${arms[$i]}.log" >&2
            failed=1
        fi
    done
    return "$failed"
}

# The workflow itself, run under the deadline by `main`.
workflow() {
    ROOT=$(realpath -m "$1")
    local blocks=$2 repo
    repo=$(cd "$(dirname "$0")/../.." && pwd)
    ARMS=${ARMS:-net8 entities}
    declare -gA ARM_WORKERS
    if [ "$ARMS" = "net8 entities" ]; then
        ARM_WORKERS[net8]=$(( $(nproc) / 5 > 2 ? $(nproc) / 5 : 2 ))
        ARM_WORKERS[entities]=$(( $(nproc) > ARM_WORKERS[net8] + 1 ? $(nproc) - ARM_WORKERS[net8] : 1 ))
    elif [ "$ARMS" = net8 ] || [ "$ARMS" = entities ]; then
        ARM_WORKERS[$ARMS]=$(nproc)
    else
        echo "ARMS must be net8, entities, or both, not $ARMS" >&2
        return 2
    fi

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
    [ "$ARMS" = "net8 entities" ] || return 0
    python3 python/tools/entities_compare_v1.py eval \
        --sources "$ROOT/sources.json" --blocks "$blocks" --root "$ROOT" \
        --workers "$(nproc)" --binary target/release/expanded_deck_training_v1 --out "$ROOT/eval.json"
}

main() {
    local root=$1 blocks=$2 hours=${3:-6} status=0
    trap stop_pod EXIT
    run_with_deadline "${hours}h" "$0" --workflow "$root" "$blocks" || status=$?
    exit "$status"
}

if [ "${BASH_SOURCE[0]}" = "$0" ]; then
    if [ "${1:-}" = --workflow ]; then
        shift
        workflow "$@"
    else
        main "$@"
    fi
fi
