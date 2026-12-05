#!/usr/bin/env bash
# A RunPod pod's start command for the entities comparison:
#
#   curl -fsSL https://raw.githubusercontent.com/WillWroble/mtg-kernel/COMMIT/scripts/experiments/entities_compare_v1_pod.sh \
#       | [ARMS=...] [GRACE=SECONDS] bash -s COMMIT BLOCKS MAX_HOURS
#
# Arms the pod's stop guard and one absolute deadline of MAX_HOURS first,
# then, within that deadline, installs the pinned Rust toolchain if missing,
# checks out COMMIT under /workspace/mtg-kernel, and runs
# entities_compare_v1.sh on the remaining budget, with results under
# COMPARE_DIR (default /workspace/compare) and this log in COMPARE_DIR.log. /workspace is
# the pod's (network) volume, so results survive the pod; a new pod on the
# same volume resumes. However this ends, the pod is stopped, after first
# waiting GRACE seconds (default 0) so its log and results can be read.
set -euo pipefail
COMMIT=$1
BLOCKS=$2
MAX_HOURS=$3
GRACE=${GRACE:-0}
RAW=https://raw.githubusercontent.com/WillWroble/mtg-kernel/$COMMIT/scripts/experiments
# REPO: the checkout, one per pod when pods overlap.
REPO=${REPO:-/workspace/mtg-kernel}
COMPARE_DIR=${COMPARE_DIR:-/workspace/compare}
exec >> "$COMPARE_DIR.log" 2>&1
echo "== $(date -u) start: commit $COMMIT, ${ARMS:-net8 entities}, $BLOCKS blocks, $MAX_HOURS h"
# A whole-block update holds every one of its 1,620 games' files: the soft
# open-file limit up to the hard one.
ulimit -n "$(ulimit -Hn)"
echo "== open files: soft $(ulimit -Sn), hard $(ulimit -Hn)"

# A minimal stop until the full helper (bounded retries, API fallback) is
# fetched, so a failed fetch still stops the pod.
stop_pod() {
    [ -z "${RUNPOD_POD_ID:-}" ] || timeout 60 runpodctl stop pod "$RUNPOD_POD_ID"
}
finish() {
    local status=$1
    if [ "$GRACE" -gt 0 ]; then
        echo "== $(date -u) ended with status $status; stopping the pod in $GRACE s"
        sleep "$GRACE"
    fi
    if ! stop_pod && [ "$status" = 0 ]; then
        status=3
    fi
    exit "$status"
}
trap 'finish $?' EXIT
helper=$(curl -fsSL --max-time 60 "$RAW/runpod_stop_v1.sh")
eval "$helper"
deadline=$(awk -v h="$MAX_HOURS" -v now="$(date +%s)" 'BEGIN { if (!(h + 0 > 0)) exit 1; printf "%d", now + h * 3600 }') || {
    echo "MAX_HOURS must be positive, not $MAX_HOURS"
    exit 2
}
left() { echo "$(( deadline - $(date +%s) ))"; }

setup() {
    if ! command -v cargo > /dev/null; then
        curl -fsSL https://sh.rustup.rs | sh -s -- -y --profile minimal --default-toolchain none
    fi
    # Pods share the volume's checkout, and git refuses one another pod's
    # container sees as owned by someone else.
    git config --global --add safe.directory "$REPO"
    if [ ! -d "$REPO/.git" ]; then
        git clone https://github.com/WillWroble/mtg-kernel "$REPO"
    fi
    # One bootstrap runs per volume, so a lock left by a container killed
    # mid-checkout (an outage or a restart) is stale.
    rm -f "$REPO/.git/index.lock"
    git -C "$REPO" fetch origin "$COMMIT"
    git -C "$REPO" checkout --force --detach "$COMMIT"
}
budget=$(left)
if [ "$budget" -le 0 ]; then
    echo "no time left for setup"
    exit 2
fi
timeout --kill-after=60 "${budget}s" bash -c "set -euo pipefail; $(declare -f setup); REPO=$REPO COMMIT=$COMMIT setup"
export PATH="$HOME/.cargo/bin:$PATH"
STOP_POD=0 "$REPO/scripts/experiments/entities_compare_v1.sh" "$COMPARE_DIR" "$BLOCKS" \
    "$(awk -v s="$(left)" 'BEGIN { printf "%.6f", s / 3600 }')"
