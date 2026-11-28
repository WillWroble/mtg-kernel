#!/usr/bin/env bash
# A RunPod pod's start command for the entities comparison:
#
#   curl -fsSL https://raw.githubusercontent.com/WillWroble/mtg-kernel/COMMIT/scripts/experiments/entities_compare_v1_pod.sh \
#       | bash -s COMMIT BLOCKS MAX_HOURS
#
# Installs the pinned Rust toolchain if missing, checks out COMMIT under
# /workspace/mtg-kernel, and runs entities_compare_v1.sh with results under
# /workspace/compare and its log in /workspace/compare.log. /workspace is the
# pod's volume, so the results survive the pod stopping. A restarted pod
# resumes the run.
set -euo pipefail
COMMIT=$1
BLOCKS=$2
MAX_HOURS=$3
REPO=/workspace/mtg-kernel
exec >> /workspace/compare.log 2>&1
echo "== $(date -u) start: commit $COMMIT, $BLOCKS blocks, $MAX_HOURS h"

if ! command -v cargo > /dev/null; then
    curl -fsSL https://sh.rustup.rs | sh -s -- -y --profile minimal --default-toolchain none
fi
export PATH="$HOME/.cargo/bin:$PATH"
if [ ! -d "$REPO/.git" ]; then
    git clone https://github.com/WillWroble/mtg-kernel "$REPO"
fi
git -C "$REPO" fetch origin "$COMMIT"
git -C "$REPO" checkout --detach "$COMMIT"
exec "$REPO/scripts/experiments/entities_compare_v1.sh" /workspace/compare "$BLOCKS" "$MAX_HOURS"
