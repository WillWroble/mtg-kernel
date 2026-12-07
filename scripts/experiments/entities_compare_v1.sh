#!/usr/bin/env bash
# Entities net vs net-8 on one pod (python/tools/entities_compare_v1.py).
#
#   scripts/experiments/entities_compare_v1.sh ROOT BLOCKS [MAX_HOURS]
#
# Builds the binaries, writes both arms' fresh sources once, trains both
# arms concurrently for BLOCKS blocks of 1,620 games (an entities iteration
# costs about five net-8 iterations, so net-8 gets a fifth of the CPUs),
# and, every EVAL_EVERY blocks (default BLOCKS), once both arms reach it,
# plays their checkpoints against each other (ROOT/eval-block-NN.json,
# written only for the complete panel; BLOCKS must be a multiple of
# EVAL_EVERY). Rerunning resumes. The whole workflow, setup included, runs
# under one deadline of MAX_HOURS (default 6, must be positive); when it
# ends, for any reason, the pod is stopped on RunPod (set STOP_POD=0 to keep
# it running), so a forgotten run cannot keep billing.
#
# ARMS (default "net8 entities") picks the arms this pod trains; a pod with
# one arm gives it every CPU and skips the evaluation, which needs both.
# ENTITIES_GPU=1 trains the entities net on the GPU server
# (python/tools/entities_gpu_v1/server.py, log in ROOT/server.log), started
# here under the same deadline.
#
# ENTITIES_RECIPE=RECIPE (e.g. p2-capped) switches the entities arm to a
# fresh lineage of that recipe once (switch_entities_recipe).
#
# GPU=1 is the GPU version of the run: both arms play and train on the GPU
# in PyTorch with MERGE (default 16) of the schedule's updates as one update
# of 10*MERGE games, at learning rate LR (default 4e-4), one collection
# thread per game. The entities net plays and trains on the entities server
# (as with ENTITIES_GPU=1, scoring there too); net-8 on a second server
# (MTG_NET8_SERVER, python/tools/entities_gpu_v1/net8.py), which also scores
# the entities arm's net-8 opponent and the evaluation's net-8.
#
# ENTITIES_NET=xgraph (with GPU=1) makes the entities arm the x-graph learner:
# MageZero's own entity net on XMage graphs (x_learner_v1), playing and
# training on python/tools/entity_net_gpu_v1/gpu_server.py (MAGEZERO_SRC: a
# clone of WillWroble/magezero at MAGEZERO_COMMIT next to the repo; socket
# MTG_XGRAPH_SERVER, log ROOT/xgraph-server.log), and every game of both arms
# and of the evaluations plays XMage combat (entities_compare_v1.py --learner
# xgraph). Net-8 keeps its server. Use a new ROOT: its sources.json holds the
# x-graph source (entities_init_v1 xsources), made by that server.
# XGRAPH_LOGIT_CAP=CAP bounds that server's policy logits at CAP (gpu_server.py
# --logit-cap; default 0, none). XGRAPH_REPLICAS=K (default 1) runs K copies of
# that server on the GPU (sockets xgraph.sock, xgraph-1.sock, ...): collection
# threads score on all K (MTG_XGRAPH_SCORE_SERVERS), training on the first.
#
# EVAL_AGAINST=K makes the pod an evaluator only: it trains nothing and, at
# every EVAL_EVERY mark up to BLOCKS, plays the entities checkpoint against
# net-8's block K (ROOT/eval-eNN-nKK.json). MIRROR_URL=URL first copies the
# sources and those checkpoints from another comparison's ROOT served at URL
# (entities_compare_v1.py mirror; ROOT must be that comparison's path).
# With it, EVAL_BLOCKS="N..." evaluates those entities blocks instead of every
# mark, and XGRAPH_TEMPERATURE=T samples the entities net at temperature T
# (gpu_server.py --temperature; ROOT/eval-eNN-nKK-tT.json). EVAL_OPPONENT_ARM=entities
# plays an earlier entities checkpoint instead, its block K (ROOT/eval-eNN-eKK.json;
# the mirror copies it too).
#
# A48_BASELINE=1 (with GPU=1 ENTITIES_NET=xgraph) compares each net under
# its own algorithm against Jack's fixed opponent A48: net-8 trains on his
# CPU trainer unchanged (10-game updates, the baseline's learning rate; no
# net-8 server, so every net-8 scores on the CPU); the x-graph entities net
# trains by PPO on its server, one update per 1,620-game block (MERGE 162,
# PPO_LR default 1e-4, PPO_CLIP default 0.2, PPO_MINIBATCH default 64 whole
# decisions, PPO_EPOCHS passes, default 1), its block-start games playing the previous block's
# net. FIXED (a48, the default, or g115: Jack's released Archon 1 or 3,
# its SHA256SUMS checked, rebound to this build by rebind_card_db_v1.py) is
# both arms' fixed opponent (sources entry FIXED). Each arm runs on its own
# (a48_arm_loop): every EVAL_EVERY mark plays its checkpoint against FIXED
# (ROOT/eval-ARM-NN-FIXED.json), either arm only every PANEL_EVERY
# marks (default 5), and every block records its own FIXED training
# games' win rate (ARM/block-NN.FIXED.json). Switching FIXED mid-run,
# FIXED_FROM=N leaves the finished marks before block N unevaluated against
# it, and ENTITIES_PANEL_BLOCKS="N..." first evaluates those entities blocks,
# (NET8_PPO=1 with ARMS=net8 GPU=1: net-8 trains as the entities arm does, by
# PPO on the GPU server, one update per block, the previous block's net as
# its 50% opponent; the server keeps the true Adam step counts in
# ROOT/net8-adam-steps.json.)
# against PANEL_AGAINST (another release, e.g. basilisk1) if set; with
# PANEL_AGAINST_EVERY=N, every Nth mark trained also plays PANEL_AGAINST.
#
# ENTITIES_ROLLBACK=N sets the entities arm back to its block-N checkpoint
# (0: its fresh source) once (rollback_entities): it then trains again from
# block N+1.
set -euo pipefail

MAGEZERO_COMMIT=ee6876b

# shellcheck source=runpod_stop_v1.sh
source "$(dirname "${BASH_SOURCE[0]}")/runpod_stop_v1.sh"

# The EXIT trap of `main`: stops the pod, and turns a successful run whose
# pod did not stop into status 3, so a shutdown failure is never reported
# as success.
finish() {
    local status=$1
    if ! stop_pod && [ "$status" = 0 ]; then
        status=3
    fi
    exit "$status"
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
# background (W from ARM_WORKERS), each appending to its log ROOT/ARM.log
# under a heading, and waits for each. Fails, naming every failed arm,
# unless all succeed.
run_arms() {
    local arms=($ARMS) pids=() i status failed=0
    for i in "${!arms[@]}"; do
        echo "== $(date -u) $*" >> "$ROOT/${arms[$i]}.log"
        # shellcheck disable=SC2086 # ARM_ARGS holds words
        "$@" --arm "${arms[$i]}" --workers "${ARM_WORKERS[${arms[$i]}]}" ${ARM_ARGS[${arms[$i]}]:-} \
            >> "$ROOT/${arms[$i]}.log" 2>&1 &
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

# The entities recipe of the active entities source: the initial state that
# ROOT/sources.json pins (its hash checked), `entities-initial.bin` being the
# comparison's original p2 and `entities-initial-RECIPE.bin` a switch's.
active_entities_recipe() {
    python3 - "$ROOT/sources.json" <<'PY'
import hashlib, json, re, sys
from pathlib import Path
pin = json.loads(Path(sys.argv[1]).read_text())["entities"]["e_learner"]["initial"]
path = Path(pin["path"])
if hashlib.sha256(path.read_bytes()).hexdigest() != pin["sha256"]:
    sys.exit(f"the pinned entities source {path} does not match its hash")
match = re.fullmatch(r"entities-initial(?:-(.+))?\.bin", path.name)
if not match:
    sys.exit(f"cannot tell the recipe of the entities source {path}")
print(match.group(1) or "p2")
PY
}

# Makes RECIPE (ENTITIES_RECIPE, an entities_init_v1 recipe) the entities
# arm's recipe, unless it already is: a fresh initial state of RECIPE (seed
# 1) becomes the entities source in ROOT/sources.json (net-8's source is
# untouched), after the entities arm's blocks and every evaluation so far
# move to a new ROOT/before-RECIPE[-K], so the arm trains again from block 1
# and the milestone evaluations compare the new lineage.
switch_entities_recipe() {
    local recipe=$1 active before path k=1 item
    active=$(active_entities_recipe) || return 1
    [ "$active" = "$recipe" ] && return 0
    before="$ROOT/before-$recipe"
    while [ -e "$before" ]; do
        k=$((k + 1))
        before="$ROOT/before-$recipe-$k"
    done
    mkdir -p "$before" "$ROOT/sources"
    path="$ROOT/sources/entities-initial-$recipe.bin"
    target/release/entities_init_v1 init "$path" 1 "$recipe"
    for item in "$ROOT/entities" "$ROOT"/eval-block-* "$ROOT"/eval-e*; do
        [ -e "$item" ] && mv "$item" "$before/"
    done
    # Last, so an interrupted switch is redone in full.
    python3 - "$ROOT/sources.json" "$path" <<'PY'
import hashlib, json, sys
from pathlib import Path
sources, path = Path(sys.argv[1]), Path(sys.argv[2])
data = json.loads(sources.read_text())
data["entities"]["e_learner"]["initial"] = {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
partial = sources.with_name(sources.name + ".partial")
partial.write_text(json.dumps(data) + "\n")
partial.replace(sources)
PY
    echo "$(date -u) switched the entities arm from $active to $recipe" > "$before/switched"
}

# Moves the entities arm's blocks after N, and the evaluations after N, to
# ROOT/before-rollback-N, once (its `rolled-back` marker), so the arm resumes
# from its block-N checkpoint and the later milestones are evaluated again.
rollback_entities() {
    local n=$1 before="$ROOT/before-rollback-$1" item b
    [ -e "$before/rolled-back" ] && return 0
    [ "$n" = 0 ] || [ -e "$ROOT/entities/$(printf block-%02d "$n")/completion.json" ] || {
        echo "the entities arm has no finished block $n to roll back to" >&2
        return 1
    }
    mkdir -p "$before"
    for item in "$ROOT"/entities/block-* "$ROOT"/eval-block-* "$ROOT"/eval-entities-*; do
        [ -e "$item" ] || continue
        b=$(basename "$item" | sed -E 's/^(eval-)?(block|entities)-0*([0-9]+).*/\3/')
        [ "$b" -gt "$n" ] && mv "$item" "$before/"
    done
    echo "$(date -u) rolled the entities arm back to block $n" > "$before/rolled-back"
}

# Adds release $1 to ROOT/sources.json as its own entry, once: Jack's released
# checkpoint (its SHA256SUMS checked, the checkpoint the one his manifests
# pin), rebound to this build's card database.
declare -A FIXED_RELEASE=([a48]=archon-1-pauper [g115]=archon-3-pauper [basilisk1]=basilisk-1-pauper
    [basilisk2]=basilisk-2-pauper)
declare -A FIXED_CHECKPOINT=([a48]=beb86b4116c6eaa8406f12eb391adde1a637e063375740ea0b9812251bcff4a4
    [g115]=88c0b997708c2b5156b44f3940ad9d5d682f78ac24d346978bb3c9f34c59e8d1
    [basilisk1]=8a52be51b92d9f7bbca211c5f0a20c7f291c1c78a74f1dd83fb71c1cb27c8837
    [basilisk2]=a4d9838498dfd9e9be9a2ff166fd3efe40b16787a49d2093518764fb0d6344ab)
add_fixed_source() {
    local name=$1
    python3 -c 'import json, sys; sys.exit(sys.argv[2] in json.load(open(sys.argv[1])))' "$ROOT/sources.json" "$name" \
        || return 0
    local url=https://huggingface.co/mtg-kernel/${FIXED_RELEASE[$name]}/resolve/main
    local checkpoint=${FIXED_CHECKPOINT[$name]} release=$ROOT/sources/$name-release file card_db
    mkdir -p "$release"
    curl -fsSL --retry 3 "$url/SHA256SUMS" -o "$release/SHA256SUMS"
    grep -q "^$checkpoint  weights/$checkpoint.json$" "$release/SHA256SUMS"
    for file in $(awk '{print $2}' "$release/SHA256SUMS"); do
        mkdir -p "$release/$(dirname "$file")"
        curl -fsSL --retry 3 "$url/$file" -o "$release/$file"
    done
    (cd "$release" && sha256sum -c --quiet SHA256SUMS)
    # This build's card database: its own fresh net-8's initialization target.
    card_db=$(python3 - "$ROOT/sources.json" <<'PY'
import json, sys
play_import = json.load(open(json.load(open(sys.argv[1]))["net8"]["play_import"]["path"]))
print(json.load(open(play_import["initialization"]["path"]))["target"]["card_db_hash"])
PY
)
    python3 python/tools/rebind_card_db_v1.py rebind --release "$release/weights" --card-db-hash "$card_db" \
        --out "$ROOT/sources/$name" > "$ROOT/sources/$name.json"
    python3 - "$ROOT/sources.json" "$ROOT/sources/$name.json" "$name" <<'PY'
import json, os, sys
sources = json.load(open(sys.argv[1]))
sources[sys.argv[3]] = json.load(open(sys.argv[2]))
with open(sys.argv[1] + ".partial", "w") as out:
    json.dump(sources, out, indent=1)
os.replace(sys.argv[1] + ".partial", sys.argv[1])
PY
}

# Plays ARM's block MARK against release OPPONENT (default FIXED;
# ROOT/eval-ARM-NN-OPPONENT.json), once.
fixed_panel() {
    local arm=$1 mark=$2 opponent=${3:-$FIXED} out
    out=$ROOT/$(printf "eval-%s-%02d-%s.json" "$arm" "$mark" "$opponent")
    [ -s "$out" ] && return 0
    python3 python/tools/entities_compare_v1.py eval --arm "$arm" --opponent-source "$opponent" \
        --sources "$ROOT/sources.json" --blocks "$mark" --root "$ROOT" --workers "$(( $(nproc) / $(wc -w <<< "$ARMS") ))" \
        --binary target/release/expanded_deck_training_v1 --out "$out" "${learner[@]}" \
        >> "$ROOT/$arm.log" 2>&1
}

# One arm of the fixed-opponent comparison on its own: at every mark, its blocks up to
# the mark, then its checkpoint against FIXED (ROOT/eval-ARM-NN-FIXED.json),
# the CPUs shared between the arms running alongside (ARMS=net8 alone: net-8
# on a CPU-only pod, no x-graph server).
# Each arm plays that panel every PANEL_EVERY marks (default 5), and
# PANEL_AGAINST every PANEL_AGAINST_EVERY; between them its blocks' own FIXED training games
# (ARM/block-NN.FIXED.json, --record-fixed-games) measure it.
a48_arm_loop() {
    local arm=$1 mark panel
    if [ "$arm" = entities ]; then
        for mark in ${ENTITIES_PANEL_BLOCKS:-}; do
            fixed_panel entities "$mark" "${PANEL_AGAINST:-$FIXED}" || return 1
        done
    fi
    for mark in $marks; do
        panel=0
        if (( mark % ${PANEL_EVERY:-5} == 0 )); then panel=1; fi
        # A resumed run skips every finished mark at once: walking them one by
        # one costs a pass over all earlier blocks each.
        # A second opponent due at this mark keeps it from being skipped.
        if [ -e "$ROOT/$arm/$(printf block-%02d "$mark")/completion.json" ] && { [ "$panel" = 0 ] \
                || (( mark < ${FIXED_FROM:-1} )) || [ -s "$ROOT/$(printf "eval-%s-%02d-%s.json" "$arm" "$mark" "$FIXED")" ]; } \
                && { [ -z "${PANEL_AGAINST_EVERY:-}" ] || (( mark % PANEL_AGAINST_EVERY )) \
                     || [ -s "$ROOT/$(printf "eval-%s-%02d-%s.json" "$arm" "$mark" "$PANEL_AGAINST")" ]; }; then
            continue
        fi
        ARMS=$arm run_arms python3 python/tools/entities_compare_v1.py run \
            --sources "$ROOT/sources.json" --blocks "$mark" --root "$ROOT" \
            --binary target/release/native_expanded_training_run_v1 "${learner[@]}" || return 1
        if [ "$panel" = 1 ]; then
            fixed_panel "$arm" "$mark" || return 1
        fi
        if [ -n "${PANEL_AGAINST_EVERY:-}" ] && (( mark % PANEL_AGAINST_EVERY == 0 )); then
            fixed_panel "$arm" "$mark" "$PANEL_AGAINST" || return 1
        fi
    done
}

# The workflow itself, run under the deadline by `main`.
workflow() {
    ROOT=$(realpath -m "$1")
    local blocks=$2 repo
    repo=$(cd "$(dirname "$0")/../.." && pwd)
    ARMS=${ARMS:-net8 entities}
    declare -gA ARM_WORKERS ARM_ARGS
    local xgraph=0 learner=()
    if [ "${ENTITIES_NET:-entities}" = xgraph ]; then
        # (net-8 alone needs no x-graph server: the flag only sets its games' combat.)
        if { [ "${GPU:-0}" != 1 ] && [ "$ARMS" != net8 ]; } || [ -n "${ENTITIES_RECIPE:-}" ]; then
            echo "ENTITIES_NET=xgraph runs with GPU=1 (or ARMS=net8) and without ENTITIES_RECIPE" >&2
            return 2
        fi
        xgraph=1
        learner=(--learner xgraph)
    elif [ "${ENTITIES_NET:-entities}" != entities ]; then
        echo "ENTITIES_NET must be entities or xgraph, not $ENTITIES_NET" >&2
        return 2
    fi
    if [ -z "${EVAL_AGAINST:-}" ] && [ -n "${EVAL_BLOCKS:-}${XGRAPH_TEMPERATURE:-}${MIRROR_URL:-}${EVAL_OPPONENT_ARM:-}" ]; then
        echo "EVAL_BLOCKS, XGRAPH_TEMPERATURE, MIRROR_URL and EVAL_OPPONENT_ARM need EVAL_AGAINST" >&2
        return 2
    fi
    if [ -n "${XGRAPH_TEMPERATURE:-}" ] && [ "$xgraph" != 1 ]; then
        echo "XGRAPH_TEMPERATURE samples the x-graph server; it needs ENTITIES_NET=xgraph" >&2
        return 2
    fi
    if [ -n "${EVAL_AGAINST:-}" ] && [ "$ARMS" != "net8 entities" ]; then
        echo "EVAL_AGAINST evaluates both arms' checkpoints; leave ARMS unset" >&2
        return 2
    fi
    if [ "${A48_BASELINE:-0}" = 1 ] && { [ "$xgraph" != 1 ] \
            || { [ "$ARMS" != "net8 entities" ] && [ "$ARMS" != net8 ] && [ "$ARMS" != entities ]; } \
            || [ -n "${EVAL_AGAINST:-}${MERGE:-}${LR:-}${XGRAPH_TEMPERATURE:-}" ]; }; then
        # XGRAPH_TEMPERATURE scales the x-graph's sampled logits, so in a
        # training run it would play games the PPO update does not assume.
        echo "A48_BASELINE trains both arms or one (ARMS) with ENTITIES_NET=xgraph, GPU=1 unless ARMS=net8, without EVAL_AGAINST, MERGE, LR or XGRAPH_TEMPERATURE" >&2
        return 2
    fi
    FIXED=${FIXED:-a48}
    if [ -z "${FIXED_RELEASE[$FIXED]:-}" ] || [ -z "${FIXED_RELEASE[${PANEL_AGAINST:-$FIXED}]:-}" ]; then
        echo "FIXED and PANEL_AGAINST must be among: ${!FIXED_RELEASE[*]}" >&2
        return 2
    fi
    if [ "${A48_BASELINE:-0}" = 1 ]; then
        { [ "$ARMS" = net8 ] && [ "${NET8_PPO:-0}" != 1 ]; } || ENTITIES_GPU=1
        # Net-8's collection takes one worker per game of its 10-game update;
        # the entities collection one thread per game of its block.
        ARM_WORKERS[net8]=10
        ARM_WORKERS[entities]=160
        ARM_ARGS[net8]="--fixed-source $FIXED --record-fixed-games"
        ARM_ARGS[entities]="--merge 162 --learning-rate ${PPO_LR:-1e-4} --max-batch-mebibytes 16384 \
--fixed-source $FIXED --previous-block-opponent --record-fixed-games"
        if [ "${NET8_PPO:-0}" = 1 ]; then
            ARM_WORKERS[net8]=160
            ARM_ARGS[net8]=${ARM_ARGS[entities]}
        fi
    elif [ "${GPU:-0}" = 1 ]; then
        local merge=${MERGE:-16} lr=${LR:-4e-4} arm
        ENTITIES_GPU=1
        for arm in $ARMS; do
            ARM_WORKERS[$arm]=$(( 10 * merge ))
        done
        # A wide update's trajectories exceed the default 512 MiB bound (several
        # MB per game, more as games lengthen), so both arms take the driver's
        # largest (4096 MiB); both updates read their rows directly (one
        # preparation worker).
        ARM_ARGS[net8]="--merge $merge --learning-rate $lr --max-batch-mebibytes 4096"
        ARM_ARGS[entities]="--merge $merge --learning-rate $lr --max-batch-mebibytes 4096"
    elif [ "$ARMS" = "net8 entities" ]; then
        ARM_WORKERS[net8]=$(( $(nproc) / 5 > 2 ? $(nproc) / 5 : 2 ))
        ARM_WORKERS[entities]=$(( $(nproc) > ARM_WORKERS[net8] + 1 ? $(nproc) - ARM_WORKERS[net8] : 1 ))
    elif [ "$ARMS" = net8 ] || [ "$ARMS" = entities ]; then
        # Collection uses at most one worker per game (10 per update), and
        # the native driver accepts at most 32; the entities gradient takes
        # every core on its own.
        ARM_WORKERS[$ARMS]=$(( $(nproc) < 16 ? $(nproc) : 16 ))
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
    local marks
    marks=${EVAL_BLOCKS:-$(seq "${EVAL_EVERY:-$blocks}" "${EVAL_EVERY:-$blocks}" "$blocks")}
    if [ -n "${MIRROR_URL:-}" ]; then
        # shellcheck disable=SC2086 # the marks are words
        python3 python/tools/entities_compare_v1.py mirror --url "$MIRROR_URL" --root "$ROOT" \
            --blocks $marks $([ "${EVAL_OPPONENT_ARM:-net8}" = net8 ] && echo --opponent-blocks) "$EVAL_AGAINST"
    fi
    if [ "$xgraph" = 0 ] && [ ! -s "$ROOT/sources.json" ]; then
        target/release/entities_init_v1 sources "$ROOT/sources" 1 > "$ROOT/sources.json.partial"
        mv "$ROOT/sources.json.partial" "$ROOT/sources.json"
    fi
    if [ -n "${ENTITIES_RECIPE:-}" ]; then
        switch_entities_recipe "$ENTITIES_RECIPE"
    fi
    if [ -n "${ENTITIES_ROLLBACK:-}" ]; then
        rollback_entities "$ENTITIES_ROLLBACK"
    fi

    if [ "${ENTITIES_GPU:-0}" = 1 ]; then
        # The server end to end on its device first (against a CPU forward).
        if ! python3 python/tools/entities_gpu_v1/server_check.py --device cuda > "$ROOT/server_check.log" 2>&1; then
            echo "the entities GPU server check failed; see $ROOT/server_check.log" >&2
            return 1
        fi
        # One server for the entities net; in GPU mode a second one for
        # net-8 (the learner arm's net and the entities arm's net-8 opponent).
        local names=(entities) servers="" name _
        if [ "$xgraph" = 1 ]; then
            # MageZero itself, at the commit the server is written against,
            # then its checks: the preprocessing and heads on hand-built
            # XMage states, and the server end to end over its socket.
            local magezero
            magezero=$(cd "$repo/.." && pwd)/magezero-$MAGEZERO_COMMIT
            if [ ! -d "$magezero/.git" ]; then
                rm -rf "$magezero"
                git clone --quiet https://github.com/WillWroble/magezero "$magezero"
            fi
            git -C "$magezero" checkout --quiet "$MAGEZERO_COMMIT"
            python3 -m pip install --quiet h5py
            export MAGEZERO_SRC="$magezero/src/magezero"
            for check in magezero_check server_check; do
                python3 "python/tools/entity_net_gpu_v1/$check.py" --device cuda > "$ROOT/xgraph-$check.log" 2>&1 || {
                    echo "the x-graph $check failed; see $ROOT/xgraph-$check.log" >&2
                    return 1
                }
            done
            names=()
        fi
        # The entities recipe's PyTorch forward against the Rust one (whose
        # forward scores the evaluations) on a stored game's graphs.
        # The game is the one full game an evaluation keeps
        # (entities_compare_v1.py); the recipe is the active source's.
        if [ "$xgraph" = 0 ] && [ -s "$ROOT/parity-game.json" ]; then
            local recipe
            recipe=$(active_entities_recipe) || return 1
            rm -rf "$ROOT/parity-fixture"
            target/release/entities_init_v1 parity "$ROOT/parity-game.json" "$ROOT/parity-fixture" 200 "$recipe"
            python3 python/tools/entities_gpu_v1/parity_check.py "$ROOT/parity-fixture" --device cuda \
                > "$ROOT/parity_check.log" 2>&1 || {
                echo "the entities PyTorch/Rust parity check failed; see $ROOT/parity_check.log" >&2
                return 1
            }
        fi
        if [ "${GPU:-0}" = 1 ] && { [ "${A48_BASELINE:-0}" != 1 ] || [ "${NET8_PPO:-0}" = 1 ]; }; then
            python3 python/tools/entities_gpu_v1/net8_check.py --device cuda > "$ROOT/net8_check.log" 2>&1 || {
                echo "the net-8 GPU check failed; see $ROOT/net8_check.log" >&2
                return 1
            }
            names+=(net8)
        fi
        local net8_ppo=() server_args
        [ "${NET8_PPO:-0}" = 1 ] && net8_ppo=(--ppo-clip "${PPO_CLIP:-0.2}" --minibatch "${PPO_MINIBATCH:-64}" --epochs "${PPO_EPOCHS:-1}" \
            --adam-steps "$ROOT/net8-adam-steps.json")
        for name in "${names[@]}"; do
            rm -f "$ROOT/$name.sock"
            server_args=()
            [ "$name" = net8 ] && server_args=("${net8_ppo[@]}")
            python3 python/tools/entities_gpu_v1/server.py --socket "$ROOT/$name.sock" --stats 300 \
                "${server_args[@]}" > "$ROOT/$name-server.log" 2>&1 &
            servers="$servers $!"
        done
        if [ "$xgraph" = 1 ]; then
            local replica scoring=() ppo=()
            [ "${A48_BASELINE:-0}" = 1 ] && ppo=(--ppo-clip "${PPO_CLIP:-0.2}" --minibatch "${PPO_MINIBATCH:-64}" \
                --epochs "${PPO_EPOCHS:-1}")
            for replica in xgraph $(seq -f xgraph-%g 1 $(( ${XGRAPH_REPLICAS:-1} - 1 ))); do
                rm -f "$ROOT/$replica.sock"
                python3 python/tools/entity_net_gpu_v1/gpu_server.py --socket "$ROOT/$replica.sock" --device cuda \
                    --stats 300 --logit-cap "${XGRAPH_LOGIT_CAP:-0}" --temperature "${XGRAPH_TEMPERATURE:-1}" \
                    "${ppo[@]}" \
                    > "$ROOT/$replica-server.log" 2>&1 &
                servers="$servers $!"
                names+=("$replica")
                scoring+=("$ROOT/$replica.sock")
            done
        fi
        # shellcheck disable=SC2064 # the PIDs are fixed now
        trap "status=\$?; kill $servers 2> /dev/null || true; wait $servers 2> /dev/null || true; exit \$status" EXIT
        for name in "${names[@]}"; do
            for _ in $(seq 120); do
                [ -S "$ROOT/$name.sock" ] && break
                sleep 1
            done
            if [ ! -S "$ROOT/$name.sock" ]; then
                echo "the $name GPU server did not start; see $ROOT/$name-server.log" >&2
                return 1
            fi
        done
        if [ "$xgraph" = 1 ]; then
            export MTG_XGRAPH_SERVER="$ROOT/xgraph.sock"
            { [ "${A48_BASELINE:-0}" = 1 ] && [ "${NET8_PPO:-0}" != 1 ]; } || export MTG_NET8_SERVER="$ROOT/net8.sock"
            MTG_XGRAPH_SCORE_SERVERS=$(IFS=,; echo "${scoring[*]}")
            export MTG_XGRAPH_SCORE_SERVERS
            # The sources once, the x-graph container made by its server.
            if [ ! -s "$ROOT/sources.json" ]; then
                target/release/entities_init_v1 xsources "$ROOT/sources" 1 > "$ROOT/sources.json.partial"
                mv "$ROOT/sources.json.partial" "$ROOT/sources.json"
            fi
            if [ "${A48_BASELINE:-0}" = 1 ]; then
                add_fixed_source "$FIXED"
                [ -n "${PANEL_AGAINST:-}" ] && add_fixed_source "$PANEL_AGAINST"
            fi
        else
            export MTG_ENTITIES_SERVER="$ROOT/entities.sock"
            if [ "${GPU:-0}" = 1 ]; then
                export MTG_ENTITIES_REMOTE_SCORE=1 MTG_NET8_SERVER="$ROOT/net8.sock"
            fi
        fi
    fi
    local every=${EVAL_EVERY:-$blocks} mark
    if (( every < 1 || blocks % every )); then
        echo "BLOCKS ($blocks) must be a multiple of EVAL_EVERY ($every)" >&2
        return 2
    fi
    if [ "${A48_BASELINE:-0}" = 1 ]; then
        local arm pids=() failed=0
        for arm in $ARMS; do
            a48_arm_loop "$arm" & pids+=("$!")
        done
        for arm in "${pids[@]}"; do
            wait "$arm" || failed=1
        done
        return "$failed"
    fi
    for mark in $marks; do
        local out against=()
        out=$ROOT/eval-block-$(printf %02d "$mark").json
        if [ -n "${EVAL_AGAINST:-}" ]; then
            out=$ROOT/$(printf eval-e%02d-%s%02d "$mark" "$([ "${EVAL_OPPONENT_ARM:-net8}" = net8 ] && echo n || echo e)" \
                "$EVAL_AGAINST")${XGRAPH_TEMPERATURE:+-t$XGRAPH_TEMPERATURE}.json
            against=(--opponent-blocks "$EVAL_AGAINST" --opponent-arm "${EVAL_OPPONENT_ARM:-net8}"
                ${XGRAPH_TEMPERATURE:+--tag "t$XGRAPH_TEMPERATURE"})
        else
            run_arms python3 python/tools/entities_compare_v1.py run \
                --sources "$ROOT/sources.json" --blocks "$mark" --root "$ROOT" \
                --binary target/release/native_expanded_training_run_v1 "${learner[@]}"
        fi
        [ "$ARMS" = "net8 entities" ] || continue
        # Every time: the evaluator reuses seat collections of this exact
        # checkpoint pair and collects again for any other.
        python3 python/tools/entities_compare_v1.py eval \
            --sources "$ROOT/sources.json" --blocks "$mark" --root "$ROOT" --workers "$(nproc)" \
            --binary target/release/expanded_deck_training_v1 --out "$out" "${against[@]}" "${learner[@]}"
    done
}

main() {
    local root=$1 blocks=$2 hours=${3:-6}
    trap 'finish $?' EXIT
    run_with_deadline "${hours}h" "$0" --workflow "$root" "$blocks"
}

if [ "${BASH_SOURCE[0]}" = "$0" ]; then
    if [ "${1:-}" = --workflow ]; then
        shift
        workflow "$@"
    else
        main "$@"
    fi
fi
