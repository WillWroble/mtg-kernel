# Sourced: `stop_pod` stops this RunPod pod (RUNPOD_POD_ID). It tries
# runpodctl, then the GraphQL API with RUNPOD_API_KEY, each bounded to 60 s,
# up to three rounds. It returns 0 only when runpodctl succeeds or the API's
# response names this pod as stopped; otherwise it logs SHUTDOWN FAILED and
# returns 1. Without RUNPOD_POD_ID, or with STOP_POD=0, it does nothing.
stop_pod() {
    if [ -z "${RUNPOD_POD_ID:-}" ] || [ "${STOP_POD:-1}" != 1 ]; then
        return 0
    fi
    local round response
    for round in 1 2 3; do
        if command -v runpodctl > /dev/null && timeout 60 runpodctl stop pod "$RUNPOD_POD_ID"; then
            return 0
        fi
        if [ -n "${RUNPOD_API_KEY:-}" ]; then
            response=$(timeout 60 curl -sS -H "Content-Type: application/json" \
                -H "Authorization: Bearer $RUNPOD_API_KEY" \
                -d "{\"query\":\"mutation { podStop(input: {podId: \\\"$RUNPOD_POD_ID\\\"}) { id } }\"}" \
                https://api.runpod.io/graphql) || response=""
            if printf '%s' "$response" | grep -q "\"podStop\":{\"id\":\"$RUNPOD_POD_ID\"}"; then
                return 0
            fi
        fi
        [ "$round" = 3 ] || sleep 10
    done
    echo "SHUTDOWN FAILED: pod $RUNPOD_POD_ID did not stop and may still be billing" >&2
    return 1
}
