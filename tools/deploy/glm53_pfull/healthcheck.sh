#!/usr/bin/env bash
set -euo pipefail
source "${GLM53_HOME:-/opt/tiger/vllm/glm53}/environment.sh"
restore_container_environment
bind=${GLM_BIND_HOST:-}
if [[ -z $bind ]]; then
    bind=0.0.0.0
    [[ -n ${BYTED_HOST_IPV6:-} || ${GLM_NODE_IP:-} == *:* ]] && bind=::
fi
case "$bind" in
    ::) host='[::1]' ;;
    0.0.0.0) host=127.0.0.1 ;;
    *:*) host="[$bind]" ;;
    *) host=$bind ;;
esac
exec curl --noproxy '*' --fail --silent --show-error --max-time 10 "http://$host:${PORT0:-8000}/health"
