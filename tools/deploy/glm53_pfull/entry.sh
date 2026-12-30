#!/usr/bin/env bash
set -Eeuo pipefail
trap 'status=$?; echo "[glm53] entry failed (status=$status, line=$LINENO)" >&2; exit "$status"' ERR
source "${GLM53_HOME:-/opt/tiger/vllm/glm53}/environment.sh"
restore_container_environment
export GLM53_HOME=${GLM53_HOME:-/opt/tiger/vllm/glm53}
export VLLM_WORKDIR=${VLLM_WORKDIR:-/opt/tiger/vllm}
mkdir -p "$VLLM_WORKDIR"
touch "$VLLM_WORKDIR/vllm.log"
exec > >(tee -a "$VLLM_WORKDIR/vllm.log") 2>&1
echo "[glm53] Bernard entry started; log=$VLLM_WORKDIR/vllm.log"
exec bash "$GLM53_HOME/glm-start.sh" "$@"
