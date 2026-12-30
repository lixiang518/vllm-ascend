#!/usr/bin/env bash
set -Eeu
app_dir=${VLLM_WORKDIR:-/opt/tiger/vllm}
log_file="$app_dir/vllm.log"
mkdir -p "$app_dir"
touch "$log_file"
exec > >(tee -a "$log_file") 2>&1
exec /vllm-workspace/upgrade-v034/.venv/bin/python "${VLLM_WORKDIR:-/opt/tiger/vllm}/bootstrap.py" "$@"
