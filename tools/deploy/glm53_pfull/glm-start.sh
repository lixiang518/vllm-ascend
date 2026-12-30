#!/usr/bin/env bash
set -Eeuo pipefail
stage=configuration
trap 'status=$?; echo "[glm53] startup failed: stage=$stage status=$status line=$LINENO" >&2; exit "$status"' ERR
export GLM53_HOME=${GLM53_HOME:-/opt/tiger/vllm/glm53}
export VLLM_WORKDIR=${VLLM_WORKDIR:-/opt/tiger/vllm}
export GLM_PD_ROLE=${GLM_PD_ROLE:-auto}
echo "[glm53] stage=$stage role=$GLM_PD_ROLE port=${PORT0:-8000}"
if [[ -z ${MODEL_PATH:-} ]]; then
    echo '[glm53] Set MODEL_PATH to the GLM-5.3 W4A4 model directory' >&2
    exit 1
fi
[[ $GLM_PD_ROLE == auto || $GLM_PD_ROLE == local || $GLM_PD_ROLE == prefill || $GLM_PD_ROLE == decode ]]

stage=ascend-environment
echo "[glm53] stage=$stage"
# CANN scripts may reference unset variables.
set +u
source "${ASCEND_TOOLKIT_ENV:-/usr/local/Ascend/ascend-toolkit/set_env.sh}"
source "${ASCEND_ATB_ENV:-/usr/local/Ascend/nnal/atb/set_env.sh}"
set -u
export PYTHONUNBUFFERED=1

stage=model-download
if [[ $MODEL_PATH == hdfs://* ]]; then
    export LOCAL_MODEL_PATH=${LOCAL_MODEL_PATH:-$VLLM_WORKDIR/models/GLM-5.3-W4A4}
    mkdir -p "$(dirname "$LOCAL_MODEL_PATH")"
    echo "[glm53] stage=$stage source=$MODEL_PATH cache=$LOCAL_MODEL_PATH; waiting for download lock"
    exec 9>"${LOCAL_MODEL_PATH}.download.lock"
    flock 9
    if [[ -f "$LOCAL_MODEL_PATH/.hdfs-source" ]] && [[ $(cat "$LOCAL_MODEL_PATH/.hdfs-source") == "$MODEL_PATH" ]]; then
        echo '[glm53] model cache source matches; reusing weights'
    else
        [[ ! -e $LOCAL_MODEL_PATH ]] || { echo '[glm53] Model cache has a different or missing source marker; choose another LOCAL_MODEL_PATH' >&2; exit 1; }
        temporary_dir=$(mktemp -d "$(dirname "$LOCAL_MODEL_PATH")/.glm53-download.XXXXXX")
        trap 'rm -rf "$temporary_dir"' EXIT
        hdfs_bin=${HDFS_BIN:-/opt/tiger/arnold/hdfs_client/hdfs}
        download_started=$SECONDS
        echo '[glm53] downloading model weights from HDFS'
        "$hdfs_bin" dfs -get -s -c 32 --ct 32 -t 32 "$MODEL_PATH" "$temporary_dir/model"
        test -f "$temporary_dir/model/config.json"
        printf '%s\n' "$MODEL_PATH" > "$temporary_dir/model/.hdfs-source"
        mv "$temporary_dir/model" "$LOCAL_MODEL_PATH"
        rmdir "$temporary_dir"
        trap - EXIT
        echo "[glm53] model download complete in $((SECONDS - download_started))s"
    fi
    flock -u 9
    exec 9>&-
else
    export LOCAL_MODEL_PATH=${LOCAL_MODEL_PATH:-$MODEL_PATH}
fi
stage=model-config
echo "[glm53] stage=$stage path=$LOCAL_MODEL_PATH"
test -f "$LOCAL_MODEL_PATH/config.json"
stage=launch
echo "[glm53] stage=$stage; public /health waits for both P and D engines"
exec python3 -u "$GLM53_HOME/launch.py" "$@"
