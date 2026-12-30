#!/usr/bin/env bash
set -Eeu
stage=configuration
trap 'status=$?; printf "[PD freeze] Startup failed: stage=%s line=%s exit_code=%s\n" "$stage" "$LINENO" "$status" >&2; exit "$status"' ERR
: "${PORT0:?PD bootstrap must set PORT0}"
: "${MODEL_PATH:?Set MODEL_PATH to an HDFS or local checkpoint}"
workdir=/vllm-workspace/upgrade-v034
python="$workdir/.venv/bin/python"
native="$workdir/native-cann921-pinned"
app_dir=${VLLM_WORKDIR:-/opt/tiger/vllm}
state_dir=${PD_RUNTIME_DIR:-$app_dir/runtime}
stage=ascend_environment
set +u
source /usr/local/Ascend/cann-9.2.1/set_env.sh
set -u
"$python" -c 'from acl.rt import memcpy; print("[PD freeze] Ascend Python bindings loaded", flush=True)'

if [[ ${PD_KV_TRANSPORT:-pcie_ipc} == pcie_ipc ]]; then
    stage=pcie_ipc_api
    PYTHONPATH="$app_dir:$workdir/dsl-with-qw${PYTHONPATH:+:$PYTHONPATH}" \
        "$python" -c 'from pd_pcie_transfer import acl_api; acl_api(); print("[PD freeze] CANN PCIe IPC APIs verified", flush=True)'
fi

# Runtime is in the immutable image; startup never downloads the runtime archive.
stage=frozen_runtime
test -s "$native/libengram_hixl.so"
test -s "$workdir/dsl-with-qw/ops_trial16/_aicpu/mqsmla_metadata_kernel.so"
test -s /root/bench950/opt-20261201/aot-pitched/index.json
"$python" "$app_dir/launch.py" --check-ports
mkdir -p "$state_dir"

stage=checkpoint
model_dir=$MODEL_PATH
if [[ $MODEL_PATH == hdfs://* ]]; then
    hdfs=${HDFS_BIN:-/opt/tiger/arnold/hdfs_client/hdfs}
    test -x "$hdfs"
    stage=hdfs_client
    printf '[PD freeze] HDFS client: %s\n' "$hdfs"
    "$hdfs" dfs -get --help >/dev/null
    hdfs_get=("$hdfs" dfs -get -s -c 32 --ct 32 -t 32)
    stage=checkpoint
    source_dir=${MODEL_PATH%/}
    cache_root=${PD_MODEL_CACHE_ROOT:-/opt/tiger/bernard_pre_download/pd-hdfs}
    cache_key=$(printf '%s' "$source_dir" | sha256sum | cut -d ' ' -f 1)
    model_dir="$cache_root/$cache_key"
    mkdir -p "$cache_root"
    printf '[PD freeze] Checkpoint cache directory: %s\n' "$model_dir"
    (
        flock 9
        if [[ -s "$model_dir/config.json" && -s "$model_dir/model.safetensors.index.json" ]]; then
            printf '[PD freeze] Reusing checkpoint cache: %s\n' "$model_dir"
            exit 0
        fi
        staging=$(mktemp -d "$cache_root/$cache_key.XXXXXXXX")
        trap 'rm -rf -- "$staging"' EXIT
        printf '[PD freeze] Downloading checkpoint: %s\n' "$source_dir"
        printf '[PD freeze] Download command: %q dfs -get -s -c 32 --ct 32 -t 32 %q %q\n' "$hdfs" "$source_dir" "$staging/model"
        "${hdfs_get[@]}" "$source_dir" "$staging/model"
        "$python" - "$staging/model" <<'PY'
import json
from pathlib import Path
import sys
root = Path(sys.argv[1])
json.loads((root / "config.json").read_text())
index = json.loads((root / "model.safetensors.index.json").read_text())
shards = set(index["weight_map"].values())
if not shards or any(not (root / shard).is_file() or (root / shard).stat().st_size == 0 for shard in shards):
    raise SystemExit("Checkpoint is missing one or more nonempty weight shards")
print(f"[PD freeze] Validated {len(shards)} weight shards", flush=True)
PY
        mv -T -- "$staging/model" "$model_dir"
        printf '[PD freeze] Checkpoint download complete: %s\n' "$model_dir"
    ) 9>"$cache_root/$cache_key.lock"
fi
test -r "$model_dir/config.json"
stage=checkpoint_page_cache
# Startup optimization 2026-12-24: keep the freshly downloaded checkpoint hot
# in page cache. The periodic checkpoint_cache daemon started by launch.py still
# reclaims unlocked files above PD_CHECKPOINT_CACHE_HIGH_WATER_RATIO.
if [[ ${PD_CHECKPOINT_CACHE_RECLAIM:-1} == 1 ]]; then
    printf '[PD freeze] Keeping checkpoint page cache hot (forced drop skipped)\n' >&2
fi
stage=pd_launch
export PD_RUNTIME_DIR="$state_dir"
export PYTHONNOUSERSITE=1
export PYTHONPATH="$workdir/vllm-0.34.0:$workdir/vllm-ascend-releases-v0.34.0:$workdir/dsl-with-qw${PYTHONPATH:+:$PYTHONPATH}"
export LD_LIBRARY_PATH="$native:$native/vendors/custom_transformer/op_api/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export ASCEND_CUSTOM_OPP_PATH="$native/vendors/custom_transformer${ASCEND_CUSTOM_OPP_PATH:+:$ASCEND_CUSTOM_OPP_PATH}"

# Keep the company's USE_BACK_DOOR hook before starting inference.
if [[ -n ${USE_BACK_DOOR:-} ]]; then
    stage=backdoor_download
    if [[ $USE_BACK_DOOR != hdfs://*.sh ]]; then
        printf '[PD freeze] USE_BACK_DOOR must point to an HDFS .sh script: %s\n' "$USE_BACK_DOOR" >&2
        exit 1
    fi
    hdfs=${HDFS_BIN:-/opt/tiger/arnold/hdfs_client/hdfs}
    test -x "$hdfs"
    backdoor_dir=$(mktemp -d /tmp/pd-backdoor.XXXXXXXX)
    trap 'rm -rf -- "$backdoor_dir"' EXIT
    backdoor_script="$backdoor_dir/backdoor.sh"
    printf '[PD freeze] Downloading backdoor script: %s\n' "$USE_BACK_DOOR"
    "$hdfs" dfs -get -s -c 32 --ct 32 -t 32 "$USE_BACK_DOOR" "$backdoor_script"
    stage=backdoor_execution
    cd "$app_dir"
    bash "$backdoor_script"
    rm -rf -- "$backdoor_dir"
    trap - EXIT
    printf '[PD freeze] Backdoor script completed\n'
fi

stage=pd_launch
cd "$state_dir"
exec "$python" "$app_dir/launch.py" "$model_dir" "$PORT0"
