#!/usr/bin/env bash
set -Eeuo pipefail
export PD_WARMUP_ENABLED=0 PD_ENABLE_LMCACHE=0 PD_CPU_PIN=1 PD_CHECKPOINT_CACHE_RECLAIM=0 PD_PREFILL_START_DELAY=200 PD_PREFILL_MAX_MODEL_LEN=65536 PD_NUM_GPU_BLOCKS_OVERRIDE=65000 PD_PREFILL_NUM_GPU_BLOCKS_OVERRIDE=4096 OMP_NUM_THREADS=1
export PD_PREFILL_COMPUTE_SLOTS=1 PD_PREFILL_MAX_NUM_BATCHED_TOKENS=16384 PD_MULTI_PREFIX=0 PD_P_SLOTS_PER_ENGINE=1

log_dir=/opt/tiger/toutiao/log/run
mkdir -p "$log_dir"
exec >>"$log_dir/bernard_stdout_log" 2>&1

stage=configuration
trap 'status=$?; printf "[950PR] Startup failed: stage=%s line=%s exit_code=%s\n" "$stage" "$LINENO" "$status" >&2; exit "$status"' ERR
: "${PORT0:?Merlin must set PORT0}"
: "${MODEL_PATH:?Set MODEL_PATH to the HDFS checkpoint or an existing local checkpoint}"

workdir=/vllm-workspace/upgrade-v034
python="$workdir/.venv/bin/python"
native="$workdir/native-cann921-pinned"
state_dir=${PD_RUNTIME_DIR:-/opt/tiger/merlin-pd/runtime}
plugin="$workdir/vllm-ascend-releases-v0.34.0/vllm_ascend"
metadata="$workdir/dsl-with-qw/ops_trial16/_aicpu/mqsmla_metadata_kernel.so"
aot_index=/root/bench950/opt-20261201/aot-pitched/index.json
archive_hash=4376d1262944250f90ab2516526967bca1998e31b09fc3aae0b770a1be812ecb
hdfs=${HDFS_BIN:-/opt/tiger/yarn_deploy/hadoop/bin/hdfs}
if [[ ! -x $hdfs ]]; then
    printf '[950PR] HDFS client is not executable: %s\n' "$hdfs" >&2
    exit 1
fi
stage=ascend_environment
# CANN's setup script expects optional environment variables to be unset.
set +u
source /usr/local/Ascend/cann-9.2.1/set_env.sh
set -u

stage=configuration
export JAVA_HOME=${JAVA_HOME:-/opt/tiger/jdk/byteopenjdk-1.8}
printf '[950PR] Starting on host=%s at %s; checking Merlin ports\n' "$(hostname)" "$(date -Iseconds)"
"$python" /opt/tiger/merlin-pd/launch.py --check-ports
mkdir -p "$state_dir"

stage=runtime_archive
(
    flock 9
    if [[ -s "$state_dir/runtime-$archive_hash" && -s "$metadata" && -s "$aot_index" && -s "$native/libengram_hixl.so" ]]; then
        printf '[950PR] Reusing validated Ascend runtime in %s\n' "$state_dir"
        exit 0
    fi
    printf '[950PR] Installing preloaded frozen Ascend runtime\n'
    test -s "$metadata"
    test -s "$aot_index"
    test -s "$native/libengram_hixl.so"
    install -m 0755 "$native"/vllm_ascend_C*.so "$native/libengram_hixl.so" "$plugin/"
    mkdir -p "$plugin/_cann_ops_custom"
    ln -sfn "$native/vendors" "$plugin/_cann_ops_custom/vendors"
    printf '%s\n' "$archive_hash" >"$state_dir/runtime-$archive_hash"
    printf '[950PR] Ascend runtime installed and validated\n'
) 9>"$state_dir/runtime.lock"

configure_inference_runtime() {
    export PD_RUNTIME_DIR="$state_dir"
    export PYTHONNOUSERSITE=1
    export PYTHONPATH="$workdir/vllm-0.34.0:$workdir/vllm-ascend-releases-v0.34.0:$workdir/dsl-with-qw${PYTHONPATH:+:$PYTHONPATH}"
    export LD_LIBRARY_PATH="$native:$native/vendors/custom_transformer/op_api/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    export ASCEND_CUSTOM_OPP_PATH="$native/vendors/custom_transformer${ASCEND_CUSTOM_OPP_PATH:+:$ASCEND_CUSTOM_OPP_PATH}"
}
case ${PD_ENABLE_LMCACHE:-0} in
    1)
        stage=lmcache_npu_extensions
        export PD_ASCEND_RUNTIME_REVISION="$archive_hash"
        (
            configure_inference_runtime
            /opt/tiger/merlin-pd/compile_lmcache_ubx.sh "$python"
        )
        ;;
    0) ;;
    *) printf '[950PR] PD_ENABLE_LMCACHE must be 0 or 1\n' >&2; exit 2 ;;
esac

validate_checkpoint() {
    "$python" - "$1" <<'PY'
import json
from pathlib import Path
import sys

root = Path(sys.argv[1])
if not (root / "config.json").is_file() or not (root / "model.safetensors.index.json").is_file():
    raise SystemExit("HDFS checkpoint is missing config.json or model.safetensors.index.json")
json.loads((root / "config.json").read_text())
index = json.loads((root / "model.safetensors.index.json").read_text())
shards = set(index["weight_map"].values())
if not shards or any(not (root / shard).is_file() or (root / shard).stat().st_size == 0 for shard in shards):
    raise SystemExit("HDFS checkpoint is missing one or more weight shards")
print(f"[950PR] Validated {len(shards)} weight shards", flush=True)
PY
}

download_checkpoint_with_platform_hdfs() {
    "$python" - "$hdfs" "$1" "$2" <<'PY'
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import posixpath
import subprocess
import sys

client, source, destination = sys.argv[1:]
listing = subprocess.run([client, "dfs", "-ls", source], check=True, text=True, stdout=subprocess.PIPE).stdout
paths = []
for line in listing.splitlines():
    fields = line.split(maxsplit=7)
    if len(fields) == 8 and fields[0].startswith(("-", "d")):
        name = posixpath.basename(fields[-1].rstrip("/"))
        if name not in ("", ".", ".."):
            paths.append((int(fields[4]), f"{source}/{name}"))
if not paths:
    raise SystemExit("Platform HDFS client did not list any checkpoint files")

# Start large shards first so one large file does not delay an otherwise
# completed download. Each worker writes to the same staging directory.
paths = [path for _, path in sorted(paths, reverse=True)]
Path(destination).mkdir()
workers = min(8, len(paths))
print(f"[950PR] Downloading {len(paths)} checkpoint entries with {workers} platform HDFS workers", flush=True)
with ThreadPoolExecutor(max_workers=workers) as executor:
    copies = [executor.submit(subprocess.run, [client, "dfs", "-get", *paths[index::workers], destination], check=True)
              for index in range(workers)]
    for copy in copies:
        copy.result()
PY
}

stage=checkpoint
model_dir=$MODEL_PATH
if [[ $MODEL_PATH == hdfs://* ]]; then
    source_dir=${MODEL_PATH%/}
    cache_root=${PD_MODEL_CACHE_ROOT:-/opt/tiger/bernard_pre_download/pd-hdfs}
    cache_key=$(printf '%s' "$source_dir" | sha256sum | cut -d ' ' -f 1)
    model_dir="$cache_root/$cache_key"
    mkdir -p "$cache_root"
    (
        flock 9
        if [[ -s "$model_dir/config.json" && -s "$model_dir/model.safetensors.index.json" ]]; then
            printf '[950PR] Using the completed HDFS checkpoint cache at %s\n' "$model_dir"
            exit 0
        fi
        staging=$(mktemp -d "$cache_root/$cache_key.XXXXXXXX")
        trap 'rm -rf -- "$staging"' EXIT
        printf '[950PR] Downloading checkpoint from HDFS: %s -> %s\n' "$source_dir" "$staging/model"
        df -hP "$staging"
        download_started=$SECONDS
        if ! { /opt/tiger/arnold/hdfs_client/hdfs dfs -get -s -c 16 --ct 32 -t 8 "$source_dir" "$staging/model" \
                && validate_checkpoint "$staging/model"; }; then
            printf '[950PR] Parallel HDFS client unavailable or checkpoint incomplete; using %s\n' "$hdfs"
            rm -rf -- "$staging/model"
            download_checkpoint_with_platform_hdfs "$source_dir" "$staging/model"
            validate_checkpoint "$staging/model"
        fi
        printf '[950PR] HDFS download and checkpoint validation completed in %ss\n' "$((SECONDS - download_started))"
        mv -T -- "$staging/model" "$model_dir"
        printf '[950PR] HDFS checkpoint ready at %s\n' "$model_dir"
    ) 9>"$cache_root/$cache_key.lock"
fi
test -r "$model_dir/config.json"
stage=pd_launch

configure_inference_runtime
cd "$state_dir"
launch_args=("$model_dir" "$PORT0")
warmup_script=/opt/tiger/merlin-pd/warmup_code.py
if [[ -r $warmup_script ]]; then
    case ${PD_WARMUP_ENABLED:-1} in
        1) launch_args+=("$warmup_script") ;;
        0) printf '[950PR] Startup inference warmup disabled\n' ;;
        *) printf '[950PR] PD_WARMUP_ENABLED must be 0 or 1\n' >&2; exit 2 ;;
    esac
fi
printf '[950PR] Starting PD workers and ingress on Merlin Port 0 (%s)\n' "$PORT0"
exec "$python" /opt/tiger/merlin-pd/launch.py "${launch_args[@]}"
