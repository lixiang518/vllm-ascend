#!/usr/bin/env bash
# Source this file from bash before the platform entrypoint.
ds41_load_plan() {
    local key value config
    config="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/args.json" || return 1
    for key in PD_WORKERS PD_PREFILL_ARGS PD_DECODE_ARGS; do
        value=$(python3 -c 'import json,sys;print(json.dumps(json.load(open(sys.argv[1]))[sys.argv[2]],separators=(",",":")))' "$config" "$key") || return 1
        export "$key=$value"
    done
}
ds41_load_plan || return 1
unset -f ds41_load_plan
export MAX_MODEL_LEN=1048576 MAX_NUM_SEQS=16
export PD_KV_TRANSPORT=ascend PD_KV_CONNECTOR=MooncakeConnectorV2
export PD_CUDAGRAPH_CAPTURE_SIZES=8,16,24,32,40,48,56,64 PD_MAX_CUDAGRAPH_CAPTURE_SIZE=64
export PD_QW_EXTRA_LENGTHS=24552 OMP_PROC_BIND=false TASK_QUEUE_ENABLE=1
export HCCL_BUFFSIZE=2100 HCCL_CONNECT_TIMEOUT=1200 HCCL_EXEC_TIMEOUT=3600 HCCL_OP_EXPANSION_MODE=AIV
export VLLM_USE_FASTOKENS=1 VLLM_USE_V2_MODEL_RUNNER=1 VLLM_USE_AOT_COMPILE=0
export VLLM_USE_BREAKABLE_CUDAGRAPH=0 VLLM_DISABLE_COMPILE_CACHE=1
export VLLM_ENGINE_READY_TIMEOUT_S=36000 VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=300
