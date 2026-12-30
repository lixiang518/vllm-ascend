"""16-NPU GLM-5.3: one PP2 PCP4 TP1 P, one DP1 TP8 D (EP disabled)."""
from __future__ import annotations

import argparse
import ipaddress
import json
import os
from pathlib import Path
import shlex
import signal
import site
import subprocess
import sys
import threading
import time
import uuid

from discovery import DecodeDiscovery
from network import resolve_network

HERE = Path(__file__).resolve().parent


def without_pool_environment(env):
    removed = {'KV_P2P', 'MEMFABRIC_BUNDLE_DIR', 'MEMCACHE_ROOT', 'GLM_START_META'}
    return {key: value for key, value in env.items()
            if key not in removed and not key.startswith(('MMC_', 'MF_', 'GLM_META_', 'GLM_POOL_'))}


def required(env, key):
    value = env.get(key, '').strip()
    if not value:
        raise ValueError(f'{key} is required')
    return value


def number(env, key, default):
    value = int(env.get(key, default))
    if value <= 0:
        raise ValueError(f'{key} must be positive')
    return value


def host(value):
    return f'[{value}]' if ':' in value else value


def devices(value, count):
    result = [int(x.strip()) for x in value.split(',')]
    if len(result) != count or len(set(result)) != count or min(result) < 0:
        raise ValueError(f'Expected {count} distinct non-negative device IDs: {value}')
    return result


def layer_partition(config, env):
    text = config.get('text_config') or config
    layers = int(text['num_hidden_layers'])
    if layers < 2:
        raise ValueError('PP2 requires at least two model layers')
    partition = [int(x) for x in env.get('GLM_P_LAYER_PARTITION', f'{layers // 2},{layers - layers // 2}').split(',')]
    if len(partition) != 2 or min(partition) <= 0 or sum(partition) != layers:
        raise ValueError('GLM_P_LAYER_PARTITION must contain two positive sizes summing to num_hidden_layers')
    return layers, ','.join(map(str, partition))


def transfer(role, port, engine_id, layers, partition):
    # Each P is an independent DP1 engine. V2 publishes PP/PCP/TP worker
    # metadata dynamically; V1 rejects PP+PCP and prefill TP1 -> decode TP2.
    return {
        'kv_connector': 'MooncakeConnectorV2', 'kv_role': role,
        'engine_id': engine_id, 'kv_port': port,
        'kv_connector_extra_config': {
            'use_ascend_direct': True,
            'prefill': {'dp_size': 1, 'pp_size': 2, 'tp_size': 1, 'pcp_size': 4, 'pp_layer_partition': partition},
            'decode': {'dp_size': 1, 'pp_size': 1, 'tp_size': 8, 'pp_layer_partition': str(layers)}}}


def make_plan(env, model_config):
    env = without_pool_environment(env)
    if not env.get('GLM_NODE_IP'):
        env = resolve_network(env)
    role = env.get('GLM_PD_ROLE', 'auto')
    if role == 'auto':
        role = 'local'
    if role not in ('local', 'prefill', 'decode'):
        raise ValueError('GLM_PD_ROLE must be auto, local, prefill or decode')
    env['GLM_PD_ROLE'] = role
    if role == 'local':
        env.pop('GLM_PD_AUTO', None)
        env.update(MAX_MODEL_LEN='135000', P_MAX_NUM_BATCHED_TOKENS='8192',
                   D_MAX_NUM_BATCHED_TOKENS='384', P_MAX_NUM_SEQS='32',
                   D_MAX_NUM_SEQS='32', HCCL_BUFFSIZE='200')
        if env.get('GLM_DECODE_HOST') or env.get('GLM_DECODE_PORT'):
            raise ValueError('Local 1P1D uses GLM_D_ENGINE_PORT; remove cross-node GLM_DECODE_HOST/GLM_DECODE_PORT')
    automatic = env.get('GLM_PD_AUTO') == '1'
    node_ip = required(env, 'GLM_NODE_IP')
    ipaddress.ip_address(node_ip)
    rdma_ip = None if role == 'local' else env.get('GLM_RDMA_IP')
    if rdma_ip:
        ipaddress.ip_address(rdma_ip)
    model = required(env, 'LOCAL_MODEL_PATH')
    layers, partition = layer_partition(model_config, env)
    api_port = number(env, 'PORT0', 8000)
    bind = env.get('GLM_BIND_HOST', '::' if ':' in node_ip else '0.0.0.0')
    local = '::1' if ':' in bind else '127.0.0.1'
    runtime = Path(env.get('GLM_RUNTIME_DIR', '/opt/tiger/vllm/runtime/glm53'))
    defaults = {
        'ASCEND_TRANSFER_TIMEOUT': '10000', 'HCCL_BUFFSIZE': '200',
        'HCCL_CONNECT_TIMEOUT': '1800', 'HCCL_EXEC_TIMEOUT': '1800', 'HCCL_OP_EXPANSION_MODE': 'AIV',
        # The plugin changes HCCL_DETERMINISTIC to strict when batch invariance
        # is enabled, which makes A5 AIV collectives fall back to AI CPU.
        'VLLM_BATCH_INVARIANT': '0', 'HCCL_DETERMINISTIC': 'false',
        'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1', 'PYTHONDONTWRITEBYTECODE': '1',
        'PYTORCH_NPU_ALLOC_CONF': 'expandable_segments:True', 'TASK_QUEUE_ENABLE': '1',
        'VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS': '30000', 'VLLM_RPC_TIMEOUT': '3600000',
        'VLLM_ENGINE_READY_TIMEOUT_S': '3600', 'GLM53_PIN_MOE_ALLGATHER': '1',
        'VLLM_HOST_IP': node_ip,
        'PYTHONPATH': str(HERE) + (':' + env['PYTHONPATH'] if env.get('PYTHONPATH') else '')}
    defaults = {key: env.get(key, value) for key, value in defaults.items()}
    defaults['HCCL_BUFFSIZE'] = '200'
    # This identity must match the generated plan even when the platform
    # injected stale environment variables from a different deployment.
    for key in ('VLLM_HOST_IP', 'PYTHONPATH'):
        defaults[key] = {'VLLM_HOST_IP': node_ip,
                         'PYTHONPATH': str(HERE) + (':' + env['PYTHONPATH'] if env.get('PYTHONPATH') else '')}[key]
    packages = Path(site.getsitepackages()[0])
    defaults['LD_LIBRARY_PATH'] = str(packages / 'mooncake') + ':' + env.get('LD_LIBRARY_PATH', '')
    bypass_hosts = ['127.0.0.1', 'localhost', '::1', node_ip]
    if rdma_ip:
        bypass_hosts.append(rdma_ip)
    if env.get('GLM_DECODE_HOST'):
        bypass_hosts.append(env['GLM_DECODE_HOST'])
    bypass = ','.join(bypass_hosts) + (',' + env['NO_PROXY'] if env.get('NO_PROXY') else '')
    defaults['NO_PROXY'] = defaults['no_proxy'] = bypass
    if env.get('GLM_NETWORK_INTERFACE'):
        defaults['TP_SOCKET_IFNAME'] = env['GLM_NETWORK_INTERFACE']
    if env.get('GLM_MANAGEMENT_INTERFACE'):
        defaults['HCCL_IF_IP'] = env['GLM_MANAGEMENT_IP']
        defaults['HCCL_SOCKET_IFNAME'] = defaults['GLOO_SOCKET_IFNAME'] = env['GLM_MANAGEMENT_INTERFACE']
    base_additional = {'enable_fused_mc2': 0, 'enable_flashcomm1': True, 'recompute_scheduler_enable': True,
                       'enable_cpu_binding': True, 'multistream_overlap_shared_expert': True}
    processes, owned_ports = [], {}

    def reserve(name, ports):
        for port in ports:
            if not 1 <= port <= 65535 or port in owned_ports:
                raise ValueError(f'Invalid or overlapping port {port}: {name} / {owned_ports.get(port)}')
            owned_ports[port] = name

    def engine(name, engine_role, device_ids, http_port, kv_port, rpc_port, pp, pcp, tp, dp, speculative):
        reserve(name + '-http', [http_port])
        reserve(name + '-kv', range(kv_port, kv_port + pp * pcp * tp * dp + dp))
        reserve(name + '-dp-rpc', [rpc_port])
        additional = dict(base_additional, enable_shared_expert_dp=(engine_role == 'decode'))
        if role == 'local' and engine_role == 'prefill':
            additional['enable_pcp_o_proj_weight_sharding'] = False
        if engine_role == 'decode':
            additional.update({'ascend_compilation_config': {'enable_static_kernel': True, 'enable_super_kernel': False},
                               'finegrained_tp_config': {'lmhead_tensor_parallel_size': 1, 'oproj_tensor_parallel_size': 1, 'embedding_tensor_parallel_size': 1, 'mlp_tensor_parallel_size': 1}})
        kv = transfer('kv_producer' if engine_role == 'prefill' else 'kv_consumer', kv_port, str(uuid.uuid4()), layers, partition)
        if role == 'local':
            kv['kv_connector_module_path'] = 'pd_pcie_connector'
            defaults['PD_PCIE_SOCKET_DIR'] = env.get('PD_PCIE_SOCKET_DIR', '/tmp/glm-ipc-dry-run')
        argv = ['vllm', 'serve', model, '--host', bind, '--port', str(http_port),
                '--served-model-name', env.get('MODEL_NAME', 'default_model'),
                '--tensor-parallel-size', str(tp), '--pipeline-parallel-size', str(pp),
                '--prefill-context-parallel-size', str(pcp), '--data-parallel-size', str(dp),
                '--data-parallel-address', node_ip, '--data-parallel-rpc-port', str(rpc_port),
                '--quantization', 'ascend', '--kv-cache-dtype', 'fp8', '--attention-config', '{"indexer_kv_dtype":"fp8"}',
                '--additional-config', json.dumps(additional), '--kv-transfer-config', json.dumps(kv),
                '--speculative-config', json.dumps({'num_speculative_tokens': speculative, 'method': 'deepseek_mtp', 'enforce_eager': True,
                                                   'draft_sample_method': 'probabilistic' if engine_role == 'decode' else 'greedy'}),
                '--max-model-len', str(number(env, 'MAX_MODEL_LEN', 524288)),
                '--max-num-batched-tokens', str(number(env, 'P_MAX_NUM_BATCHED_TOKENS' if engine_role == 'prefill' else 'D_MAX_NUM_BATCHED_TOKENS', 8192 if engine_role == 'prefill' else 256)),
                '--max-num-seqs', str(number(env, 'P_MAX_NUM_SEQS' if engine_role == 'prefill' else 'D_MAX_NUM_SEQS', 32 if engine_role == 'prefill' else 16)),
                '--gpu-memory-utilization', env.get('GPU_MEMORY_UTILIZATION', '0.95' if engine_role == 'prefill' else '0.90'),
                '--safetensors-load-strategy', 'prefetch', '--seed', '1024', '--reasoning-parser', 'glm47', '--tool-call-parser', 'glm47',
                '--async-scheduling', '--enable-auto-tool-choice', '--enable-chunked-prefill', '--enable-prefix-caching', '--trust-remote-code']
        if engine_role == 'prefill':
            argv += ['--enforce-eager', '--enable-prompt-tokens-details', '--enable-expert-parallel']
        else:
            # Responses state lives in the HTTP process, not in the DP engines.
            argv += ['--api-server-count', '1', '--compilation-config', json.dumps({'cudagraph_mode': 'FULL_DECODE_ONLY', 'decode_cudagraph_capture_request_sizes': list(range(1, 9)),
                'prefill_cudagraph_capture_token_sizes': list(range(6, 49, 6))})]
        child_env = dict(defaults, ASCEND_RT_VISIBLE_DEVICES=','.join(map(str, device_ids)),
                         VLLM_DP_MASTER_IP=node_ip, VLLM_DP_MASTER_PORT=str(rpc_port + 1),
                         VLLM_PP_LAYER_PARTITION=partition if pp == 2 else str(layers),
                         VLLM_ASCEND_PCIE_DECODE_ALLGATHER='0' if engine_role == 'prefill' else '1')
        if engine_role == 'decode':
            child_env['VLLM_ENABLE_RESPONSES_API_STORE'] = '1'
            if role == 'local':
                child_env['PYTHONPATH'] = str(HERE / 'bootstrap') + ':' + child_env['PYTHONPATH']
        if rdma_ip and not env.get('ASCEND_LOCAL_COMM_RES'):
            child_env['ASCEND_LOCAL_COMM_RES'] = json.dumps({'version': '1.3', 'net_instance_id': f'glm53-{engine_role}-{name}', 'endpoint_list': [{'protocol': 'roce', 'comm_id': rdma_ip, 'placement': 'host'}]})
        reserve(name + '-dp-master', [rpc_port + 1])
        processes.append({'name': name, 'argv': argv, 'env': child_env})

    if role in ('prefill', 'local'):
        p0 = devices(env.get('GLM_P0_DEVICES', '0,1,2,3,4,5,6,7'), 8)
        p0_port = number(env, 'GLM_P0_PORT', 8230)
        if role == 'local':
            d_devices = devices(env.get('GLM_D_DEVICES', '8,9,10,11,12,13,14,15'), 8)
            if sorted(p0 + d_devices) != list(range(16)):
                raise ValueError('Local P/D must assign all 16 visible NPU devices exactly once')
            env['GLM_LOCAL_DECODE_HOST'] = local
            env['GLM_D_ENGINE_PORT'] = str(number(env, 'GLM_D_ENGINE_PORT', 8250))
        discovery = DecodeDiscovery(env)
        engine('p0', 'prefill', p0, p0_port, number(env, 'GLM_P0_KV_PORT', 31000), number(env, 'GLM_P0_RPC_PORT', 29500), 2, 4, 1, 1, 1)
        if role == 'local':
            engine('d', 'decode', d_devices, int(env['GLM_D_ENGINE_PORT']), number(env, 'GLM_D_KV_PORT', 32000), number(env, 'GLM_D_RPC_PORT', 29700), 1, 1, 8, 1, 5)
        reserve('proxy', [api_port])
        proxy_env = dict(defaults, GLM_DECODE_DISCOVERY='static' if discovery.static else 'bernard',
                         GLM_DECODE_PSM=discovery.psm, GLM_SD_ENV=discovery.env)
        if role == 'local':
            d_port = int(env['GLM_D_ENGINE_PORT'])
            proxy_env.update(GLM_PD_ROLE='local', GLM_LOCAL_DECODE_HOST=local,
                             GLM_D_ENGINE_PORT=env['GLM_D_ENGINE_PORT'])
            processes.append({'name': 'proxy', 'argv': [sys.executable, str(HERE / 'proxy_fair.py'), '--host', bind, '--port', str(api_port), '--workers', '1',
                               '--prefiller-hosts', local, '--prefiller-ports', str(p0_port),
                               '--decoder-hosts', local, '--decoder-ports', str(d_port)], 'env': proxy_env})
            ready_urls = [f'http://{host(local)}:{p0_port}/health', f'http://{host(local)}:{d_port}/health']
        else:
            decoder_args = (['--decoder-hosts', discovery.static.host, '--decoder-ports', str(discovery.static.port)]
                            if discovery.static else [])
            processes.append({'name': 'proxy', 'argv': [sys.executable, str(HERE / 'proxy.py'), '--host', bind, '--port', str(api_port), '--workers', '1',
                               '--prefiller-hosts', local, '--prefiller-ports', str(p0_port),
                               *decoder_args], 'env': proxy_env})
            ready_urls = [f'http://{host(local)}:{p0_port}/health']
            if discovery.static:
                ready_urls.append(discovery.static.url + '/health')
    else:
        if env.get('GLM_DECODE_PORT') and int(env['GLM_DECODE_PORT']) != api_port:
            raise ValueError('On D, GLM_DECODE_PORT must equal the actual platform PORT0')
        d_devices = devices(env.get('GLM_D_DEVICES', ','.join(map(str, range(8)))), 8)
        engine_port = number(env, 'GLM_D_ENGINE_PORT', 8250) if automatic else api_port
        engine('d', 'decode', d_devices, engine_port, number(env, 'GLM_D_KV_PORT', 32000), number(env, 'GLM_D_RPC_PORT', 29700), 1, 1, 8, 1, 5)
        ready_urls = [f'http://{host(local)}:{engine_port}/health']
        if automatic:
            reserve('gateway', [api_port])
            processes.append({'name': 'gateway', 'argv': [sys.executable, str(HERE / 'gateway.py'), '--host', bind, '--port', str(api_port)],
                              'env': dict(defaults, GLM_D_ENGINE_URL=f'http://{host(local)}:{engine_port}')})
    return {'role': role, 'topology': {'nodes': 1 if role == 'local' else 2, 'total_devices': 16, 'P_instances': 1, 'P_each': {'pp': 2, 'pcp': 4, 'tp': 1, 'dp': 1, 'ep': 4}, 'D': {'dp': 1, 'tp': 8, 'ep': False}},
            'runtime_dir': str(runtime), 'ports': owned_ports, 'ready_urls': ready_urls, 'processes': processes}


def verify_model(model):
    root = Path(model)
    index_path = root / 'model.safetensors.index.json'
    if index_path.exists():
        mapping = json.loads(index_path.read_text()).get('weight_map', {})
        if not mapping or any(not (root / file).is_file() for file in set(mapping.values())):
            raise ValueError('Incomplete safetensors shards')
    elif not list(root.glob('*.safetensors')):
        raise ValueError('No safetensors model weights found')


def prepare_dependencies(env):
    subprocess.run([sys.executable, '-c', 'from mooncake.engine import TransferEngine'], env=env, check=True)
    if env['GLM_PD_ROLE'] == 'prefill' and not env.get('GLM_DECODE_HOST'):
        subprocess.run([sys.executable, '-c', 'import servicediscovery; assert callable(servicediscovery.lookup)'], env=env, check=True)
    subprocess.run([sys.executable, '-c', 'import torch, torch_npu; import sys; assert torch.npu.device_count() > int(sys.argv[1]), "Insufficient visible NPU devices"', str(max(int(x) for x in env['GLM_REQUIRED_DEVICES'].split(',')))], env=env, check=True)
    if env['GLM_PD_ROLE'] == 'local':
        subprocess.run([sys.executable, '-c', 'import torch, torch_npu; assert torch.npu.device_count() == 16, "Local GLM 1P1D requires exactly 16 visible NPUs in one Pod; for separate 8-NPU hosts set explicit prefill/decode roles"'], env=env, check=True)
    elif env.get('GLM_PD_AUTO') == '1':
        subprocess.run([sys.executable, '-c', 'import torch, torch_npu; assert torch.npu.device_count() == 8, "Automatic GLM pairing requires exactly 8 visible NPUs per host (2 hosts, 16 total)"'], env=env, check=True)


def supervise(plan, env):
    runtime = Path(plan['runtime_dir'])
    runtime.mkdir(parents=True, exist_ok=True)
    (runtime / 'engine-command.json').write_text(json.dumps(plan, indent=2) + '\n')
    children = []
    stopping = threading.Event()

    def terminate(signum=None, frame=None):
        stopping.set()
        for name, proc in children:
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGTERM)

    signal.signal(signal.SIGTERM, terminate)
    signal.signal(signal.SIGINT, terminate)

    def spawn(spec):
        child_env = dict(env, **spec['env'])
        if spec['name'] == 'proxy':
            child_env['GLM_READY_URLS'] = json.dumps(plan['ready_urls'])
        print(f'[glm53] start {spec["name"]}: {shlex.join(spec["argv"])}', flush=True)
        cwd = None
        if spec['name'] == 'd' and plan['role'] == 'local':
            cwd = runtime.resolve().parent / 'glm53-decode-cache'
            cwd.mkdir(mode=0o700, parents=True, exist_ok=True)
            if cwd.is_symlink() or cwd.stat().st_uid != os.geteuid() or cwd.stat().st_mode & 0o022:
                raise RuntimeError(f'Unsafe decode cache directory: {cwd}')
        proc = subprocess.Popen(spec['argv'], cwd=cwd, env=child_env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, start_new_session=True, text=True, bufsize=1)
        children.append((spec['name'], proc))

        def copy_log():
            with (runtime / (spec['name'] + '.log')).open('a') as output:
                for line in proc.stdout:
                    output.write(line)
                    output.flush()
                    print(f'[{spec["name"]}] {line}', end='', flush=True)
        threading.Thread(target=copy_log, daemon=True).start()

    try:
        # Start engines without waiting for public service registration.
        # P->D handshakes are provided by V2;
        # proxy /health stays 503 until the P and D engines are actually ready.
        for spec in plan['processes']:
            if stopping.is_set():
                return
            spawn(spec)
        while not stopping.wait(1):
            for name, proc in children:
                if proc.poll() is not None:
                    raise RuntimeError(f'{name} exited with status {proc.returncode}; see {runtime / (name + ".log")}')
    finally:
        terminate()
        deadline = time.monotonic() + 30
        for _, proc in children:
            try:
                proc.wait(timeout=max(0.1, deadline - time.monotonic()))
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dry-run', action='store_true', help='Print commands/config without NPU imports, writes or process startup')
    args = parser.parse_args()
    if os.getenv('GLM_PD_ROLE', 'auto') in ('local','auto'):
        import tempfile
        os.environ['PD_PCIE_SOCKET_DIR'] = '/tmp/glm-ipc-dry-run' if args.dry_run else tempfile.mkdtemp(prefix='glm-ipc-')
        for key in ('ASCEND_LOCAL_COMM_RES','ASCEND_LOCAL_COMM_RES_PATH'):
            os.environ.pop(key,None)
        print('GLM local KV via PCIe IPC',os.environ['PD_PCIE_SOCKET_DIR'],flush=True)
    env = resolve_network(without_pool_environment(os.environ))
    if env.get('GLM_PD_ROLE','auto') in ('local','auto'):
        env.pop('GLM_RDMA_IP', None)
    print(f'[glm53] network: worker={env["GLM_NODE_IP"]} ({env["GLM_NETWORK_INTERFACE"]}), management={env["GLM_MANAGEMENT_IP"]} ({env["GLM_MANAGEMENT_INTERFACE"]}), host RoCE={env.get("GLM_RDMA_IP", "not selected")}', file=sys.stderr, flush=True)
    config = json.loads((Path(required(env, 'LOCAL_MODEL_PATH')) / 'config.json').read_text())
    if env.get('GLM_PD_ROLE', 'auto') in ('auto', 'local'):
        env['GLM_PD_ROLE'] = 'local'
        env.pop('GLM_PD_AUTO', None)
        print('[glm53] local 16-NPU 1P1D: starting P and D in this Pod; no service discovery pairing', file=sys.stderr, flush=True)
    plan = make_plan(env, config)
    if args.dry_run:
        print(json.dumps(plan, indent=2))
        return
    print('[glm53] validating model weight shards', flush=True)
    verify_model(env['LOCAL_MODEL_PATH'])
    env['GLM_REQUIRED_DEVICES'] = ','.join(spec['env']['ASCEND_RT_VISIBLE_DEVICES'] for spec in plan['processes'] if spec['name'] in ('p0', 'p1', 'd'))
    # Preflight needs the runtime library paths, but must not make P's
    # partition, DP identity or communication resources common to all children.
    preflight_env = dict(env, **plan['processes'][0]['env'])
    preflight_env.pop('ASCEND_RT_VISIBLE_DEVICES', None)
    preflight_env.pop('VLLM_PP_LAYER_PARTITION', None)
    print('[glm53] checking Mooncake and visible NPU devices', flush=True)
    prepare_dependencies(preflight_env)
    supervise(plan, env)


if __name__ == '__main__':
    main()
