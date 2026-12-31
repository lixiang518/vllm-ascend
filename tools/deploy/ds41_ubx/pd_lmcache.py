"""Private LMCache processes and shared-table ABase attachment for UBX Prefill."""

import asyncio
import hashlib
import json
import logging
import os
import sys
from pathlib import Path

from aiohttp import ClientError, ClientTimeout

LOG = logging.getLogger("merlin-pd")
RUNTIME = Path("/opt/tiger/pd-lmcache")
DEVICE_CLASS = "950pr-ubx-112"
EXTRA_PORTS = 4
CONNECTOR_NAME = "PDLMCacheMPConnector"
PLUGIN_NAME = "merlin_pd_lmcache"
DEFAULT_ABASE_TTL_SECONDS = 24 * 60 * 60


def register_vllm_connector():
    # MultiConnector reconstructs request statistics by name in the API process.
    from vllm.distributed.kv_transfer.kv_connector.factory import KVConnectorFactory

    if CONNECTOR_NAME not in KVConnectorFactory._registry:
        KVConnectorFactory.register_connector(CONNECTOR_NAME, "pd_lmcache_connector", CONNECTOR_NAME)


def enabled(env):
    value = env.get("PD_ENABLE_LMCACHE", "0")
    if value not in {"0", "1"}:
        raise ValueError("PD_ENABLE_LMCACHE must be 0 or 1")
    if value == "0":
        return False
    if env.get("PD_LMCACHE_DEVICE_CLASS") != DEVICE_CLASS:
        raise ValueError(f"PD_LMCACHE_DEVICE_CLASS must be {DEVICE_CLASS} on the UBX test deployment")
    if env.get("LMCACHE_ABASE_CROSS_FORMAT", "0") != "0":
        raise ValueError("Cross-format cache must be disabled for 950PR UBX")
    if env.get("ABASE_BASE_CONFIG"):
        raise ValueError("Set the shared ABase table through ABASE_ENDPOINTS, ABASE_NAMESPACE and ABASE_TABLE")
    for key in ("ABASE_ENDPOINTS", "ABASE_NAMESPACE", "ABASE_TABLE", "ABASE_TENANT"):
        if not env.get(key, "").strip():
            raise ValueError(f"{key} is required when PD_ENABLE_LMCACHE=1")
    abase_ttl_seconds(env)
    return True


def abase_ttl_seconds(env):
    try:
        ttl = int(env.get("ABASE_TTL_SECONDS", DEFAULT_ABASE_TTL_SECONDS))
    except (ValueError, TypeError) as error:
        raise ValueError("ABASE_TTL_SECONDS must be a positive integer") from error
    if ttl < 1:
        raise ValueError("ABASE_TTL_SECONDS must be a positive integer")
    return ttl


def validate_parallelism(args, devices):
    def size(name):
        flag = f"--{name}-parallel-size"
        for index, arg in enumerate(args):
            if arg == flag:
                return int(args[index + 1])
            if arg.startswith(flag + "="):
                return int(arg.split("=", 1)[1])
        return 1

    topology = tuple(size(name) for name in ("tensor", "prefill-context", "decode-context", "pipeline", "data"))
    if topology != (1, 4, 1, 1, 1) or len(devices) != 4:
        raise ValueError(f"UBX Prefill LMCache requires TP1/PCP4/DCP1/PP1/DP1; got {topology}")


def transfer_config(mooncake, port):
    if mooncake["kv_connector"] != "MooncakeConnectorV2" or mooncake["kv_role"] != "kv_producer":
        raise ValueError("LMCache requires the existing Mooncake Prefill producer")
    return {
        "kv_connector": "MultiConnector",
        "kv_role": "kv_producer",
        "kv_port": mooncake["kv_port"],
        "kv_connector_extra_config": {"connectors": [
            mooncake,
            {
                "kv_connector": CONNECTOR_NAME,
                "kv_connector_module_path": "pd_lmcache_connector",
                "kv_role": "kv_both",
                "kv_connector_extra_config": {
                    "lmcache.mp.host": "tcp://127.0.0.1",
                    "lmcache.mp.port": port,
                    "lmcache.mp.autostart": False,
                    "lmcache.mp.mp_transfer_mode": "lmcache_driven",
                },
            },
        ]},
    }


def process_env(env):
    result = env.copy()
    if "VLLM_PLUGINS" in result:
        plugins = result["VLLM_PLUGINS"].split(",")
        if PLUGIN_NAME not in plugins:
            result["VLLM_PLUGINS"] = ",".join(filter(None, [*plugins, PLUGIN_NAME]))
    paths = [str(RUNTIME / name) for name in ("LMCache", "LMCache-Ascend", "site", "sdk")]
    if env.get("PYTHONPATH"):
        paths.insert(0, env["PYTHONPATH"])
    result["PYTHONPATH"] = os.pathsep.join(paths)
    return result


def server_args(port, http_port, state, env):
    cache_gb = int(env.get("PD_LMCACHE_L1_GB", "8"))
    initial_gb = int(env.get("PD_LMCACHE_L1_INIT_GB", "1"))
    if not 0 < initial_gb <= cache_gb:
        raise ValueError("PD_LMCACHE_L1_INIT_GB must be positive and no larger than PD_LMCACHE_L1_GB")
    launcher = (
        "import faulthandler, runpy, signal; "
        "faulthandler.register(signal.SIGUSR1, all_threads=True); "
        "runpy.run_module('lmcache_abase.server_entry', run_name='__main__', alter_sys=True)"
    )
    return [
        sys.executable, "-c", launcher, "server",
        "--host", "127.0.0.1", "--port", str(port),
        "--http-host", "127.0.0.1", "--http-port", str(http_port),
        "--chunk-size", str(int(env.get("PD_LMCACHE_MIN_CHUNK", "4096"))),
        "--l1-size-gb", str(cache_gb), "--l1-init-size-gb", str(initial_gb),
        "--l1-align-bytes", "65536", "--separate-object-groups",
        "--supported-transfer-mode", "lmcache_driven", "--eviction-policy", "LRU",
        "--server-module", json.dumps({
            "module_path": "lmcache_abase.late_adapter", "config": {"startup_dir": str(state)},
        }),
    ]


async def wait_for(client, port, path, condition, process, *, worker=None, timeout=3600):
    url = f"http://127.0.0.1:{port}{path}"
    async with asyncio.timeout(timeout):
        while process.returncode is None:
            if worker is not None and worker.returncode is not None:
                raise RuntimeError(f"Prefill engine exited before LMCache registration: code={worker.returncode}")
            try:
                async with client.get(url, timeout=ClientTimeout(total=3)) as response:
                    if response.status == 200:
                        data = await response.json() if path == "/status" else {}
                        if condition(data):
                            return data
            except (ClientError, TimeoutError):
                pass
            await asyncio.sleep(1)
        raise RuntimeError(f"LMCache exited before {path}: code={process.returncode}")


def attachment(config, model, status, worker_args, model_facts):
    """Build a conservative v1 domain using the actual registration, not an assumed dtype/shape."""
    from lmcache_abase.config import Config, canonical_json
    from lmcache_abase.registered_layout import registered_layout

    layout = registered_layout(status, 4, model)
    chunk = status["chunk_size"]
    if layout is None or chunk % layout["chunk_size"]:
        raise ValueError("LMCache did not register four compatible workers with an aligned chunk")
    domain = {
        **model_facts,
        "tenant": config["compatibility"]["tenant"],
        "platform": "ascend",
        "device_class": DEVICE_CLASS,
        "tp_size": 4,  # The reference adapter checks this field against the MP worker count.
        "parallelism": {"tp": 1, "pcp": 4, "dcp": 1, "pp": 1, "dp": 1},
        "execution_args": worker_args,
        "chunk_size": chunk,
        "hash_algorithm": status["hash_algorithm"],
        "group_schema": layout,
        "layout_signature": hashlib.sha256(canonical_json(layout)).hexdigest(),
        "kv_dtype": "registered-layout",
        "state_dtype": "registered-layout",
    }
    result = {**config, "compatibility": domain}
    evidence = {
        "domain": Config(**result).domain, "registered_layout": layout,
        "registered_gpu_ids": sorted(status["registered_gpu_ids"]),
    }
    return result, evidence


def prepare_facts(argv, env):
    from lmcache_abase.compatibility import (
        _digest_files, _model_identity, _tokenizer_files, model_identity_inputs,
    )

    model, config_path, _, tokenizer, template = model_identity_inputs(argv, dict(env))
    model_revision, _ = _model_identity(model, trust_manifest=False)
    tokenizer_revision, _ = _digest_files(tokenizer, _tokenizer_files(tokenizer), "tokenizer")
    model_config_revision, _ = _digest_files(config_path.parent, [config_path], "model config")
    # The ABase domain also changes when cache-moving code or native ops change.
    runtime_revision = (RUNTIME / "runtime-revision").read_text().strip()
    native_revision = env["PD_ASCEND_RUNTIME_REVISION"]
    return {
        "model_revision": model_revision, "tokenizer_revision": tokenizer_revision,
        "template_digest": template, "runtime_revision": f"{runtime_revision}:{native_revision}",
        "model_config_revision": model_config_revision,
    }


async def attach(client, model, worker_args, caches, env):
    """Complete both late attachments before warmup or public readiness."""
    sys.path.append(str(RUNTIME / "site"))
    from lmcache_abase.serving import atomic_json, storage_base

    ttl = abase_ttl_seconds(env)
    storage_env = {**env, "ABASE_TTL_SECONDS": str(ttl)}
    LOG.info("Deriving ABase cache identity from the local model and tokenizer")
    facts = await asyncio.to_thread(prepare_facts, caches[0][3], env)
    LOG.info("ABase cache identity is ready; waiting for both Prefill worker groups")
    statuses = await asyncio.gather(*(
        wait_for(client, http, "/status", lambda row: len(row.get("registered_gpu_ids", ())) >= 4,
                 process, worker=worker)
        for http, _, process, _, worker in caches
    ))
    candidates = []
    for (http, state, process, _, _), status in zip(caches, statuses, strict=True):
        if status["storage_manager"]["num_l2_adapters"] != 0:
            raise RuntimeError("LMCache already has an unexpected ABase adapter")
        config = storage_base(storage_env, state)
        config["compatibility"]["tenant"] += f":ascend:{DEVICE_CLASS}:pd-prefill:v1"
        payload, evidence = attachment(config, model, status, worker_args, facts)
        candidates.append((http, state, process, payload, evidence))
    if len({entry[-1]["domain"] for entry in candidates}) != 1:
        raise RuntimeError("The two Prefill workers disagree on the 950PR cache identity")
    for _, state, _, payload, evidence in candidates:
        atomic_json(state / "abase.json", payload)
        atomic_json(state / "attach-request.json", evidence)
    for http, state, process, _, evidence in candidates:
        await wait_for(client, http, "/status",
                       lambda row: (state / "attach-result.json").is_file(), process, timeout=120)
        result = json.loads((state / "attach-result.json").read_text())
        domain_matches = result.get("domain") == evidence["domain"]
        workers_match = result.get("registered_gpu_ids") == evidence["registered_gpu_ids"]
        if result.get("passed") is not True or not domain_matches or not workers_match:
            error = result.get("error", f"domain matches: {domain_matches}, worker IDs match: {workers_match}")
            raise RuntimeError(f"950PR ABase attachment failed on port {http}: {error}")
        await wait_for(client, http, "/status",
                       lambda row: row["storage_manager"]["num_l2_adapters"] == 1, process, timeout=10)
        LOG.info("Prefill ABase ready: card=%s domain=%s ports=%s ttl_seconds=%d",
                 DEVICE_CLASS, evidence["domain"], http, ttl)
