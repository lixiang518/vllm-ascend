"""加载 PD 配置并应用旧 fast 的 RELAY_PREFILL 覆盖规则。"""

import argparse
import copy
import json
import os
from pathlib import Path
import sys
import startup_cache

HERE = Path(__file__).resolve().parent
JSON_FLAGS = {
    "--engram-config", "--additional-config", "--speculative-config",
    "--compilation-config", "--profiler-config",
}
MANAGED_FLAGS = {
    "--host", "--port", "--data-parallel-address",
    "--data-parallel-rpc-port", "--kv-transfer-config", "--served-model-name",
}


def normalize_args(args):
    if not isinstance(args, list) or not all(isinstance(value, str) for value in args):
        raise ValueError("Worker arguments must be an array of strings")
    result = list(args)
    for i, arg in enumerate(result):
        flag, separator, value = arg.partition("=")
        if flag in MANAGED_FLAGS:
            raise ValueError(f"The launcher manages {flag}; configure its PD environment setting instead")
        if flag in JSON_FLAGS:
            if not separator:
                if i + 1 >= len(result):
                    raise ValueError(f"Missing value for {flag}")
                value = result[i + 1]
            parsed = json.loads(value)
            if not isinstance(parsed, dict):
                raise ValueError(f"{flag} must contain a JSON object")
            encoded = json.dumps(parsed, separators=(",", ":"))
            result[i if separator else i + 1] = f"{flag}={encoded}" if separator else encoded
    return result


def apply_prefill_override(args, environment):
    value = environment.get("RELAY_PREFILL", "16384")
    if not isinstance(value, str) or not value.isascii() or not value.isdigit() or int(value) < 1:
        raise ValueError("RELAY_PREFILL 必须是正整数")
    result = list(args)
    for flag in ("--max-num-batched-tokens", "--long-prefill-token-threshold"):
        found = False
        for index, arg in enumerate(result):
            if arg.startswith(flag + "="):
                result[index] = flag + "=" + value
                found = True
            elif arg == flag:
                if index + 1 >= len(result) or result[index + 1].startswith("--"):
                    raise ValueError(f"缺少 {flag} 的参数值")
                result[index + 1] = value
                found = True
        if not found:
            result.extend((flag, value))
    if environment.get("PD_PREFILL_SHARE_ENGRAM", "0") == "1":
        expected = {
            "--tensor-parallel-size": "1", "--pipeline-parallel-size": "1",
            "--data-parallel-size": "1", "--data-parallel-size-local": "1",
            "--prefill-context-parallel-size": "4",
            "--worker-cls": "p2_host_allocator.ChunkedHostWorker",
        }
        for flag, expected_value in expected.items():
            if startup_cache.flag_value(result, flag)[1] != expected_value:
                raise ValueError(f"PD_PREFILL_SHARE_ENGRAM requires {flag}={expected_value}")
        span, raw = startup_cache.flag_value(result, "--engram-config")
        engram = json.loads(raw or "{}")
        if engram.get("cpu_offload") is not True or set(engram) - {"cpu_offload", "dp_shared_memory"}:
            raise ValueError("PD_PREFILL_SHARE_ENGRAM requires the standard host-only Prefill Engram config")
        # The Ascend model resolves the PCP sharing group itself. The custom
        # allocator shares those tables between the two independent engines.
        engram["dp_shared_memory"] = False
        result[span] = ["--engram-config", json.dumps(engram, separators=(",", ":"))]
    return result


def resolve_cache_profile(env):
    mode = env.get("PD_STARTUP_CACHE_PROFILE", "auto")
    if mode not in {"auto", "0", "1"}:
        raise ValueError("PD_STARTUP_CACHE_PROFILE must be auto, 0 or 1")
    if mode == "auto":
        app = Path(env.get("VLLM_WORKDIR", str(HERE)))
        # The image creates CANNBOTDSL's directory even in a build without seeds.
        bundled = (app / startup_cache.STATIC_SEED.parent).exists() or (app / startup_cache.TRITON_SEED).exists()
        enabled = env["MODEL_PATH"].rstrip("/") == startup_cache.MODEL_SOURCE and bundled
        mode = "1" if enabled else "0"
        if enabled:
            # A prepared image must not silently start with an incomplete bundle.
            env["PD_REQUIRE_STARTUP_SEEDS"] = "1"
    if env.get("PD_REQUIRE_STARTUP_SEEDS") == "1" and mode != "1":
        raise ValueError("Required startup seeds are disabled or not available for this MODEL_PATH")
    env["PD_STARTUP_CACHE_PROFILE"] = mode


def settings(config, incoming):
    env = incoming.copy()
    for key, value in config["environment"].items():
        if not isinstance(value, str):
            raise ValueError(f"environment.{key} must be a string")
        env.setdefault(key, value)
    resolve_cache_profile(env)
    mapping = {
        "PD_WORKERS": config["workers"],
        "PD_PREFILL_ARGS": config["prefill_args"],
        "PD_DECODE_ARGS": config["decode_args"],
    }
    decoded = {}
    for key, default in mapping.items():
        value = json.loads(env[key]) if key in env else copy.deepcopy(default)
        if key != "PD_WORKERS":
            value = normalize_args(value)
        if key == "PD_PREFILL_ARGS":
            value = apply_prefill_override(value, env)
        if key == "PD_DECODE_ARGS":
            value = startup_cache.decode_args(value, env)
        decoded[key] = value
        env[key] = json.dumps(value, separators=(",", ":"))
    workers = decoded["PD_WORKERS"]
    if not isinstance(workers, list) or not all(isinstance(w, dict) for w in workers):
        raise ValueError("PD_WORKERS must contain worker objects")
    devices = [d for w in workers for d in w["devices"]]
    if any(type(d) is not int for d in devices) or sorted(devices) != list(range(16)):
        raise ValueError("Assign all 16 NPU cards exactly once")
    if sorted((w["role"], len(w["devices"])) for w in workers) != [
        ("decode", 8), ("prefill", 4), ("prefill", 4),
    ]:
        raise ValueError("Expected two four-card Prefill workers and one eight-card Decode worker")
    if env["PD_STARTUP_CACHE_PROFILE"] == "1":
        if env["MODEL_PATH"].rstrip("/") != startup_cache.MODEL_SOURCE:
            raise ValueError(f"Startup cache profile requires MODEL_PATH={startup_cache.MODEL_SOURCE}")
        if workers != config["workers"]:
            raise ValueError("Startup cache profile requires the platform 4+4+8 role layout")
        env.setdefault("PD_RUNTIME_DIR", str(startup_cache.RUNTIME))
        path = startup_cache.APP / "cannbotdsl_cache"
        if Path(env.setdefault("CANNBOTDSL_CACHE_DIR", str(path))) != path:
            raise ValueError(f"Startup cache profile requires CANNBOTDSL_CACHE_DIR={path}")
    if not env.get("PORT_LIST") and not any(k.startswith("PORT") and k[4:].isdigit() for k in incoming):
        base = int(env.get("PD_PORT_BASE", "9000"))
        if not 1 <= base <= 65523:
            raise ValueError("PD_PORT_BASE must allow thirteen consecutive ports")
        env["PORT_LIST"] = ",".join(str(base + i) for i in range(13))
    if env.get("PORT_LIST"):
        ports = env["PORT_LIST"].split(",")
        if len(ports) < 11:
            raise ValueError("Allocate at least eleven service ports")
        for i, value in enumerate(ports):
            value = value.strip()
            if not value.isascii() or not value.isdigit() or not 1 <= int(value) <= 65535:
                raise ValueError(f"Invalid PORT{i}")
            if f"PORT{i}" in env and env[f"PORT{i}"] != value:
                raise ValueError(f"PORT{i} disagrees with PORT_LIST")
            env[f"PORT{i}"] = value
        if len(set(map(int, ports))) != len(ports):
            raise ValueError("Duplicate service ports")
    return env, decoded


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=os.environ.get("PD_CONFIG_FILE", str(HERE / "config/platform.json")))
    parser.add_argument("--print-config", action="store_true", help="Validate and print effective settings without loading NPU libraries")
    parser.add_argument("--print-commands", action="store_true", help="Show vLLM arguments; actual sockets are assigned by launch.py")
    args = parser.parse_args()
    config = json.loads(Path(args.config).read_text())
    env, decoded = settings(config, os.environ)
    if args.print_config:
        output = {"source": config.get("source"), "workers": decoded["PD_WORKERS"],
                  "prefill_args": decoded["PD_PREFILL_ARGS"], "decode_args": decoded["PD_DECODE_ARGS"],
                  "environment": {k: env[k] for k in (*config["environment"], "PD_RUNTIME_DIR") if k in env},
                  "PORT_LIST": env.get("PORT_LIST")}
        print(json.dumps(output, ensure_ascii=False, indent=2))
        return
    if args.print_commands:
        for worker in decoded["PD_WORKERS"]:
            print(json.dumps({"role": worker["role"], "devices": worker["devices"],
                              "model": env["MODEL_PATH"],
                              "args": decoded[f"PD_{worker['role'].upper()}_ARGS"]}, ensure_ascii=False))
        return
    if env.get("PD_START_SCRIPT"):
        start = env["PD_START_SCRIPT"]
    else:
        start = "/usr/bin/pd-start.sh"
    print(f"[PD freeze] config={args.config} model={env['MODEL_PATH']} "
          f"startup_cache_profile={env['PD_STARTUP_CACHE_PROFILE']}", flush=True)
    os.execve(start, [start], env)


if __name__ == "__main__":
    try:
        main()
    except (KeyError, ValueError) as error:
        sys.exit(f"Invalid PD configuration: {error}")
