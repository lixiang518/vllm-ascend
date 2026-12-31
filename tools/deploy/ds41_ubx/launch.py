"""Launch two Prefill workers, a Decode worker, and the Merlin inference entry."""

import asyncio
import contextlib
import errno
import fcntl
import ipaddress
from itertools import chain
import json
import logging
import os
from pathlib import Path
import shutil
import signal
import socket
import struct
import sys
import tempfile

from aiohttp import ClientError, ClientSession, ClientTimeout, web

import pd_lmcache
import pd_metrics
import pd_launch
from pd_routes import FORWARDED_ROUTES, OPERATOR_HEADERS, REQUEST_HEADERS, RESPONSE_HEADERS, selected_headers


ENGINE_HOME = Path("/opt/tiger/merlin-pd")
APPLICATION_PORTS = 11
LOG = logging.getLogger("merlin-pd")


def read_worker_config():
    workers = json.loads(os.environ["PD_WORKERS"])
    assigned = [device for worker in workers for device in worker["devices"]]
    if sorted(assigned) != list(range(16)):
        raise ValueError("PD_WORKERS must assign all 16 cards exactly once")
    roles = sorted((worker["role"], len(worker["devices"])) for worker in workers)
    if roles != [("decode", 8), ("prefill", 4), ("prefill", 4)]:
        raise ValueError("PD_WORKERS must define two four-card Prefill workers and one eight-card Decode worker")
    return [{"role": worker["role"], "devices": worker["devices"]} for worker in workers]


def platform_ports():
    listed = os.environ.get("PORT_LIST")
    if listed:
        values = [value.strip() for value in listed.split(",")]
    else:
        indexes = [int(name[4:]) for name in os.environ if name.startswith("PORT") and name[4:].isdigit()]
        values = [os.environ.get(f"PORT{index}", "") for index in range(max(indexes, default=-1) + 1)]
    required = APPLICATION_PORTS + (pd_lmcache.EXTRA_PORTS if pd_lmcache.enabled(os.environ) else 0)
    if len(values) < required:
        raise ValueError(
            f"Merlin must allocate at least {required} ports (PORT0 through PORT{required - 1}); "
            f"only {len(values)} were injected. Increase the service's port count."
        )
    for index, value in enumerate(values):
        name = f"PORT{index}"
        if not value.isascii() or not value.isdigit() or not 1 <= int(value) <= 65535:
            raise ValueError(f"Missing or invalid Merlin {name}={value!r}")
        if name in os.environ and os.environ[name] != value:
            raise ValueError(f"Merlin {name} disagrees with PORT_LIST at index {index}")
    ports = tuple(map(int, values))
    if len(set(ports)) != len(ports):
        raise ValueError(f"Merlin assigned duplicate ports: {ports}")
    return ports


def hold_port(stack, host, port):
    family = socket.AF_INET6 if ":" in host else socket.AF_INET
    sock = stack.enter_context(socket.socket(family, socket.SOCK_STREAM))
    if family == socket.AF_INET6:
        sock.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 1)
    try:
        sock.bind((host, port))
    except OSError as error:
        raise OSError(error.errno, f"Cannot bind {host}:{port}: {error.strerror}") from error
    return sock.getsockname()[1]


def reserve_kv_block(stack, host, anchor, width, unavailable):
    # Mooncake uses one consecutive handshake port per rank, plus scheduler ports.
    for attempt in range(64):
        with contextlib.ExitStack() as candidate:
            preferred = attempt == 0
            base = anchor if preferred else hold_port(candidate, host, 0)
            block = set(range(base, base + width))
            allowed = unavailable - {anchor} if preferred else unavailable
            if base + width > 65536 or block & allowed:
                continue
            try:
                for port in range(base if preferred else base + 1, base + width):
                    hold_port(candidate, host, port)
            except OSError as error:
                if error.errno != errno.EADDRINUSE:
                    raise
                continue
            stack.enter_context(candidate.pop_all())
            return base
    raise RuntimeError(f"No free consecutive block of {width} Mooncake ports for anchor {anchor}")


def data_parallel_size(args):
    size = 1
    for index, arg in enumerate(args):
        flag, equals, value = arg.partition("=")
        if flag in ("--data-parallel-size", "-dp"):
            size = int(value if equals else args[index + 1])
    return size


def reserve_internal_port(stack, host, ports, preferred, spare_indexes):
    for index in chain((preferred,), spare_indexes):
        with contextlib.ExitStack() as candidate:
            try:
                hold_port(candidate, host, ports[index])
            except OSError as error:
                if error.errno != errno.EADDRINUSE:
                    raise
                LOG.warning("Merlin PORT%d=%d is already in use on %s", index, ports[index], host)
                continue
            stack.enter_context(candidate.pop_all())
            if index != preferred:
                LOG.info("Using Merlin spare PORT%d=%d for internal PORT%d", index, ports[index], preferred)
            return index
    raise RuntimeError(f"Merlin PORT{preferred}={ports[preferred]} is occupied and no assigned spare is available")


def plan_ports(workers, args_by_role, ports, ip, bind, use_lmcache=False):
    unavailable = set(ports)
    preferred_cache = iter(range(APPLICATION_PORTS, APPLICATION_PORTS + pd_lmcache.EXTRA_PORTS))
    first_spare = APPLICATION_PORTS + (pd_lmcache.EXTRA_PORTS if use_lmcache else 0)
    spare_indexes = iter(range(first_spare, len(ports)))
    with contextlib.ExitStack() as held:
        hold_port(held, bind, ports[0])
        proxy_index = reserve_internal_port(held, "127.0.0.1", ports, 1, spare_indexes)
        for index, worker in enumerate(workers):
            for name, preferred in (("port", 2 + index), ("dp_port", 5 + index)):
                assigned = reserve_internal_port(held, ip, ports, preferred, spare_indexes)
                worker[name] = ports[assigned]
                worker[f"{name}_index"] = assigned
        for index, worker in enumerate(workers):
            if use_lmcache and worker["role"] == "prefill":
                pd_lmcache.validate_parallelism(args_by_role["prefill"], worker["devices"])
                for name in ("lmcache_port", "lmcache_http_port"):
                    port_index = reserve_internal_port(held, "127.0.0.1", ports, next(preferred_cache), spare_indexes)
                    worker[name] = ports[port_index]
            replicas = data_parallel_size(args_by_role[worker["role"]])
            if not 1 <= replicas <= len(worker["devices"]):
                raise ValueError(f"Invalid data parallel size {replicas} for {worker['devices']}")
            width = len(worker["devices"]) + replicas
            anchor = ports[8 + index]
            base = reserve_kv_block(held, ip, anchor, width, unavailable)
            unavailable.update(range(base, base + width))
            worker["kv_port"] = base
            worker["kv_end"] = base + width - 1
            worker["kv_anchor"] = anchor
    return proxy_index


def worker_launch_config(ports):
    workers = read_worker_config()
    args_by_role = {role: worker_options(role) for role in ("prefill", "decode")}
    interface = os.environ.get("PD_NETWORK_INTERFACE", "eth1")
    ip = os.environ.get("PD_WORKER_IP") or ip_for_interface(interface)
    bind = os.environ.get("PD_BIND_HOST", "::")
    proxy_index = plan_ports(workers, args_by_role, ports, ip, bind, pd_lmcache.enabled(os.environ))
    return workers, args_by_role, interface, ip, bind, proxy_index


def ip_for_interface(interface):
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        result = fcntl.ioctl(sock.fileno(), 0x8915, struct.pack("256s", interface.encode()))
    return socket.inet_ntoa(result[20:24])


def host_roce_port(interface, address):
    root = Path("/sys/class/infiniband")
    for netdev in root.glob("*/ports/*/gid_attrs/ndevs/*"):
        port = netdev.parents[2]
        try:
            if netdev.read_text().strip() != interface:
                continue
            gid_type = (port / "gid_attrs" / "types" / netdev.name).read_text().strip()
            gid = ipaddress.IPv6Address((port / "gids" / netdev.name).read_text().strip())
            state = (port / "state").read_text().split(":", 1)[-1].strip()
        except (OSError, ValueError):
            continue
        if gid_type == "RoCE v2" and state == "ACTIVE" and gid.ipv4_mapped == address:
            return f"{port.parent.parent.name}/{port.name}"
    raise RuntimeError(f"No active RoCE v2 address {address} on {interface}")


def management_address(interface):
    requested_ip = os.environ.get("PD_MANAGEMENT_IP")
    if not requested_ip:
        try:
            requested_ip = ip_for_interface(interface)
        except OSError:
            requested_ip = os.environ.get("MY_HOST_IPV6")
    if not requested_ip:
        raise RuntimeError(f"No management address on {interface}; set PD_MANAGEMENT_IP")

    address = ipaddress.ip_address(requested_ip)
    if address.version == 4:
        addresses = {ipaddress.ip_address(ip_for_interface(interface))}
    else:
        addresses = {
            ipaddress.IPv6Address(bytes.fromhex(row[0]))
            for line in Path("/proc/net/if_inet6").read_text().splitlines()
            if len(row := line.split()) == 6 and row[-1] == interface
        }
    if address not in addresses or address.is_loopback or address.is_link_local:
        raise RuntimeError(f"Management address {address} is not usable on {interface}")
    return str(address)


def host_roce_settings(worker_interface):
    net_instance = os.environ.get("PD_HOST_ROCE_NET_INSTANCE_ID")
    if not net_instance:
        return {}

    device_dir = Path("/dev/infiniband")
    devices = sorted(device.name for device in device_dir.glob("uverbs*")
                     if device.is_char_device() and os.access(device, os.R_OK | os.W_OK))
    if not devices:
        raise RuntimeError("Manual Host RoCE requires an accessible /dev/infiniband/uverbs* device")

    roce_interface = os.environ.get("PD_HOST_ROCE_INTERFACE", worker_interface)
    roce_address = ipaddress.IPv4Address(ip_for_interface(roce_interface))
    port = host_roce_port(roce_interface, roce_address)
    management_interface = os.environ.get("PD_MANAGEMENT_INTERFACE", "eth0")
    management_ip = management_address(management_interface)
    LOG.info("Host RoCE %s (%s) uses %s; management %s uses %s; RDMA devices=%s",
             roce_interface, port, roce_address, management_interface, management_ip, devices)
    return {
        "ASCEND_LOCAL_COMM_RES": json.dumps({
            "version": "1.3", "net_instance_id": net_instance,
            "endpoint_list": [{"protocol": "roce", "comm_id": str(roce_address), "placement": "host"}],
        }),
        "HCCL_IF_IP": management_ip,
        "HCCL_SOCKET_IFNAME": management_interface,
        "GLOO_SOCKET_IFNAME": management_interface,
    }


def worker_options(role):
    key = "PD_PREFILL_ARGS" if role == "prefill" else "PD_DECODE_ARGS"
    args = json.loads(os.environ[key])
    if not isinstance(args, list) or not all(isinstance(arg, str) for arg in args):
        raise ValueError(f"{key} must contain a JSON array of argument strings")
    managed_flags = {"--host", "--port", "--data-parallel-address", "--data-parallel-rpc-port", "--kv-transfer-config"}
    flags = {arg.partition("=")[0] for arg in args}
    overrides = managed_flags.intersection(flags)
    if overrides:
        raise ValueError(f"{key} cannot override the launcher-managed flags: {', '.join(sorted(overrides))}")

    for variable, flag in (("MAX_MODEL_LEN", "--max-model-len"), ("MAX_NUM_SEQS", "--max-num-seqs")):
        value = os.environ.get(variable)
        if flag == "--max-model-len" and role == "prefill":
            value = os.environ.get("PD_PREFILL_MAX_MODEL_LEN") or value
        if value is None:
            continue
        if not value.strip():
            raise ValueError(f"{variable} cannot be empty")
        # Role-specific values take precedence over service-wide defaults.
        if flag not in flags:
            args.append(f"{flag}={value}")

    if role == "prefill":
        for index, arg in enumerate(args):
            flag, equals, value = arg.partition("=")
            if flag != "--additional-config":
                continue
            raw = value if equals else args[index + 1]
            data = json.loads(raw)
            data["enable_prefill_mc2"] = False
            if equals:
                args[index] = f"{flag}={json.dumps(data)}"
            else:
                args[index + 1] = json.dumps(data)
            break
        batched = os.environ.get("PD_PREFILL_MAX_NUM_BATCHED_TOKENS")
        if batched:
            replaced = False
            for index, arg in enumerate(args):
                flag, equals, _ = arg.partition("=")
                if flag == "--max-num-batched-tokens":
                    args[index] = f"{flag}={batched}"
                    if not equals:
                        del args[index + 1]
                    replaced = True
                    break
            if not replaced:
                args.extend(["--max-num-batched-tokens", batched])
        override_blocks = os.environ.get("PD_PREFILL_NUM_GPU_BLOCKS_OVERRIDE", "2048")
        if override_blocks and "--num-gpu-blocks-override" not in flags:
            args.extend(["--num-gpu-blocks-override", override_blocks])
    if role == "decode":
        override_blocks = os.environ.get("PD_NUM_GPU_BLOCKS_OVERRIDE", "65000")
        if override_blocks and "--num-gpu-blocks-override" not in flags:
            args.extend(["--num-gpu-blocks-override", override_blocks])
        capture_sizes = os.environ.get("PD_CUDAGRAPH_CAPTURE_SIZES", "8,16,24,32,40,48,56,64")
        max_capture = os.environ.get("PD_MAX_CUDAGRAPH_CAPTURE_SIZE", "64")
        if capture_sizes and "--compilation-config" in flags:
            sizes = [int(item) for item in capture_sizes.split(",") if item.strip()]
            for index, arg in enumerate(args):
                flag, equals, value = arg.partition("=")
                if flag != "--compilation-config":
                    continue
                raw = value if equals else args[index + 1]
                data = json.loads(raw)
                data["cudagraph_capture_sizes"] = sizes
                data["max_cudagraph_capture_size"] = int(max_capture)
                if equals:
                    args[index] = f"{flag}={json.dumps(data)}"
                else:
                    args[index + 1] = json.dumps(data)
                break
    return args


def worker_command(worker, args, model_path, model_name, ip, connector_options, shared_memory=False):
    transfer = {
        "kv_connector": os.environ.get("PD_KV_CONNECTOR", "MooncakeConnectorV2"),
        "kv_role": "kv_producer" if worker["role"] == "prefill" else "kv_consumer",
        "kv_port": worker["kv_port"],
    }
    if connector_options:
        transfer["kv_connector_extra_config"] = connector_options
    if shared_memory:
        transfer["kv_connector_module_path"] = "pd_shm_connector"
        transfer["kv_load_failure_policy"] = "fail"
    if "lmcache_port" in worker:
        transfer = pd_lmcache.transfer_config(transfer, worker["lmcache_port"])
    return [
        sys.executable, "-m", "vllm.entrypoints.cli.main", "serve", model_path,
        "--served-model-name", model_name, "--host", ip, "--port", str(worker["port"]),
        "--data-parallel-address", ip, "--data-parallel-rpc-port", str(worker["dp_port"]),
        "--kv-transfer-config", json.dumps(transfer), *args,
    ]


def worker_environment(worker, ip, interface):
    env, runtime = pd_launch.worker_environment(worker, ip, interface, ENGINE_HOME)
    env["PD_WORKER_ROLE"] = worker["role"]
    env.setdefault("CANNBOTDSL_CACHE_DIR", str(ENGINE_HOME / "cannbotdsl_cache"))
    return env, runtime


async def reachable(client, url):
    try:
        async with client.get(url, timeout=ClientTimeout(total=3)) as response:
            return response.status == 200
    except (ClientError, OSError, asyncio.TimeoutError):
        return False


def create_ingress(client, proxy_url, engine_urls, warmup_ready=None):
    app = web.Application()
    upstreams = dict(engine_urls, proxy=proxy_url + "/healthcheck")
    previous = None

    async def health(_request):
        nonlocal previous
        results = await asyncio.gather(
            *(reachable(client, url) for url in upstreams.values()),
        )
        checks = dict(zip(upstreams, results))
        if warmup_ready is not None:
            checks["warmup"] = warmup_ready.is_set()
        if checks != previous:
            LOG.info("Readiness: %s", checks)
            previous = checks
        ready = all(checks.values())
        return web.json_response({"ready": ready, "checks": checks}, status=200 if ready else 503)

    async def inference(request):
        if warmup_ready is not None and not warmup_ready.is_set():
            raise web.HTTPServiceUnavailable(text="PD startup warmup in progress")
        target = proxy_url + request.rel_url.path_qs
        headers = selected_headers(request.headers, REQUEST_HEADERS + OPERATOR_HEADERS)
        body = request.content if request.can_read_body else None
        try:
            upstream = await client.request(request.method, target, headers=headers, data=body)
        except (ClientError, OSError, asyncio.TimeoutError):
            raise web.HTTPServiceUnavailable(text="PD proxy unavailable") from None
        async with upstream:
            headers = selected_headers(upstream.headers, RESPONSE_HEADERS)
            downstream = web.StreamResponse(status=upstream.status, headers=headers)
            await downstream.prepare(request)
            async for block in upstream.content.iter_any():
                await downstream.write(block)
            return downstream

    app.router.add_get("/health", health)
    app.router.add_get("/ping", health)
    app.router.add_post("/ping", health)
    for method, path in FORWARDED_ROUTES:
        app.router.add_route(method, path, inference)
    return app


async def forward_output(name, process):
    while not process.stdout.at_eof():
        try:
            line = await process.stdout.readuntil(b"\n")
        except asyncio.LimitOverrunError as error:
            line = await process.stdout.readexactly(error.consumed)
        except asyncio.IncompleteReadError as error:
            line = error.partial
        if line:
            message = line.decode(errors="replace").rstrip("\r\n")
            print(f"[{name} pid={process.pid}] {message}", flush=True)


async def launch_child(name, command, children, **kwargs):
    process = await asyncio.create_subprocess_exec(
        *command, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT, limit=1024 * 1024, **kwargs
    )
    children.append((name, process, asyncio.create_task(forward_output(name, process))))
    LOG.info("Started %s with pid=%s", name, process.pid)
    return process


async def launch_cached_prefill(client, name, command, children, env, cwd, cache, port, state):
    timeout = int(env.get("PD_LMCACHE_STARTUP_TIMEOUT", "600"))
    try:
        await pd_lmcache.wait_for(client, port, "/healthcheck", lambda _: True, cache, timeout=timeout)
    except TimeoutError as error:
        LOG.error("%s LMCache startup timed out on port %s; requesting Python stacks", name, port)
        with contextlib.suppress(ProcessLookupError):
            cache.send_signal(signal.SIGUSR1)
            await asyncio.sleep(1)
        raise RuntimeError(f"{name} LMCache did not become ready in {timeout}s") from error
    engine = await launch_child(name, command, children, env=env, cwd=cwd)
    return port, state, cache, command, engine


async def staged_warmup(client, proxy_url, engine_urls, ip, model_name, prefill, children, stop):
    from business_warmup import wait_healthy, warm_business_once

    workers = tuple(children)

    def ensure_running():
        if stop.is_set():
            raise RuntimeError("Stopped during staged warmup")
        for name, child, _ in workers:
            if child.returncode is not None:
                raise RuntimeError(f"{name} exited during staged warmup: {child.returncode}")

    prefill_health = [url for name, url in engine_urls.items() if name.startswith("prefill-")]
    if len(prefill_health) != 2:
        raise ValueError("Staged warmup requires two Prefill workers")
    ready_timeout = float(os.environ.get("PD_BUSINESS_READY_TIMEOUT", "3600"))
    await asyncio.wait_for(wait_healthy(client, prefill_health, ensure_running), timeout=ready_timeout)
    warmup = await launch_child("qw-warmup", [
        sys.executable, "-u", str(ENGINE_HOME / "warm.py"), ip, model_name, *prefill,
    ], children)
    if await warmup.wait() != 0:
        raise RuntimeError(f"Prefill bucket warmup failed with exit code {warmup.returncode}")
    await warm_business_once(proxy_url, engine_urls, model_name, ensure_running)


async def main(model_path, ports, warmup_script=None):
    workers, args_by_role, interface, ip, bind, proxy_index = worker_launch_config(ports)
    transfer_mode = os.environ.get("PD_KV_TRANSPORT", "ascend")
    if transfer_mode not in {"ascend", "shared_memory"}:
        raise ValueError("PD_KV_TRANSPORT must be ascend or shared_memory")
    shared_memory = transfer_mode == "shared_memory"
    connector = os.environ.get("PD_KV_CONNECTOR", "MooncakeConnectorV2")
    use_lmcache = pd_lmcache.enabled(os.environ)
    if use_lmcache and (shared_memory or connector != "MooncakeConnectorV2"):
        raise ValueError("Prefill LMCache requires the existing Mooncake Ascend transport")
    if shared_memory and (connector != "MooncakeConnectorV2" or os.environ.get("PD_HOST_ROCE_NET_INSTANCE_ID")):
        raise ValueError("Shared-memory KV transfer requires MooncakeConnectorV2 without Host RoCE")
    roce_settings = {} if shared_memory else host_roce_settings(interface)
    port, proxy_port = ports[0], ports[proxy_index]
    no_proxy = ",".join(filter(None, ("localhost,127.0.0.1,::1", ip, os.environ.get("NO_PROXY"))))
    os.environ.update(NO_PROXY=no_proxy, no_proxy=no_proxy, PYTHONUNBUFFERED="1")
    runtime_root = Path(os.environ.get("PD_RUNTIME_DIR", "/opt/tiger/otto_runtime/pd"))
    for stale_share in runtime_root.glob("engram_share_*"):
        if stale_share.is_dir():
            shutil.rmtree(stale_share, ignore_errors=True)
    engram_share = runtime_root / f"engram_share_{os.getpid()}"
    engram_share.mkdir(parents=True, exist_ok=True)
    os.environ["PD_ENGRAM_SHARE_DIR"] = str(engram_share)
    os.environ.setdefault("CANNBOTDSL_CACHE_DIR", str(ENGINE_HOME / "cannbotdsl_cache"))
    decode_port = next((str(worker["port"]) for worker in workers if worker["role"] == "decode"), "9900")
    seed_src = Path(os.environ.get("PD_STATIC_KERNEL_SEED_DIR", str(ENGINE_HOME / "static_kernel_seed")))
    if seed_src.is_dir():
        seed_dst = runtime_root / decode_port / "static_kernel_compile_outputs"
        seed_dst.mkdir(parents=True, exist_ok=True)
        seeded = 0
        cache_src = seed_src / "static_kernel_cache"
        cache_dst = seed_dst / "static_kernel_cache"
        cache_dst.mkdir(parents=True, exist_ok=True)
        marker = "static_kernel_compile_outputs/"
        for src_json in sorted(cache_src.glob("*.json")):
            dst_json = cache_dst / src_json.name
            src_data = json.loads(src_json.read_text())
            dst_data = json.loads(dst_json.read_text()) if dst_json.exists() else {}
            added = 0
            for key, value in src_data.items():
                if key not in dst_data:
                    rel = value.split(marker, 1)[-1]
                    dst_data[key] = str(seed_dst / rel)
                    added += 1
            dst_json.write_text(json.dumps(dst_data))
            seeded += added
        for child in seed_src.iterdir():
            if child.name == "static_kernel_cache" or not child.is_dir():
                continue
            shutil.copytree(child, seed_dst / child.name, dirs_exist_ok=True)
        LOG.info("Seeded static kernel cache: %s entries from %s to port %s", seeded, seed_src, decode_port)
    runtime_seed_root = Path(os.environ.get("PD_RUNTIME_SEED_DIR", str(ENGINE_HOME / "startup_seed")))
    if runtime_seed_root.is_dir():
        seeded_triton = 0
        seeded_ports = set()
        for worker in workers:
            src_triton = runtime_seed_root / worker["role"] / "triton"
            if not src_triton.is_dir():
                continue
            dst_triton = runtime_root / str(worker["port"]) / "triton"
            dst_triton.mkdir(parents=True, exist_ok=True)
            for entry in src_triton.iterdir():
                dst_entry = dst_triton / entry.name
                if dst_entry.exists():
                    continue
                if entry.is_dir():
                    shutil.copytree(entry, dst_entry)
                else:
                    shutil.copy2(entry, dst_entry)
                seeded_triton += 1
            seeded_ports.add(str(worker["port"]))
        LOG.info("Seeded runtime triton cache: %s entries from %s to ports %s",
                 seeded_triton, runtime_seed_root, sorted(seeded_ports))
    model_name = os.environ.get("MODEL_NAME", "default_model")
    connector_options = json.loads(os.environ.get("PD_KV_CONNECTOR_EXTRA_CONFIG", "{}"))
    if not isinstance(connector_options, dict):
        raise ValueError("PD_KV_CONNECTOR_EXTRA_CONFIG must contain a JSON object")
    proxy_url = f"http://127.0.0.1:{proxy_port}"
    LOG.info("Startup: model=%s model_path=%s interface=%s worker_ip=%s PORT0=%s:%s proxy PORT%d=%s",
             model_name, model_path, interface, ip, bind, port, proxy_index, proxy_url)
    LOG.info("KV connector=%s transport=%s, topology directory exists=%s, manual endpoint directory=%s",
             connector, transfer_mode,
             Path("/usr/local/Ascend/driver/topo/950").is_dir(),
             connector_options.get("ascend_local_comm_res_path", os.environ.get("ASCEND_LOCAL_COMM_RES_PATH")))
    children = []
    maintenance = []
    watchers = {}
    stopping = None
    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    for signum in (signal.SIGTERM, signal.SIGINT):
        loop.add_signal_handler(signum, stop.set)
    socket_dir = None
    cache_dirs = contextlib.ExitStack()
    cached_prefills = []
    try:
        if shared_memory:
            socket_dir = tempfile.TemporaryDirectory(prefix="merlin-pd-shm-", dir="/tmp")
        engine_urls = {}
        if os.environ.get("PD_CHECKPOINT_CACHE_RECLAIM", "1") == "1":
            health_host = "::1" if bind == "::" else "127.0.0.1" if bind == "0.0.0.0" else bind
            if ":" in health_host:
                health_host = f"[{health_host}]"
            try:
                await launch_child("checkpoint-cache", [
                    sys.executable, str(ENGINE_HOME / "checkpoint_cache.py"),
                    "--model-dir", model_path, "--health-url", f"http://{health_host}:{port}/health",
                    "--loader-parent-pid", str(os.getpid()),
                    "--high-water-ratio", os.environ.get("PD_CHECKPOINT_CACHE_HIGH_WATER_RATIO", "0.95"),
                    "--interval", os.environ.get("PD_CHECKPOINT_CACHE_INTERVAL", "30"),
                    "--max-seconds", os.environ.get("PD_CHECKPOINT_CACHE_MAX_SECONDS", "14400"),
                ], maintenance)
            except OSError:
                LOG.exception("Checkpoint cache recovery unavailable; continuing startup")
        prefill_delay = max(0.0, float(os.environ.get("PD_PREFILL_START_DELAY", "0") or 0))
        delayed_prefills = False
        ordered_workers = sorted(enumerate(workers), key=lambda item: item[1]["role"] == "prefill")
        for index, worker in ordered_workers:
            if worker["role"] == "prefill" and prefill_delay > 0 and not delayed_prefills:
                LOG.info("Delaying prefill engine startup by %.1fs so decode weight loading stays uncontended",
                         prefill_delay)
                await asyncio.sleep(prefill_delay)
                delayed_prefills = True
            name = f"{worker['role']}-{index}"
            command = worker_command(
                worker, args_by_role[worker["role"]], model_path, model_name, ip, connector_options, shared_memory,
            )
            env, cwd = worker_environment(worker, ip, interface)
            env["PD_WORKER_NAME"] = name
            env["PD_ENGRAM_SHARE_DIR"] = str(engram_share)
            if socket_dir is not None:
                env["PD_SHM_SOCKET_DIR"] = socket_dir.name
            if roce_settings:
                env.pop("ASCEND_GLOBAL_RESOURCE_CONFIG", None)
                env.update(roce_settings)
            LOG.info("%s cards=%s HTTP PORT%d=%s DP RPC PORT%d=%s KV=%s-%s (PORT%d anchor=%s) cwd=%s",
                     name, worker["devices"], worker["port_index"], worker["port"], worker["dp_port_index"], worker["dp_port"],
                     worker["kv_port"], worker["kv_end"], 8 + index, worker["kv_anchor"], cwd)
            engine_urls[name] = f"http://{ip}:{worker['port']}/health"
            if "lmcache_port" in worker:
                env = pd_lmcache.process_env(env)
                state = Path(cache_dirs.enter_context(tempfile.TemporaryDirectory(prefix="lmcache-", dir=cwd)))
                cache = await launch_child(f"{name}-lmcache", pd_lmcache.server_args(
                    worker["lmcache_port"], worker["lmcache_http_port"], state, env,
                ), children, env=env, cwd=cwd)
                cached_prefills.append((name, command, env, cwd, cache, worker["lmcache_http_port"], state))
            else:
                await launch_child(name, command, children, env=env, cwd=cwd)

        prefill = [str(worker["port"]) for worker in workers if worker["role"] == "prefill"]
        decode = [str(worker["port"]) for worker in workers if worker["role"] == "decode"]
        proxy_args = pd_launch.proxy_command(ENGINE_HOME, proxy_port, ip, prefill, decode)
        if os.environ.get("PD_PREFILL_COMPUTE_SLOTS", "0") == "1":
            proxy_args.extend(("--workers", "1", "--prefill-compute-slots"))
        if os.environ.get("PD_ENABLE_PREFILL_AFFINITY", "0") == "1":
            proxy_args.append("--enable-prefill-affinity")
        await launch_child("proxy", proxy_args, children)
        timeout = ClientTimeout(total=int(os.environ.get("PD_REQUEST_TIMEOUT", "1800")))
        async with ClientSession(timeout=timeout) as client:
            # Each Prefill waits only for its own cache process. Decode starts
            # immediately, and the result order still matches the worker plan.
            async with asyncio.TaskGroup() as group:
                prefill_tasks = [
                    group.create_task(launch_cached_prefill(client, name, command, children,
                                                           env, cwd, cache, port, state))
                    for name, command, env, cwd, cache, port, state in cached_prefills
                ]
            pending_caches = [task.result() for task in prefill_tasks]
            if pending_caches:
                await pd_lmcache.attach(client, Path(model_path).resolve(), args_by_role["prefill"],
                                        pending_caches, os.environ)
            warmup_ready = asyncio.Event() if warmup_script else None
            runner = web.AppRunner(create_ingress(client, proxy_url, engine_urls, warmup_ready), access_log=None)
            await runner.setup()
            metrics_job = None
            try:
                await web.TCPSite(runner, bind, port).start()
                LOG.info("Merlin PORT0 listening at %s:%s, forwarding to %s", bind, port, proxy_url)
                stopping = asyncio.create_task(stop.wait())
                watchers = {asyncio.create_task(child.wait()): (name, child.pid) for name, child, _ in children}
                if warmup_script:
                    warmup_mode = os.environ.get("PD_WARMUP_MODE", "short")
                    if warmup_mode == "staged":
                        warmup = asyncio.create_task(staged_warmup(
                            client, proxy_url, engine_urls, ip, model_name, prefill, children, stop,
                        ))
                    elif warmup_mode == "short":
                        warmup_process = await launch_child("warmup", [
                            sys.executable, "-u", warmup_script, proxy_url, model_name,
                            proxy_url + "/healthcheck", *engine_urls.values(),
                        ], children)
                        warmup = asyncio.create_task(warmup_process.wait())
                    else:
                        raise ValueError("PD_WARMUP_MODE must be short or staged")
                    try:
                        finished, _ = await asyncio.wait(
                            [stopping, *watchers, warmup], return_when=asyncio.FIRST_COMPLETED,
                        )
                        if warmup in finished and not stop.is_set() and not any(task.done() for task in watchers):
                            if warmup.result():
                                raise RuntimeError(f"PD startup warmup failed with exit code {warmup.result()}")
                            warmup_ready.set()
                            LOG.info("Startup warmup complete; enabling Port 0 traffic")
                    finally:
                        warmup.cancel()
                        await asyncio.gather(warmup, return_exceptions=True)
                if not stop.is_set() and os.environ.get("PD_CPU_PIN", "1") == "1":
                    pin_deadline = asyncio.get_running_loop().time() + float(os.environ.get("PD_CPU_PIN_WAIT_TIMEOUT", "3600"))
                    while not stop.is_set() and not any(task.done() for task in watchers):
                        engines = await asyncio.gather(*(reachable(client, url) for url in engine_urls.values()))
                        if all(engines) or asyncio.get_running_loop().time() >= pin_deadline:
                            break
                        await asyncio.sleep(2)
                    api_pids = [str(child.pid) for role in ("prefill", "decode")
                                for name, child, _ in children
                                if name.startswith(role + "-") and not name.endswith("-lmcache")]
                    if not stop.is_set() and len(api_pids) == 3:
                        pin = await launch_child("cpu-affinity", [
                            sys.executable, str(ENGINE_HOME / "cpu_affinity.py"), "apply",
                            str(os.getpid()), *api_pids,
                        ], maintenance, cwd=str(ENGINE_HOME))
                        if await pin.wait():
                            LOG.warning("Team CPU binding failed; continuing startup; see cpu-affinity log")
                    elif not stop.is_set():
                        LOG.warning("Skipping CPU binding: expected 3 engine API processes, got %s", api_pids)
                if not stop.is_set() and not any(task.done() for task in watchers):
                    metrics_job = asyncio.create_task(pd_metrics.start(client, port, pending_caches, os.environ))
                completed, _ = await asyncio.wait([stopping, *watchers], return_when=asyncio.FIRST_COMPLETED)
                if stopping not in completed:
                    exits = ", ".join(f"{watchers[task][0]} pid={watchers[task][1]} exit_code={task.result()}"
                                      for task in completed)
                    raise RuntimeError(f"PD child exited before the service was stopped: {exits}; see its log above")
            finally:
                if metrics_job is not None:
                    await pd_metrics.stop(metrics_job)
                await runner.cleanup()
    except Exception:
        LOG.exception("PD launcher failed; stopping child processes")
        raise
    finally:
        for _, child, _ in children + maintenance:
            if child.returncode is None:
                with contextlib.suppress(ProcessLookupError):
                    child.terminate()
        for _, child, _ in children + maintenance:
            try:
                await asyncio.wait_for(child.wait(), timeout=15)
            except asyncio.TimeoutError:
                with contextlib.suppress(ProcessLookupError):
                    child.kill()
                with contextlib.suppress(asyncio.TimeoutError):
                    await asyncio.wait_for(child.wait(), timeout=5)
        for watcher in watchers:
            watcher.cancel()
        if stopping is not None:
            stopping.cancel()
        with contextlib.suppress(asyncio.TimeoutError):
            await asyncio.wait_for(asyncio.gather(*(pump for _, _, pump in children + maintenance), return_exceptions=True), 3)
        cache_dirs.close()
        if socket_dir is not None:
            socket_dir.cleanup()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s [launcher] %(message)s")
    ports = platform_ports()
    LOG.info("Merlin injected %s ports: %s", len(ports), {f"PORT{i}": port for i, port in enumerate(ports)})
    if sys.argv[1:] == ["--check-ports"]:
        worker_launch_config(ports)
        LOG.info("Merlin port and socket preflight passed")
        sys.exit(0)
    model, port_arg, *warmup = sys.argv[1:]
    if len(warmup) > 1:
        raise ValueError("Only one warmup script may be specified")
    if ports[0] != int(port_arg):
        raise ValueError("PD ingress must use Merlin PORT0")
    asyncio.run(main(model, ports, *warmup))
