"""Launch two Prefill workers, a Decode worker, and the Merlin inference entry."""

import asyncio
import contextlib
import errno
import fcntl
import ipaddress
from itertools import chain
import json
import logging
import math
import os
from pathlib import Path
import signal
import socket
import struct
import sys
import tempfile

from aiohttp import ClientError, ClientSession, ClientTimeout, web
from bootstrap import apply_prefill_override
from business_warmup import warm_business_once
from pd_routes import MESSAGES_ROUTES, REQUEST_HEADERS, RESPONSE_HEADERS, RESPONSES_ROUTES, selected_headers
import startup_cache


ENGINE_HOME = Path(os.environ.get("VLLM_WORKDIR", "/opt/tiger/vllm"))
APPLICATION_PORTS = 11
LOG = logging.getLogger("merlin-pd")
INFERENCE_ROUTES = (
    ("GET", "/v1/models"),
    ("POST", "/v1/chat/completions"),
    ("POST", "/v1/completions"),
) + RESPONSES_ROUTES + MESSAGES_ROUTES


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
    if len(values) < APPLICATION_PORTS:
        raise ValueError(
            f"Merlin must allocate at least {APPLICATION_PORTS} ports (PORT0 through PORT10); "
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


def hold_port(stack, host, port, *, reuse_address=False):
    family = socket.AF_INET6 if ":" in host else socket.AF_INET
    sock = stack.enter_context(socket.socket(family, socket.SOCK_STREAM))
    if reuse_address:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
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


def plan_ports(workers, args_by_role, ports, ip, bind):
    unavailable = set(ports)
    spare_indexes = iter(range(APPLICATION_PORTS, len(ports)))
    with contextlib.ExitStack() as held:
        # Match the ingress listener when an earlier instance left TIME_WAIT sockets.
        hold_port(held, bind, ports[0], reuse_address=True)
        proxy_index = reserve_internal_port(held, "127.0.0.1", ports, 1, spare_indexes)
        for index, worker in enumerate(workers):
            for name, preferred in (("port", 2 + index), ("dp_port", 5 + index)):
                assigned = reserve_internal_port(held, ip, ports, preferred, spare_indexes)
                worker[name] = ports[assigned]
                worker[f"{name}_index"] = assigned
        for index, worker in enumerate(workers):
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
    if os.environ.get("PD_PREFILL_SHARE_ENGRAM", "0") == "1" and [
        w["role"] for w in workers
    ] != ["prefill", "prefill", "decode"]:
        raise ValueError("PD_PREFILL_SHARE_ENGRAM requires the Prefill, Prefill, Decode worker order")
    args_by_role = {role: worker_options(role) for role in ("prefill", "decode")}
    interface = os.environ.get("PD_NETWORK_INTERFACE", "eth1")
    ip = os.environ.get("PD_WORKER_IP") or ip_for_interface(interface)
    bind = os.environ.get("PD_BIND_HOST", "::")
    proxy_index = plan_ports(workers, args_by_role, ports, ip, bind)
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
    overrides = managed_flags.intersection(arg.partition("=")[0] for arg in args)
    if overrides:
        raise ValueError(f"{key} cannot override the launcher-managed flags: {', '.join(sorted(overrides))}")
    if role == "prefill":
        args = apply_prefill_override(args, os.environ)
    else:
        api_counts = [
            value if equals else args[index + 1] if index + 1 < len(args) else ""
            for index, arg in enumerate(args)
            for flag, equals, value in (arg.partition("="),)
            if flag == "--api-server-count"
        ]
        if api_counts and any(value != "1" for value in api_counts):
            raise ValueError("Responses retrieval requires --api-server-count=1 on Decode")
        if not api_counts:
            args.append("--api-server-count=1")
    return args


def worker_command(worker, args, model_path, model_name, ip, connector_options, shared_memory=False, pcie_ipc=False):
    transfer = {
        "kv_connector": os.environ.get("PD_KV_CONNECTOR", "MooncakeConnectorV2"),
        "kv_role": "kv_producer" if worker["role"] == "prefill" else "kv_consumer",
        "kv_port": worker["kv_port"],
    }
    if connector_options:
        transfer["kv_connector_extra_config"] = connector_options
    if shared_memory or pcie_ipc:
        transfer["kv_connector_module_path"] = "pd_pcie_connector" if pcie_ipc else "pd_shm_connector"
        transfer["kv_load_failure_policy"] = "fail"
    return [
        sys.executable, "-m", "vllm.entrypoints.cli.main", "serve", model_path,
        "--served-model-name", model_name, "--host", ip, "--port", str(worker["port"]),
        "--data-parallel-address", ip, "--data-parallel-rpc-port", str(worker["dp_port"]),
        "--kv-transfer-config", json.dumps(transfer), *args,
    ]


def worker_environment(worker, ip, interface, name=None, engram_dir=None):
    env = os.environ.copy()
    if worker["role"] == "decode":
        # The Ascend static kernel backend reads the vLLM compile cache flag.
        flag = env.get("PD_DECODE_DISABLE_COMPILE_CACHE", "0")
        if flag not in {"0", "1"}:
            raise ValueError("PD_DECODE_DISABLE_COMPILE_CACHE must be 0 or 1")
        env["VLLM_DISABLE_COMPILE_CACHE"] = flag
    env.pop("PD_WORKER_NAME", None)
    env.pop("PD_ENGRAM_SHARE_DIR", None)
    if engram_dir is not None and worker["role"] == "prefill":
        env.update(PD_WORKER_NAME=name, PD_ENGRAM_SHARE_DIR=engram_dir)
    runtime = (Path(env.get("PD_RUNTIME_DIR", str(startup_cache.RUNTIME))) / str(worker["port"])).resolve()
    runtime.mkdir(parents=True, exist_ok=True)
    caches = {
        "VLLM_CACHE_ROOT": "vllm",
        "TRITON_CACHE_DIR": "triton",
        "VLLM_RPC_BASE_PATH": "ipc",
        "TMPDIR": "tmp",
        "TORCHAIR_CACHE_HOME": "torchair",
        "TORCH_EXTENSIONS_DIR": "extensions",
    }
    for key, directory in caches.items():
        path = runtime / directory
        path.mkdir(exist_ok=True)
        env[key] = str(path)
    env.update({
        "ASCEND_RT_VISIBLE_DEVICES": ",".join(map(str, worker["devices"])),
        "PD_WORKER_ROLE": worker["role"],
        "VLLM_ASCEND_PCIE_DECODE_ALLGATHER": "0" if worker["role"] == "prefill" else env.get("VLLM_ASCEND_PCIE_DECODE_ALLGATHER", "1"),
        "VLLM_HOST_IP": ip,
        "HCCL_IF_IP": ip,
        "HCCL_SOCKET_IFNAME": interface,
        "GLOO_SOCKET_IFNAME": interface,
        "TP_SOCKET_IFNAME": interface,
        "PYTHONPATH": os.pathsep.join(filter(None, (str(ENGINE_HOME), env.get("PYTHONPATH")))),
    })
    # The native Responses store is process-local. Only Decode owns responses.
    env["VLLM_ENABLE_RESPONSES_API_STORE"] = (
        env.get("VLLM_ENABLE_RESPONSES_API_STORE", "1") if worker["role"] == "decode" else "0"
    )
    return env, runtime


async def reachable(client, url):
    try:
        async with client.get(url, timeout=ClientTimeout(total=3)) as response:
            return response.status == 200
    except (ClientError, OSError, asyncio.TimeoutError):
        return False


def create_ingress(client, proxy_url, engine_urls, prepared=None, business_prepared=None):
    app = web.Application()
    upstreams = dict(engine_urls, proxy=proxy_url + "/healthcheck")
    previous = None

    async def health(_request):
        nonlocal previous
        results = await asyncio.gather(
            *(reachable(client, url) for url in upstreams.values()),
        )
        checks = dict(zip(upstreams, results))
        if prepared is not None:
            checks["qw_warmup"] = prepared.is_set()
        if business_prepared is not None:
            checks["business_warmup"] = business_prepared.is_set()
        if checks != previous:
            LOG.info("Readiness: %s", checks)
            previous = checks
        ready = all(checks.values())
        return web.json_response({"ready": ready, "checks": checks}, status=200 if ready else 503)

    async def inference(request):
        if any(event is not None and not event.is_set() for event in (prepared, business_prepared)):
            raise web.HTTPServiceUnavailable(text="PD warmup in progress")
        target = proxy_url + request.rel_url.path_qs
        headers = selected_headers(request.headers, REQUEST_HEADERS)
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
    for method, path in INFERENCE_ROUTES:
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
        *command, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT,
        limit=1024 * 1024, start_new_session=True, **kwargs
    )
    children.append((name, process, asyncio.create_task(forward_output(name, process))))
    LOG.info("Started %s with pid=%s", name, process.pid)
    return process


async def wait_before_prefill(delay, stop, engines):
    """Wait for the startup offset, unless the launcher or a running engine stops."""
    stopping = asyncio.create_task(stop.wait())
    exits = {asyncio.create_task(child.wait()): name for name, child in engines}
    try:
        done, _ = await asyncio.wait([stopping, *exits], timeout=delay,
                                     return_when=asyncio.FIRST_COMPLETED)
        if stop.is_set():
            return False
        for task in done:
            if task in exits:
                raise RuntimeError(f"{exits[task]} exited before prefill startup: {task.result()}")
        return True
    finally:
        for task in (stopping, *exits):
            task.cancel()
        await asyncio.gather(stopping, *exits, return_exceptions=True)


async def prepare_qw(engine_urls, ip, model_name, prefill, children, maintenance, stop):
    def ensure_running():
        if stop.is_set():
            raise RuntimeError("Stopped during QW preparation")
        for name, child, _ in children:
            if child.returncode is not None:
                raise RuntimeError(f"{name} engine exited during QW preparation: {child.returncode}")

    async with ClientSession(timeout=ClientTimeout(total=4), trust_env=False) as client:
        pending = {name: url for name, url in engine_urls.items() if name.startswith("prefill-")}
        if not pending or len(pending) != len(prefill):
            raise ValueError("Missing prefill endpoints")
        while pending:
            ensure_running()
            checks = await asyncio.gather(*(reachable(client, url) for url in pending.values()))
            pending = {name: url for (name, url), ready in zip(pending.items(), checks) if not ready}
            if pending:
                await asyncio.sleep(1)
    ensure_running()
    warmup = await launch_child("qw-warmup", [sys.executable, "-u", str(ENGINE_HOME / "warm.py"),
                               ip, model_name, *prefill], maintenance, cwd=str(ENGINE_HOME))
    try:
        while warmup.returncode is None:
            ensure_running()
            await asyncio.sleep(0.2)
        ensure_running()
        if warmup.returncode:
            raise RuntimeError(f"QW warmup failed with exit code {warmup.returncode}")
    finally:
        if warmup.returncode is None:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(warmup.pid, signal.SIGKILL)
            await warmup.wait()

    # P warmup overlaps D initialization; every engine must be ready before ingress opens.
    async with ClientSession(timeout=ClientTimeout(total=4), trust_env=False) as client:
        while True:
            ensure_running()
            if all(await asyncio.gather(*(reachable(client, url) for url in engine_urls.values()))):
                ensure_running()
                break
            await asyncio.sleep(1)


async def prepare_business(proxy_url, engine_urls, model_name, children, stop, business_prepared):
    def ensure_running():
        if stop.is_set():
            raise RuntimeError("Stopped during business warmup")
        for name, child, _ in children:
            if child.returncode is not None:
                raise RuntimeError(f"{name} exited during business warmup: {child.returncode}")

    ensure_running()
    if os.environ.get("PD_BUSINESS_WARMUP", "1") == "1":
        await warm_business_once(proxy_url, engine_urls, model_name, ensure_running)
    ensure_running()
    business_prepared.set()


async def stop_children(children, grace=15):
    # vLLM and the proxy spawn workers. Stop each owned process group even if
    # its leader has exited, so a restart does not leave workers holding ports.
    for _, child, _ in children:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(child.pid, signal.SIGTERM)
    if children:
        await asyncio.wait(
            [asyncio.create_task(child.wait()) for _, child, _ in children], timeout=grace,
        )
    for _, child, _ in children:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(child.pid, signal.SIGKILL)
    await asyncio.gather(*(child.wait() for _, child, _ in children))


async def main(model_path, ports):
    workers, args_by_role, interface, ip, bind, proxy_index = worker_launch_config(ports)
    cache_profile = os.environ.get("PD_STARTUP_CACHE_PROFILE", "0") == "1"
    require_seeds = os.environ.get("PD_REQUIRE_STARTUP_SEEDS", "0") == "1"
    if cache_profile and require_seeds:
        startup_cache.validate_seed_tree(ENGINE_HOME)
    prefill_delay = float(os.environ.get("PD_PREFILL_START_DELAY", "0"))
    if not math.isfinite(prefill_delay) or prefill_delay < 0:
        raise ValueError("PD_PREFILL_START_DELAY must be finite and nonnegative")
    transfer_mode = os.environ.get("PD_KV_TRANSPORT", "pcie_ipc")
    if transfer_mode not in {"ascend", "shared_memory", "pcie_ipc"}:
        raise ValueError("PD_KV_TRANSPORT must be ascend, shared_memory or pcie_ipc")
    shared_memory = transfer_mode == "shared_memory"
    pcie_ipc = transfer_mode == "pcie_ipc"
    local_transport = shared_memory or pcie_ipc
    connector = os.environ.get("PD_KV_CONNECTOR", "MooncakeConnectorV2")
    if local_transport and (connector != "MooncakeConnectorV2" or os.environ.get("PD_HOST_ROCE_NET_INSTANCE_ID")):
        raise ValueError("Local KV transfer requires MooncakeConnectorV2 without Host RoCE")
    roce_settings = {} if local_transport else host_roce_settings(interface)
    port, proxy_port = ports[0], ports[proxy_index]
    no_proxy = ",".join(filter(None, ("localhost,127.0.0.1,::1", ip, os.environ.get("NO_PROXY"))))
    os.environ.update(NO_PROXY=no_proxy, no_proxy=no_proxy, PYTHONUNBUFFERED="1")
    os.environ.setdefault("PD_RUNTIME_DIR", str(startup_cache.RUNTIME))
    runtime_root = Path(os.environ["PD_RUNTIME_DIR"]).resolve()
    runtime_root.mkdir(parents=True, exist_ok=True)
    if cache_profile:
        for worker in workers:
            startup_cache.seed_role(ENGINE_HOME, runtime_root / str(worker["port"]),
                                    worker["role"], require_seeds=require_seeds)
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
    engram_dir = None
    try:
        if os.environ.get("PD_PREFILL_SHARE_ENGRAM", "0") == "1":
            engram_dir = tempfile.TemporaryDirectory(prefix=f"engram_share_{os.getpid()}_", dir=runtime_root)
        if os.environ.get("PD_CHECKPOINT_CACHE_RECLAIM", "1") == "1":
            health_host = "::1" if bind == "::" else "127.0.0.1" if bind == "0.0.0.0" else bind
            if ":" in health_host:
                health_host = f"[{health_host}]"
            try:
                await launch_child("checkpoint-cache", [
                    sys.executable, str(ENGINE_HOME / "checkpoint_cache.py"),
                    "--model-dir", model_path, "--health-url", f"http://{health_host}:{port}/health",
                    "--loader-parent-pid", str(os.getpid()),
                    "--high-water-ratio", os.environ.get("PD_CHECKPOINT_CACHE_HIGH_WATER_RATIO", "0.80"),
                    "--interval", os.environ.get("PD_CHECKPOINT_CACHE_INTERVAL", "30"),
                    "--max-seconds", os.environ.get("PD_CHECKPOINT_CACHE_MAX_SECONDS", "14400"),
                ], maintenance)
            except OSError:
                LOG.exception("Checkpoint cache recovery unavailable; continuing startup")
        if local_transport:
            prefix = "merlin-pd-pcie-" if pcie_ipc else "merlin-pd-shm-"
            socket_dir = tempfile.TemporaryDirectory(prefix=prefix, dir="/tmp")
        engine_urls = {}
        pending_prefills = []
        for index, worker in enumerate(workers):
            name = f"{worker['role']}-{index}"
            command = worker_command(
                worker, args_by_role[worker["role"]], model_path, model_name, ip, connector_options, shared_memory, pcie_ipc,
            )
            env, cwd = worker_environment(worker, ip, interface, name, engram_dir and engram_dir.name)
            if socket_dir is not None:
                env["PD_PCIE_SOCKET_DIR" if pcie_ipc else "PD_SHM_SOCKET_DIR"] = socket_dir.name
            if roce_settings:
                env.pop("ASCEND_GLOBAL_RESOURCE_CONFIG", None)
                env.update(roce_settings)
            LOG.info("%s cards=%s HTTP PORT%d=%s DP RPC PORT%d=%s KV=%s-%s (PORT%d anchor=%s) cwd=%s",
                     name, worker["devices"], worker["port_index"], worker["port"], worker["dp_port_index"], worker["dp_port"],
                     worker["kv_port"], worker["kv_end"], 8 + index, worker["kv_anchor"], cwd)
            engine_urls[name] = f"http://{ip}:{worker['port']}/health"
            if worker["role"] == "prefill" and prefill_delay > 0:
                pending_prefills.append((name, command, env, cwd))
            else:
                await launch_child(name, command, children, env=env, cwd=cwd)

        prefill = [str(worker["port"]) for worker in workers if worker["role"] == "prefill"]
        decode = [str(worker["port"]) for worker in workers if worker["role"] == "decode"]
        proxy_command = [
            sys.executable, str(ENGINE_HOME / "proxy_fair.py"), "--host", "127.0.0.1",
            "--port", str(proxy_port), "--prefiller-hosts", *([ip] * len(prefill)),
            "--prefiller-ports", *prefill, "--decoder-hosts", *([ip] * len(decode)),
            "--decoder-ports", *decode, "--workers", "1",
        ]
        if os.environ.get("PD_PREFILL_COMPUTE_SLOTS", "1") == "1":
            proxy_command.append("--prefill-compute-slots")
        prepared = asyncio.Event()
        business_prepared = asyncio.Event()
        timeout = ClientTimeout(total=int(os.environ.get("PD_REQUEST_TIMEOUT", "1800")))
        async with ClientSession(timeout=timeout) as client:
            runner = web.AppRunner(create_ingress(client, proxy_url, engine_urls, prepared, business_prepared),
                                   access_log=None)
            await runner.setup()
            try:
                await web.TCPSite(runner, bind, port, reuse_address=True).start()
                LOG.info("Merlin PORT0 listening at %s:%s, forwarding to %s", bind, port, proxy_url)
                if pending_prefills:
                    LOG.info("Delaying prefill engine startup by %.1fs to give decode a head start", prefill_delay)
                    if not await wait_before_prefill(prefill_delay, stop, [(name, child) for name, child, _ in children]):
                        return
                    for name, command, env, cwd in pending_prefills:
                        if stop.is_set():
                            return
                        await launch_child(name, command, children, env=env, cwd=cwd)
                if os.environ.get("PD_QW_WARMUP", "1") == "1":
                    await asyncio.wait_for(prepare_qw(engine_urls, ip, model_name, prefill,
                                                     children, maintenance, stop),
                                           timeout=float(os.environ.get("PD_QW_READY_TIMEOUT", "3400")))
                if stop.is_set():
                    return
                if os.environ.get("PD_CPU_PIN", "1") == "1":
                    api_pids = [str(child.pid) for role in ("prefill", "decode")
                                for name, child, _ in children if name.startswith(role + "-")]
                    pin = await launch_child("cpu-affinity", [
                        sys.executable, str(ENGINE_HOME / "cpu_affinity.py"), "apply",
                        str(os.getpid()), *api_pids,
                    ], maintenance, cwd=str(ENGINE_HOME))
                    if await pin.wait():
                        LOG.warning("Team CPU binding failed; continuing startup; see cpu-affinity log")
                if stop.is_set():
                    return
                await launch_child("proxy", proxy_command, children)
                prepared.set()
                await prepare_business(proxy_url, engine_urls, model_name, children, stop, business_prepared)
                stopping = asyncio.create_task(stop.wait())
                watchers = {asyncio.create_task(child.wait()): (name, child.pid) for name, child, _ in children}
                completed, _ = await asyncio.wait([stopping, *watchers], return_when=asyncio.FIRST_COMPLETED)
                if stopping not in completed:
                    exits = ", ".join(f"{watchers[task][0]} pid={watchers[task][1]} exit_code={task.result()}"
                                      for task in completed)
                    raise RuntimeError(f"PD child exited before the service was stopped: {exits}; see its log above")
            finally:
                await runner.cleanup()
    finally:
        stop.set()
        await stop_children(children + maintenance)
        for watcher in watchers:
            watcher.cancel()
        if stopping is not None:
            stopping.cancel()
        with contextlib.suppress(asyncio.TimeoutError):
            await asyncio.wait_for(asyncio.gather(*(pump for _, _, pump in children + maintenance), return_exceptions=True), 3)
        if socket_dir is not None:
            socket_dir.cleanup()
        if engram_dir is not None:
            engram_dir.cleanup()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s [launcher] %(message)s")
    ports = platform_ports()
    LOG.info("Merlin injected %s ports: %s", len(ports), {f"PORT{i}": port for i, port in enumerate(ports)})
    if sys.argv[1:] == ["--check-ports"]:
        worker_launch_config(ports)
        LOG.info("Merlin port and socket preflight passed")
        sys.exit(0)
    model, port_arg = sys.argv[1:]
    if ports[0] != int(port_arg):
        raise ValueError("PD ingress must use Merlin PORT0")
    asyncio.run(main(model, ports))
