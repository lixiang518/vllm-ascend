"""Shared worker setup and Merlin ingress for the Ascend P/D launchers."""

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
import socket
import struct
import sys

from aiohttp import ClientError, ClientSession, ClientTimeout, web

from pd_routes import FORWARDED_ROUTES, OPERATOR_HEADERS, REQUEST_HEADERS, RESPONSE_HEADERS, selected_headers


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


def plan_ports(workers, args_by_role, ports, ip, bind):
    unavailable = set(ports)
    spare_indexes = iter(range(APPLICATION_PORTS, len(ports)))
    with contextlib.ExitStack() as held:
        hold_port(held, bind, ports[0])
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


def worker_launch_config(ports, worker_options):
    workers = read_worker_config()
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


def read_worker_options(role):
    key = "PD_PREFILL_ARGS" if role == "prefill" else "PD_DECODE_ARGS"
    args = json.loads(os.environ[key])
    if not isinstance(args, list) or not all(isinstance(arg, str) for arg in args):
        raise ValueError(f"{key} must contain a JSON array of argument strings")
    managed_flags = {"--host", "--port", "--data-parallel-address", "--data-parallel-rpc-port", "--kv-transfer-config"}
    flags = {arg.partition("=")[0] for arg in args}
    overrides = managed_flags.intersection(flags)
    if overrides:
        raise ValueError(f"{key} cannot override the launcher-managed flags: {', '.join(sorted(overrides))}")

    return args


def worker_command(worker, args, model_path, model_name, ip, connector_options, connector_module=None):
    transfer = {
        "kv_connector": os.environ.get("PD_KV_CONNECTOR", "MooncakeConnectorV2"),
        "kv_role": "kv_producer" if worker["role"] == "prefill" else "kv_consumer",
        "kv_port": worker["kv_port"],
    }
    if connector_options:
        transfer["kv_connector_extra_config"] = connector_options
    if connector_module:
        transfer["kv_connector_module_path"] = connector_module
        transfer["kv_load_failure_policy"] = "fail"
    return [
        sys.executable, "-m", "vllm.entrypoints.cli.main", "serve", model_path,
        "--served-model-name", model_name, "--host", ip, "--port", str(worker["port"]),
        "--data-parallel-address", ip, "--data-parallel-rpc-port", str(worker["dp_port"]),
        "--kv-transfer-config", json.dumps(transfer), *args,
    ]


def worker_environment(worker, ip, interface, engine_home):
    env = os.environ.copy()
    runtime = Path(os.environ.get("PD_RUNTIME_DIR", "/opt/tiger/otto_runtime/pd")) / str(worker["port"])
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
        "VLLM_HOST_IP": ip,
        "HCCL_IF_IP": ip,
        "HCCL_SOCKET_IFNAME": interface,
        "GLOO_SOCKET_IFNAME": interface,
        "TP_SOCKET_IFNAME": interface,
        "PYTHONPATH": os.pathsep.join(filter(None, (str(engine_home), env.get("PYTHONPATH")))),
    })
    return env, runtime


async def reachable(client, url):
    try:
        async with client.get(url, timeout=ClientTimeout(total=3)) as response:
            return response.status == 200
    except (ClientError, OSError, asyncio.TimeoutError):
        return False


def create_ingress(client, proxy_url, engine_urls, readiness=None):
    app = web.Application()
    upstreams = dict(engine_urls, proxy=proxy_url + "/healthcheck")
    readiness = readiness or {}
    previous = None

    async def health(_request):
        nonlocal previous
        results = await asyncio.gather(
            *(reachable(client, url) for url in upstreams.values()),
        )
        checks = dict(zip(upstreams, results))
        checks.update({name: event.is_set() for name, event in readiness.items()})
        if checks != previous:
            LOG.info("Readiness: %s", checks)
            previous = checks
        ready = all(checks.values())
        return web.json_response({"ready": ready, "checks": checks}, status=200 if ready else 503)

    async def inference(request):
        if any(not event.is_set() for event in readiness.values()):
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


async def launch_child(name, command, children, *, start_new_session=False, **kwargs):
    process = await asyncio.create_subprocess_exec(
        *command, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT, limit=1024 * 1024, start_new_session=start_new_session, **kwargs
    )
    children.append((name, process, asyncio.create_task(forward_output(name, process))))
    LOG.info("Started %s with pid=%s", name, process.pid)
    return process


def configure_proxy_environment(ip):
    no_proxy = ",".join(filter(None, ("localhost,127.0.0.1,::1", ip, os.environ.get("NO_PROXY"))))
    os.environ.update(NO_PROXY=no_proxy, no_proxy=no_proxy, PYTHONUNBUFFERED="1")


def proxy_command(engine_home, proxy_port, ip, prefill, decode):
    return [
        sys.executable, str(engine_home / "proxy_fair.py"), "--host", "127.0.0.1",
        "--port", str(proxy_port), "--prefiller-hosts", *([ip] * len(prefill)),
        "--prefiller-ports", *prefill, "--decoder-hosts", *([ip] * len(decode)),
        "--decoder-ports", *decode,
    ]


async def launch_workers(workers, args_by_role, model_path, model_name, ip, interface, children, *,
                         connector_options, connector_module, worker_env, spawn, socket_env, roce_settings):
    engine_urls = {}
    prefill, decode = [], []
    for index, worker in enumerate(workers):
        role = worker["role"]
        name = f"{role}-{index}"
        command = worker_command(
            worker, args_by_role[role], model_path, model_name, ip, connector_options, connector_module,
        )
        env, cwd = worker_env(worker, ip, interface)
        env.update(socket_env)
        if roce_settings:
            env.pop("ASCEND_GLOBAL_RESOURCE_CONFIG", None)
            env.update(roce_settings)
        LOG.info("%s cards=%s HTTP PORT%d=%s DP RPC PORT%d=%s KV=%s-%s (PORT%d anchor=%s) cwd=%s",
                 name, worker["devices"], worker["port_index"], worker["port"], worker["dp_port_index"], worker["dp_port"],
                 worker["kv_port"], worker["kv_end"], 8 + index, worker["kv_anchor"], cwd)
        engine_urls[name] = f"http://{ip}:{worker['port']}/health"
        (prefill if role == "prefill" else decode).append(str(worker["port"]))
        await spawn(name, command, children, env=env, cwd=cwd)
    return engine_urls, prefill, decode


async def wait_for_service_exit(stopping, watchers):
    completed, _ = await asyncio.wait([stopping, *watchers], return_when=asyncio.FIRST_COMPLETED)
    if stopping not in completed:
        exits = ", ".join(f"{watchers[task][0]} pid={watchers[task][1]} exit_code={task.result()}"
                          for task in completed)
        raise RuntimeError(f"PD child exited before the service was stopped: {exits}; see its log above")
