"""Start the shared observability hook with the PD inference and cache sources."""

import asyncio
import hashlib
import json
import logging
import os
from pathlib import Path
import re
import sys
import tempfile

from aiohttp import ClientError, ClientTimeout, web

LOG = logging.getLogger("merlin-pd")


def read_adapter_snapshots(paths):
    snapshots = [json.loads(path.read_bytes()) for path in paths]
    if len({row["domain"] for row in snapshots}) != 1:
        raise ValueError("Prefill adapters have different cache domains")
    first = snapshots[0]
    combined = {
        "schema_version": first["schema_version"], "domain": first["domain"],
        "instance_id": "+".join(row["instance_id"] for row in snapshots),
        "accepting": all(row["accepting"] for row in snapshots),
    }
    for name in ("pending_admitted_tasks", "completed_not_drained", "read_budget_bytes_in_use",
                 "write_budget_bytes_in_use", "read_queue_depth", "write_queue_depth"):
        combined[name] = sum(row.get(name, 0) for row in snapshots)
    counters = {}
    for row in snapshots:
        for key, value in row["counters"].items():
            previous = counters.get(key, 0)
            counters[key] = max(previous, value) if key.endswith("_max") else previous + value
    combined["counters"] = counters
    return combined


def combine_prometheus(bodies):
    from prometheus_client import generate_latest
    from prometheus_client.core import Metric
    from prometheus_client.parser import text_string_to_metric_families

    families = {}
    for index, body in enumerate(bodies):
        for source in text_string_to_metric_families(body):
            if not source.name.startswith("lmcache_mp_"):
                continue
            metric = families.setdefault(source.name, Metric(source.name, source.documentation, source.type))
            if source.type != metric.type:
                raise ValueError(f"LMCache /metrics type mismatch for {source.name}")
            for sample in source.samples:
                metric.add_sample(sample.name, {**sample.labels, "pd_prefill": str(index)}, sample.value)

    class Registry:
        def collect(self):
            return families.values()

    return generate_latest(Registry())


async def create_cache_exporter(client, caches, state):
    outputs = [directory / "adapter-metrics.json" for _, directory, *_ in caches]
    snapshot = state / "adapter-metrics.json"

    async def get_metrics(_request):
        async def fetch(port):
            async with client.get(f"http://127.0.0.1:{port}/metrics", timeout=ClientTimeout(total=1)) as response:
                response.raise_for_status()
                return await response.text()

        try:
            bodies = await asyncio.gather(*(fetch(port) for port, *_ in caches))
            metrics = combine_prometheus(bodies)
        except (ClientError, TimeoutError, ValueError) as error:
            raise web.HTTPServiceUnavailable(text="Prefill LMCache metrics are unavailable") from error
        try:
            adapter = read_adapter_snapshots(outputs)
            temporary = snapshot.with_suffix(".tmp")
            temporary.write_text(json.dumps(adapter))
            temporary.replace(snapshot)
        except (OSError, ValueError, KeyError, TypeError):
            # A missing snapshot must not look like a zero/reset counter to the relay.
            pass
        return web.Response(body=metrics, content_type="text/plain")

    app = web.Application()
    app.router.add_get("/metrics", get_metrics)
    runner = web.AppRunner(app, access_log=None)
    await runner.setup()
    try:
        await web.TCPSite(runner, "127.0.0.1", 0).start()
    except BaseException:
        await runner.cleanup()
        raise
    return runner, runner.addresses[0][1], snapshot


async def start(client, engine_port, caches, env):
    path = env.get("USE_BACK_DOOR", "")
    if not path or not env.get("VLLM_METRICS_GLOBAL_PREFIX"):
        return None
    sha256 = env.get("USE_BACK_DOOR_SHA256", "")
    if not (path.startswith("hdfs://") and path.endswith(".sh") and re.fullmatch(r"[0-9a-f]{64}", sha256)):
        LOG.warning("[metrics-relay] set an HDFS startup hook and its reviewed SHA-256")
        return None
    directory = tempfile.TemporaryDirectory(prefix="pd-metrics-")
    runner = None
    try:
        state = Path(directory.name)
        hook = state / "metrics-hook.sh"
        with hook.open("wb") as output:
            download = await asyncio.create_subprocess_exec(
                "timeout", "30s", env.get("HDFS_BIN", "/opt/tiger/yarn_deploy/hadoop/bin/hdfs"),
                "dfs", "-cat", path, stdout=output,
            )
            if await download.wait() != 0:
                raise RuntimeError("cannot fetch the shared metrics hook")
        if hashlib.sha256(hook.read_bytes()).hexdigest() != sha256:
            raise RuntimeError("shared metrics hook changed since it was reviewed")
        relay_env = {
            **env,
            "VLLM_METRICS_ENGINE_PORT": str(engine_port),
            "VLLM_METRICS_OWNER_PID": str(os.getpid()),
            "VLLM_METRICS_PYTHON": sys.executable,
        }
        relay_env.pop("BASH_ENV", None)
        if caches:
            runner, port, snapshot = await create_cache_exporter(client, caches, state)
            relay_env.update(VLLM_METRICS_CACHE_PORT=str(port), VLLM_METRICS_ADAPTER_FILE=str(snapshot))
        relay = await asyncio.create_subprocess_exec("timeout", "20s", "bash", str(hook), env=relay_env)
        if await relay.wait() != 0:
            raise RuntimeError("shared metrics hook failed its preflight")
        LOG.info("[metrics-relay] started for engine port %s and %s Prefill cache sources", engine_port, len(caches))
        return runner, directory
    except (OSError, RuntimeError, ValueError, asyncio.CancelledError) as error:
        if runner is not None:
            await runner.cleanup()
        directory.cleanup()
        if isinstance(error, asyncio.CancelledError):
            raise
        LOG.warning("[metrics-relay] skipped: %s", error)
        return None


async def stop(job):
    job.cancel()
    try:
        state = await job
    except asyncio.CancelledError:
        return
    if state is not None:
        runner, directory = state
        if runner is not None:
            await runner.cleanup()
        directory.cleanup()
