"""Upstream PD routing with automatic Bernard D discovery and 1P1D readiness."""
import asyncio
from contextlib import asynccontextmanager, suppress
import json
import logging
import os
import sys

import httpx
import uvicorn
from fastapi import Request
from fastapi.responses import JSONResponse

from discovery import DecodeDiscovery
from api_routes import NATIVE_GENERATION_PATHS, SPLIT_PATHS
from native_api import install_routes, install_scheduler

sys.path.insert(0, '/opt/glm53-src/examples/disaggregated_prefill_v1')
import load_balance_proxy_server_example as upstream

LOG = logging.getLogger('glm53.discovery')


async def check_engines(urls):
    async with httpx.AsyncClient(timeout=3, trust_env=False) as client:
        results = await asyncio.gather(*(client.get(url) for url in urls), return_exceptions=True)
    return [isinstance(r, httpx.Response) and r.status_code == 200 for r in results]


class DecodeManager:
    def __init__(self, source, runtime, prefill_urls):
        if len(prefill_urls) != 1:
            raise ValueError('GLM proxy requires exactly one local P health URL')
        self.source, self.runtime, self.prefill_urls = source, runtime, prefill_urls
        self.endpoint = None
        self.ready = False
        self.error = 'Waiting for D discovery and engine initialization'

    @property
    def urls(self):
        return [*self.prefill_urls, *([self.endpoint.url + '/health'] if self.endpoint else [])]

    async def refresh(self):
        previous_error = self.error
        try:
            candidate = await asyncio.to_thread(self.source.resolve)
            if candidate is None:
                self.ready = False
                self.error = 'No D pod registered for this PSM/env/role'
                return
            checks = await check_engines([*self.prefill_urls, candidate.url + '/health'])
            if not checks[-1]:
                self.ready = False
                self.error = 'D pod is registered but not healthy'
                return
            # Install a healthy replacement first, then drain old routes. Keep
            # their HTTP clients until the upstream scheduler drains requests.
            scheduler = self.runtime.scheduler
            scheduler.activate_waiting_instance(upstream.ServerRole.DECODE, candidate.host, candidate.port)
            old = [(s['host'], s['port']) for s in scheduler.get_snapshot()['decode_instances']
                   if (s['host'], s['port']) != (candidate.host, candidate.port)]
            scheduler.remove_instances(upstream.ServerRole.DECODE, old)
            scheduler.finalize_tainted_instances()
            await self.runtime.sync_clients()
            if candidate != self.endpoint:
                LOG.info('D endpoint ready: %s (previous=%s)', candidate.url, self.endpoint)
            self.endpoint = candidate
            self.ready = all(checks)
            self.error = '' if self.ready else 'Waiting for the local P engine'
        except Exception as exc:
            self.ready = False
            self.error = f'D discovery failed: {exc}'
        finally:
            if self.error and self.error != previous_error:
                LOG.warning('%s', self.error)

    async def run(self):
        while True:
            await self.refresh()
            await asyncio.sleep(5)


def install_direct_clients():
    # Upstream HTTP clients otherwise inherit http_proxy/https_proxy, which can
    # send a dynamically discovered internal D address to the external proxy.
    class DirectRuntime(upstream.WorkerRuntime):
        async def _sync_clients(self, role, targets):
            clients = self._clients[role]
            for key in [key for key in clients if key not in targets]:
                await clients.pop(key).aclose()
            for key, (host, port) in targets.items():
                if key not in clients:
                    clients[key] = httpx.AsyncClient(
                        timeout=None, trust_env=False, base_url=upstream.build_base_url(host, port),
                        limits=httpx.Limits(max_connections=100000, max_keepalive_connections=100000))
    upstream.WorkerRuntime = DirectRuntime


async def health(request: Request = None):
    manager = getattr(request.app.state, 'decode_manager', None) if request else None
    urls = manager.urls if manager else json.loads(os.environ['GLM_READY_URLS'])
    checks = await check_engines(urls)
    ready = len(checks) == 2 and all(checks) and (manager is None or manager.ready)
    body = {'status': 'ok' if ready else 'starting', 'engines_ready': ready}
    if manager:
        body.update(decode_endpoint=manager.endpoint.url if manager.endpoint else None, discovery_error=manager.error)
    return JSONResponse(body, status_code=200 if ready else 503)


def create_app():
    args = upstream.get_global_args()
    if args.workers != 1:
        raise ValueError('GLM D discovery requires exactly one proxy worker')
    # Never let upstream's localhost:8002 placeholder become a D route. Even
    # explicit peers are installed only after their /health succeeds.
    args.decoder_instances = []
    source = DecodeDiscovery(os.environ)
    install_scheduler(upstream)
    install_direct_clients()
    app = upstream.create_app()
    install_routes(app, upstream)
    original_lifespan = app.router.lifespan_context

    @asynccontextmanager
    async def lifespan(application):
        async with original_lifespan(application):
            manager = DecodeManager(source, upstream.get_runtime(), json.loads(os.environ['GLM_READY_URLS'])[:1])
            application.state.decode_manager = manager
            task = asyncio.create_task(manager.run())
            try:
                yield
            finally:
                task.cancel()
                with suppress(asyncio.CancelledError):
                    await task

    app.router.lifespan_context = lifespan
    app.add_api_route('/health', health, methods=['GET'])

    @app.middleware('http')
    async def require_decode(request, call_next):
        generation_paths = SPLIT_PATHS | NATIVE_GENERATION_PATHS | {'/v1/completions', '/v1/chat/completions'}
        if request.url.path in generation_paths and not app.state.decode_manager.ready:
            return JSONResponse({'error': {'message': 'GLM 1P1D engines are not ready', 'type': 'service_unavailable'}}, status_code=503)
        # Starlette replays a cached body as one frame. Prevent upstream's
        # disconnect watcher from consuming later chunks of large prompts.
        if request.url.path in ('/v1/chat/completions', '/v1/completions'):
            await request.body()
        return await call_next(request)

    return app


if __name__ == '__main__':
    args = upstream.parse_args()
    upstream.global_args = args
    upstream.setup_logging(args.log_level)
    uvicorn.run(create_app(), host=args.host, port=args.port, workers=1)
