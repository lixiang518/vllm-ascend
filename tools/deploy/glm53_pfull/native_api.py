"""Native GLM APIs with P/D handoff and drain-safe HTTP lifetimes."""
import asyncio
import copy
import hmac
import json
import logging
import os
import uuid

import anyio
import httpx
from fastapi import Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from starlette.requests import ClientDisconnect

from api_routes import (DOC_PATHS, DOC_ROUTES, NATIVE_GENERATION_PATHS, NATIVE_ROUTES,
                        OPERATOR_ROUTES, OPTIONAL_PATHS, REQUEST_HEADERS,
                        RESPONSE_HEADERS, SPLIT_PATHS, TOKENIZATION_PATHS, selected_headers)

LOG = logging.getLogger('glm53.api')


def api_error(status, message):
    return JSONResponse({'error': {'message': message, 'code': status}}, status_code=status)


def build_prefill_request(path, body):
    payload = copy.deepcopy(body)
    payload['stream'] = False
    payload.pop('stream_options', None)
    payload['kv_transfer_params'] = {
        'do_remote_decode': True, 'do_remote_prefill': False,
        'remote_engine_id': None, 'remote_block_ids': None,
        'remote_host': None, 'remote_port': None,
    }
    if path == '/v1/responses':
        payload.update(max_output_tokens=1, store=False, ignore_eos=True, stop=[], stop_token_ids=[])
    else:
        payload['max_tokens'] = 1
        # Only the P copy changes; D retains the client's legal max/min pair.
        payload['min_tokens'] = 1
    return payload


def needs_local_generation(body):
    tools = body.get('tools')
    server_tools = isinstance(tools, list) and any(
        isinstance(tool, dict) and tool.get('type') != 'function' for tool in tools)
    return bool(body.get('previous_response_id') or body.get('background')
                or body.get('conversation') or server_tools)


async def until_disconnect(request, operation):
    # Consume the body before listening, so the watcher cannot steal payload
    # frames from the handler. After headers, DrainingResponse owns cleanup.
    try:
        await request.body()
    except ClientDisconnect:
        return Response(status_code=499)

    async def watch():
        while (await request.receive())['type'] != 'http.disconnect':
            pass

    handler = asyncio.create_task(operation(request))
    watcher = asyncio.create_task(watch())
    handed_off = False
    try:
        done, _ = await asyncio.wait((handler, watcher), return_when=asyncio.FIRST_COMPLETED)
        if handler in done:
            result = handler.result()
            handed_off = True
            return result
        return Response(status_code=499)
    finally:
        for task in (handler, watcher):
            if not task.done():
                task.cancel()
        with anyio.CancelScope(shield=True):
            await asyncio.gather(handler, watcher, return_exceptions=True)
            # Cancellation can race with a completed handler that has already
            # reserved the decoder and opened a stream, but not sent headers.
            if not handed_off and not handler.cancelled() and handler.exception() is None:
                result = handler.result()
                if isinstance(result, DrainingResponse):
                    await result.close()


class DrainingResponse(StreamingResponse):
    """Release even if ASGI disconnects before consuming the first chunk."""
    def __init__(self, *args, close, **kwargs):
        super().__init__(*args, **kwargs)
        self.close = close

    async def __call__(self, scope, receive, send):
        try:
            await super().__call__(scope, receive, send)
        finally:
            await self.close()


def install_scheduler(upstream):
    class DrainingScheduler(upstream.SharedProxyScheduler):
        def begin_native_request(self, role, load, target=None, single=False):
            # Selection, load reservation and global count must be atomic with
            # remove_instances(), including requests that never go through P.
            with self._lock:
                pool = self._pool(role)
                available = pool.servers.keys() - pool.tainted
                if not available or (single and len(available) != 1):
                    raise RuntimeError('No unique available model worker' if single else 'No available model worker')
                if target is not None:
                    if target not in available:
                        raise RuntimeError('Selected worker is draining or unavailable')
                    entry = pool.servers[target]
                    entry.active_tokens += load
                    self._push_heap(role, target)
                    worker = {'key': target, 'host': entry.host, 'port': entry.port}
                else:
                    worker = self._pick_server(role, load, active_tokens=True)
                self.request_num += 1
                return worker

        def finish_native_request(self, role, key, load):
            with self._lock:
                self._release_load(role, key, load, active_tokens=True)
                self.request_num = max(0, self.request_num - 1)

        def begin_split_request(self, prefill_load, decode_load, single=False):
            with self._lock:
                p = self._pool(upstream.ServerRole.PREFILL)
                d = self._pool(upstream.ServerRole.DECODE)
                available_d = d.servers.keys() - d.tainted
                if not (p.servers.keys() - p.tainted) or not available_d or (single and len(available_d) != 1):
                    raise RuntimeError('No available P/D pair')
                producer = self._pick_server(upstream.ServerRole.PREFILL, prefill_load, kv_cache=True)
                decoder = self._pick_server(upstream.ServerRole.DECODE, decode_load, active_tokens=True)
                self.request_num += 1
                return producer, decoder

    upstream.SharedProxyScheduler = DrainingScheduler


class NativeAPI:
    def __init__(self, upstream):
        self.upstream = upstream

    async def forward(self, request, body, split=False):
        u = self.upstream
        runtime = u.get_runtime()
        path = request.url.path
        headers = selected_headers(request.headers, REQUEST_HEADERS)
        request_id = request.headers.get('X-Request-Id') or uuid.uuid4().hex
        headers['X-Request-Id'] = request_id
        if api_key := os.environ.get('OPENAI_API_KEY'):
            headers['Authorization'] = f'Bearer {api_key}'
        timeout = httpx.Timeout(float(os.environ.get('PD_REQUEST_TIMEOUT', '1800')), connect=5)
        load = u.calculate_decode_score(len(await request.body()))
        p_load = u.calculate_prefill_score(len(await request.body()))
        role = u.ServerRole.PREFILL if path in TOKENIZATION_PATHS else u.ServerRole.DECODE
        producer = worker = response = None
        closed = transferred = False

        async def close():
            nonlocal closed
            if closed:
                return
            closed = True
            with anyio.CancelScope(shield=True):
                try:
                    if response is not None:
                        await response.aclose()
                finally:
                    if worker is not None:
                        if split:
                            await runtime.schedule('finish_request', producer['key'], p_load,
                                                   worker['key'], load, True)
                        else:
                            await runtime.schedule('finish_native_request', role, worker['key'], load)

        async def send(client, worker, payload):
            # Absolute URLs avoid /v1/v1 and also support /metrics and /tokenize.
            url = httpx.URL(u.build_server_url(worker['host'], worker['port'])
                            + request.scope['raw_path'].decode('ascii'), query=request.scope['query_string'])
            kwargs = {'json': payload} if isinstance(payload, dict) else {'content': payload}
            outgoing = client.build_request(request.method, url, headers=headers, timeout=timeout, **kwargs)
            return await client.send(outgoing, stream=True)

        try:
            single = path == '/v1/responses' or path.startswith('/v1/responses/')
            target = None
            if (request.method, path) in OPERATOR_ROUTES:
                configured = os.environ.get('PD_ADMIN_API_KEY')
                provided = request.headers.get('X-PD-Admin-Key', '')
                if not configured or not hmac.compare_digest(configured.encode(), provided.encode()):
                    return api_error(403, 'This PD operator endpoint requires a configured admin key')
                snapshot = await runtime.schedule('get_snapshot')
                aliases = {f'{r.value}-{i}': (r, w) for r in u.ServerRole
                           for i, w in enumerate(snapshot[f'{r.value}_instances'])}
                chosen = aliases.get(request.headers.get('X-PD-Worker'))
                if chosen is None:
                    return api_error(400, 'Select a worker with X-PD-Worker: ' + ', '.join(aliases))
                role, chosen_worker = chosen
                target = u.server_key(chosen_worker['host'], chosen_worker['port'])
            if split:
                producer, worker = await runtime.schedule('begin_split_request', p_load, load, single=single)
                p_client = await runtime.get_client(u.ServerRole.PREFILL, producer['key'])
                response = await send(p_client, producer, build_prefill_request(path, body))
                p_bytes = await response.aread()
                if response.status_code >= 400:
                    return Response(p_bytes, status_code=response.status_code,
                                    headers=selected_headers(response.headers, RESPONSE_HEADERS))
                try:
                    p_body = json.loads(p_bytes)
                except ValueError:
                    p_body = None
                kv = p_body.get('kv_transfer_params') if isinstance(p_body, dict) else None
                if isinstance(kv, dict) and kv.get('remote_engine_id') and kv.get('remote_block_ids'):
                    body = copy.deepcopy(body)
                    body['kv_transfer_params'] = dict(kv, do_remote_prefill=True, do_remote_decode=False)
                    LOG.info('PD_KV_HANDOFF path=%s request_id=%s', path, request_id)
                else:
                    # MR 164 semantics: successful P without KV -> D recompute.
                    LOG.info('%s_LOCAL_FALLBACK request_id=%s', 'RESPONSES' if single else 'MESSAGES', request_id)
                await response.aclose()
                response = None
            else:
                worker = await runtime.schedule('begin_native_request', role, load, target, single)
            client = await runtime.get_client(role, worker['key'])
            response = await send(client, worker, body)
            response_headers = selected_headers(response.headers, RESPONSE_HEADERS)
            if response.status_code >= 400:
                error_body = await response.aread()
                if response.status_code == 404 and path in OPTIONAL_PATHS:
                    try:
                        missing = json.loads(error_body) == {'detail': 'Not Found'}
                    except ValueError:
                        missing = False
                    if missing:
                        return api_error(501, f'The running model engine does not implement {path}')
                return Response(error_body, status_code=response.status_code, headers=response_headers)

            async def chunks():
                try:
                    async for chunk in response.aiter_bytes():
                        yield chunk
                finally:
                    await close()

            result = DrainingResponse(chunks(), status_code=response.status_code,
                                      headers=response_headers, close=close)
            transferred = True
            return result
        except httpx.TimeoutException:
            return api_error(504, 'Timed out waiting for the model engine')
        except httpx.RequestError:
            return api_error(502, 'Could not connect to the model engine')
        except (KeyError, RuntimeError):
            return api_error(503, 'The selected model worker is unavailable')
        finally:
            if not transferred:
                await close()

    async def split(self, request: Request):
        return await until_disconnect(request, self._split)

    async def _split(self, request):
        try:
            body = await request.json()
        except ValueError:
            return api_error(400, 'Expected a JSON request body')
        if not isinstance(body, dict):
            return api_error(400, 'Expected a JSON object')
        if 'kv_transfer_params' in body:
            return api_error(400, 'kv_transfer_params is reserved for the PD proxy')
        split = request.url.path != '/v1/responses' or not needs_local_generation(body)
        return await self.forward(request, body, split=split)

    async def native(self, request: Request):
        return await until_disconnect(request, self._native)

    async def _native(self, request):
        body = await request.body()
        if request.url.path in NATIVE_GENERATION_PATHS and body:
            try:
                parsed = json.loads(body)
            except ValueError:
                parsed = None
            if isinstance(parsed, dict) and 'kv_transfer_params' in parsed:
                return api_error(400, 'kv_transfer_params is reserved for the PD proxy')
        return await self.forward(request, body)


def install_routes(app, upstream):
    api = NativeAPI(upstream)
    # Forward engine docs, rather than exposing only the proxy's small schema.
    app.router.routes = [route for route in app.router.routes if getattr(route, 'path', None) not in DOC_PATHS]
    # Static /responses/render must precede /responses/{response_id}.
    for method, path in sorted(NATIVE_ROUTES, key=lambda route: '{' in route[1]) + list(OPERATOR_ROUTES + DOC_ROUTES):
        app.add_api_route(path, api.native, methods=[method], include_in_schema=False)
    for path in sorted(SPLIT_PATHS):
        app.add_api_route(path, api.split, methods=['POST'], include_in_schema=False)
