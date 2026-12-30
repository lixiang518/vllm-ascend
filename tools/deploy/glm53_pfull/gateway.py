"""Forward a shared instance's D public endpoint to the P routing proxy."""
import argparse
import asyncio
from contextlib import asynccontextmanager
import os

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse
import httpx
from starlette.background import BackgroundTask
import uvicorn

from pairing import PairDiscovery

HOP_HEADERS = {'connection', 'keep-alive', 'proxy-authenticate', 'proxy-authorization',
               'te', 'trailer', 'transfer-encoding', 'upgrade', 'host'}


def forwarded_headers(headers):
    blocked = HOP_HEADERS | {name.strip().lower() for name in headers.get('connection', '').split(',')}
    return {name: value for name, value in headers.items() if name.lower() not in blocked}


def create_app(env=None, lookup=None, transport=None):
    env = dict(os.environ if env is None else env)
    source = PairDiscovery(env, lookup)
    engine_url = env['GLM_D_ENGINE_URL'].rstrip('/')

    @asynccontextmanager
    async def lifespan(app):
        async with httpx.AsyncClient(trust_env=False, transport=transport,
                                     timeout=httpx.Timeout(None, connect=5, pool=5)) as client:
            app.state.client = client
            yield

    app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)

    @app.api_route('/health', methods=['GET', 'HEAD'])
    async def health():
        try:
            peer = await asyncio.to_thread(source.peer, 'decode')
            if peer is None:
                raise ValueError('Waiting for both GLM pods in the common group')
            results = await asyncio.gather(app.state.client.get(engine_url + '/health', timeout=3),
                                           app.state.client.get(peer.url + '/health', timeout=3), return_exceptions=True)
            ready = all(isinstance(result, httpx.Response) and result.status_code == 200 for result in results)
            return JSONResponse({'status': 'ok' if ready else 'starting', 'engines_ready': ready,
                                 'role': 'decode', 'prefill_endpoint': peer.url}, status_code=200 if ready else 503)
        except Exception as error:
            return JSONResponse({'status': 'starting', 'engines_ready': False, 'error': str(error)}, status_code=503)

    @app.api_route('/{path:path}', methods=['GET', 'HEAD', 'POST', 'PUT', 'DELETE', 'PATCH', 'OPTIONS'])
    async def forward(request: Request, path: str):
        try:
            peer = await asyncio.to_thread(source.peer, 'decode')
            if peer is None:
                raise ValueError('Waiting for the GLM prefill proxy')
        except Exception as error:
            return JSONResponse({'error': {'message': str(error), 'type': 'service_unavailable'}}, status_code=503)
        url = httpx.URL(peer.url).copy_with(path=request.url.path, query=request.url.query.encode())
        try:
            outgoing = app.state.client.build_request(request.method, url, headers=forwarded_headers(request.headers),
                                                      content=await request.body())
            response = await app.state.client.send(outgoing, stream=True)
        except httpx.HTTPError as error:
            return JSONResponse({'error': {'message': str(error), 'type': 'upstream_unavailable'}}, status_code=502)

        async def chunks():
            try:
                async for chunk in response.aiter_raw():
                    yield chunk
            finally:
                await response.aclose()

        return StreamingResponse(chunks(), status_code=response.status_code, headers=forwarded_headers(response.headers),
                                 background=BackgroundTask(response.aclose))

    return app


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--host', default='0.0.0.0')
    parser.add_argument('--port', type=int, required=True)
    args = parser.parse_args()
    uvicorn.run(create_app(), host=args.host, port=args.port, workers=1)
