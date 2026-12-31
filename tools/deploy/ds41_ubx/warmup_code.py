"""Send three successful inference requests before opening the Merlin ingress."""

import asyncio
import os
import sys
import time
import uuid

from aiohttp import ClientError, ClientSession, ClientTimeout


WARMUP_ROUNDS = 3


def positive_env(name, default):
    value = int(os.environ.get(name, default))
    if value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


async def ready(client, url):
    try:
        async with client.get(url, timeout=ClientTimeout(total=3)) as response:
            return response.status == 200
    except (ClientError, TimeoutError):
        return False


async def wait_for_workers(client, urls, timeout):
    print(f"Waiting up to {timeout}s for {len(urls)} PD health endpoints")
    async with asyncio.timeout(timeout):
        while not all(await asyncio.gather(*(ready(client, url) for url in urls))):
            await asyncio.sleep(5)


async def warmup_round(client, url, model, timeout):
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": "Reply with the result of 2026 minus 1997."}],
        "chat_template_kwargs": {"enable_thinking": False},
        "max_tokens": 16,
        "temperature": 0,
        "stream": False,
        "cache_salt": f"startup-warmup-{uuid.uuid4().hex}",
    }
    async with client.post(url, json=payload, timeout=ClientTimeout(total=timeout)) as response:
        response.raise_for_status()
        result = await response.json()
    choices = result.get("choices") or []
    if not choices or not choices[0].get("finish_reason"):
        raise RuntimeError("Warmup response did not include a completed choice")
    content = (choices[0].get("message") or {}).get("content")
    if not isinstance(content, str) or not content.strip():
        raise RuntimeError("Warmup response did not include generated text")


async def main(proxy, model, urls):
    worker_timeout = positive_env("PD_WARMUP_READY_TIMEOUT_SECONDS", 3600)
    request_timeout = positive_env("PD_WARMUP_REQUEST_TIMEOUT_SECONDS", 300)
    async with ClientSession() as client:
        await wait_for_workers(client, urls, worker_timeout)
        for number in range(1, WARMUP_ROUNDS + 1):
            print(f"Warmup round {number}/{WARMUP_ROUNDS}: sending a non-streaming request (timeout {request_timeout}s)")
            started = time.monotonic()
            await warmup_round(client, proxy + "/v1/chat/completions", model, request_timeout)
            print(f"Warmup round {number}/{WARMUP_ROUNDS} succeeded: total={time.monotonic() - started:.3f}s")


if __name__ == "__main__":
    proxy, model, *urls = sys.argv[1:]
    asyncio.run(main(proxy, model, urls))
