"""Run one baked business case through the local PD proxy before readiness."""

import asyncio
import json
import logging
import os
from pathlib import Path
import time
import uuid

from aiohttp import ClientError, ClientSession, ClientTimeout


LOG = logging.getLogger("merlin-pd-business")
CASE_PATH = Path(__file__).with_name("business_warmup_case0.json")
FINISH_REASONS = {"stop", "length", "tool_calls", "function_call"}


def load_case():
    case = json.loads(CASE_PATH.read_text(encoding="utf-8"))
    if (not isinstance(case, dict) or set(case) != {"messages", "tools"}
            or not isinstance(case["messages"], list) or not case["messages"]
            or not isinstance(case["tools"], list)):
        raise ValueError("Invalid baked business warmup case")
    return case


async def wait_healthy(client, urls, ensure_running):
    async def healthy(url):
        try:
            async with client.get(url, timeout=ClientTimeout(total=3), allow_redirects=False) as reply:
                return reply.status == 200
        except (ClientError, OSError, asyncio.TimeoutError):
            return False

    while True:
        ensure_running()
        if all(await asyncio.gather(*(healthy(url) for url in urls))):
            ensure_running()
            return
        await asyncio.sleep(1)


async def send_once(client, proxy_url, payload, timeout):
    started = time.monotonic()
    first_token = None
    finished = False
    done = False
    usage = None
    event_lines = []
    LOG.info("Sending baked business case0 once: messages=%d tools=%d model=%s",
             len(payload["messages"]), len(payload["tools"]), payload["model"])
    # No redirect or retry: even a failed startup submits only one business POST.
    async with client.post(proxy_url + "/v1/chat/completions", json=payload,
                           timeout=ClientTimeout(total=timeout), allow_redirects=False) as reply:
        if reply.status != 200:
            raise RuntimeError(f"Business warmup failed: HTTP {reply.status}")
        if reply.headers.get("Content-Type", "").split(";", 1)[0].strip() != "text/event-stream":
            raise RuntimeError("Business warmup did not return an SSE stream")
        async for raw in reply.content:
            line = raw.decode("utf-8").rstrip("\r\n")
            if line.startswith("data:"):
                event_lines.append(line[5:].lstrip(" "))
            elif not line and event_lines:
                data = "\n".join(event_lines)
                event_lines.clear()
                if data == "[DONE]":
                    done = True
                    break
                chunk = json.loads(data)
                if not isinstance(chunk, dict) or chunk.get("error"):
                    raise RuntimeError("Business warmup returned a stream error")
                choices = chunk.get("choices") or []
                if not isinstance(choices, list) or any(not isinstance(c, dict) for c in choices):
                    raise RuntimeError("Business warmup returned invalid choices")
                for choice in choices:
                    delta = choice.get("delta") or {}
                    if not isinstance(delta, dict):
                        raise RuntimeError("Business warmup returned an invalid delta")
                    if first_token is None and any(delta.get(k) for k in
                            ("content", "reasoning_content", "reasoning", "tool_calls", "function_call")):
                        first_token = time.monotonic() - started
                        LOG.info("Business warmup first token: TTFT=%.3fs", first_token)
                    reason = choice.get("finish_reason")
                    if reason is not None:
                        if reason not in FINISH_REASONS:
                            raise RuntimeError("Business warmup returned an unsuccessful finish reason")
                        finished = True
                if isinstance(chunk.get("usage"), dict):
                    usage = {k: chunk["usage"][k] for k in
                             ("prompt_tokens", "completion_tokens", "total_tokens") if k in chunk["usage"]}
    if not done or not finished:
        raise RuntimeError("Business warmup stream incomplete: expected finish_reason and [DONE]")
    result = {"ttft_seconds": first_token, "elapsed_seconds": time.monotonic() - started, "usage": usage}
    LOG.info("Business warmup complete: elapsed=%.3fs TTFT=%s usage=%s",
             result["elapsed_seconds"], first_token, usage)
    return result


async def warm_business_once(proxy_url, engine_urls, model_name, ensure_running):
    if not engine_urls:
        raise ValueError("Business warmup requires native engine health endpoints")
    payload = dict(load_case(), model=model_name, stream=True,
                   stream_options={"include_usage": True}, thinking=True,
                   cache_salt="startup-business-" + uuid.uuid4().hex)
    ready_timeout = float(os.environ.get("PD_BUSINESS_READY_TIMEOUT", "3600"))
    request_timeout = float(os.environ.get("PD_BUSINESS_REQUEST_TIMEOUT",
                                          os.environ.get("PD_REQUEST_TIMEOUT", "1800")))
    async with ClientSession(trust_env=False) as client:
        LOG.info("Business warmup waiting for native engines and local proxy")
        await asyncio.wait_for(wait_healthy(client, [*engine_urls.values(), proxy_url + "/healthcheck"],
                                           ensure_running), timeout=ready_timeout)
        ensure_running()
        request = asyncio.create_task(send_once(client, proxy_url, payload, request_timeout))
        try:
            while not request.done():
                ensure_running()
                await asyncio.wait({request}, timeout=0.2)
            ensure_running()
            return await request
        finally:
            request.cancel()
            await asyncio.gather(request, return_exceptions=True)
