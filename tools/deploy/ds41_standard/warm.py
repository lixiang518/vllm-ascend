"""Compile A5 QW buckets on both PCP4 workers, then verify a fresh-cache pass."""

import json
import os
import sys
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from urllib.request import ProxyHandler, Request, build_opener

LENGTHS = (32, 96, 160, 224, 288, 352, 416, 1024, 12544)


def probe(host, model, port, length):
    payload = dict(model=model, prompt=[42] * length, cache_salt=uuid.uuid4().hex,
                   max_tokens=1, temperature=0, stream=False, add_special_tokens=False)
    if ":" in host and not host.startswith("["):
        host = f"[{host}]"
    request = Request(f"http://{host}:{port}/v1/completions", data=json.dumps(payload).encode(),
                      headers={"Content-Type": "application/json"})
    start = time.monotonic()
    with build_opener(ProxyHandler({})).open(request, timeout=360) as response:
        usage = json.load(response)["usage"]
    elapsed = time.monotonic() - start
    if usage["prompt_tokens"] != length or usage["completion_tokens"] != 1:
        raise RuntimeError(f"Unexpected warmup token counts on port {port}")
    print(f"QW port={port} tokens={length} seconds={elapsed:.4f}", flush=True)
    return elapsed


def warm(host, model, port):
    raw = os.environ.get("PD_QW_EXTRA_LENGTHS", "")
    extra = [part.strip() for part in raw.split(",")] if raw.strip() else []
    if any(not part.isascii() or not part.isdecimal() or int(part) < 1 for part in extra):
        raise ValueError("PD_QW_EXTRA_LENGTHS must be a comma-separated list of positive token counts")
    lengths = tuple(dict.fromkeys((*LENGTHS, *map(int, extra))))
    for length in lengths:
        probe(host, model, port, length)
    slowest = max(probe(host, model, port, length) for length in lengths)
    limit = float(os.environ.get("PD_QW_VERIFY_SECONDS", "5"))
    if limit <= 0 or slowest > limit:
        raise RuntimeError(f"Prefill port {port} still slow after warmup ({slowest:.3f}s; limit={limit}s)")


def main(host, model, first, second):
    if int(first) == int(second):
        raise ValueError("Two distinct prefill ports required")
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(warm, host, model, port) for port in (first, second)]
        for future in futures:
            future.result()
    print("QW_READY", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
