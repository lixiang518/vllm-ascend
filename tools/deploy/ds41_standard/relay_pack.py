"""Pack validated KV ranges on the NPU before one contiguous host copy.

Adapted from vllm-ascend A5 example 03a3653 (Apache-2.0).
"""

import queue

import numpy as np
import torch
import torch_npu  # noqa: F401
import triton
import triton.language as tl


@triton.jit
def _pack_kv(records, BLOCK: tl.constexpr):
    r = tl.program_id(0) * 3
    x = tl.load(records + r).to(tl.pointer_type(tl.uint8))
    y = tl.load(records + r + 1).to(tl.pointer_type(tl.uint8))
    length = tl.load(records + r + 2).to(tl.int32)
    idx = tl.arange(0, BLOCK)
    for start in range(0, length, BLOCK):
        j = start + idx
        val = tl.load(x + j, mask=j < length, other=0)
        tl.store(y + j, val, mask=j < length)


class Packer:
    def __init__(self, device, size, slots=2):
        self.pool = queue.Queue(slots)
        self.size = size
        for _ in range(slots):
            stream = torch.npu.Stream(device=device)
            with torch.npu.stream(stream):
                block = torch.empty(size, dtype=torch.uint8, device=f"npu:{device}")
            self.pool.put((stream, block))

    def copy(self, base, spans, copier):
        stream, block = self.pool.get(timeout=20)
        try:
            with torch.npu.stream(stream):
                a = np.asarray(spans, dtype=np.int64)
                ends = a[:, 1].cumsum()
                size = int(ends[-1])
                if not 0 < size <= self.size or np.any(a[:, 1] <= 0):
                    raise ValueError("Invalid packed KV transfer size")
                desc = np.empty((len(a), 3), dtype=np.int64)
                desc[:, 0] = a[:, 0]
                desc[:, 1] = block.data_ptr() + ends - a[:, 1]
                desc[:, 2] = a[:, 1]
                records = torch.from_numpy(desc).to(block.device)
                _pack_kv[(len(a),)](records, 8192)
                stream.synchronize()
                copier(base, block.data_ptr(), size, 2)
        finally:
            try:
                stream.synchronize()
            finally:
                self.pool.put((stream, block))
