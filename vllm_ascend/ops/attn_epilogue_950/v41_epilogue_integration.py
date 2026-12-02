# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Qualified TP8 V4.1 decode projection, with the native collective retained."""

import torch
import torch_npu
from vllm.distributed import tensor_model_parallel_all_reduce
from vllm.logger import logger

from vllm_ascend.utils import oproj_tp_enable

from .attn_epilogue import attn_epilogue
from .attn_epilogue_kernel import GROUP_INPUT_DIM, HEAD_DIM, HEADS_PER_GROUP, MM1_OUTPUT_DIM, OUTPUT_DIM, ROPE_DIM

# Only real-checkpoint cases qualified by the device test are enabled.
DECODE_ROWS = (1, 7, 8, 16, 32)
DRAFT_ROWS = (14,)
QUALIFIED_TP_SIZE = 8
LOCAL_GROUPS = 1
SCALE_PAIR_SIZE = 64


def prepare_epilogue(attn):
    """Prepare stable aliases and warm the runtime wrapper before graph capture."""
    if hasattr(attn.v41_impl, "epilogue_weights"):
        return
    attn.v41_impl.epilogue_weights = None
    projector = attn.dsa_attn.dsa_attn.impl
    if (
        oproj_tp_enable()
        or getattr(projector, "enable_pcp_o_proj_weight_sharding", False)
        or attn.n_local_heads != HEADS_PER_GROUP
        or attn.head_dim != HEAD_DIM
        or attn.n_local_groups != LOCAL_GROUPS
        or attn.wo_b.tp_size != QUALIFIED_TP_SIZE
        or attn.wo_a.bias is not None
        or attn.wo_b.bias is not None
        or not attn.wo_b.input_is_parallel
        or tuple(getattr(attn.wo_b, "mxfp8_tp_padding", (0, 0))) != (0, 0)
    ):
        return
    wa, wb = attn.wo_a.weight, attn.wo_b.weight
    sa = getattr(attn.wo_a, "weight_scale", None)
    sb = getattr(attn.wo_b, "weight_scale", None)
    if sa is None or sb is None:
        return
    if tuple(wa.shape) != (LOCAL_GROUPS, GROUP_INPUT_DIM, MM1_OUTPUT_DIM) or tuple(wb.shape) != (
        MM1_OUTPUT_DIM,
        OUTPUT_DIM,
    ):
        return
    if tuple(sa.shape) != (LOCAL_GROUPS, GROUP_INPUT_DIM // SCALE_PAIR_SIZE, MM1_OUTPUT_DIM, 2) or tuple(sb.shape) != (
        MM1_OUTPUT_DIM // SCALE_PAIR_SIZE,
        OUTPUT_DIM,
        2,
    ):
        return
    if wa.device.type != "npu" or wb.device != wa.device:
        return
    if wa.dtype not in (torch.int8, torch.uint8, torch.float8_e4m3fn) or wb.dtype not in (
        torch.int8,
        torch.uint8,
        torch.float8_e4m3fn,
    ):
        return
    wa, wb = wa.view(torch.float8_e4m3fn), wb.view(torch.float8_e4m3fn)
    if torch_npu.get_npu_format(wa) != torch_npu.Format.FRACTAL_NZ:
        wa = torch_npu.npu_format_cast(wa, torch_npu.Format.FRACTAL_NZ)
    if torch_npu.get_npu_format(wb) != torch_npu.Format.FRACTAL_NZ:
        wb = torch_npu.npu_format_cast(wb, torch_npu.Format.FRACTAL_NZ)
    weights = wa, wb, sa.view(torch.float8_e8m0fnu), sb.view(torch.float8_e8m0fnu)
    # Zeros preserve model RNG state; compilation and first launches occur here.
    qualified_rows = DECODE_ROWS + (DRAFT_ROWS if getattr(attn, "is_dspark_draft", False) else ())
    for rows in qualified_rows:
        x = torch.zeros(rows, HEADS_PER_GROUP, HEAD_DIM, dtype=torch.bfloat16, device=wa.device)
        sin = torch.zeros(rows, ROPE_DIM, dtype=torch.float32, device=wa.device)
        cos = torch.ones_like(sin)
        attn_epilogue(x, *weights, sin, cos)
    attn.v41_impl.epilogue_weights = weights
    logger.info("V41 epilogue prepared: %s, rows=%s", attn.v41_layer_name, qualified_rows)


def try_epilogue(attn, x, cos, sin, output, metadata):
    """Return False before any collective when native execution is required."""
    weights = getattr(attn.v41_impl, "epilogue_weights", None)
    if (
        weights is None
        or (metadata.swa.num_prefills and not getattr(attn, "is_dspark_draft", False))
        or (
            x.shape[0] not in DECODE_ROWS and not (getattr(attn, "is_dspark_draft", False) and x.shape[0] in DRAFT_ROWS)
        )
        or output.shape[0] != x.shape[0]
        or not x.is_contiguous()
        or x.dtype != torch.bfloat16
    ):
        return False
    # V4.1 metadata stores broadcast tables as [T, 1, 1, Dr].
    cos = cos.reshape(x.shape[0], ROPE_DIM)
    sin = sin.reshape(x.shape[0], ROPE_DIM)
    projected = attn_epilogue(x, *weights, sin, cos)
    if attn.wo_b.reduce_results:
        projected = tensor_model_parallel_all_reduce(projected)
    output.copy_(projected)
    if not getattr(attn.v41_impl, "epilogue_used", False):
        attn.v41_impl.epilogue_used = True
        logger.info("V41 epilogue first decode: %s, rows=%s", attn.v41_layer_name, x.shape[0])
    return True
