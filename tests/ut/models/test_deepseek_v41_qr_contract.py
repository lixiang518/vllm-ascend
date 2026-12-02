# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU coverage of the floating/packed QR handoff; NPU math is tested separately."""

import ast
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch


@pytest.fixture
def runtime():
    source = Path(__file__).resolve().parents[3] / "vllm_ascend/attention/dsa_v41.py"
    original = next(
        n for n in ast.parse(source.read_text()).body if isinstance(n, ast.ClassDef) and n.name == "AscendDSAV41Impl"
    )
    names = {"_supports_query_norm_quant", "_project_query", "_prepare_indexer_inputs"}
    original.bases = []
    original.body = [n for n in original.body if isinstance(n, ast.FunctionDef) and n.name in names]
    future = ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0)
    config = SimpleNamespace(
        compilation_config=SimpleNamespace(pass_config=SimpleNamespace(fuse_norm_quant=True)), lora_config=None
    )
    scope = dict(
        torch=torch,
        get_current_vllm_config=lambda: config,
        get_current_hardware_profile=lambda: SimpleNamespace(supports=lambda _: True),
        HardwareCapability=SimpleNamespace(DYNAMIC_MX_QUANT_FUSION=object()),
        DynamicMXQuantScaleAlg=SimpleNamespace(MAX_EXPONENT=0),
        Q_NORM_QUANT_GROUP_SIZE=32,
        Q_NORM_QUANT_WIDTH=1280,
        DeepseekV41PreparedIndexer=lambda **kwargs: SimpleNamespace(**kwargs),
        logger=Mock(),
    )
    exec(
        compile(ast.fix_missing_locations(ast.Module(body=[future, original], type_ignores=[])), str(source), "exec"),
        scope,
    )
    owner = scope["AscendDSAV41Impl"]()
    owner._q_norm_quant_eligible = None
    owner.role = SimpleNamespace(has_long_context=True, is_index_source=True)
    owner.prefix = "layer"
    wrapper = SimpleNamespace(
        _mxfp8_quant_method=SimpleNamespace(group_size=32, dynamic_mx_quant_scale_alg=0),
        _has_communication=False,
        matmul=Mock(return_value=torch.zeros(8, 4096)),
    )
    attn = SimpleNamespace(
        indexer=SimpleNamespace(fused_prologue_qw=Mock()),
        q_norm=SimpleNamespace(weight=torch.ones(1280, dtype=torch.bfloat16), bias=None),
        wq_a=Mock(return_value=torch.ones(8, 1280, dtype=torch.bfloat16)),
        wq_b=SimpleNamespace(bias=None, mxfp8_tp_padding=(0, 0)),
        head_dim=512,
        dsa_attn=SimpleNamespace(dsa_attn=SimpleNamespace(impl=SimpleNamespace(cv_wq_b=wrapper))),
    )
    return SimpleNamespace(owner=owner, attn=attn, config=config, wrapper=wrapper)


@pytest.mark.parametrize("qw_available", [True, False])
def test_index_source_requires_a_packed_qr_consumer(runtime, monkeypatch, qw_available):
    monkeypatch.setattr(torch.ops.npu, "npu_rms_norm_dynamic_mx_quant", Mock(), raising=False)
    if not qw_available:
        runtime.attn.indexer.fused_prologue_qw = None
    assert runtime.owner._supports_query_norm_quant(runtime.attn) is qw_available


@pytest.mark.parametrize("reason", ["disabled", "lora", "communication", "scale_alg", "padding", "norm_bias"])
def test_qw_does_not_bypass_existing_fusion_guards(runtime, monkeypatch, reason):
    monkeypatch.setattr(torch.ops.npu, "npu_rms_norm_dynamic_mx_quant", Mock(), raising=False)
    if reason == "disabled":
        runtime.config.compilation_config.pass_config.fuse_norm_quant = False
    elif reason == "lora":
        runtime.config.lora_config = object()
    elif reason == "communication":
        runtime.wrapper._has_communication = True
    elif reason == "scale_alg":
        runtime.wrapper._mxfp8_quant_method.dynamic_mx_quant_scale_alg = 1
    elif reason == "padding":
        runtime.attn.wq_b.mxfp8_tp_padding = (0, 16)
    else:
        runtime.attn.q_norm.bias = torch.ones(1280)
        runtime.attn.q_norm.bias_loaded = True
    assert not runtime.owner._supports_query_norm_quant(runtime.attn)


def test_fused_query_preserves_the_actual_qw_consumer_contract(runtime):
    owner, attn = runtime.owner, runtime.attn
    quantized = torch.zeros(8, 1280, dtype=torch.uint8)
    scale = torch.ones(8, 20, 2, dtype=torch.uint8)
    owner._can_fuse_query_norm_quant = Mock(return_value=True)
    owner._fused_query_norm_quant = Mock(return_value=(quantized, scale))
    hidden = torch.zeros(8, 5120, dtype=torch.bfloat16)
    query, packed = owner._project_query(attn, hidden, SimpleNamespace(num_prefills=0))
    assert query.shape == (8, 8, 512)
    assert packed[0] is quantized and packed[1] is scale
    iq, iscale, weights = torch.zeros(8, 32, 64), torch.ones(8, 32, 2, 2), torch.ones(8, 32)
    attn.indexer.project_fused = Mock(return_value=(iq, iscale, weights))
    cos, sin = torch.ones(8, 64), torch.zeros(8, 64)
    prepared = owner._prepare_indexer_inputs(attn, hidden, packed, cos, sin)
    attn.indexer.project_fused.assert_called_once_with(hidden, quantized, scale, cos, sin)
    assert prepared.quantized_query is iq and prepared.query_scale is iscale
    assert prepared.weights is weights
