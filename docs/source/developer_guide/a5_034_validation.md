# Ascend 950PR A5 validation on v0.34.0

This branch starts at deployed upstream revision
`92dc7c53293f478501519a25932e870c432fe14c`. It preserves the working A5 ports in the
deployment and extends the query norm/quant fusion to index-source layers whose
QW projection accepts the same packed input. The upstream release alone does
not contain this complete deployment patch set.

## Preserved optimizations

| Optimization | Previous A5 reference | v0.34.0 behavior |
| --- | --- | --- |
| Logical 8 to physical 16 query heads | `674713bc4` | Pitched MLA query, sink and metadata contracts retained |
| Batched MXFP4 indexer quantization | `9fd777110` | Large-prefill path and JIT warmup retained |
| BF16 router and FP32 norm-write avoidance | `d6c4cfe2c` | Native `GateLinear` BF16 operands/FP32 logits and current norm path provide the corresponding behavior |
| Static QuantBatchMatmulV3 on 950 | `dd7e66008` | Keep its 950-only exclusion from the static-kernel blacklist |
| Attention output epilogue | `1195a86e1` | RoPE/quantization and output projection integration retained |
| Query norm/quant and persistent padding | `fbfbd2e54` | Existing fusion and persistent physical-head buffers retained |
| DSpark draft and 14-row coverage | `5a00c20c0` | Draft-only metadata exception retained; main prefill keeps its fallback |

The indexer QW projection is a separate integration already present in the
working v0.34.0 deployment. It is distinct from fusing the main Q_A projection
with SWA-KV and the complete attention prologue.

## Query norm/quant extension

The main Q_B projection and the indexer QW kernel already share the MXFP8 QR
payload and scales. Index-source layers can therefore use native fused RMSNorm
and MX quantization without materializing a BF16 QR intermediate.

The single-stream projector returns `(quantized_qr, qr_scale)` to the indexer;
returning `None` would break the QW consumer. The existing multistream path
already returns that pair. A missing QW implementation keeps the floating QR
fallback. The existing hardware, dtype, group size, scale algorithm, LoRA,
communication, padding, norm-bias, token-count and prefill guards remain active.

Validation used real checkpoint projection weights, with synthetic activations:

- 40 single-stream cases across eight index-source layers and five row counts,
  plus the missing-QW fallback.
- 24 multistream cases using the production QW consumer. Query and KV outputs,
  quantized inputs and scales match exactly, including changed-input graph replay.
- Nine CPU regression tests cover the packed consumer and eligibility guards.

## Controlled end-to-end results

Both services use TP8/DP1/EP8, DSpark k7, the same 28 business cases in the same
order, concurrency one and seed 123. Business requests omit `temperature`,
`top_p` and `max_tokens`. Public quality and fixed-length probes are separate
tests and use explicit sampling settings. The call order is identical across
fresh service starts; fixed-length probes and profiling run after business tests.

Business decode rate is calculated per case as
`(output_tokens - 1) / (latency_seconds - first_token_latency_seconds)`, then
averaged arithmetically over all 28 successful cases.

| Metric | Working v0.34.0 baseline | Extended query fusion |
| --- | ---: | ---: |
| Business arithmetic mean, token/s | 282.6432 | 283.0700 |
| Business success count | 28/28 | 28/28 |
| Business output + reasoning + length matches | Reference | 28/28 |
| Business draft steps | 3043 | 3043 |
| Business accepted draft tokens | 6890 | 6890 |
| Bench output throughput, token/s | 107.5126 | 107.5464 |
| Bench mean ITL, ms | 15.0762 | 15.0556 |
| Bench acceptance length | 1.9774206 | 1.9774206 |

The business improvement is 0.15%, with unchanged outputs and acceptance
counters. One paired run does not establish a statistically robust throughput
gain. The profile confirms actual operator removal: across seven target decode
steps, 56 RMSNorm and 56 DynamicMxQuant calls are replaced by 56 additional
RmsNormDynamicMxQuant calls. QuantBatchMatmulV3 counts are unchanged.

## DeepInfer follow-up experiments

Reference implementations are pinned to
[DeepInfer projections](https://github.com/deepseek-ai/DeepInfer/blob/68f0edbe7f273b2465303b014a5b763b0d3643df/deepinfer/model_executor/models/v4_modules/v41f_projections.py)
and its
[DeepGEMM-Ascend Mega Gate API](https://github.com/deepseek-ai/DeepGEMM-Ascend/blob/fd5d22d85e17d6b47bab5587a53cde4a7c3c7cf7/csrc/apis/mega_gate.hpp).

- Simple merged Q_A/SWA-KV weights do not improve the hot eight-row multistream
  segment: 1039.13 to 1048.98 microseconds for 40 layers. A 32-row layer-0 case
  also changes the query output by up to 0.015625. This variant is excluded.
- Mega Gate fuses the gate GEMM, scoring and expert selection. A matched TP8
  microbenchmark must include vision routing, native NZ gate weights, token
  slicing and index dtype conversion. The initial integration saves only about
  11 microseconds per 40 layers. An isolated INT32-output variant sharing one
  image mask across 40 layers reduces that segment from 397.33 to 263.30
  microseconds. This is a microbenchmark, not a business throughput result.
- The Mega Gate prototype passes 960 TP8 routing cases and 45 production
  gate/router/MC2 handoff cases. Expert sets match; weights have small FP32
  differences. Its first full-model startup faults during static operator
  collection, so it is not part of the validated branch or a production gain.
  A separate experiment is investigating the SDK's non-finite-score hardware
  trap during synthetic warmup.

The complete DeepInfer prologue requires adaptation: its published path checks
32 AI cores, 64 query heads and Q_B output dimensions 32768/36864. This system
reports 28 AI cores and uses eight logical query heads per TP rank, padded to
16 physical heads. Removing those checks does not establish kernel correctness.

## Deployment dependencies and rollback

The tested deployment uses CANN 9.2.1, pinned native Ascend bindings, the existing
pitched AOT assets and both DSL provider integrations. This source branch does
not replace the native libraries or upgrade Transformers. Reproducing on a
different machine requires matching those dependencies; rebuilding all current
upstream native operators against another CANN version is a separate change.

Keep the working launch file, plan and source tree before switching. Experiments
use isolated source/cache/runtime directories and a shared device-test lock.
The switch controller restores the previous launch and plan on startup failure.
The retained deployment must be checked for health and eight live workers after
the final switch. Raw business payloads, service environment files and model
weights are excluded from the delivery artifact.
