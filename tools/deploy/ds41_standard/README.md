# DeepSeek-V4.1-Flash · Standard 2P1D 性能基线

本分支以 vLLM Ascend `f76408ca5744871adfe43a15a31a458d973b45fd`（v0.34.0rc1 后发布提交）为基础。单机 16 张 Ascend 950PR，vLLM / vLLM-Ascend 0.34 系列，CANN 9.2.1。A5 DeepSeek V4.1 实现提交与设备工作区的 6 个运行时修改文件已在本分支还原；启动器、代理、测试客户端由同版本设备归档还原。模型权重、业务数据、原始请求、编译缓存与启动种子不随源码发布。

## 2026-12-30 基线

每档先预热 1 轮，再正式测 2 轮，每轮 28 条。四档共 224 次正式请求成功，含预热共 336/336 成功。每轮独立 cache salt，seed 123，流式，启用 thinking，不覆盖温度或输出长度。P95 为各轮 P95 的平均值；吞吐按轮取平均。逐轮数据见 [baseline.csv](baseline.csv)。

|并发|正式轮|成功/总数|平均首字 ms|首字 P95 ms|平均端到端 s|单请求解码 tok/s|系统吞吐 tok/s|前缀缓存命中率|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|1|2/2|56/56|658.41|1378.01|2.65|236.12|158.37|42.69%|
|2|2/2|56/56|722.78|1420.23|2.51|223.61|264.88|40.05%|
|4|2/2|56/56|907.08|2013.60|2.68|178.47|396.44|36.48%|
|8|2/2|56/56|1637.56|3465.57|4.13|154.54|296.18|36.07%|

C1/C2/C4/C8 两轮正式输出分别为 9951/13654、6510/13332、9070/7682、12475/9889 token。对比其他版本时，需同时检查输出长度和整轮墙钟时间；固定长度的诊断不应混入此表。

## 配置

- 2P1D：两个 Prefill 各 4 卡（TP1/PCP4/DP1/PP1，启用专家并行），Decode 8 卡（TP8/DP1/PP1/PCP1，关闭专家并行）。
- Prefill：最大上下文 1048576，`max_num_batched_tokens=16384`，`long_prefill_token_threshold=16384`，`RELAY_PREFILL=16384`，KV 块自动计算（约 54534），eager 模式、前缀缓存、chunked prefill、SWA bounded replay。
- Decode：最大上下文 1048576，`max_num_seqs=16`，`max_num_batched_tokens=384`，`num_gpu_blocks_override=96000`，`gpu_memory_utilization=0.9`，DSpark K7（probabilistic 草稿 + block 拒绝采样）、`FULL_DECODE_ONLY`、图档 `[8,16,24,32,40,48,56,64]`、NPU Graph EX、静态核开启、SuperKernel 关闭、Decode 重计算调度、`weight_nz_mode=2`。
- 公共：`enable_prefill_mc2=false`、`multistream_overlap_shared_expert=true`、`enable_shared_expert_dp=true`、`enable_fused_mc2=0`；KV 传输为 `MooncakeConnectorV2` + `pd_pcie_connector`（PCIe IPC）；单代理 `--prefill-compute-slots`，前缀亲和路由键不含 `cache_salt`；每轮缓存隔离由客户端 `cache_salt` 保持。
- 启动与主机：`PD_CPU_PIN=1`、`OMP_NUM_THREADS=1`、`PD_PREFILL_SHARE_ENGRAM=1`、`PD_PREFILL_START_DELAY=200`、`PD_QW_WARMUP=1`、`PD_QW_EXTRA_LENGTHS=24552`、`PD_STARTUP_CACHE_PROFILE=auto`（S01 启动缓存）。启动种子与 CANNBOTDSL 编译缓存不随源码发布，目标容器需按同机同模型重新准备。
- 模型与算子包：DeepSeek-V4.1-Flash-1214，`--quantization deepseek_v4_fp8`。A5 注意力算子从运行时 `ops_trial16` / `aot-pitched` 包加载；本仓库只含插件源码，不含算子包与权重。
- 脱敏说明：`config/platform.json` 的 `MODEL_PATH` 与 `startup_cache.py` 的默认模型源已改为占位路径 `hdfs://<cluster>/<path>/models/deepseek-ai/DeepSeek-V4.1-Flash-1214`。部署时请改成实际路径，并设置 `PD_STARTUP_CACHE_MODEL_SOURCE`（默认与 `MODEL_SOURCE` 相同）与 `MODEL_PATH` 一致，否则 S01 启动缓存会自动关闭。
- `business_warmup_case0.json` 是部署侧预置业务样例，未随仓库发布。请将该文件放入本目录，或设置 `PD_BUSINESS_WARMUP=0` 关闭启动期业务预热。

## 运行

设备侧入口为 `/usr/bin/entry.sh -> bootstrap.py -> /usr/bin/pd-start.sh -> launch.py`。`entry.sh` 与 `pd-start.sh` 保留了设备路径（venv、`/vllm-workspace/upgrade-v034`、运行时算子包等），迁移到其他容器时需按目标环境调整。模型路径需可读，工作目录可写，内部端口仅应在受信任网络开放。

```bash
export DS41_HOME="$PWD/tools/deploy/ds41_standard"
export VLLM_WORKDIR=/opt/tiger/vllm
export PD_CONFIG_FILE="$DS41_HOME/config/platform.json"
export MODEL_PATH=/models/DeepSeek-V4.1-Flash-1214
export PD_STARTUP_CACHE_MODEL_SOURCE="$MODEL_PATH"
export PD_RUNTIME_DIR=/var/lib/ds41_standard/runtime
export PD_NETWORK_INTERFACE=eth1
export PD_BUSINESS_WARMUP=0   # 提供 business_warmup_case0.json 时可按需改为 1
export PORT_LIST=...          # 按 Merlin 注入规则提供至少 11 个不重复端口
bash "$DS41_HOME/entry.sh"
```

健康检查与压测在同一环境的另一个终端运行。业务数据、原始结果、权重、编译产物和认证信息不随源码发布。`bench.py` 会校验输入摘要，输出目录应保持私有。

```bash
cd "$DS41_HOME"
PORT0=... bash healthcheck.sh
python3 bench.py --data /data/glm52_eval_cases_30.json --base-url http://127.0.0.1:$PORT0 \
  --concurrencies 1 2 4 8 --warmup-rounds 1 --repeat-times 2 --output-root /var/lib/ds41_standard/results
```

## 还原说明

- 分支基线为 `f76408ca5744871adfe43a15a31a458d973b45fd`；与 `glm-5.3-standard` 使用同一 v0.34.0rc1 基线。
- DeepSeek 实现提交（Indexer MXFP4 batch、A5 attention、静态核与 native gating map、QR contract 测试、A5 验证文档、README 依赖说明）来自设备仓库 HEAD `746ae5b`（其开发基于 `92dc7c5`）；在 `f76408c` 上重放后，与 `DeepseekV4.1Flash-UBX` 的代码差异与 `92dc7c5..f76408c` 上游差异一致。
- 设备工作区 6 个未提交修改文件已快照：`vllm_ascend/ascend_config.py`、`vllm_ascend/ascend_forward_context.py`、`vllm_ascend/ops/packaged_attention.py`、`vllm_ascend/ops/triton/quantize_mxfp4_indexer.py`、`vllm_ascend/quantization/methods/w4a8/w4a8_mxfp4.py`、`vllm_ascend/quantization/methods/w8a8/w8a8_mxfp8.py`。
- 部署与基线数据对应 2026-12-30 e519 标卡实测（`baseline_restart`，1 轮预热 + 2 轮正式计分，28 条业务用例，seed 123，每轮独立 `cache_salt`，含预热 336/336 成功）。测试结束后设备已恢复该基线配置并保持健康。

## 12/31 设备复核

本分支保留标卡既有上游提交和 12/30 已测配置。设备实际基于 746ae5ba，两个 DeepSeek 设备的插件树完全相同。六个本地修改文件已一致。标卡分支的 vllm_ascend 和 csrc 相对设备有 22 个内容差异及 1 个分支新增文件，来自上游版本差异。需要逐文件复现时，在独立目录检出本仓库提交 4c623710c074c13aa347ae5eb79b2b755502fd54 的插件树，使用本分支 tools/deploy/ds41_standard 的部署目录，勿使用 UBX 启动器。可用下列命令在插件副本中校验。

```bash
# 在标卡分支的仓库根目录中运行，目标目录须尚不存在
archive="$PWD/tools/deploy/ds41_standard/device"
git worktree add --detach ../ds41-device 4c623710c074c13aa347ae5eb79b2b755502fd54
(cd ../ds41-device && sha256sum -c "$archive/plugin.sha256")
```

device/vllm.patch 保存 vLLM 0.34 外部项目中两个主机内存回退修改。在 vLLM 源码根目录用 device/vllm.sha256 检查，已匹配则不再应用。否则先执行 git apply --check，再应用并复验。device/runtime.sha256 用于在 /vllm-workspace/upgrade-v034 核对运行依赖，不包含运行二进制。

设备当前 Prefill 实际开启 MC2，12/30 基线关闭。仅复现 12/31 配置时在本目录的独立副本执行 `git apply device/mc2.patch`。设备平台文件中的模型默认值为 Flash-1017，进程加载 Flash-1214，归档以有效模型为准。部署时按上文设置真实模型源。上述基线分数不能归给启用 MC2 的配置。
