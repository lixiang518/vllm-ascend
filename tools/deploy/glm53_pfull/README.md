# GLM-5.3 W4A4 · pfull 性能基线

本分支以 vLLM Ascend `351396afb941fd4d8b957d96af3069bb9e3065a6` 为基础。单机 16 张 Ascend 950PR，vLLM 0.34 系列，CANN 9.3.0。启动器、代理和测试客户端由同版本归档与实测配置还原。原设备离线，未能逐文件比对设备工作区或在 NPU 上重新验收本次提交。下表来自已有实测。

## 2026-12-30 基线

每档先预热一轮，再正式测三轮，每轮 28 条。四档共 336 次正式请求成功。每轮独立 cache salt，seed 123，流式，启用 thinking，不覆盖温度或输出长度。系统吞吐按轮取平均。逐轮数据见 [baseline.csv](baseline.csv)。

|并发|平均首字 ms|首字 P95 ms|平均端到端 s|单请求解码 tok/s|系统吞吐 tok/s|
|---|---:|---:|---:|---:|---:|
|1|1653.15|3068.25|13.11|124.69|90.37|
|2|1997.33|3987.69|6.03|115.26|135.98|
|4|2787.10|5754.13|7.74|99.01|170.86|
|8|5598.89|11270.78|17.60|88.74|122.79|

C8 三轮输出分别为 43469、31312、15041 token。对比其他版本时，同时检查输出长度和整轮墙钟时间。固定长度的诊断不应混入此表。

## 配置

- P 使用 PP2、PCP4、TP1，78 层按 39/39 切分。pfull 将 `enable_pcp_o_proj_weight_sharding` 设为 false，每卡保留完整的输出投影权重。
- D 使用 TP8、DP1，关闭专家并行，K5 概率草稿，主模型捕获 1～8 请求的八组图。FlashComm1 在无 EP 的当前模型上由框架禁用。
- 单机 1P1D，PCIe IPC，FP8 KV，最大上下文 135000，P/D 分块为 8192/384，最大序列数各 32。
- 解码进程通过 bootstrap/sitecustomize.py 加载 fast_boot.py。临时从静态编译排除 ScatterPaCache，避免不稳定的 tiling_data 导致整图缓存失效，保留框架原始校验。上游解决编译输入稳定性后可移除此排除项并重新测量。路由兼容处理会检测原生算子是否支持 expert_replica_routing_table。
- 缓存放在 GLM_RUNTIME_DIR 的父目录下的 glm53-decode-cache，首次启动会生成。专用目录应由服务账号持有，不能允许组或其他用户写入。更换模型、镜像或芯片时使用新的缓存目录。

## 运行

在隔离的 Linux NPU 容器中安装本分支插件、对应的 vLLM、torch_npu、CANN、ATB、Mooncake、Triton 和代理依赖。保证模型路径可读，工作目录可写，内部端口仅在受信任网络开放。下列命令从仓库根目录执行。

```bash
export GLM53_HOME="$PWD/tools/deploy/glm53_pfull"
export GLM_PD_ROLE=local
export MODEL_PATH=/models/GLM-5.3-W4A4
export GLM_RUNTIME_DIR=/var/lib/glm53/pfull/logs
export PORT0=8000
bash "$GLM53_HOME/glm-start.sh" --dry-run
bash "$GLM53_HOME/glm-start.sh"
```

健康检查与压测在同一环境的另一个终端运行。业务数据、原始结果、权重、编译产物和认证信息不随源码发布。bench.py 核对输入摘要，输出目录应保持私有。

```bash
cd "$GLM53_HOME"
bash healthcheck.sh
python3 bench.py --data /data/cases.json --base-url http://127.0.0.1:8000 \
  --concurrencies 1 2 4 8 --warmup-rounds 1 --repeat-times 3 --output-root /var/lib/glm53/results
```

CPU 回归使用 Python 3.12，在本目录安装 requests、httpx、regex、fastapi、uvicorn 后执行 `python3 -m unittest -v test_pfull`。

## 12/31 历史修改复核

设备离线，pfull 仍是默认还原版。fast_boot.py 与留存源码逐字节一致。历史 K5 和启动加速修改保存在 history 下，仅用于审计。以下操作在临时副本还原早期参考文件，再回放两份历史修改，不要对 pfull 入口直接应用。

```bash
set -e
here="$PWD"
copy=$(mktemp -d)
cp launch.py "$copy/"
cd "$copy"
git apply "$here/history/reference.patch"
echo 'd7ccd0188457882e1591ee3c670c5c1e8620dba96322b8dcfaf299613850699c  launch.py' | sha256sum -c -
git apply "$here/history/final5.patch"
git apply -C1 "$here/history/fast-start.patch"
echo 'e64e387274d040889135693bb81d321c54204f2e268ec96cc8d45e890b481990  launch.py' | sha256sum -c -
```

参考文件与历史补丁上下文中的 HCCL_BUFFSIZE 不同，第一处仅使用一行上下文。历史热启动日志记录的 launch.py 摘要以 861157d0 开头，和上述参考重建结果不同。该日志未绑定 pfull 测量。不得据此宣称已还原原机的逐字节副本。默认 pfull 另包含 Prefill 关闭输出投影权重分片、可迁移缓存目录及权限检查。复核通过了四项 CPU 测试，未进行新一轮 NPU 验收。
