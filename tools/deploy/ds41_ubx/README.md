# DeepSeek V4.1 Flash 1017 · 950PR UBX

12/31 设备快照。插件工作区以 746ae5ba 为基础，六个修改已在 4c623710 中。核对了设备 Git 跟踪的 5397 个普通文件，不含未初始化的 CATLASS 子模块。此目录补齐插件以外的部署代码。保留 H16、DSpark K7、S01、原代理和每 P 单槽。多级路由和双槽仅作为实验补丁保存。

## 还原

1. 使用 vLLM 0.34、Python 3.12、CANN 9.2.1 对应的 16 卡 UBX 镜像。在插件源码根目录执行 `sha256sum -c tools/deploy/ds41_ubx/plugin.sha256`。在独立的 vLLM 源码根目录先检查 `vllm.sha256`，若已匹配就跳过补丁。否则使用绝对路径执行 `git apply --check /path/to/vllm.patch`，检查成功后应用，再次核对两文件摘要。
2. 原运行包 SHA256 为 `4376d1262944250f90ab2516526967bca1998e31b09fc3aae0b770a1be812ecb`。先校验原包，在隔离目录解包，按原布局放置 dsl-with-qw、native-cann921-pinned 和 /root/bench950/opt-20261201/aot-pitched。在 /vllm-workspace/upgrade-v034 下以绝对路径校验 runtime.sha256，覆盖 453 个算子源码与库文件。入口假定运行包已预装。
3. 在容器内将本目录服务文件部署到 /opt/tiger/merlin-pd，使用 entry.sh 作为平台入口。由平台提供 MODEL_PATH、PORT0 及其余分配端口、网络接口、模型和依赖。启动前在同一 Bash 中执行 `source /opt/tiger/merlin-pd/baseline.sh`。args.json 是平台原始参数，实际 launch.py 会关闭 Prefill MC2，将 Decode 图裁至 8 至 64。entry.sh 固定 P 每实例 4096 块、16K 预算和阈值，D 65000 块。保留业务预热关闭设置。
4. 冷启动就绪后，在本机执行 seed.py 留存 D 静态核，再执行 seed_triton.py，将已完成的 triton 目录按角色复制到 startup_seed/decode/triton 和 startup_seed/prefill/triton。已有缓存时保留原件。不要跨不同设备或算子版本复用。
5. CPU 检查需 Python 3.12 和 aiohttp。在此目录执行 `python3 -m unittest -v test_baseline`。基线业务复测使用 bench.py 和 time_test_simple_post.py，提供原 28 条输入，指定 `--warmup-rounds 1 --repeat-times 2 --concurrencies 1 2 4 8` 和实际入口、数据及输出路径。seed 123，独立 salt。12/31 对齐复测按 C2、C4、C8、C1 执行，P95 合并两轮，TPOT 按后续 token 加权。

实验仅在单独副本执行 `git apply experiments/prefix-slots.patch`，补丁相对该目录生成。设置 PD_MULTI_PREFIX=1 或 PD_P_SLOTS_PER_ENGINE=2 需要单代理、单 worker，并启用计算槽。不要把候选配置接入基线入口。未发布权重、请求、密钥、二进制或编译缓存。
