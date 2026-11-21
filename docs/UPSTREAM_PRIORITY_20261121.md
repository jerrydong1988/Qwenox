# Qwenox 官方 v0.1.4 移植记录

2026-11-21，官方 `main` 从 `b8a4059`（v0.1.3）推进到 `32e5cd7`（v0.1.4），共 34 个提交，含合并提交。本次自维护分支为 `codex/qwen38-27b`，起点为 `5db93de`。[官方提交范围](https://github.com/IIIIIllllIIIIIlllll/Qwenox/compare/b8a405908b1819600d70ffe056054215773db9af...32e5cd7b5874077e6182c22fae0a7f1a8296a44f)

官方另两个分支 `hgn-hq` 和 `ui/usage-chart-hover-tip` 的分支尖端都已包含在这次检查的 `main` 中。

## 合入的引擎改动

| 官方来源 | 自维护分支的实现 | 对照开关 |
| --- | --- | --- |
| [eb3fa31](https://github.com/IIIIIllllIIIIIlllll/Qwenox/commit/eb3fa31) | Flash 主模型和 MTP 草稿头在单 token、512 个专家选 10 个的路由上复用现有 wave32 内核。单行只发射 32 个线程。批量入口和单行入口共用分发条件。 | `GDEC_ROUTER_W32=0` 选择原来的 512 线程归约。 |
| [eb3fa31](https://github.com/IIIIIllllIIIIIlllll/Qwenox/commit/eb3fa31) | Flash 串行采样在 GPU 上筛选 top-k，主机沿用本分支的候选顺序、过滤、随机抽取、历史计数和 logprob 计算。首 token、检查点续跑、常规解码和混合起草中的串行回退共用入口。修正 logits 时复用当前空闲的验证行。 | `QWENOX_SMS_SERIAL=0` 选择原来的全词表主机采样。`top_k=0`、`top_k>64`、重复 bias 和候选溢出也走原路径。 |
| [0fbd487](https://github.com/IIIIIllllIIIIIlllll/Qwenox/commit/0fbd487) | 移植 Windows 小额回读中的采样部分。一次 kernel 将各行的计数、有效 ID 和分数写入模型私有的映射主机内存，随后只同步一次。每行保留真实计数，超过 512 个候选时沿用全量采样。 | `QWENOX_WIN_SMALLCOPY=0` 使用原来的 HIP 拷贝。分配或映射失败时也使用该路径。 |

## 其余提交的取舍

| 官方改动 | 本轮判断 |
| --- | --- |
| Q8/FP16 KV、Q8 临时 BF16 缓冲、配置页和 1M 上限（`b128c86`、`28b78a7`、`1e28ab6`、`69b28bc`、`ee85da8` 及相关合并） | Q8 是后续容量工作的优先项。本地 Flash 的内存估算、分页与写时复制、MTP KV 和磁盘快照需要识别编码与真实行宽。27B 使用独立的 FP32 KV 实现。官方的固定容量上限也与本地按模型估算的策略不同。 |
| HGN 单行 GEMV、采样 verify 省略最后一次输出投影（`6f8b55b`、`5d44e9b`） | 单行 dtype 16/24 已走 GEMV，两个日用 Flash 配置也已启用 `GDEC_SPEC_SKIP_UNUSED_FINAL=1`。本地路径还处理验证缓冲生命周期和并发借用工作区。 |
| verify 专家分组、HC/GDN/MoE 融合、共享专家旁路流及其 Windows 默认值（`5cf0579`、`eb3fa31` 其余部分、`3d847af`、`a9e160d`、`3093ed1`、`963e8db`、`068a1c7`） | 官方分组 kernel 对应的 HGN 专家后端在日用配置中仅用于超过 16 行的批次，官方优化的 verify 区间为 2–16 行。其余融合需要分别核对本地精度、图捕获和共享工作区。官方自己也将 Windows 共享专家旁路流改为默认关闭。 |
| MTP 成本表、采样与 greedy 置信度门控（`cb5ad02`、`14d2e57`、`28412ef`） | 本机 Flash HGN 的 aligned、gamma 2 配置与官方 gamma 4 的基准不同。此前本机固定输入测试中，0.9 门控增加了 MTP 总耗时，保留现有草稿策略，r2 代价表需独立验证。[本机门控对照](UPSTREAM_PRIORITY_20261113.md) |
| Windows 全局小额拷贝替换与队列提交事件（`0fbd487` 的其余部分） | 本轮把映射内存限定在采样器独占并同步消费的缓冲区。通用 HIP 拷贝和逐层提交会覆盖更多图捕获、预填充和并发路径，需另行剖析。 |
| 控制向量、修正、启动配置与向量分发（`56b3b24` 至 `cb30ef2` 的 CVEC 提交、`5adc575`、`7a74075`、`dca3453`） | 这是改变模型输出的新功能，需要给本地配置档和快照加入向量身份，并验证 MTP、视觉和多槽的行为。 |
| 启动器监听、忽略规则和版本标记（`fca3728`、`20b0efe`、`32e5cd7`） | 沿用维护分支的启动器回环监听、运行文件布局和版本策略。官方监听变更针对可启停服务的管理页面。 |

## Windows gfx1151 验证

从 `5db93de` 的源码归档和修改后的工作树分别构建引擎，使用 AMD Clang 23.0.0git、`-O3` 和 `--offload-arch=gfx1151`。真实模型用短输入在隔离的回环端口验证，每槽配置 4096 token，双槽共享 8192 token，预填充块为 512。

相同的两个引擎分别在 Windows 系统 HIP `10.0.3686.0` 和日用 Qwenox 随附的 HIP `10.0.3581.0` 上对照。后者使用日用安装的 DLL 副本，并核实了每个模型引擎进程加载的 `amdhip64_7.dll`、`rocblas.dll` 和 `libhipblaslt.dll` 路径。下表按每个运行时分别统计。

| 真实模型 | 成对请求 | 对照结果 |
| --- | ---: | --- |
| Flash HGN（v2 + ngram + MTP） | 21 | 1,029 个输出 token、961 个返回的 logprob 和全部结束状态一致。 |
| Flash GGUF（UD-IQ4_XS + Q8_0 MTP） | 21 | 1,029 个输出 token、961 个返回的 logprob 和全部结束状态一致。 |
| 27B HGN | 5 | 196 个输出 token、160 个返回的 logprob 和全部结束状态一致。作为独立后端的回归对照。 |

Flash 覆盖 greedy、固定种子串行采样、惩罚和 bias、`top_k` 为 0/1/20/64/65、重复 bias、MTP、ngram/MTP 混合、检查点标记和双请求并发。分别将三款模型接到独立的 Chat Completions API 后，普通响应和 SSE 响应的算术题答案都是 `42`，且正常停止。

GPU 内核套件的 261 项检查通过，新增的单行路由对照覆盖随机值、全相等值和部分并列值，专家 ID 与 FP32 权重均逐位相同。单独的 top-k 内核测试比较 65 行映射回读与 HIP 拷贝，覆盖两个词表规模、三个 k 值和候选溢出。前缀惩罚探针的 28 个 GPU 用例通过，CPU 采样回归的 96 个分布用例通过。测试中的 CPU 参考已按 `sms_prefix_upload` 的实际契约修正，重复出现在历史和前缀中的 token 只扣一次合并惩罚。

Flash HGN 还对照了 6 个开启诊断和关闭两项采样优化的请求。把 600 个 token 的校正后分数设成并列最高值，实际触发 512 个候选的容量回退，生成的 12 个 token 和对应 logprob 与全词表采样一致。开启 `GDEC_SMS_CHECK=1` 的运行中，最后一条周期记录为 256 次检查、0 次分布差异。

## 日用运行时的解码速度

下表使用随安装版 HIP `10.0.3581.0`。每个请求输入 5 个 token，固定随机种子和 `top_k=20`，生成 80 个 token。分两轮交换新旧引擎的测试顺序，每个模型、模式和版本各取 8 次解码耗时的中位数。计时来自引擎的 `D` 行，排除模型加载和预填充。吞吐变化按旧耗时除以新耗时计算。

| 模型 | 采样模式 | 旧版耗时 | 移植后耗时 | 吞吐变化 |
| --- | --- | ---: | ---: | ---: |
| Flash HGN | 串行 | 2415.10 ms | 2280.10 ms | +5.92% |
| Flash HGN | MTP | 1989.85 ms | 1963.80 ms | +1.33% |
| Flash GGUF | 串行 | 3065.45 ms | 2900.00 ms | +5.71% |
| Flash GGUF | MTP | 6158.85 ms | 6118.30 ms | +0.66% |

主要收益出现在串行采样。MTP 在这组短请求上的差距较小。两套 HIP 的逐次计时、引擎 SHA-256 和输出摘要均已记录。[验证数据](benchmarks/upstream-priority-20261121.json)

本机原始请求、API 响应摘要、构建命令及日志在 `build/upstream-priority-20261121/`。其中 `deployed-runtime/` 放置了测试用的日用 DLL 副本和本表对应的记录。
