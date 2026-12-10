# Qwenox：Windows HGN v2 推理优化分支

![Strix Halo — Qwen3.8-Flash-Next](media/strix_banner_21x9_v2.png)

*English: [README_EN.md](README_EN.md)*

Windows 启动器还可运行 Qwen4-35B-A3B GGUF。四种已验证量化、配套运行库和构建方式见 [35B 使用说明](docs/QWEN4_35B_WINDOWS.md)。

这是 [Qwenox 上游实验项目](https://github.com/IIIIIllllIIIIIlllll/Qwenox)
的研究 Fork，历史开发分支为 `codex/qwen38-27b`；当前实用主线为
`codex/hybrid-mainline`。面向 **Windows 11 /
Ryzen AI Max+ 395 / Radeon 8060S（gfx1151）/ 128 GiB 统一内存**，重点是
Halogen Flash-Next v2 HGN 格式支持、专家计算与 Prefill 优化，以及串行/MTP 的数值对齐。
支持 Qwen3.8-Flash-Next（`qwen4_exp`）以及新增的 **Qwen3.8-27B HGN 文本模型**，不是通用模型推理框架。

Qwen3.8-27B 使用独立的稠密/GDN 后端，自动识别 `qwen3.8-27b-p1w4d-d2.hgn`，
支持文本对话、工具调用、采样、连续前缀复用和经过主模型验证的 MTP 推测解码。
默认使用补偿预填充，保留 FP32 对照模式。构建、配置、精度与性能验证见
[Qwen27 适配说明](docs/QWEN27.md)，配置样例为 [windows_qwen27.conf.example](tools/windows_qwen27.conf.example)。

**旧版 w4b / Q4CP 路径仍保留，v2 是新增支持，并非替换旧格式。**
不同格式的验证范围见下表；格式兼容不表示所有新内核都适用于旧权重，也不保证新旧版本逐位输出相同。

截至 **2026-10-03**：累计引擎包含 R1–R13、默认关闭的 R15–R17 候选与 R16 计时防护；
R14/R17/R18 包含实际工具任务测试。R18 增加工具参数校验、错误诊断与客户端有界恢复；
R19 完成上游基础设施整合与同权重的三方 v2 对照，新增可切换的融合路径。
局部收益和有限数值检查不代表跨输入长度的稳定整体加速。
这些编号是本分支研究阶段，不是上游发布版本。
当前结果不构成生产可用、全场景无损或全面超过上游的承诺。

## 当前 Windows 实用部署

已选定 **v2 hybrid + aligned MTP gamma 2** 为本机实用主线。直接双击
`start_win.exe`，从 `service.conf` 读取完整计算参数；不再需要多个 PowerShell
快捷方式切换方案。配置样例为 [windows_hybrid.conf.example](tools/windows_hybrid.conf.example)，
部署方式和限制见 [Windows 融合版部署](docs/WINDOWS_HYBRID_DEPLOYMENT.md)。
本地多图输入支持与性能验证见 [32 张图片扩容说明](docs/VISION_CAPACITY_20261007.md)；上限按整次请求累计，包含历史图片。
2026-10-10 的窄长图、共享 KV 容量、启动校验和工具格式适配见 [上游精选整合记录](docs/UPSTREAM_INTEGRATION_20261010.md)。
R24 重建引擎以增加宿主计时和默认关闭的页读取候选；计算内核与权重不变，API 沿用此前二进制。
exact 路径与历史实验继续保留在源码，未作为另外的本机服务部署。
R23 的独立交付校验仍属于测试客户端，没有随引擎安装进 Octop。

## R24：真实研究负载的延迟诊断与输出组织

控制台已增加新增 token／缓存状态筛选；PLE 慢读取的现场证据、日志汇总与只读采样方式见
[Prefill 诊断说明](docs/PREFILL_DIAGNOSTICS_20261007.md)。图表筛选不改变顶部统计或推理配置。

对历史输入重放、MTP 深度和固定资料报告分别测试。偶发 Prefill 长尾与磁盘读取等待同窗出现，
根因仍未确定；新增请求/分块/PLE 计时。实验页读取通过 382 MB 字节核对及 1536 个输出 token/logprob
一致性检查，但未证明稳定收益，默认关闭。gamma 3 在长输出反例中慢于 gamma 2，继续保留 gamma 2。

同一基线二进制和 gamma 2 上，简洁正文、来源编号及程序补链将一次完整报告请求由
373.413 秒降至 197.867 秒（47.0%），输出由 10681 降至 6175 token。人工质量复核为 74→78/100，
仍有需修订的事实和证据边界问题。这是固定资料上的单次流程收益，**不是引擎提速 47% 或完整 Octop 任务提速**。
补链器及提示策略没有自动安装进 Octop。
[全部条件、反例、校验漏洞修复及限制](docs/RESEARCH_WORKLOAD_R24.md)。

## R23：输出预算与独立交付校验

新增可选的有界截断恢复和源表独立核算，推理内核及日常部署不变。16 次 hybrid
主测试中，固定 8192 输出上限通过 **8/8**，4096→8192 自适应通过 **7/8**。
A 代码在重生成后漏算无小数金额的分位，公开测试通过仍未通过独立评分；
有界恢复不等于答案可靠，也没有体现稳定加速。

另列 exact B 回归与 A 代码三次重复，全部成功、失败和重试成本均保留。
交付核算仅适配声明的合成台账，未接入 Octop，亦不代替真实 Excel 口径审阅。
[完整条件、结果与限制](docs/TASK_RELIABILITY_R23.md)。

## R22：融合与 exact 路径的实际工具任务对照

在同一 R21 二进制中选择 hybrid / exact 两套计算配置，完成 3 份合成台账和
3 份代码修复题的配对测试，共 12 次任务。固定每轮 4096 输出 token 时，融合通过
4/6、exact 通过 3/6；4 次失败耗尽输出预算，另有 1 次 exact 台账任务自然结束但
SQL 去重错误。**保持参考数值不等于业务答案必然正确，小样本计数也不能证明质量排名。**

含失败请求的加权 Prefill / Decode：台账融合 1051.52 / 45.79、exact 652.21 / 25.47
token/s；代码融合 574.81 / 45.65、exact 417.77 / 24.33 token/s。Prefill 只计新处理
token，已命中前缀缓存的部分不充作吞吐。完整任务时间同时受模型方案和输出长度影响。
本轮保留融合速度路径与 R21 数值参照，没有改写推理内核、权重或日常部署。

[冻结条件、全部成功和失败、独立复算及单列的预算补测](docs/ROUTE_QUALITY_R22.md)。

## R21：保持参考计算顺序的数据流优化

在 R20 exact-reuse 之上，增加默认关闭的专家任务重排、逐专家逆变换与归约融合，
以及缓存 BF16 投影的小批量 GEMV 布局。保留乘加与变换次序，不额外量化权重。
15,859 个 Prefill 评分位置与 R20 参考首选 token 及全词表原始 logits 指纹一致；
另有逐 token 串行路径的配对检查。有限验证不等于所有输入和并发场景等价。

[开关范围、数值检查、整请求计时与未采用的方案](docs/EXACT_DATAFLOW_R21.md)。
三轮正式对照中，32K 完整请求中位耗时：串行 59.65 → 57.12 秒，MTP 58.01 → 55.02 秒；
18/18 组配对请求均更快且生成 token 一致。日常部署保持原样；R19 快速 hybrid 的数值差异未因本轮消失。

## R20：保持参考数值顺序的专家加速

新增默认关闭的 `GDEC_V2_EXACT_REUSE=1`：保留原 exact 的 FP32 乘加与归约顺序，
通过输入复用、tile 和寄存器优化加速专家 Prefill。512/1K/8K/16K 共 15,859 个
评分位置首选 token 全部一致，同一二进制开关对照的全词表原始 logits 指纹也一致。
这是有限样例的验证，不是全场景证明，亦不表示原 hybrid 已变成 exact 的无损替代。

[原因拆分、算子搜索、完整请求计时及边界](docs/REFERENCE_SPEED_R20.md)。
本轮研究没有自动替换日常部署或改写权重。

## R19：同步上游并融合两套 v2 计算

已整合截至 `c9c5aa6` 的 17 个上游提交，包括连接帧排空、Windows PLE 预取、
共享 KV admission、YaRN 配置、独立 benchmark 和上游 HGN v2。保留本分支
`exact`、aligned MTP、采样/槽位修复与 R18 工具参数校验。

在同一 v2 权重的受控测试中，上游批量专家计算更快；融合候选采用它处理大批次，
短验证继续使用本分支专家路径，并给上游 HT 投影增加固定 split 顺序归约。
32K 输入、128 输出、两次重复的 MTP 完整请求中位耗时，从原分支计算路径的
30.38 秒降至 26.99 秒；上游原版为 28.20 秒。**不同计算路径并非数值等价，
这不代表模型任务准确率提高。** 保守模式仍可独立选择。

三方 MTP 和融合串行共八项办公/代码工具任务均通过独立校验；融合串行与 MTP 的
19 轮消息和输出 token 数一致，MTP 将这两项任务用时分别缩短约 16% / 26%。
融合方案没有在所有任务中跑赢原分支；260K 输入、128 输出时 MTP 仍比自身串行慢
约 3.40 秒。整合后 exact 在 2040 个参考位置首选 token 100% 一致；融合与这个
同量化权重 exact 参考的一致率为 96.275%，不能称为 exact 的无损替代。

Windows 可通过 [配置启动器](tools/start_windows_profile.ps1) 选择 `v2-exact`、
`v2-fork`、`v2-hybrid` 或旧 `w4b`；四个预设在 Windows PowerShell 5.1 / PowerShell 7
均通过配置检查。模型文件仍需放在自己的权重目录。

[整合范围、完整对照、数值边界与验证记录](docs/UPSTREAM_INTEGRATION_R19.md)。
历史阶段的下列表格保留原条件，不应当作 R19 的统一排名。

## 我们相对上游做了什么

| 方向 | 本分支增加或改进的内容 | 当前边界 |
|---|---|---|
| HGN v2 加载 | 与上游 v2 加载/映射共用基础设施，保留本分支布局、qparam 和缺失张量校验以及 exact 解码路径 | 不是所有 HGN 变体；旧 Q4CP 与 GGUF 分派保留 |
| v2 专家计算 | 保留 `exact` 与 grouped 路径；可选融合上游大批次专家，并为上游 HT 投影补充固定 split 顺序归约 | `grouped` 等路径会改变浮点计算，不能称为逐位等价 |
| MTP 数值与状态 | 可选 `aligned` 策略，对齐残差、GDN、QSA 和短验证计算；修复已复现的多行累加差异，补充槽位/检查点保护与采样器修正 | 有限样例通过不等于随机采样、缓存、多槽位全部等价 |
| 普通 Prefill | 延后专家缩放、重排 Q4 读取、PLE 预读、gate/up 与激活融合、归约与 Hadamard 融合 | R10/R12 有同权重、同二进制的开关对照 |
| MTP 前置处理 | 可选 KV-only ingest、融合读取、跳过未使用验证头、tap/RMSNorm 融合、四路原尺寸投影及双输出归一化 | 按形状、槽位和运行库条件启用，保留回退；并非总能缩短完整请求 |
| 工具任务可靠性 | 常见参数 schema 校验、重复参数拒绝、有界诊断；可复现的任务 fixture 和客户端有限重试 | 不是完整 JSON Schema 或约束解码；Octop 需自行接入消费者侧恢复 |
| 研究记录 | 格式/内核检查、数值对照、长输入计时、真实工具循环与失败案例 | 未把局部微核速度或“能加载”当作完整任务质量证明 |

这项工作建立在上游已有的 Windows 移植、OpenAI 风格 API、Q4CP/GGUF、MTP、
PLE、视觉和缓存实现之上；这些不是本分支从零新增的功能。
实现与开关详情见 [累计研究记录](docs/WINDOWS_V2_RESEARCH_CHECKPOINT.md)。

## 权重兼容性：旧格式没有移除

| 权重路径 | 当前代码 | 本分支实测范围 |
|---|---|---|
| `qwen38-flash-next-w4b.hgn` + 旧版 overlay / 外部 MTP | 旧 HGN、Q4CP 解码及串行/批量专家分派保留；仓库 `service.conf` 仍以此为默认 | R19 在 262144 容量、开启视觉塔下完成加载、3 类短任务的串行/MTP 对照、真实 API 和单图识别回归；不等于全部旧格式/长输入组合验证 |
| 其他旧格式 HQ / overlay 组合 | 继承旧容器与 overlay 路径，仍须满足原张量布局与模型结构 | 未逐一验证全部 HQ 文件/组合，不能按文件后缀承诺兼容 |
| `qwen38-flash-next-v2.hgn` + `qwen38-flash-next-ngram.hgn` | 新增 storage 16 / 23 / 24 的已观察布局；主文件含内置 MTP | 当前 Windows 研究主线，有内核、整模型、长输入及工具循环记录 |
| 同结构 GGUF | 继承 GGUF 加载和专家计算分支，Linux 入口仍在 | 本轮 Windows v2 研究未做 GGUF 端到端回归，不能据此声称 Windows GGUF 全面可用 |

代码依据：[HGN 解码](src/hgn.h)、[模型分派](src/gpu/parts/40_model.inc)、
[主程序加载](src/gpu/parts/52_main.inc)。
新 v2 专家核按张量类型选择，旧 Q4CP 不会自动获得下面的 v2 专属提速。
公共采样器与 MTP 逻辑也有修改，因此“保留兼容”不是“旧路径所有行为完全不变”。

v2 的 `NGRAM_FILE` 是 **PLE 查表权重**，不是开启 ngram 推测解码的开关。
测试 v2 时应清空旧 `OVERLAY_FILE`，避免覆盖新权重；清空 `MTP_FILE` 只是不加载
外部草稿，**不会关闭主文件内置 MTP**。参见 [格式和隔离配置](docs/HGN_V2.md)。

## 实测性能与比较口径

测试设备为上述 Windows 11 / 395 / 8060S / 128 GiB 机器。以下是各阶段的历史结果，
不是对最新提交所有开关组合重新做出的统一排行。未修改或重新量化模型文件；
这并不代表所有计算路径的数值和模型质量相同。

### 早期专家优化与上游旧权重组合

三次重复的中位数；上下文容量 16384，单槽位、BF16 KV、greedy、关闭思考/视觉，
无复用 prompt token。单位为阶段 token/s。

| 测项 | 较早 v2 exact | v2 grouped + native HT | 上游实验版本：旧 w4b + quality overlay + 外部 MTP |
|---|---:|---:|---:|
| Prefill，8138 输入 token | 358.45 | 1164.40 | 1397.20 |
| 串行 Decode，128 输出 token | 15.37 | 26.57 | 32.75 |
| MTP Decode，128 输出 token | 15.60 | 27.38 | 32.69 |

`grouped` 的 Prefill 达到较早 `exact` 的 **3.25 倍**、该上游配置的 **83.3%**。
上游对照为 `78a41cc`，较早 exact 为 `1825905`；两边权重、MTP 和执行路径不同，
所以这不是“只改引擎”的对照，也不是最新累计版本对上游的结论。
额外舍入更大的 `grouped-f16` 曾达到 1351.85 token/s（该上游配置的 96.8%），
但不是等价加速或默认设置。[完整条件与数值检查](docs/HGN_V2_GROUPED_OPTIMIZATION.md)

### 后续同一 v2 配置下的受控优化

同一二进制开关对照，固定输入、串行 greedy、128 输出 token、单槽位、
BF16 KV、262144 上下文容量、8192 分块，实际 cached token 为 0。
后续实验沿用 grouped/native HT 等研究配置，并非默认 exact 配置。
每个长度三对，保留慢样本。表中是**逐对耗时降幅的中位数**，不是吞吐增幅。

| 阶段 / 输入 token | Prefill 耗时减少 | 完整请求耗时减少 |
|---|---:|---:|
| R10 / 32768 | 5.34% | 4.69% |
| R10 / 131072 | 6.65% | 6.37% |
| R10 / 260000 | 6.25% | 6.18% |
| R12c / 32768 | 2.264% | 1.861% |
| R12c / 131072 | 2.387% | 2.269% |

这些 Prefill 对照均为 3/3 更快；Decode 并非每次更快。
R10 的 260K 完整请求中位耗时为 **247.659 → 232.758 秒**。
请求时间不含进程启动、模型加载、tokenization 和清理。不同阶段收益不能相加，
也不能直接乘到前一张历史表上。[配置、方法与边界](docs/WINDOWS_V2_RESEARCH_CHECKPOINT.md)

### MTP：Decode 加速不等于任务必然加速

R13 新增两项前置处理开关，在 131072 / 260000 输入下相对关闭它们的 MTP，
完整请求逐对耗时仅减少 0.1667% / 0.1734%；抖动和自动 kernel 选择限制了归因。
**260000 输入、128 输出时，开启它们的 MTP 仍比串行慢 0.2585%，三对均更慢。**
因此尚未实现长输入短输出下稳定的整体收益。

R14 在四个隔离实例中依次运行串行/MTP/MTP/串行，每个实例执行一个办公聚合任务和
一个代码修复任务，共 64 次模型请求。工具实际执行，不是只检查生成的 JSON。

| 场景 | 串行 Decode | MTP Decode | 完成情况 |
|---|---:|---:|---|
| 代码修复 | 22.28 token/s | 40.72 token/s | 两种模式各 2/2 成功；任务平均 96.01 → 51.91 秒 |
| 办公聚合 | 23.05 token/s | 40.55 token/s | 两种模式各 0/2 成功，均在工具协议处失败 |

代码任务平均耗时减少 45.9%，但首次串行 Prefill 波动较大，不能据此声称 MTP 稳定提升
Prefill。办公任务生成了未知工具 `query_ledser`（应为 `query_ledger`）和无效 SQL；
当时 API 又将解析失败映射为 `length`，实际并未耗尽输出预算。
R17 已修复这项错误分类，返回明确的 `invalid_tool_call`；模型工具名/SQL 错误与
任务成功率仍须独立评估，不能把接口修复视为模型能力修复。

工具校验错误现在同时提供工具名、从 0 开始的调用/数组位置及违反的规则；
例如明确指出 `present` 的 `files[2].status` 是未声明字段。Chat Completions 与
Responses 的流式/非流式错误中均附带 `error.details`，诊断不回显参数值。
字段约定、兼容边界和测试命令见 [工具错误诊断](docs/TOOL_ERROR_DIAGNOSTICS.md)。

上述是每种固定场景各两次测试，不是完整 Octop UI 测试或广泛 Agent 排名；
实际最长 prompt 为办公 45496、代码 4114 token，不能称为 256K Agent 测试。
[研究记录与计时定义](docs/WINDOWS_V2_RESEARCH_CHECKPOINT.md)

### R15：双输出归一化已接入，默认关闭

将 R13 的 norm → FP32 → BF16 转换合并为一次 norm，同时保留 FP32 回退和原有舍入。
新增 54 个生产内核用例，累计 241 个内核用例通过；冷启动与前缀复用测试的
448 个对应输出 token，以及已捕获的 MTP 缓存状态和草稿 logits 均与关闭时一致。
这不代表所有输入或所有模型状态都已证明等价。

六次独立启动、32K/128K 各三对完整请求测试**未证明稳定的整体加速**。
逐对完整请求耗时变化的中位数为：32K 增加 **0.471%**，128K 减少 **0.028%**。
独立微测试的局部耗时减少 33.3%，不能作为 Prefill 或任务提速；启动间自动选核
也有差异。因此 `GDEC_MTP_TAP_NORM_DUAL` 保持默认关闭。
[实现、完整请求计时和数值边界](docs/R15_INTEGRATION.md) /
[先前微测试](docs/R15_NORM_OUTPUT_PROBE.md)

### R16：热点复测、微小收益叠加与计时防护

重新剖析专家、GDN、QSA，加入默认关闭的 GU 双缓冲与 down 遍历候选。
微测试约 2.2%–2.4% / 1.5%–2.0% 的局部耗时降幅，未稳定累积为整机收益：
八次独立启动的四组对照中，叠加后的完整请求配对降幅中位数仅为
32K **0.009%**、128K **0.031%**，两轮均一快一慢。不能据此宣称稳定加速。

组合的 20 个块边界残差、完整目标 logits 及 256 个对应生成 token 一致；
正式计时中 2048 个生成 token 也对应一致，但不是全输入/全状态等价证明。
最终内核及策略测试共 251 条 PASS。新增受校验的 indexer 选核固定选项，
并过滤会干扰计时/自动选核的负值及非有限耗时；两项调度候选仍默认关闭。
[全部样本、数值边界和版本区分](docs/R16_PREFILL_RESEARCH.md)

### R17：真实路由、QSA 数据流、GDN 与工具链

完成 144 组模型路由捕获、QSA 实际张量回放、GDN 32 形状分块扫描与 8 形状双投影实验。
专家小 tile 分流、LDS 地址缓存与 GDN 通用替换未得到足够收益，保留负结果。

新增两个默认关闭的开关：`GDEC_QSA_HEAD_INTERLEAVE`、`GDEC_QSA_KV_FUSED`。
相邻 head 调度的局部 QSA 耗时减少 10.6%–18.2%；两次 128K 完整请求分别减少
0.98%/3.02%，短输入结果混合。KV 融合及两项叠加也未证明稳定的普遍收益。
保留慢样本和一次加载超时，没有将微核收益相加或选择性删样本。

24 次正式请求的 3072 个输出 token 与关闭新开关时一致，另有分块 hidden/logits 对照；
252 个内核用例与 72 个 KV 数据流边界用例通过。这是同一量化基线的有限验证。
工具错误分类修复覆盖 Chat/Responses、JSON/SSE，真实预算耗尽仍保留 length/incomplete。
既有串行/MTP 路径的代码任务复测各 2/2 成功，平均 Decode 为 24.18/40.71 token/s，
任务耗时为 83.96/51.96 秒；办公任务各 0/2 成功，另加一次错误反馈仍未在 12 轮内交付。
这些 MTP 对照不是本轮新增 QSA 开关的加速收益。
[四方向结果、Agent 冷/热请求、失败与复算数据](docs/R17_REAL_WORKLOAD_RESEARCH.md)

### R18：从“能生成调用”到核验完整任务

修复合成账库工具误拒绝 CTE `count(*)` 的问题，完善 API 参数校验，并将提交结构
与独立验收标准对齐。客户端仅对明确的 `invalid_tool_call` 最多重新生成两次；
失败响应不执行半截工具调用，超时或网络异常不盲目重放。

开启思考、明确提交结构后，正式合成任务 **5/5 通过**：MTP 的原数据/变更金额办公任务及代码任务，
以及串行办公/代码对照。办公按整数分独立复算，代码分别通过 283 个私有用例。
这是有限固定任务，不是普遍成功率；未重跑 Octop UI 或真实台账 HTML/PPTX，
且同时改变了工具环境和任务配置，不能把收益单独归因于 API 或量化。

[根因、完整结果与边界](docs/R18_TASK_RELIABILITY.md) /
[可运行的合成账库、客户端与离线测试](tools/agent_reliability/README.md)

## 精度、默认值与未完成事项

- 默认 `GDEC_V2_MOE=exact`、native HT 关闭、`GDEC_SPEC_PRECISION=legacy`。
  `exact` 指专家运算保持该 FP32 参考的顺序，不是未量化模型质量保证；
  默认密集 HT/Q6 转 BF16 还有约 7.83 GiB 常驻副本开销。
- `grouped`、`grouped-f16`、native HT、`aligned` 和后续可选融合需显式选择。
  本页高速数据并非出厂默认值。公共采样器修正并非全部由 `aligned` 门控。
- 较早 1020 个 teacher-forced 位置，exact 首选 token 与存储参考一致率 100%，
  grouped 为 87.843%。这是行为一致率，**不是答题正确率**；局部误差小、PPL 接近，
  也不能保证整模型输出或统计任务质量。
- 部分串行/MTP 差异已定位并修复，测试过的有限配置可对齐；
  任意随机采样、warm/cache、多槽位、所有长输入与多模态仍不能承诺全场景等价。
- 最新累计版本的旧权重完整回归、Linux 新路径实机验证、更多办公任务及 Octop 端到端验证、
  长输入短输出 MTP 稳定收益及 R15 持久缓存/多槽位验证仍待完成。

[精度策略](docs/SPEC_NUMERIC_ALIGNMENT.md) /
[专家数值实验](docs/HGN_V2_GROUPED_OPTIMIZATION.md) /
[完整边界说明](docs/WINDOWS_V2_RESEARCH_CHECKPOINT.md)

## Windows 构建与开始使用

使用单独目录检出本分支，准备 Git Bash、TheRock ROCm 工具链及匹配的驱动。
在 Git Bash 中设置 `THEROCK` 为本机工具链目录，再构建：

```bash
git clone --branch codex/qwen38-27b https://github.com/jerrydong1988/Qwenox.git
cd Qwenox
bash build_win.sh
bash build_win.sh api
bash build_win.sh launcher
bash build_win.sh eng-cli
bash build_win.sh v2-test
bash build_win.sh test
```

`api`、`launcher`、`eng-cli` 是主机端构建：仍需 TheRock clang 与 Visual Studio
开发环境，但不要求 HIP 编译器，不复制 GPU 运行库或 kernel 数据库。
`eng-cli` 生成 `build/eng-cli-win.exe`，用于直接检查引擎协议；其余 GPU 目标仍需完整工具链。
API 在引擎尚未就绪时以单槽启动，后台重试 INFO，取得有效容量后恢复实际并发数。
`/health.engine_info_ready` 只表示初始容量协商已完成，不是持续存活探针。

1. 按 [v2 隔离配置](docs/HGN_V2.md) 修改 `service.conf`：主权重、匹配的 PLE sidecar、
   tokenizer，先用短上下文和单槽位。仓库默认配置仍指向旧 w4b，克隆不会自动切换 v2。
2. 在 PowerShell 运行 `.\start_win.exe --check` 检查配置，再运行 `.\start_win.exe`。
   首次完整加载和请求成功是运行验证，单元测试通过不能替代它们。
3. 要复现后续研究配置，按 [R13 参数与限制](docs/WINDOWS_V2_RESEARCH_CHECKPOINT.md)
   在启动前设置进程环境变量；它们不是新增 `service.conf` 键。
   空外部 MTP 文件或 gamma=0 都不表示串行模式。

Windows 当前启动器已设置 `GDEC_GEMM_WMMA` 和 `GDEC_GDN_FUSED`；
不要沿用旧 README 中“Windows 未启用”的描述。实际运行库身份、内存/提交额度、
上下文长度和并发数仍会影响加载与运行，不能由 128 GiB 容量单独推定 256K 多并发可用。

详细构建步骤见 [BUILD.md](BUILD.md)。部分上游文档保留了历史参数、性能和平台结论；
本分支的新路径与验证范围以这里链接的研究记录为准。本仓库未发布全部本地测试清单、
输入捕获和任务驱动，现有构建命令不能一键复现本页全部表格。

## 优化记录与文档导航

| 记录 | 内容 |
|---|---|
| [HGN v2](docs/HGN_V2.md) / [首次验证](docs/HGN_V2_VALIDATION.md) | 格式、加载、配置、早期 Windows 实测和旧权重检查 |
| [首轮内核优化](docs/HGN_V2_OPTIMIZATION.md) | exact / WMMA 探索及被拒绝的精度折中 |
| [顺序保持优化](docs/HGN_V2_EXACT_OPTIMIZATION.md) | 同一 v2 下的 exact 提速与 token 对照 |
| [分组矩阵核](docs/HGN_V2_GROUPED_OPTIMIZATION.md) | grouped/native HT、历史上游对照、数值及任务失败 |
| [MTP 数值对齐](docs/SPEC_NUMERIC_ALIGNMENT.md) | 对齐策略、使用方法与未覆盖范围 |
| [R1–R14 累计记录](docs/WINDOWS_V2_RESEARCH_CHECKPOINT.md) | 已提交实现、长输入性能、工具循环及复现条件 |
| [R15 接入验证](docs/R15_INTEGRATION.md) / [先前微测试](docs/R15_NORM_OUTPUT_PROBE.md) | 默认关闭的实现、数值对照及无稳定整机收益的完整记录 |
| [R16 Prefill 探索](docs/R16_PREFILL_RESEARCH.md) | 热点复测、四组叠加实测、计时异常防护；未证明稳定整机收益 |
| [R17 真实负载探索](docs/R17_REAL_WORKLOAD_RESEARCH.md) | 路由回放、QSA 数据流、GDN 负结果、完整请求与实际 Agent 验证 |
| [R18 任务可靠性](docs/R18_TASK_RELIABILITY.md) | 参数校验、客户端恢复、思考对照、严格业务验收与数据扰动测试 |

继承的格式与使用文档：[快速开始](QUICKSTART.md)、[GGUF](GGUF.md)、
[旧 HGN HQ](HGN-HQ.md)、[HGN 容器](HGN-FORMAT.md)、[MTP](MTP.md)、
[ngram](NGRAM.md)、[并发](CONCURRENCY.md)、[转换](CONVERT.md)、[KLD](KLD.md)。

## 致谢

本项目的实现方式借鉴了 peonist-ai 的 [halogen-flash-server](https://github.com/peonist-ai/halogen-flash-server);`.hgn` 权重容器格式即 halogen 的 checkpoint 容器格式(见 [HGN-FORMAT.md](HGN-FORMAT.md))。感谢 halogen 作者的工作。

GGUF 支持大量参考了 [gufo](https://github.com/gufo-org/gufo)(MIT 许可证):路由专家 F16 WMMA GEMM kernel 移植自其 RoutedF16GEMMKernel(`src/gpu/parts/26_kernels_moe_gguf.inc`),hgn q4cp / GGUF IQ4 的 LUT 解码版沿用同一条流水线(`27_kernels_moe_lut.inc`),GGUF 与引擎张量间的变换语义参考其 reference.cpp(`src/gguf_map.h`);prefill 的 HC 门控融合、生产者 epilogue 直写下一 GEMM 输入等优化也借鉴了 gufo 的做法(对照分析见 [GUFO-GAP.md](GUFO-GAP.md))。

ngram 投机解码的起草思路与两级 prompt 缓存借鉴了开源项目 [llama.cpp](https://github.com/ggml-org/llama.cpp)(MIT 许可证),GGUF 权重与视觉塔(mmproj)直接复用 llama.cpp 的同一份文件;ngram 声明详见 [NGRAM.md](NGRAM.md) 的「来源与声明」一节。

## 许可证

[AGPL-3.0](LICENSE)
