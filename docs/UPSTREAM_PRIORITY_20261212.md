# 2026-12-12 官方更新移植记录

官方主线从 `90c4100` 前进到 `3b6291a`，两项新增提交均已移植到自维护分支 `codex/qwen38-27b`，本轮基线为 `173f15e`。官方最新发行版仍为 v0.1.8，`hgn-hq` 和 `ui/usage-chart-hover-tip` 的提交均已包含在主线中。[官方提交区间](https://github.com/IIIIIllllIIIIIlllll/Qwenox/compare/90c4100c23905d2116c3a37971c172ca23209e8b...3b6291a30ac6647ff55f5f428776ea38705cee62) · [v0.1.8](https://github.com/IIIIIllllIIIIIlllll/Qwenox/releases/tag/v0.1.8)

## 请求采样日志

默认 API 和 35B API 都在 `REQ <id> start` 行记录发给引擎的参数。补齐默认值、应用服务端覆盖、限制输出预算之后，再记录最终的贪心或采样模式、温度、top-k、top-p、min-p 和种子来源。偏置只记录项数。浮点字段保留可还原相同单精度数值的精度。当前分支的协议使用 `PENALTY`，日志按实际命令记录，未引入上游的 `REPEAT` 采样策略。[官方提交 3b6291a](https://github.com/IIIIIllllIIIIIlllll/Qwenox/commit/3b6291a30ac6647ff55f5f428776ea38705cee62)

## 内嵌 HT4R 的 GGUF 显存预估

启动器和 `gguf_ls.py` 按每 128 个元素 64 字节计算类型 257 的张量。Windows 探针统计专家、稠密权重和旋转参数，排除映射在主机上的 PLE 表。35B 路径识别官方转换工具生成的融合专家矩阵，检查层数、形状和旋转参数。自维护 Flash 引擎缺少 HT4R 内核，启动器为这类文件显示估算值并阻止启动。HGN HT4 沿用原有加载路径。[官方提交 77a5630](https://github.com/IIIIIllllIIIIIlllll/Qwenox/commit/77a5630de3b2b5bf978bc696f77b28323fd98b84) · [官方 HT4R 封装格式](https://github.com/IIIIIllllIIIIIlllll/Qwenox/blob/1b08e02ebe85a217599e4405bf3a7afca2e8884b/tools/gguf/gguf_ht4r_embed.py)

## 验证结果

- Windows 下编译了两套 API、原生启动器、设置程序和显存探针。两套 API 分别通过 11 个采样用例，逐条核对请求日志与模拟引擎收到的 `GEN` 命令。使用七个日用预设的真实分词数据，新旧 API 在贪心和固定种子采样下的 14 组命令逐字节一致。
- 单槽和双槽断连测试各通过 49 项检查，API 鉴权 88 项、Responses 推理 158 项、工具调用续写 395 项、启动器鉴权 36 项均通过。
- 九个预设的新旧内存探针结果一致。七个预设成功读取权重。27B HGN 和 Flash GGUF UD-IQ4_XS 的主文件在原路径缺失，两版探针均报告不可用。
- 本地 44 个 GGUF 文件中未检出类型 257。测试用合成 GGUF 检查分片、截断、无效网格、旋转参数和整套 40 层融合专家的字节数，并通过启动器 HTTP 接口和原生预检验证 Flash 限制。本轮验证覆盖主机侧代码，未进行 GPU 推理或吞吐测试。[验证数据](benchmarks/upstream-priority-20261212.json)
