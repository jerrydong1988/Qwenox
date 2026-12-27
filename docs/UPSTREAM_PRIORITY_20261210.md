# 2026-12-10 官方更新移植记录

官方仓库已恢复更新。以 12 月 2 日审查的 `75ad85f`（v0.1.5）为起点，到 `90c4100` 共新增 120 个可达提交，其中有一次历史合并。最新发布版 v0.1.8 位于 `1b08e02`，其后一个提交优化 Qwen4-35B 的预填充。另两个官方分支的尖端均已包含在 main 中。自维护分支 `codex/qwen38-27b` 本轮起点为 `f1c404f`。[官方提交区间](https://github.com/IIIIIllllIIIIIlllll/Qwenox/compare/75ad85f3e35826f6f582a57cbe88d5d080ab7582...90c4100c23905d2116c3a37971c172ca23209e8b) · [v0.1.8](https://github.com/IIIIIllllIIIIIlllll/Qwenox/releases/tag/v0.1.8)

## 已移植

| 官方来源 | 自维护分支的变化 |
| --- | --- |
| [69bc322](https://github.com/IIIIIllllIIIIIlllll/Qwenox/commit/69bc322) | 双槽遇到客户端重写消息尾部时，可按共同前缀选回该会话原先的槽位。关闭磁盘快照、开启 RAM 检查点时，只保留最新消息边界和本地已有的重试切点，并在分页会话结束时保存可恢复状态。沿用配置的 RAM 检查点数量。 |
| [d0f780a](https://github.com/IIIIIllllIIIIIlllll/Qwenox/commit/d0f780a) | QSA 稀疏注意力的块号扩至 32 位，零掩码填充使用可读的有效块。接入分支现有的分页 K/V 地址转换，修正不足四行的边缘批次和尾部选块偏移，并同步引擎与启动器的工作区估算。该路径仍由 `GDEC_QSA_UNION` 显式启用。 |
| [3aeff62](https://github.com/IIIIIllllIIIIIlllll/Qwenox/commit/3aeff62)、[f955e77](https://github.com/IIIIIllllIIIIIlllll/Qwenox/commit/f955e77)、[8b5e61a](https://github.com/IIIIIllllIIIIIlllll/Qwenox/commit/8b5e61a) | Windows、Linux 启动器和 benchmark 为 GGUF 首选权重内嵌词表，加载失败时依次尝试外置词表和随包词表。benchmark 默认按启动器的权重格式标记选择模型，显式覆盖仍优先。 |
| [56b0642](https://github.com/IIIIIllllIIIIIlllll/Qwenox/commit/56b0642) | Windows 图像解码诊断转义不可打印字节。HTTP 错误保留结构化详情并替换非法 UTF-8。连接线程关闭自己的套接字并归还连接额度。 |
| [185fbc9](https://github.com/IIIIIllllIIIIIlllll/Qwenox/commit/185fbc9) | 接受率只累计实际提交的草稿 token。普通串行回退及冷却输出不进入接受数。服务结束日志使用整次请求的计数，覆盖检查点将生成拆成多个阶段的情况。 |

## 验证

- Windows gfx1151 的 GPU 内核套件通过 267 项检查。分别对连续 KV 和逆序映射的分页 KV 测试绝对块号 65535、65536，注意力输出与低地址参考逐位相同。这项检查只平移地址，没有运行长上下文吞吐测试。
- 使用本机三分片 Flash-Next-Uncensored Q4_K_M 和配套 MTP，通过隔离的原生启动器运行基线和候选。相同的双槽驱逐场景下，恢复量从 320 增至 325 个 token，续写结果相同。2053-token 稀疏预填充及非整组续写也生成了相同的 token。
- N-gram 验证中实际接受 6/6 个草稿并串行回退 1 次，旧协议计数推得 7/6，候选为 6/6。另一组实际接受 3/6 并回退 4 次，候选为 3/6。贪婪和采样 MTP、链式草稿的输出均做了基线对照。
- 同时提供 GGUF 和刻意不同的外置测试词表，原生启动器对 `Q` 的分词从外置词表的 `1105` 改为权重内嵌的 `48`。候选的短算术请求返回 `42`，以 `stop` 结束。另覆盖词表回退、benchmark 格式选择、API 鉴权、连接断开、持久 token 缓存和启动内存估算。WSL 用隔离的替身进程核对了 Linux 启动器传给 API 的实参。[数值与逐提交取舍](benchmarks/upstream-priority-20261210.json)
- 在 HGN 与 GGUF 权重均存在、外置词表目录缺失的隔离配置中，`gdec-bench run` 按 GGUF 标记加载实际权重，完成 32-token 预填充和三个短解码用例。
- 当天的 UD-IQ4_XS 和 27B HGN 预设所指权重文件均不可用。真实推理对照使用了上述 Uncensored 三分片。Flash HGN 另通过了读取真实权重元数据的内存估算检查。

## 其余主要改动

- 本机 Qwen4-35B-A3B GGUF 的元数据为 2048 隐藏维、256 个专家、每次选 8 个。当前 Flash 路径使用 2560 隐藏维、512 个专家、每次选 10 个。35B 需一并适配模型加载、路由、MTP、视觉投影、聊天模板及检查点尺寸。近期的 35B 优化和 HT4R 内核留在该适配范围内。
- NVFP4 KV 和主干、MTP 混合精度牵涉 KV 页、快照身份及容量预估。采样链替换会影响随机种子重放、惩罚窗口和返回的 logprobs。这些改动需要各自的数值兼容性验证。
- 自维护分支通过 Windows 适配器记录读取专用显存并区分主机内存，已有 HGN 外置 MTP 入口。官方 D1b 修复针对的延迟 BF16 写回状态在本分支不存在。完整分组还列出了功耗策略、界面、版本标记及历史合并。

在本次选择性移植之后，Windows 日用启动器另行接入了官方 35B 运行时。四种本地 GGUF 均已完成实际启动和短请求验证。[35B 配置和部署记录](QWEN4_35B_WINDOWS.md)
