# Windows 日用启动器的 Qwen4-35B-A3B 支持

官方 v0.1.6 开始支持 Qwen4-35B-A3B。自维护启动器根据 HGN 或 GGUF 的模型维度选择引擎。Flash 使用自维护引擎，35B 使用独立目录中的官方 v0.1.8 gfx1151 Windows 引擎、同包 ROCm 运行库和计算内核。两条路径共用启动器、服务地址和原有认证设置。[官方 v0.1.8 发布](https://github.com/IIIIIllllIIIIIlllll/Qwenox/releases/tag/v0.1.8)

## 已验证的启动方案

| 启动器中的方案 | 主权重 | MTP 草稿 | 视觉投影 |
| --- | --- | --- | --- |
| Qwen4-35B-A3B · UD-Q4_K_XL | Unsloth，两分片 | 同目录系列 Q8_0 | BF16 |
| Qwen4-35B-A3B · UD-Q8_K_XL | Unsloth，两分片 | 同目录系列 Q8_0 | BF16 |
| Qwen4-35B-A3B Uncensored · Q4_K_M | OpenUncensored，单文件 | 同系列 Q4_K_M | BF16 |
| Qwen4-35B-A3B Uncensored · Q8_0 | OpenUncensored，单文件 | 同系列 Q8_0 | BF16 |
| Qwen4-35B-A3B Uncensored · HGN HT4 · 1M | wanleung HT4，独立 n-gram PLE 表 | drafter-v2，chain，gamma 4 | 纯文本 |

五个日用方案均采用原生上下文 **1,048,576 token**、单槽、同容量的 BF16 分页 KV 池和 2,048-token 预填充块。`ROPE_FACTOR=1`，每种量化都有独立 API 模型名。GGUF 沿用各自的 MTP 和缓存设置。HGN 使用配套 PLE 和 drafter-v2，并按本机实测配置关闭磁盘 KV 快照、循环状态检查点和 API token 缓存。

35B 分支按 GGUF 的 `qwen4exp` 元数据识别 2048 隐藏维、256 个专家、top-8 和 512 专家中间维度。启动前读取全部分片，检查主干、MTP 及视觉投影的尺寸。内存估算分别计入驻留权重、KV、工作区和余量。PLE 大表从映射文件读取。最终分配由引擎完成。

35B API 使用自维护的鉴权、CORS、Chat Completions、Responses 和 Messages 接口，同一套 Jinja 解释器渲染两种权重的聊天模板。HGN HT4 方案将主权重、PLE 和草稿文件传给引擎，`TOKENIZER_DIR` 指向 HGN 权重旁的 `tokenizer/` 目录。API 从其中的 `tokenizer.json` 加载词表、合并规则及特殊标记，并读取同目录的 `chat_template.jinja`。GGUF 方案继续从主文件读取内嵌词表和 `tokenizer.chat_template`，已有的 HGN 方案也可显式指定兼容的 GGUF 作为分词器。外置 MTP 路径为空时关闭投机草稿。

DeepSeek Harness 和 Zcode 的五个 35B 预设提供 `off`、`low`、`high`、`xhigh`，默认 `high`。DeepSeek Harness 按供应商设置默认值，35B 使用独立的 `Qwenox · Qwen4-35B` 分组（`qwenox-35b`），原 Qwenox 分组的四个旧模型沿用 `medium`。旧 35B 会话可在选择器中重选新组里的同名模型。Zcode 在原供应商内按模型保存档位。

## 构建和安装

使用本分支的 Windows 构建环境编译启动器、内存探针和 35B API。然后将发布页上的 `qwenox-0.1.8-win64.zip` 交给安装工具。该工具校验完整 ZIP 的 SHA-256，并将所需程序、DLL、gfx1151 内核数据库和许可证安装到目标的 `build/qwen4-35b-v0.1.8/`。

```bash
bash build_win.sh launcher
bash build_win.sh web-launcher
bash build_win.sh qwen4-api
python tools/install_qwen4_runtime.py --archive /path/to/qwenox-0.1.8-win64.zip --api build/qwenox-api-35b-win.exe --root /path/to/Qwenox
```

`--root` 指定正式部署根目录。启动器和探针使用本分支重新构建的 `start_win.exe`、`launcher_settings.exe` 和 `build/qwenox-memory-probe.exe`。单独运行安装工具时，原有服务配置和启动方案由启动器继续管理。

## 验证与后续同步

2026-12-10，四个 GGUF 方案先在 256K 完成初次验证。每个方案都加载了独立 MTP 和输出维度 2048 的视觉投影，文字短请求均返回 `42` 和 `stop`。两种 Flash 方案也各完成了一次短请求。四份 GGUF 的模板与 Python Jinja2 逐字节对照共 108 项，全部通过。[256K 验证数据](benchmarks/qwen4-35b-windows-20261210.json)

同日将五个 35B 方案切到原生 1M 后，逐个从启动器启动。API 报告的单请求上下文和 KV 池均为 1,048,576，五套权重均完成文字短请求，草稿提议均出现在引擎日志中。DeepSeek Harness 和 Zcode 的已保存连接共通过十组模型列表与聊天检查，四套 GGUF 均正确识别红色测试图。测试覆盖 1M 的启动分配和短请求；完整长度提示的生成质量未评测。部署目录的 `deployment-qwen4-1m-20261210.json` 记录了各方案、实测分配和程序校验值。

HGN HT4 改用自己的分词器目录后，在日用启动器上通过了一次短请求，返回 `42` 和 `stop`。引擎报告 1,048,576 token 的上下文和 KV 池，并用 gamma 4 提议了 4 个草稿 token，接受了 1 个。实际加载路径和程序校验值见部署目录的 `deployment-qwen4-hgn-tokenizer-20261210.json`。

后续上游同步优先核对新模型、权重与 KV 格式、聊天模板和 API 能力。升级 35B 引擎时，同时核对官方发布 SHA、配套 HIP 库、INFO/GEN 协议和内存估算，再通过正式启动入口验证对应权重。模板对照可用 `tools/qwen4_template_ab_test.py --gguf FIRST_SHARD` 重跑。
