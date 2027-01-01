# Windows 日用启动器的 Qwen4-35B-A3B 支持

自维护启动器按 HGN 或 GGUF 的模型维度选择引擎与 API。Windows 版本化安装读取根目录的 `runtime.json`。Flash 与 35B 共用 [Qwenox c44d39d4](https://github.com/IIIIIllllIIIIIlllll/Qwenox/commit/c44d39d49ccbf22ca0eabd2be4d2f9ee6d16fc2e) 的 gfx1151 引擎，分别配套原有两种定制 API。保留原服务地址、认证设置和各自的快照目录。

工具调用仍默认使用 XML。独立测试用的 [35B 双格式模板](QWEN4_35B_DUAL.md) 需要匹配版本的 API 和单独的分词器副本，日用配置不会自动加载。

## 已验证的启动方案

| 启动器中的方案 | 主权重 | MTP 草稿 | 视觉投影 |
| --- | --- | --- | --- |
| Qwen4-35B-A3B · UD-Q4_K_XL | Unsloth，两分片 | 同目录系列 Q8_0 | BF16 |
| Qwen4-35B-A3B · UD-Q8_K_XL | Unsloth，两分片 | 同目录系列 Q8_0 | BF16 |
| Qwen4-35B-A3B Uncensored · Q4_K_M | OpenUncensored，单文件 | 同系列 Q4_K_M | BF16 |
| Qwen4-35B-A3B Uncensored · Q8_0 | OpenUncensored，单文件 | 同系列 Q8_0 | BF16 |
| Qwen4-35B-A3B Uncensored · HGN HT4 · 1M | wanleung HT4，独立 n-gram PLE 表 | drafter-v2，chain，gamma 4 | 配套视觉塔 |

五个日用方案均采用原生上下文 **1,048,576 token**、单槽、同容量的 BF16 分页 KV 池和 2,048-token 预填充块。`ROPE_FACTOR=1`，每种量化都有独立 API 模型名。GGUF 沿用各自的 MTP 和缓存设置。HGN 使用配套 PLE 和 drafter-v2，并按本机实测配置关闭磁盘 KV 快照、循环状态检查点和 API token 缓存。

35B 分支按 GGUF 的 `qwen4exp` 元数据识别 2048 隐藏维、256 个专家、top-8 和 512 专家中间维度。启动前读取全部分片，检查主干、MTP 及视觉投影的尺寸。内存估算分别计入驻留权重、KV、工作区和余量。PLE 大表从映射文件读取。最终分配由引擎完成。

35B API 使用自维护的鉴权、CORS、Chat Completions、Responses 和 Messages 接口，同一套 Jinja 解释器渲染两种权重的聊天模板。HGN HT4 方案将主权重、PLE 和草稿文件传给引擎，`TOKENIZER_DIR` 指向 HGN 权重旁的 `tokenizer/` 目录。API 从其中的 `tokenizer.json` 加载词表、合并规则及特殊标记，并读取同目录的 `chat_template.jinja`。GGUF 方案继续从主文件读取内嵌词表和 `tokenizer.chat_template`，已有的 HGN 方案也可显式指定兼容的 GGUF 作为分词器。外置 MTP 路径为空时关闭投机草稿。

DeepSeek Harness 和 Zcode 的五个 35B 预设提供 `off`、`low`、`high`、`xhigh`，默认 `high`。DeepSeek Harness 按供应商设置默认值，35B 使用独立的 `Qwenox · Qwen4-35B` 分组（`qwenox-35b`），原 Qwenox 分组的四个旧模型沿用 `medium`。旧 35B 会话可在选择器中重选新组里的同名模型。Zcode 在原供应商内按模型保存档位。

## 构建和安装

在 Git Bash 中分别构建本分支的启动器、探针与两套 API。35B 引擎固定在上面的官方提交，在对应的独立源码目录中运行其 Windows 构建入口。使用同一套 SDK 的头文件、编译器和运行库。Linux 量化工具使用该提交的 `tools/gguf/gguf_ht4_patch.hip` 和配套头文件。

```bash
bash build_win.sh launcher
bash build_win.sh web-launcher
bash build_win.sh qwen4-api
```

### 版本化运行时

从干净的暂存目录组包。Windows 的 Web 预检、`start_win.exe --check` 和正式启动共享 `src/windows_runtime.h`。主程序位于 `build/runtime/<短提交>/`，包含 `qwenox-engine-win.exe`、`qwenox-api-35b-win.exe`、`qwenox-api-flash-win.exe` 和匹配的 DLL、rocBLAS、hipBLASLt。旧引擎和它原有的运行库、独立 Flash API 副本在 `build/legacy/`。仅在启动器进程设置 `QWENOX_FLASH_LEGACY=1` 即可回退 Flash，退出后移除此变量。35B 不受影响。清单缺失或失效时，版本化安装拒绝启动，不回退到同名文件。

更新时在仓库运行下列 PowerShell 示例。变量分别指向已验证的上游引擎目录、已编译的两个启动器所在目录、API、完整提交和不存在的输出目录。工具要求 Python 3.12 或以上。只在验证后切换整个包。首次从旧布局迁移时 `--legacy` 和 `--utilities` 均指向原 build，Flash API 的输入文件为 `gdec-api-win.exe`。

```powershell
python -B -X utf8 tools/package_windows_runtime.py assemble --current $engineDir --commit $commit --launchers $launchers --legacy "$install/build/legacy" --utilities "$install/build" --flash-api $flashApi --api-35b $api35b --destination $stage
python -B -X utf8 tools/package_windows_runtime.py verify $stage
python -B -X utf8 tools/windows_runtime_test.py
```

完整校验包括两组运行库、内核库及辅助程序。快照后缀保留 `qwen4-35b-<短提交>` 和 `flash-<短提交>`，实际路径不随本次目录调整而变更。`tools/install_qwen4_runtime.py` 仅用于旧版 v0.1.8 归档。

### 采样、精度和监控

- 在请求参数覆盖页保存并切换方案。使用 `/v1/models` 列出的 `模型名-方案名` 只为单个请求选择方案。裸模型名与未知后缀使用全局表。管理写入沿用管理密钥检查。
- 35B 的 `GGUF_NATIVE=bf16` 默认保留 BF16，`1` 为混合模型重编码，`0` 将非 Q8_0 矩阵重编码为 q8g32。`ROUTER_Q8=0` 默认保留 Router 原始精度。两项均在下次加载时生效。
- 运行时内存页每 1.5 秒获取一次 `/kv` 快照，显示页池、共享页和各槽位的进度。直接访问启用鉴权的 API 时需提供现有凭据。
- 使用 `python tools/api_preset_id_test.py --api <API程序>` 对两套 API 分别验证模型后缀、实际采样命令和四类接口。

### 图片复用、预填充保护与内存

- 35B 引擎按图像内容复用视觉嵌入，API 在各自进程内缓存预处理结果。缓存命中仍计入单请求的图像预算。图像末尾可作为 35B 的检查点边界，能否复用还取决于最小检查点长度和图像是否一致。
- Windows 启动器仅在引擎和 API 都达到就绪状态后，对预填充停滞退出码 86 尝试一次恢复。会话的两个自管子进程一起重启，重试日志另加 .retry 后缀。主动停止、端口占用、其他退出码及重试失败均不会再重启。正在处理的请求可能需要调用方重新发送。
- Flash 在预分配池放不下整个权重集时，改为按张量申请空间。单个张量保持连续，已分配的池优先使用。不修改现有预设或系统显存设置。
- 本地验证工具为 tools/power/power_guard.py。使用 --abort-on-violation 包裹独立测试进程。保留 110 W 持续目标、超过 120 W 连续 3 秒和达到 95 °C 连续 5 秒的中止条件，补充芯片最高温度超过 100 °C 立即中止。传感器缺失视为异常。此工具按需运行，未安装常驻服务。

## 验证与后续同步

2026-12-10，四个 GGUF 方案先在 256K 完成初次验证。每个方案都加载了独立 MTP 和输出维度 2048 的视觉投影，文字短请求均返回 `42` 和 `stop`。两种 Flash 方案也各完成了一次短请求。四份 GGUF 的模板与 Python Jinja2 逐字节对照共 108 项，全部通过。[256K 验证数据](benchmarks/qwen4-35b-windows-20261210.json)

同日将五个 35B 方案切到原生 1M 后，逐个从启动器启动。API 报告的单请求上下文和 KV 池均为 1,048,576，五套权重均完成文字短请求，草稿提议均出现在引擎日志中。DeepSeek Harness 和 Zcode 的已保存连接共通过十组模型列表与聊天检查，四套 GGUF 均正确识别红色测试图。测试覆盖 1M 的启动分配和短请求；完整长度提示的生成质量未评测。部署目录的 `deployment-qwen4-1m-20261210.json` 记录了各方案、实测分配和程序校验值。

HGN HT4 改用自己的分词器目录后，在日用启动器上通过了一次短请求，返回 `42` 和 `stop`。引擎报告 1,048,576 token 的上下文和 KV 池，并用 gamma 4 提议了 4 个草稿 token，接受了 1 个。实际加载路径和程序校验值见部署目录的 `deployment-qwen4-hgn-tokenizer-20261210.json`。

后续上游同步优先核对新模型、权重与 KV 格式、聊天模板和 API 能力。升级 35B 引擎时，同时核对官方发布 SHA、配套 HIP 库、INFO/GEN 协议和内存估算，再通过正式启动入口验证对应权重。模板对照可用 `tools/qwen4_template_ab_test.py --gguf FIRST_SHARD` 重跑。
