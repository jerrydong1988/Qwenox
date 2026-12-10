# Windows 日用启动器的 Qwen4-35B-A3B GGUF 支持

官方 v0.1.6 开始支持 Qwen4-35B-A3B。自维护启动器根据 GGUF 中的模型维度选择引擎。Flash 继续用自维护引擎，35B 使用独立目录中的官方 v0.1.8 gfx1151 Windows 引擎、同包 ROCm 运行库和计算内核。两条路径共用启动器、服务地址和原有认证设置。[官方 v0.1.8 发布](https://github.com/IIIIIllllIIIIIlllll/Qwenox/releases/tag/v0.1.8)

## 已验证的启动方案

| 启动器中的方案 | 主权重 | MTP 草稿 | 视觉投影 |
| --- | --- | --- | --- |
| Qwen4-35B-A3B · UD-Q4_K_XL | Unsloth，两分片 | 同目录系列 Q8_0 | BF16 |
| Qwen4-35B-A3B · UD-Q8_K_XL | Unsloth，两分片 | 同目录系列 Q8_0 | BF16 |
| Qwen4-35B-A3B Uncensored · Q4_K_M | OpenUncensored，单文件 | 同系列 Q4_K_M | BF16 |
| Qwen4-35B-A3B Uncensored · Q8_0 | OpenUncensored，单文件 | 同系列 Q8_0 | BF16 |

四个方案均设为单请求 262144 token、单槽、2048-token 预填充块，使用 BF16 分页 KV。模型元数据中的原生上下文为 1048576，方案使用原生 RoPE。每种量化都有独立 API 模型名和 token 缓存文件。35B 的磁盘 KV 快照位于所选缓存根目录的 `qwen4-35b-v018` 子目录。

35B 分支按 GGUF 的 `qwen4exp` 元数据识别 2048 隐藏维、256 个专家、top-8 和 512 专家中间维度。启动前读取全部分片，检查主干、MTP 及视觉投影的尺寸。内存估算分别计入驻留权重、KV、工作区和余量。PLE 大表从映射文件读取。最终分配由引擎完成。

35B API 使用自维护的鉴权、CORS、Chat Completions、Responses 和 Messages 代码，并通过官方同版本的 Jinja 解释器渲染模型文件中的 `tokenizer.chat_template`。启动器把选中的模型文件同时传给推理引擎和 API。外置 MTP 路径为空时关闭投机草稿。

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

2026-12-10 在 Windows gfx1151 上通过正式安装的程序验证了四个 35B 方案。每个方案都加载了独立 MTP 和输出维度 2048 的视觉投影，文字短请求均返回 `42` 和 `stop`。两种 Flash 方案也各完成了一次短请求。四份 GGUF 的模板与 Python Jinja2 逐字节对照共 108 项，全部通过。[验证数据](benchmarks/qwen4-35b-windows-20261210.json)

后续上游同步优先核对新模型、权重与 KV 格式、聊天模板和 API 能力。升级 35B 引擎时，同时核对官方发布 SHA、配套 HIP 库、INFO/GEN 协议和内存估算，再通过正式启动入口验证对应权重。模板对照可用 `tools/qwen4_template_ab_test.py --gguf FIRST_SHARD` 重跑。
