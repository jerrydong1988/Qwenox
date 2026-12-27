# 2026-11-15 单部署清理与 Harness 配置

已移除 `C:\Users\Jerry\llama.cpp\Qwenox-qwen27`。日常仅保留主目录 `C:\Users\Jerry\llama.cpp\Qwenox`、一个桌面启动入口、三套模型配置，共用 API `http://127.0.0.1:18861/v1`。管理页为 8729，每次加载一个模型。

清理前核对进程、桌面/开始菜单/启动项入口、计划任务、三个方案、LlamaServerManager 及历史配置过的八个 Harness，未发现活动配置依赖旧目录或 18871。旧目录 build 下 261 个运行文件（211,704,649 字节）与主目录逐文件 SHA-256 相同。模型权重均在部署目录之外，未作改动。

## Harness

根据历史会话定位并实查了八个客户端，它们原有 Qwenox 地址本来就是 18861，本次没有虚构端口迁移。DeepSeek Harness、OpenCode、Hermes、ZCode、WorkBuddy AI、Octop、GitHub Copilot 新增以下模型条目：

- `qwen3.8-27b-hgn`：27B HGN，8K，纯文本。
- `qwen3.8-flash-next-gguf`：Flash GGUF，8K，纯文本。

原 Flash 条目、默认模型、供应商内部标识、其他供应商和凭证保留。新模型输出上限为 2048（Hermes 延续其现有上下文元数据结构）；存在独立输入上限时设为 6144。五个文本配置通过解析与精确语义差异检查；Octop/Copilot SQLite 完整性检查通过，其他行/表内容未改变。Copilot 钥匙串未操作。

OpenCode CLI 已实际列出三个 Qwenox 模型。没有逐个执行七个客户端的 GUI Agent 会话；已打开的客户端可能需要重开以刷新配置。Cursor 的 `openAIBaseUrl` 正确，但当前存储未找到 Qwenox 模型条目，因此保留设置，未声称其原生推理已验证。

客户端模型选项必须与启动器当前运行方案一致；更改请求 model ID 不会自动切换服务端模型。

## 清理后的实际验证

| 主目录方案 | API / 上下文 | 算术 | 工具调用 | 固定种子 | 实时/历史指标 |
| --- | --- | --- | --- | --- | --- |
| Flash HGN | 18861 / 262144 | 2/2 | 通过 | 3次一致 | 通过 |
| 27B HGN | 18861 / 8192 | 2/2 | 通过 | 3次一致 | 通过 |
| Flash GGUF | 18861 / 8192 | 2/2 | 通过 | 3次一致 | 通过 |

以上均在旧目录删除后，通过主目录网页启动器启动真实模型并请求各自 model ID。模型身份、实际进程和 HIP/BLAS DLL 路径已核对，停止后端口释放。这是短请求验证，不代表完整长上下文质量或性能评测，也不将三次一致推广为所有请求严格确定。

最终默认 service.conf 按原字节恢复（SHA-256 `d5202a2c2e2e5e95ac6468d30b8bb14a375b2ecf29c890f613d3ddbb74f33536`），默认 Flash HGN；模型停止，网页启动器打开。原请求记录保留，追加18条验证请求。四个程序和三个方案文件哈希未变。

## 回滚

必要备份位于 `C:\Users\Jerry\llama.cpp\Qwenox\backups\retire-qwen27-20261115T142402Z`，包含当前统一部署程序/配置/入口、七个客户端原配置或一致性数据库快照、旧27B目录独有的配置/请求历史/缓存/日志及历史说明。没有保留另一套完整重复部署。含凭证的备份仅留本机，不加入仓库。

`restore-current-main.ps1` 用于恢复当前统一部署，不覆盖新增请求记录/缓存，不重建旧目录。`restore-harness.py` 可在退出指定客户端后单独恢复其原配置。更早稳定程序仍保留于主目录既有备份，原旧版回退脚本已修正，避免恢复指向不存在27B目录的快捷方式。备份清单与脚本语法已校验；未为了测试回退而覆盖当前正常配置。

机器可读结果：[deployment-retirement-20261115.json](benchmarks/deployment-retirement-20261115.json)。本机原始测试结果位于 `build/retire-qwen27-20261115/`，不加入版本控制。
