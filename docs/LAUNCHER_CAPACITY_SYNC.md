# 启动器容量联动与客户端同步

此功能用于维护中的 Windows 启动器。每个方案仍只启动一个模型服务；API 模型 ID 与方案显示名称相互独立。

## 上下文与并发

- `MAX_CONTEXT` 是单请求的输入与输出合计上限，不按并发数平均分配。
- `KV_POOL_MODE=auto` 为每路预留完整窗口，分页池为 `MAX_CONTEXT × PARALLEL`。修改窗口或并发时联动更新池大小。Flash HGN 和 GGUF 不再共用 512K 总池硬限制。
- `KV_POOL_MODE=shared` 使用明确的共享池大小，至少容纳一条最大窗口。池小于各路窗口之和时，界面提示长请求可能排队。每路窗口上限保持原值。
- `KV_POOL_TOKENS=0` 在自动模式下按上下文乘并发计算；在自定义共享模式下表示一条最大窗口。

例如 Flash 的 256K、两路并发，对应每路 262144 tokens、总池 524288 tokens。无需将单请求窗口改成 512K。

27B HGN 由权重头部识别，文件名可以改变。维护分支支持分页 KV、共享池和最多 8 路并发；多路必须开启分页。当前后端单请求最多 262144 tokens、物理总池最多 524288 tokens、prefill 分段不超过 512。这是其独立 FP32 后端的实现范围，不能通过忽略内存警告扩展。网页保存及原生启动时均校验，Flash 专用开关和不支持的检查点设置仍隐藏。

容量计算不等同于长上下文质量或速度保证。27B 的 FP32 KV 按最大窗口预分配；256K 主模型 KV 约32 GiB，启用 MTP 后再增加约2 GiB，另需权重、状态和工作区。27B 的 MTP 草稿长度支持 1–3，预填充速度与生成速度分别评估。

## 设备内存预算

推理页读取实际权重元数据，显示权重、KV、工作区、预留及总预算，修改上下文、并发或总池后重新计算。

- Flash 根据实际 HGN/GGUF 张量布局、BF16/FP32 KV、BTV 转置副本、MTP、预填充分段和每路状态计算；工作区分配公式与维护分支引擎保持一致。
- 27B 单独按 FP32 主模型、MTP 或 DFlash2 的 KV 平面计算，包含每路状态、草稿保护页及有界 WMMA 工作区。不会将它当成 Flash 的 BF16 布局。27B 采用独立分配器，界面中的预算仅作驻留参考，不表示它也有 Flash 的单块 arena。
- Windows 预算取实际 AMD 设备专用内存容量与 `GDEC_ARENA_CAP_GB` 的较小值；后者沿用引擎默认 95 GiB。Flash 的可选 arena 预留沿用 `GDEC_ARENA_SLACK_GB`（默认 4 GiB），预算紧张时缩减。该预估不是驱动实时空闲内存保证，其他程序的占用仍可能导致实际分配失败。
- **超过主 arena 预算只警告，允许保存和启动**，包括 Flash 的 512K × 2 路 = 1M 总池。95 GiB 是单块 arena 上限，不是整个引擎的内存上限；原有分配器可继续通过额外 `hipMalloc` 分配，可能使用共享内存。不能将超过 95 GiB 的估算直接等同于 OOM。
- 启动时重新读取元数据并记录警告；实际启动是否成功由引擎分配结果决定。结构不支持的参数或无法读取必要元数据仍会明确报错。内存估算不是峰值承诺，启动成功也不代表任意长度、图片或并发工作负载都能运行。
- `/api/memory-plan` 为只读草稿预估接口，不保存配置、不初始化 GPU，也不读取或返回 API Key。网页通过短时 `build/qwenox-memory-probe.exe` 检查权重，结束后释放全部检查状态；结果按配置、权重和程序时间戳缓存。临时 IPC 文件不含密钥并在结束时删除。未就绪的权重路径不阻止先保存方案。

1M 总池与 1M 单请求不同；本轮仅验证 8K、32K 实际输入，未进行 256K、512K 或 1M 长输入验证。

“首次输出等待上限”对应 `GDEC_API_FIRST_TOKEN_TIMEOUT_S`，默认 1800 秒，允许 1–86400 秒。API 对从请求发送给引擎到第一个输出 token 的等待设定此上限；进度消息和心跳不会延长它。首个输出之后仍使用原有 300 秒 token 间隔超时。长预填充方案需要设置足够的等待时间；客户端自身的总时限、读取超时及排队等待不由此项控制。`/health` 的 `timeouts` 字段可核对生效值。

## 客户端同步

在推理页点击“保存并检查客户端容量”，或先保存配置，再打开“客户端同步”：

1. 检查已有客户端配置，按当前 `API_MODEL` 和本地 API 地址匹配已有模型。
2. 查看容量、输入预算及匹配的容量后缀名称如何变化，选择要更新的客户端。默认同时同步 API Key，可取消勾选以仅同步容量。
3. 应用变更。每个客户端先备份，再原子替换文本配置或以 SQLite 事务更新模型字段。

支持 DeepSeek Harness、OpenCode、Hermes、ZCode、WorkBuddy AI、Octop 和 GitHub Copilot 的当前本地配置结构。未安装、未登记该模型、地址不同、结构未知或不可写的客户端会明确跳过或报告失败。Cursor 当前没有自动同步适配器。

同步保留现有输出预算；若缩小窗口导致原输出预算不再适用，则将其缩小到不超过新窗口的四分之一。具有独立输入预算的客户端设为“窗口减输出预算”。Hermes 延续其现有模型上下文元数据结构。不修改供应商内部 ID、模型 wire ID、默认选择或其他供应商，也不创建新的供应商。

API Key 属于本机设置，对此 API 地址下的所有模型生效。DeepSeek 更新供应商 Authorization 头，OpenCode、Hermes、ZCode 更新供应商密钥，WorkBuddy 更新该地址下全部模型条目，Octop 更新供应商数据库字段，Copilot 更新该供应商的 Windows 凭据管理器条目。其他供应商的凭证保留。Hermes 若将此地址交给外部命令、环境变量或凭据池管理，会跳过并提示先调整凭据来源。

预览后文件、原凭证或启动器已保存密钥变化会拒绝应用，要求重新检查；运行中的模型、上下文或密钥与已保存配置不一致时，先重启模型再同步。部分客户端失败时，界面逐项显示结果；成功项保留，可关闭失败的客户端后重新检查。客户端可能需要重开才能刷新配置。

服务启动后可点击“验证客户端连接”：重新读取各客户端已保存的凭据，请求模型列表并发送短文本生成请求，逐项展示结果。请求仅发往当前本机地址，不使用代理，也不跟随重定向；这不等同于在各 Harness GUI 中执行完整 Agent 会话。

同步只能从绑定回环地址的启动器调用；接口检查来源及回环 Host。接口不接受自定义文件路径或用户目录，不将密钥放入预览、响应、日志、命令行或 IPC JSON 文件。启动器只通过辅助进程环境传递密钥；预览版本号不使用密钥哈希。

## 回滚与构建

每次实际同步的备份位于部署目录 `backups/harness-sync-时间-随机后缀/`。其中包含原配置或一致性数据库快照、校验清单和 `restore.ps1`。这些备份可能含原配置中的凭证，仅保留在本机。

先退出要回退的客户端，再执行：

```powershell
.\restore.ps1 -Client opencode
```

可选 ID：`deepseek`、`opencode`、`hermes`、`zcode`、`workbuddy`、`octop`、`copilot`。回滚仅恢复本次同步涉及的模型与凭证字段，保留之后新增的会话和无关设置。Windows 凭据管理器的备份及凭证回滚校验数据使用当前用户的 DPAPI 保护；原配置文件的备份仍可能包含明文密钥。若同步后又修改了凭证，回滚会拒绝覆盖。它不回滚推理引擎或模型方案；整套部署回退应使用对应部署备份。

网页与原生监督程序沿用 `build_win.sh web-launcher`、`build_win.sh launcher` 的构建入口。同步组件单独打包：

```powershell
python -m pip install -r tools/harness-sync-requirements.txt
python tools/build_harness_sync.py
```

将生成的 `build/qwenox-harness-sync.exe` 随启动器部署，运行同步功能无需目标机器另装 Python。缺少组件时界面提示安装完整更新。首次输出等待设置还需要使用当前源码构建的 API（`build_win.sh api`）；旧 API 不读取该设置。`launcher_settings.exe --no-browser --no-tray` 可用于隔离测试，不增加托盘图标；日常启动不使用 `--no-tray`。

`build_win.sh web-launcher` 同时生成 `build/qwenox-memory-probe.exe`，需随网页启动器一起部署。内存检查辅助程序只读权重元数据；不启动推理、不增加托盘入口，也不执行客户端同步。

## 验证入口

### API Key（本机设置）

所有模型方案共用 `API_KEY`，保存到本机 `service.conf`，保存并重启服务后生效。
留空默认不启用鉴权。界面输入框为空时保留已有密钥；要停用鉴权，点击“清除已保存密钥”后保存并重启。
可以输入自己的密钥，或生成 256 位随机密钥；生成后先复制，保存后的密钥不会回显。
配置文件和它的备份含明文密钥，应保留在受控的本机目录。

客户端使用 `Authorization: Bearer <key>` 或 `X-API-Key: <key>`。
保存密钥后，可点击“保存并检查客户端”进入同步页面，或手动打开“客户端同步”。勾选“同时同步 API Key”并应用预览，即可更新之前配置过的客户端。未启用鉴权时，同步写入兼容客户端必填要求的 `sk-local` 占位值。
启动器的性能指标代理会自动携带当前服务的密钥；保存新密钥不会中断尚未重启的服务监控。
直接打开推理控制台时可输入密钥连接；该密钥只在页面内存中使用，刷新后需重新输入。
`/health` 和控制台静态页面仍公开，推理、模型列表、性能数据及管理接口需要密钥。
若额外设置了 `GDEC_API_ADMIN_KEY`，修改管理参数还需 `X-Admin-Key`。

原生 Windows 和 Shell 启动器将 `API_KEY` 通过子进程环境变量 `GDEC_API_KEY` 传给 API，
不放入命令行，日志只输出脱敏标记。直接运行 API 二进制时请设置 `GDEC_API_KEY`。

### 自动检查

```powershell
python tools/launcher_web_test.py --launcher PATH/launcher_settings.exe
node tools/launcher_capacity_test.cjs
python tools/launcher_memory_parity_test.py
python tools/harness_sync_test.py
python tools/harness_auth_sync_test.py
python tools/harness_sync_http_test.py --launcher PATH/launcher_settings.exe --helper PATH/qwenox-harness-sync.exe
python tools/harness_auth_http_test.py --launcher PATH/launcher_settings.exe --helper PATH/qwenox-harness-sync.exe
node tools/launcher_telemetry_test.cjs
python tools/launcher_metrics_test.py --launcher PATH/launcher_settings.exe
python tools/launcher_auth_test.py --launcher PATH/launcher_settings.exe --start PATH/start_win.exe
python tools/api_auth_test.py --api PATH/qwenox-win.exe
python tools/api_first_token_timeout_test.py --api PATH/qwenox-win.exe
```

客户端测试使用合成用户目录；不读取或改写实际 Harness 配置。模型256K的实际资格与部署记录另行记录，不能用上述CPU检查代替真实推理验证。

`tools/launcher_memory_test.cpp` 使用实际三种权重的配置做纯 CPU 元数据检查，包含充足预算下允许 Flash 1M 池、当前 arena 预算下的警告、KV 精度差异及 27B 独立限制。`tools/launcher_memory_http_test.py` 使用完整隔离运行目录验证 HGN/GGUF 的 1M 保存、重新读取及原生 `--check` 警告放行；真实启动与推理另行验证。
