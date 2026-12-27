# Qwenox 官方 v0.1.5 移植记录

2026-12-02 核对官方 `main`，从上次的 `8b5792d` 到 `75ad85f`（v0.1.5）新增 51 个提交，包含两次合并。另两个官方分支的尖端都已包含在 `main` 中。GitHub 显示仓库已归档，维护者在 README 中宣布停止维护。此次自维护分支为 `codex/qwen38-27b`，起点为 `6d7aad3`。[官方区间](https://github.com/IIIIIllllIIIIIlllll/Qwenox/compare/8b5792d3b77e2b4ef9427e0b024abebf2569519c...75ad85f3e35826f6f582a57cbe88d5d080ab7582) · [归档声明](https://github.com/IIIIIllllIIIIIlllll/Qwenox/blob/75ad85f3e35826f6f582a57cbe88d5d080ab7582/README.md)

## 已移植

| 官方来源 | 在自维护分支上的处理 |
| --- | --- |
| [22fbd23](https://github.com/IIIIIllllIIIIIlllll/Qwenox/commit/22fbd23e466bd258810e894ce2d7a34de52c2451) 和前置提交 [8b022cb](https://github.com/IIIIIllllIIIIIlllll/Qwenox/commit/8b022cb5693eca72753773c624ed773389f6f76c) | GGUF 内嵌 Q5_0 PLE 表每行 160 个值、110 字节。保留映射视图，CPU decode 和 GPU prefill 使用对应的解量化。启动器内存估算和引擎分配共用主机驻留类型判断。本机对应模型还有 24 层 Q5_0 路由专家 down 权重，因此一并接入官方的 GEMV 和 WMMA 实现。 |
| [34b7b9e](https://github.com/IIIIIllllIIIIIlllll/Qwenox/commit/34b7b9e2192cb0d16f03ac97b24d7ba3075393e7) | Windows 使用普通缓冲句柄映射 HGN 和 GGUF。加载 GPU 权重时，按实际上传任务对原文件对象调用 `ReOpenFile`，每个来源复用一个无缓冲句柄，上传结束后关闭。纯 n-gram sidecar 和内存探测无需打开无缓冲句柄。 |
| [2646cdc](https://github.com/IIIIIllllIIIIIlllll/Qwenox/commit/2646cdc40356fc0dc87e7f5b3a9148c88c42f66f) | Windows 批量读取 PLE 时先复制映射行。连续两个 512 行批次平均耗时超过 100 微秒/行时，将余下行交给已有 IOCP 读队列。小批次和显式分页读取保留原路径。可通过 `QWENOX_PLE_MAP=0` 对照。 |
| [b84d46e](https://github.com/IIIIIllllIIIIIlllll/Qwenox/commit/b84d46ecd8f596415760f639bb561cadd238f53c) | 预填充进度仅查询当前块已经记录的层事件。利用本地按层顺序入队的约定，将最后记录的层号传给进度读取函数，避免上一块或另一请求的旧事件抬高估算。 |
| [eb4facf](https://github.com/IIIIIllllIIIIIlllll/Qwenox/commit/eb4facf6d02c9c4777d53c8bad28fee781862e96) | Linux 启动器预检端口时启用 `SO_REUSEADDR`，服务停止后可以立即复用处于 `TIME_WAIT` 的端口，仍能识别正在监听的服务。 |

## 验证

在 Windows gfx1151 上重建引擎、内存探测程序和启动器。候选引擎加载了日用安装的 HIP、rocBLAS 和 hipBLASLt 的相同副本。在隔离回环端口上逐个启动模型，每个配置使用 1024-token 容量、单槽，短请求均输入 28 个 token 并输出 2 个 token。

| 模型 | PLE 格式 | 短请求 `17+25` |
| --- | --- | --- |
| orcarouter Flash-Next-Uncensored Q4_K_M | Q5_0 | 返回 `42`，正常停止 |
| Flash HGN v2 | FP8 | 返回 `42`，正常停止 |
| Unsloth Flash-Next UD-Q4_K_XL | IQ4_NL | 返回 `42`，正常停止 |

- 旧 GGUF 映射函数会拒绝同一个真实 Q5_0 文件。候选读取了 320,001,536 行的表，并在首行、中间行和末行核对解量化结果。
- 265 项 GPU 内核检查全部通过。Q5_0 PLE 的 CPU/GPU 输出与独立编码样本逐位一致。专家 GEMV 与标量参考一致。专家 WMMA 与数值等价的 Q5_1 GPU 输入逐位一致，对标量参考的最大绝对误差除以参考峰值为 `3.964e-8`。
- Windows IOCP 的 22 个用例覆盖 110 字节行、页边界、并发、失败排空与回退。可控时钟下，冷、热、冷、冷的四个批次先复制 2048 行，再由 IOCP 读取剩余 37 行，逐行核对通过。
- 旧进度探针在新块第一层仍未完成时即报告 128 个 token，实际已完成 64 个。候选在相同事件序列下报告 64、80、96、112。HGN 的 320-token 实际请求按 128、256、320 推进并正常结束。
- Linux 在 Ubuntu 24.04 WSL 的真实套接字上对照了两个版本的端口预检函数。占用端口时两者都拒绝，关闭监听并确认 `TIME_WAIT` 后候选允许复用。另通过四个 io_uring 队列恢复模拟用例。

模型测试前核对了 Gufo 会话状态、推理进程和显存，运行中继续监测其他进程。三次成功运行的监测记录均无竞争任务。此次为短文本功能回归，未测长上下文、视觉或吞吐增益。[逐项审查与验证数据](benchmarks/upstream-priority-20261202.json)

## 其他提交的取舍

- 本地默认 Windows prefill 块已经是 8192。首 token、检查点恢复和无草稿回退也已复用 GPU top-k。保留全词表采样的精确回退，官方 top-256 截断会改变部分请求的分布。
- `74bdb9d` 按所有已提议深度统计前缀接受率。本地长度评分连乘各层条件概率，直接替换计数会重复计入前缀概率。预热、离线 benchmark 和草稿控制同样有分支专用的调用约定。
- FP16/Q8 KV、1M 默认池、GDN 状态压缩、路由器和 HC 权重量化会改变缓存格式、数值行为或部署预算。采样图尾、共享流、GDN 验证融合以及单次预填充的多切点快照涉及本地的工作区借用、投机回退和快照契约，需要各自的多槽与数值对照。
- 清空系统 Standby 缓存和调整 Windows 电源方案会影响同机其他任务。本轮沿用机器原有设置。其余文档、合并、版本标记和已审查的优化均逐提交列在验证数据中。
- 检查还发现，日用 `UD-IQ4_XS` 方案保存的是已经不存在的三分片路径。现有四分片文件的专家张量含 IQ3_XXS、IQ2_S 和 Q2_0，涉及更早的独立专家内核支持。上表的 IQ4_NL 验证使用 UD-Q4_K_XL。日用配置和安装目录由单独的部署流程管理。

## 四分片 UD-IQ4_XS 后续修复

Unsloth 的四分片 `Qwen3.8-Flash-Next-UD-IQ4_XS` 在 48 层中使用六种专家量化组合。自维护分支从官方移植了 IQ3_XXS、IQ2_S 和 Q2_0 的块布局、解量化表、单 token 和小批量 GEMV，以及预填充 WMMA 内核。启动器内存估算与引擎共用同一份 GGUF 块定义。现有 Q5_0 down 路径处理其中 33 层。[官方实现](https://github.com/IIIIIllllIIIIIlllll/Qwenox/commit/c144000fcfefbca3038f965d3548eb03d07dbb44)

验证使用本机的四个分片。CPU 与 llama.cpp 参考实现逐位比较，GPU 对照覆盖六种组合的解码、重复专家合并和批量预填充。短文本请求分别覆盖独立运行和加载 Q8_0 MTP 的运行方式。[模型、数值误差与验证结果](benchmarks/flash-ud-iq4-xs-20261202.json)
