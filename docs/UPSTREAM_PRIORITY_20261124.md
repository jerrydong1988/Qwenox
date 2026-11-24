# Qwenox v0.1.4-fix-2 移植记录

2026-11-24 核对了官方 `main` 从 `32e5cd7`（v0.1.4）到 `8b5792d`（v0.1.4-fix-2）的全部 7 个提交。自维护分支 `codex/qwen38-27b` 的起点是 `5caa84c`。官方另两个分支 `hgn-hq` 和 `ui/usage-chart-hover-tip` 的尖端均已包含在 `main` 中。[官方提交对比](https://github.com/IIIIIllllIIIIIlllll/Qwenox/compare/32e5cd7b5874077e6182c22fae0a7f1a8296a44f...8b5792d3b77e2b4ef9427e0b024abebf2569519c)

| 官方提交 | 自维护分支的处理 |
| --- | --- |
| [fbb7ba1](https://github.com/IIIIIllllIIIIIlllll/Qwenox/commit/fbb7ba10b7f7bbd37ca2431ca5493db7b3c6450d) | Linux 编译和启动入口共用服务进程检查。按 `/proc/PID/exe` 识别 Qwenox、旧名 gdec 及 flash_serve，并识别 Python 直接执行的 `serve_api.py`。终端和其他脚本可以正常传入同名路径。模型转换器将相同检查嵌入生成的独立 `start.sh`，同时支持新旧引擎和 API 文件名。 |
| [713fb3d](https://github.com/IIIIIllllIIIIIlllll/Qwenox/commit/713fb3d34d44fea4c236aa7eef6e521d8b45ff44) | 打包后的 Linux 启动器读取包内记录的 `GPU_ARCH`。rocBLAS 和 hipBLASLt 分别选用各自的 `library/<GPU_ARCH>/` 或旧版平铺 `library/`。打包自检也用相同的选址函数。 |
| [b3faf81](https://github.com/IIIIIllllIIIIIlllll/Qwenox/commit/b3faf817474ba230e70efdf03919a783ffdc56b4) | API 监听 `0.0.0.0` 时，启动器按访问者的主机名或 IP 显示和复制连接地址。运行期间固定实际 API 端口，保存下次启动的配置不会改变当前地址。具体监听 IP 原样显示。本机代理和 Harness 继续使用实际连接端点。 |
| [72b0a1b](https://github.com/IIIIIllllIIIIIlllll/Qwenox/commit/72b0a1bd2e7eeb2ac16081d9b762bb2223168b51) | 给 8 个已注册的 `/v1` 模型、推理和分词接口接入浏览器跨域访问。预检核对目标路由和方法，正常推理仍通过既有密钥校验。JSON、SSE 及鉴权错误均可由浏览器读取。管理、历史、指标和启动器接口沿用原有访问策略。 |
| [040a23b](https://github.com/IIIIIllllIIIIIlllll/Qwenox/commit/040a23bb02730a35a3637393e8a6c185a1bc43d4) | 官方 Linux 构建的 API 与启动器会并行编译同一静态资源生成器。本分支的 Linux API 和 benchmark 不编译该生成器，Windows 的常规构建只有网页启动器一步使用它。目标竞争在本分支的构建流程中不存在。 |
| `19ab709`、`8b5792d` | 官方的变更日志和版本标记，用作本轮审查基线。 |

## 使用约定

- `QWENOX_API_CORS` 可通过 `service.conf` 或进程环境设置。留空时，配置了 `API_KEY` 的推理服务自动开放上述接口的 CORS。设为 `0` 强制关闭，设为 `1` 可显式允许无密钥服务跨域。调整后重新启动服务。
- LAN 地址只用于客户端展示。监听具体 IP 时使用该 IP。通配监听时支持主机名、IPv4 和带方括号的 IPv6 访问地址，缺少或无法解析的 Host 回退到回环地址。只读发现外部 API 时，新 API 的 `/health` 会报告是否监听通配地址，旧 API 则沿用已确认可连接的地址。
- 为完成 Linux 启动器验证，还补齐了 Harness 凭据探测和启动器日志读取两处 Windows 平台判断。用起点提交的源文件确认了原来的两条编译错误。

## 验证范围

Windows 构建了 API、网页启动器和原生服务启动器。Chrome 在独立用户目录中从另一个回环端口访问 API，成功列出模型、读取鉴权 SSE 至 `[DONE]`，并读取未提供密钥时的 401 JSON。请求由协议测试引擎响应。回归同时覆盖无密钥默认策略、显式开关、管理路由、两个并发槽的 Responses 协议和启动器连接信息。

| 回归套件 | 通过的断言数 |
| --- | ---: |
| API 密钥与 CORS | 88 |
| Responses 和推理输出，双槽 | 158 |
| 启动器遥测代理 / 控制台代理 | 23 / 23 |
| 网页启动器 / 启动器凭据与原生配置传递 | 78 / 36 |
| 前端遥测和连接地址 | 31 |

Linux 容器运行了 HGN 和 GGUF 两个启动脚本的 `--check`，对照真实 `/proc` 进程和四种数据库目录布局。启动预检使用小型权重占位文件，systemd 和端口查询使用测试替身。另用 GCC 14 编译网页启动器，以本地测试服务验证运行中更换下次启动端口、IPv6 访问地址、退出和回环回退。本轮范围是启动、构建路径和 HTTP 协议，GPU 内核与模型权重沿用上次版本。

Linux 三个 shell 启动入口通过 54 项配置回归。另由转换器实际生成独立启动脚本，验证了新旧二进制名和运行中服务的识别。所有轮次共用 512 MiB 测试预算。本机的验证脚本、请求、日志、校验值及逐轮磁盘账本保存在 `build/upstream-priority-20261124/evidence/`，可重建产物放在独立的 `scratch/` 中并在轮末清理。
