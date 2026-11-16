# 27B WMMA 主目录部署验收

2026-11-16，按用户授权将已验证的 `e9fbde8` 引擎更新到
`C:\Users\Jerry\llama.cpp\Qwenox\build\gdec-win.exe`。
启动器使用的 `qwenox-engine-win.exe` 是该文件的符号链接，实际进程及该入口的
哈希均已核对。替换采用暂存后原子替换目录项，未通过原有硬链接覆盖旧引擎。

- 新引擎 SHA256：`0cadf50c25d8dfc297f97b0718b594037f2145f8627dfbf6f7d1622c14c769d6`
- 旧引擎 SHA256：`fa2673d142393f8ce8d19120baf2fccf11f83cd5b2775f929b5b7e2294231990`
- API、start_win、launcher_settings、service.conf、三个模型方案和 HIP/rocBLAS/hipBLASLt
  的 SHA256 保持不变。没有复制模型权重或建立第二套部署。

## 现场验证

从现有 Chrome 启动器页面点击启动，加载当前选中的 `27B HGN · 256K`，
API 地址仍为 `http://127.0.0.1:18861/v1`。实际容量 262144、单请求槽、
MTP gamma 3；引擎日志明确显示 attention 与 FFN 均使用 compensated-WMMA。
实际加载的三个 GPU 运行库均位于主部署的 `build` 目录。

- 12 项协议/服务检查和 7 项 API 检查通过，包括取消、缓存续接、固定种子、
  中文计算、工具调用、流式输出、工具结果续接及 Responses 接口。
- 通过正式 HTTP `/v1/completions` 发送既有的 8192-token 检索输入，零缓存命中，
  返回的三个标记均正确。
- 预填充 38.5476 秒，即 **212.52 token/s**；输出 28 token，decode 1.32243 秒。
  MTP 提出 21 个草稿，接受 21 个。
- 页面实测显示输入进度、实时性能、吞吐曲线和完成记录。统计最终值从停止后
  已刷盘的 `reqstat.bin` 读取并核验 CRC，避免启动器 10 秒历史缓存的滞后。
- 通过页面停止服务后，引擎/API 已退出，18860/18861 已释放；仅原启动器进程
  继续运行，恢复部署前的 idle 状态。桌面仍为一个启动入口。

没有发送 256K 长输入，也没有在本轮重跑 32K 性能测试。
256K 容量下成功启动和完成 8K 请求，不等于完整 256K 请求已验证。

## 回滚与证据

回滚备份：
`C:\Users\Jerry\llama.cpp\Qwenox\backups\qwen27-prefill-wmma-20261116T021118Z`

包含原引擎、配置/方案/旧部署清单的参考快照、哈希、部署结果及 `rollback.ps1`。
该脚本要求服务 idle、端口释放、当前及备份引擎哈希均匹配本次更新，
然后仅原子恢复旧引擎；不会覆盖用户后续修改的配置。脚本已做语法检查，
未执行回滚，以保留本次已验收的新版本。

部署回执：
`C:\Users\Jerry\llama.cpp\Qwenox\deployment-qwen27-prefill-wmma-20261116.json`

原始 API 返回、运行库路径、指标采样、UI 截图及校验脚本：
`C:\Users\Jerry\Projects\Qwenox\build\deploy-qwen27-wmma-20261116`
