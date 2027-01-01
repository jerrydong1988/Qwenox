# Qwen4-35B 可选双格式模板

本功能只用于支持双格式协议的 Qwenox 35B API。默认仍为 XML。无需调整模型权重、引擎槽位、客户端工具注册或日用配置。模板和 API 必须配套使用。

## 在独立副本中启用

仓库的 `data/qwen4-35b-dual/chat_template.jinja` 基于 Qwen4-35B 的 tokenizer-compat 模板生成。保留同目录的 LICENSE、NOTICE。若起始模板不同，优先从实际使用的原件生成，避免替换其推理历史规则。

1. 为测试建立独立的 tokenizer 目录，把原目录中除 `chat_template.jinja` 以外的分词器文件复制进去。不要使用指向原件的联接或符号链接。
2. 在仓库根目录运行下面的生成器。源文件只读，输出文件必须尚不存在。生成器只识别已经核对过的两种源版本，读取时统一 CRLF 与 LF。陌生版本、重复套用和覆盖已有文件都会失败。
3. 仅将隔离 35B API 的 `--tokenizer` 指向新目录。引擎保留单槽。显式传入 `tool_call_format="json"` 才使用新协议。请求省略该字段或传入 `"xml"` 时沿用原 XML 分支。测试结束后停止隔离实例即可。不要在正式模型目录覆盖原文件。

```powershell
python -B -X utf8 tools/qwen4_dual_template.py "原分词器目录/chat_template.jinja" "测试分词器目录/chat_template.jinja"
```

## 兼容范围

- 客户端仍使用 Chat Completions 或 Responses 的标准函数调用结构。仅受信模板首行的版本标记与显式 JSON 请求共同启用模型侧的 `<json_call>` 封装。不要将该标记加入用户消息。内置标准版和未标记的既有 JSON 模板仍走原路径。
- 选择指定函数时，模型仅看到所选函数。服务端从同一个结构前缀开始生成与解析。若所选函数只有一个必填字符串属性，且属性名为简单标识符，可预填键名与起始引号。匹配的 PTC 注册表预填 description 键。参数值、闭合符号和其余必填项仍由模型提供。
- 历史调用按对象序列化，保留数字、布尔、空值、数组、嵌套对象和空对象。调用方按原 API 传递调用 ID 和工具回执，不要手写模型标签。保留模型模板的历史推理、媒体和回执排序逻辑。JSON 模式下完整 PTC 自动调用在最后一条用户消息边界补充固定格式提醒。
- 格式错误、错名、重复键、歧义编辑、空替换保护和权限检查仍然生效。错误不会触发静默 XML 降级。流式调用方应等待整轮完成再执行，发生终止错误要丢弃该轮全部提案，不能执行已收到的前缀。工具结果必须独立校验。
- 模板不提供任意程序执行权限。模型格式正确也可能返回错误的值或不合规的程序。继续验证路径、操作、版本、执行回执和最终内容。默认 XML 的调用行为不因这个选项自动改变。

## 回归

```text
python -B tools/api_json_tools_test.py --api <35B-API> --jinja
python -B tools/api_json_tools_test.py --api <标准版-API>
python -B -X utf8 tools/agent_reliability/run_offline.py
```

35B 的现有 JSON 测试入口会同时检查仓库内的独立模板。上述检查使用模拟服务或离线夹具，不能代替实际模型验收。
