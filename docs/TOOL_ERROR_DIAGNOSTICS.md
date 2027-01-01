# 工具调用错误诊断

API 继续以 `invalid_tool_call` 报告模型生成的非法工具调用。XML 仍是默认格式。
本次调整了部分 XML 工具事件的发布时间和对象型约束的比较方式。API 不执行工具。

## 从原有客户端迁移

| 场景 | 事件与校验行为 | 客户端处理 |
| --- | --- | --- |
| 普通文本 | 仍可增量发送 | 可以即时展示文本 |
| 默认 XML，明确封闭的简单非编辑工具 | 仍可提前收到调用头和字符串参数分片，尚未保证成功 | 只用于展示，按调用 ID 和索引拼接 |
| 默认 XML，编辑工具或不能排除编辑形状的工具 | 整个调用闭合并通过校验后，才依次发送调用头、完整参数和结束事件 | 允许更晚的首个工具事件及单个完整参数增量 |
| 严格 XML 或 JSON 工具格式 | 每次调用仍需完整校验后才发布 | 不依赖分片大小、数量或到达时间 |
| Schema 的 `const` 和 `enum` | 嵌套对象中的键序不影响匹配，数组元素位置仍有意义 | 不必预先排序参数。响应不按 Schema 键序重写 |

这里的封闭工具要求参数顶层显式设置 `additionalProperties: false`，不含顶层
`patternProperties`、`allOf`、`anyOf` 或 `oneOf`，且不属于编辑工具。
`edit`、`Edit`、`edit_file`、`replace_in_file` 和声明编辑字段组合的自定义工具均延后发布。
省略参数定义、只列出 properties、允许额外字段或使用上述组合时，默认 XML 保守地
延后工具事件。不要为了提前收到增量而关闭原本需要的扩展字段。仅延后发布不会把普通
文本字段当成删除请求。需要所有工具都在校验后才发事件时，先确认参数定义受支持，
再显式开启 `strict_tool_validation`。

例如，`{"const":{"a":1,"b":[{"x":true,"y":2},3]}}` 允许值
`{"b":[{"y":2,"x":true},3],"a":1}`。将 3 移到数组首位或把布尔值换成数字仍不匹配。
同一规则用于 `enum` 中的候选值，包括数组内的对象。不会更改 XML 的既有类型转换规则。

**先检查终态，再执行工具。** 缓冲以单次调用为单位，先前合法调用不会因后续调用出错
而撤回。客户端需要在整轮成功后统一决定是否执行。连接过早结束、输出长度截断或模型
错误均不能授权写入。以下情况需要兼容。

- Chat Completions 和 Messages 在流尚未开始时可直接返回 HTTP 502。原来已经收到
  HTTP 200 再收到错误事件的请求，改为延后发送后可能走这条路径。已开始的流仍须检查
  错误事件。HTTP 200、调用头或完整参数本身均不等于成功。
- Responses 保留 `failed`、`incomplete`、`completed` 的区分。流式请求检查
  `response.failed`、`response.incomplete` 或 `response.completed`，不要只看 HTTP 状态。
- 保持旧请求时省略新字段。不要发送 `"tool_call_format": null` 或未知格式。Messages 和
  count_tokens 只使用 XML。35B 的 JSON 能力取决于所选模板，先按模型单独验证，
  不要在未知执行状态下自动切换格式并重放。已有 `function.strict` 不会开启请求级严格模式。

迁移时先用现有请求回放，分别检查普通工具与编辑工具的首个事件、最终参数、错误终态。
对工具调用等待时间有上限的客户端，需区分“等待参数闭合”和“连接已断开”。不要把超时
当作重试写入的依据。回退版本前先暂停不确定的写操作，核对上次执行结果与当前版本。

可使用下面的命令在独立 CPU 模拟引擎上验证两个构建，包括流式、非流式和双槽同步生成。
35B 脚本使用支持两种格式的合成模板，不代表任意模型模板都具备 JSON 能力。
Windows 的 [35B 日用方案](QWEN4_35B_WINDOWS.md) 使用单槽。若另行启用双槽，应分别验证
所选权重、模板和草稿配置下的串行与并发输出，不能只依据模拟引擎的通过结果启用。

```text
python -B tools/api_stream_schema_test.py --api build/qwenox-win.exe
python -B tools/api_stream_schema_test.py --api build/qwenox-api-35b-win.exe
```

## 防止非预期的空替换

此保护不依赖严格模式。文件编辑工具将 `new_string` 设为空字符串时，API 默认返回
`invalid_tool_call`，诊断为 `keyword=emptyReplacement`、`path=$.new_string`。
受保护的 XML 调用会等到结束标记和参数校验完成才发送工具事件。模型提示、工具输出、
历史消息、先前失败记录都不能授权本轮删除。

确实需要删除时，可信客户端必须在核对文件版本、路径、原文唯一匹配和用户授权后，
在本轮请求**顶层**加入如下字段。请勿从模型输出自动复制确认，不要盲目重发带确认的请求。

```json
{
  "confirmed_empty_edit": {
    "tool": "edit_file",
    "path": "src/config.txt",
    "old_string": "debug=true"
  }
}
```

- 确认只匹配指定函数名、逐字相同的 `path` 或 `file_path`、非空且逐字相同的
  `old_string`。允许的工具参数仅为这三个编辑字段（路径、原文、空替换），
  以及可选的布尔 `replace_all: false`。不接受额外选项、双路径字段或批量删除。
  每个响应至多匹配一次；不同请求不会共享确认，重发请求需要客户端重新判断。
- 保护覆盖顶层字段 `new_string` 配合 `old_string` 或路径的调用，
  以及 `edit_file`、`Edit`、`replace_in_file` 和声明相应参数的自定义工具。
  非文件工具的独立空文本、仅含空格的替换和普通非空编辑不按空删除处理。
  不覆盖其他参数方言、嵌套批量编辑、任意 shell 命令或非空但语义错误的替换。
- API 不访问目标文件，不执行调用，也不鉴别调用者是否真正得到用户授权。
  客户端仍须等到成功终态，在执行前检查差异及目标版本，防止重复执行。
- Chat Completions、Responses 和 Messages 沿用各自的失败语义。长度截断不视作有效调用。
  Messages 对该保护返回错误码和详情，即使未开启严格模式。

## JSON 指定函数

显式按名称选择 JSON 函数时，只向模型展示指定函数定义，保留原有 JSON 前缀。
解析和校验仍使用完整注册表，并检查调用名称。自动选择、未指定名称的 required 和 XML
沿用原工具列表。若生成了空 arguments 并把参数放在外层，仍会拒绝，不自动搬运或丢弃字段。

回归入口为 `python tools/api_empty_edit_test.py --api <candidate-api-executable>`，
以及下方的 JSON 格式回归。

### 原始 PTC 的 run_code

当请求显式选择 JSON、首条消息为文本系统消息、工具列表只有一个启用的
`run_code`，且参数定义只要求 `code`、`description` 两个字符串，同时定义
`sandbox_permissions`、`justification` 字符串时，模板会补充固定格式示例。
自动模式仍允许模型不调用工具。指定函数模式在已有函数名前缀之后继续写入
`{"code":"` 这段结构，实际代码、说明以及闭合符号都必须由模型生成。
客户端继续读取原有的完整参数对象，不应再手动拼接前缀。

调用格式错误、缺失说明、字段重复和参数校验失败仍按原错误协议处理。
提示示例不授予文件权限。调用方仍须独立检查代码语法、操作、路径、审批和执行结果。
精简工具注册表和 XML 格式不启用这一提示。

### Flash 多轮与原始 PTC

标准版在严格 JSON 模式下从多工具注册表中指定函数时，若参数全部必填，
首个必填键为简单标识符且类型是字符串、整数或数字，模型和解析器共享该键的结构前缀。
前缀不含参数值或闭合符。不得由客户端再次拼接键名。没有从回执猜值或把错误类型转换为成功。

在严格 JSON、关闭并行调用且提示中有多个候选工具时，序列化函数定义会省略多余空格。
字段、顺序、约束、调用历史和工具回执保持原样。自动选择仍允许输出普通文本。
最终答案是否满足任务条件仍由调用方核验。

默认 XML 下，完整的单一 run_code 文件工具注册表会收到保留用户指定单条 inspect
语句的提示。权限不变，调用方必须继续校验语法、路径、批准范围和实际执行结果。
35B 的 Jinja 模板和单槽配置不启用这些 Flash 专用提示。

Flash 完整 PTC 注册表的 XML 系统提示说明如何产生真实工具调用。
自动、指定和带回执的轮次保留同一份格式说明。Markdown 中的代码不视为可执行操作。
自动模式仍允许直接回答。精简工具注册表保持原路径。

## 可选 JSON 工具格式

Chat Completions 和 Responses 的请求顶层可指定 `"tool_call_format": "json"`。
省略该字段或填 `"xml"` 使用原有 XML 工具格式。其余取值返回 HTTP 400。
Messages 保持 XML，不接受 JSON 格式。此选项只改变模型提示、历史调用回放和生成内容的解析。
客户端仍读取 Chat 的 `message.tool_calls`、Responses 的 `function_call` 以及各自原有的流式事件。

以下为 Chat 请求示例。严格校验是独立选项，可按需要开启。

```json
{
  "messages": [{"role":"user","content":"查询杭州天气"}],
  "tool_call_format": "json",
  "strict_tool_validation": true,
  "tools": [{
    "type": "function",
    "function": {
      "name": "weather",
      "parameters": {
        "type": "object", "required": ["city"],
        "properties": {"city": {"type": "string"}},
        "additionalProperties": false
      }
    }
  }]
}
```

模型每次调用应独立生成一个块。下列内容是模型内部格式，不是客户端的请求体。

```text
<tool_call>
{"name":"weather","arguments":{"city":"杭州"}}
</tool_call>
```

- 每个块只接受一个含 name 与 arguments 的对象。无参函数使用空对象。拒绝多余外层字段、
  重复键、字符串化参数对象、非法 JSON、未知工具和错误的指定工具。模型输出保留 JSON 类型，
  不通过 XML 转换数字或布尔值。沿用当前参数校验器；只有开启严格选项才预检不支持的 Schema 规则。
- 工具名不得重复。支持 auto、none、required 和指定函数。设置
  `parallel_tool_calls: false` 后最多允许一次调用。每个响应最多 64 次 JSON 调用，
  每帧 JSON 主体最多 1 MiB、嵌套 64 层、累计 4096 个对象键。
- 解析器增量识别字符串与转义。完整对象通过校验且结束标记到达后才发送工具事件。
  普通文本仍可流式输出。每个有效调用独立提交，后续错误不会撤回之前的合法调用。
  不从错误片段中猜测下一次调用，也不自动降级到 XML。仅完整且已验证的对象缺失结束标记时
  可进入原有一次续写流程，仍受预算、停止序列及强制选择等限制。
- 标准构建使用内置提示。35B 构建需要能按 tool_call_format 切换格式、渲染工具说明与历史的
  Jinja 模板。缺少变量、仍输出 XML 函数标记、或启用工具时缺少调用标记的模板会被拒绝。
  该检查只筛查明显的不匹配，无法保证任意自定义模板或模型都能正确生成调用。
  不支持时请省略该字段，继续使用默认路径。

回归测试使用本机临时端口及双槽模拟引擎。第二条命令还验证不兼容模板的拒绝行为。

```text
python tools/api_json_tools_test.py --api build/qwenox-win.exe
python tools/api_json_tools_test.py --api build/qwenox-api-35b-win.exe --jinja
```

## 可选的请求级严格校验

在 Chat Completions、Responses 或 Messages 的请求顶层加入
`"strict_tool_validation": true`，对本次请求的全部函数工具生效。
省略或设为 `false` 时保留原有的参数转换，事件发布时间按上方迁移表执行。客户端已有的
`function.strict` 元数据不会单独触发本扩展。此开关要求布尔值。
没有更改模型模板或工具调用的 XML 格式，也不要求客户端切换响应协议。

以下为独立文本字段的校验示例，允许空值但不能省略 `new_string`。文件替换另受前述保护。

```json
{
  "strict_tool_validation": true,
  "messages": [{"role": "user", "content": "请将示例文本字段设为空字符串"}],
  "tools": [{"type": "function", "function": {
    "name": "set_text",
    "parameters": {
      "type": "object",
      "properties": {"new_string": {"type": "string"}},
      "required": ["new_string"],
      "additionalProperties": false
    }
  }}]
}
```

- 推理前检查归一化后的函数名称是否重复、参数定义的形状及支持范围。
  预检失败返回 HTTP 400 和 `invalid_tool_schema`，附带 `tool`、`tool_index`、
  `path`、`keyword`。路径以归一化工具列表为准。原有请求格式错误仍走原有 400 诊断。
- 参数定义支持 `type`、`nullable`、`properties`、`required`、`additionalProperties`、
  `items`、`enum`、`const`、`allOf`、`anyOf`、`oneOf` 及布尔子模式。
  允许 description、title、default、examples 注释，但不填入默认值。
  未支持的约束（如 `$ref`、`pattern` 和 `minimum`）会被拒绝。
  要禁止额外属性，请显式设置 `additionalProperties: false`。
- 请在顶层 properties 里明确声明每个 XML 参数的类型。未指定类型或允许字符串时优先保留原文，
  包括空白和字面文本 `null`。数字、布尔和结构化值采用 JSON 字面量；
  不再把 `TRUE`、`1` 转换为布尔值，也不接受对象中的 Python 字面量。
  解析模型输出的结构化参数时检查嵌套重复键，深度限制为 64。
  此检查不追溯已经解析的 HTTP 请求原文，也不会拿当前工具定义重新校验历史调用。
- 指定函数后，每次调用都必须匹配。Chat 和 Responses 的 `parallel_tool_calls: false`
  以及 Messages 的 `tool_choice.disable_parallel_tool_use: true` 限制单次响应最多一个调用。
- 每个调用在完整闭合并校验通过后才发送开始、参数及结束事件。普通文本仍可流式输出。
  这会推迟工具首个事件。后续调用失败不会撤回已发送的合法调用。
  失败时仍遵循各端点已有终态以及长度截断规则。Messages 的严格模式工具错误在原有
  `error.type` 和 `error.message` 外附加 `code` 与 `details`。
  这是模型输出检查，不提供约束解码或工具执行保证。

使用隔离测试程序运行 `python tools/api_strict_validation_test.py --api <candidate-api-executable>`。
测试启动两个本地模拟槽位，覆盖三种 API、流式与非流式、定义预检、错误定位和兼容模式。

## 示例：文件交付时传入多余字段

若 `present.files` 的元素只允许 `path`、`description`，但第三个文件携带 `status`，
错误消息会明确说明是未声明字段，而不再只说 `value is forbidden`：

```text
Invalid tool arguments for tool "present" (call index 1) at "$.files[2].status": undeclared property "status"; allowed properties: ["path","description"] (additionalProperties=false)
```

对应的 `error.details`：

```json
{
  "path": "$.files[2].status",
  "keyword": "additionalProperties",
  "unexpected_property": "status",
  "allowed_properties": ["path", "description"],
  "tool": "present",
  "call_index": 1
}
```

`call_index: 1` 表示该响应的第二个工具调用；`files[2]` 表示数组第三项。索引均从 0 开始，
不是整个会话的步骤编号，也不表示工具已执行。

## 字段与错误类别

| 字段 | 含义 |
| --- | --- |
| `tool` | 解析到的工具名称；无法识别名称的 framing 错误可能没有此字段 |
| `call_index` | 本次响应内从 0 开始的工具调用序号 |
| `path` | 参数位置；普通名称使用点号，含点号等特殊字符的名称使用 `$.items["a.b"]` |
| `keyword` | 违反的规则，例如 `type`、`required`、`additionalProperties`、`enum`、`const`、`allOf`/`anyOf`/`oneOf` |
| `expected_types` / `actual_type` | 类型错误的预期类型与实际类型，不包含实际参数值 |
| `missing_property` | 缺失的必填字段名 |
| `unexpected_property` / `allowed_properties` | 多余字段名与该对象声明的候选字段；实际值仍须通过各自 schema 校验 |

解析器自身的规则使用 `unknownTool`、`duplicateParameter`、`argumentsObject`、`framing`、
`validationDepth`；布尔 `false` schema 使用 `falseSchema`，以区别于未声明字段。
这些是本 API 的诊断约定，并非所有 OpenAI 兼容服务通用的错误字段。

诊断只返回有长度上限的工具名、字段名、位置、规则和类型，不回显参数值、原始 XML 或完整 schema。
长名称/路径可能显示 `...`；允许字段列表最多列出 8 个名称，名称最长保留 64 字节的 UTF-8 前缀，
发生列表或名称截断时标记 `allowed_properties_truncated: true`。
预期类型列表也有限长；列表截断时标记 `expected_types_truncated: true`。

## 返回与日志

- Chat Completions：错误中的 `code`、`type`、`message`、`param` 保持原有形状，另加 `details`。
  非流式错误保持 HTTP 502；流已开始时仍发送 SSE 错误事件，不改变已发送的 HTTP 200。
- Responses：非流式 `response.error.details` 与流式 `response.failed.response.error.details` 一致。
  原来的 `failed`/`incomplete` 区分保持不变。
- 日志原来的 `terminal=invalid_tool_call` 行新增 `diagnostic={...}`，仍不记录参数值。
- 普通 HTTP/服务错误不附加工具诊断。客户端应按错误码识别错误，不依赖完整英文消息逐字匹配。

本 API 不知道客户端是否已执行先前发出的调用。诊断不承诺可以安全重试；
客户端仍需结合自己的执行记录决定如何恢复。

## 验证

`src/api/toolparse_test.cpp` 覆盖整个响应/逐字节解析、具体数组位置、多调用定位、
字段转义、类型/必填/布尔 false 规则、诊断限长和参数值隔离。

```text
python tools/api_tool_failure_test.py --api <candidate-api-executable>
```

该测试启动独立的 CPU 假引擎与 API 实例，覆盖 Chat Completions/Responses ×
流式/非流式共 68 个场景，包括 `present` 多余字段、`web_search` 数组类型错误、
修正后的合法调用、未知工具、未完成调用及输出长度截断。它不使用生产推理实例。
