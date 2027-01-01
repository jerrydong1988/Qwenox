#pragma once

#include <functional>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include <nlohmann/json.hpp>

namespace toolparse {

using json = nlohmann::ordered_json;

// These tags exist only between the renderer, model and parser.
struct CallFrame {
    bool qwen4_json = false;
    const char* open() const { return qwen4_json ? "<json_call>" : "<tool_call>"; }
    const char* close() const { return qwen4_json ? "</json_call>" : "</tool_call>"; }
};

struct ToolChoice {
    enum class Mode { Auto, None, Required, Named };

    Mode mode = Mode::Auto;
    std::string name;
    bool numeric_key = false;
    std::string argument_key;  // trusted structural prefill, never a value

    bool tools_enabled() const { return mode != Mode::None; }
    bool forced() const { return mode == Mode::Required || mode == Mode::Named; }
    std::string parser_prefix(bool json_calls = false, CallFrame frame = {}) const;
    std::string prompt_suffix(bool thinking_enabled, bool json_calls = false, CallFrame frame = {}) const;
};

// Convert Chat Completions or Responses tool definitions to the canonical
// {type:"function", function:{...}} shape used by the Qwen template.
bool normalize_tools(const json* input, json* output, std::string* error);

// Validate auto/none/required and named function choices against `tools`.
bool parse_tool_choice(const json* input, const json& tools, ToolChoice* output,
                       std::string* error);

// Parse JSON-string arguments in assistant history and put contiguous tool
// results back into the order declared by the preceding tool_calls array.
bool normalize_messages(json* messages, std::string* error);

// A client-side confirmation is scoped to one exact edit in one response.
// It never becomes part of the model prompt or a tool argument.
struct EmptyEdit {
    std::string tool;
    std::string path;
    std::string old_string;
};

// Opt in per request. The existing function.strict metadata stays compatible.
struct Validation {
    bool strict = false;
    bool parallel = true;
    std::string named;
    bool json_calls = false;
    std::optional<EmptyEdit> confirmed_empty_edit;
    CallFrame frame;
    bool qwen4_xml_boolean = false;
};

// Check normalized definitions before rendering a prompt or starting inference.
bool validate_schemas(const json& tools, json* details, bool check_parameters = true);

struct ToolCall {
    size_t index = 0;
    std::string id;
    std::string name;
    std::string arguments;
};

enum class EventType { Content, CallStart, ArgumentsDelta, CallEnd };

struct Event {
    EventType type = EventType::Content;
    size_t index = 0;
    std::string id;
    std::string name;
    std::string data;
};

// Incremental parser for Qwen's
// <tool_call><function=name><parameter=key>\nvalue\n</parameter>...</function>
// format. The framing newlines are removed, but string values are not trimmed.
// JSON mode accepts a single {"name": ..., "arguments": {...}} inside
// each tool_call block. Only complete and validated calls produce events.
// Default XML can stream string parameters early for flat, closed non-edit
// schemas. Open, composed, edit and strict calls defer all tool events until
// the call closes and validates. Ordinary content still streams independently.
class StreamParser {
  public:
    using IdFactory = std::function<std::string()>;

    StreamParser(json tools, IdFactory make_id, bool enabled = true,
                 Validation validation = {});

    std::vector<Event> feed(std::string_view piece);
    std::vector<Event> finish();

    const std::string& content() const { return content_; }
    const std::vector<ToolCall>& calls() const { return calls_; }
    bool has_partial_call() const { return partial_; }
    // Before finish(): more tokens can still close this call. Broken framing
    // or a known schema error must not trigger an automatic continuation.
    bool can_resume_call() const;
    // Bounded diagnostic only: never includes argument values or guesses a tool.
    const std::string& error() const { return error_; }
    // Bounded names, zero-based locations and rule identifiers; no argument values.
    const json& error_details() const { return error_details_; }

  private:
    enum class State { Text, Between, Parameter, JsonBody, ToolTail, Broken };

    std::vector<Event> pump(bool final);
    void emit_content(std::string text, std::vector<Event>* events);
    void emit_arguments(std::string text, std::vector<Event>* events);
    void start_call(std::string name, std::vector<Event>* events);
    bool start_parameter(std::string key, std::vector<Event>* events);
    bool finish_parameter(std::string raw, std::vector<Event>* events);
    bool finish_call(std::vector<Event>* events);
    bool valid_call(const json& args);
    bool check_empty_edit(const json& args);
    bool valid_name(const std::string& name);
    bool parse_json_call(const std::string& body);
    void set_error(std::string message, const std::string& keyword,
                   const std::string& path = "$");
    std::vector<std::string> schema_types(const std::string& function,
                                          const std::string& parameter) const;

    json tools_;
    IdFactory make_id_;
    bool enabled_ = true;
    Validation validation_;
    bool defer_xml_ = false;
    State state_ = State::Text;
    // Scan each byte once; the normal ToolTail state handles the closing tag.
    size_t json_offset_ = 0;
    size_t json_depth_ = 0;
    bool json_string_ = false;
    bool json_escape_ = false;
    std::string buffer_;
    std::string content_;
    std::vector<ToolCall> calls_;
    ToolCall current_;
    size_t next_index_ = 0;
    size_t argument_count_ = 0;
    std::string parameter_key_;
    std::vector<std::string> parameter_types_;
    bool stream_parameter_ = false;
    bool value_started_ = false;
    bool partial_ = false;
    std::string error_;
    json error_details_ = nullptr;
    std::vector<std::string> parameter_keys_;
};

}  // namespace toolparse
