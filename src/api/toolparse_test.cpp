#include "toolparse.h"

#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

using toolparse::json;

namespace {

void check(bool ok, const char* name) {
    if (!ok) {
        std::fprintf(stderr, "FAIL %s\n", name);
        std::exit(1);
    }
    std::printf("PASS %s\n", name);
}

json tools() {
    json properties = {
        {"path", {{"type", "string"}}},
        {"content", {{"type", "string"}}},
        {"mode", {{"type", "integer"}}},
        {"flag", {{"type", "boolean"}}},
        {"items", {{"type", "array"}}},
    };
    json result = json::array();
    result.push_back(
        {{"type", "function"},
         {"function",
          {{"name", "write_file"},
           {"parameters", {{"type", "object"}, {"properties", properties}}}}}});
    result.push_back(
        {{"type", "function"},
         {"function", {{"name", "read_file"}, {"parameters", {{"type", "object"}}}}}});
    return result;
}

}  // namespace

int main() {
    int ids = 0;
    auto make_id = [&]() { return "call_" + std::to_string(++ids); };
    const std::string raw =
        "answer before\n\n<tool_call>\n<function=write_file>\n"
        "<parameter=path>\n/tmp/a\n</parameter>\n"
        "<parameter=content>\nhello \\\"world\\\"\nline2\n</parameter>\n"
        "<parameter=mode>\n7\n</parameter>\n"
        "<parameter=flag>\nTRUE\n</parameter>\n"
        "<parameter=items>\n[1, 2]\n</parameter>\n"
        "</function>\n</tool_call>";

    toolparse::StreamParser whole(tools(), make_id);
    whole.feed(raw);
    whole.finish();
    check(whole.content() == "answer before", "content split");
    check(whole.calls().size() == 1, "one complete call");
    json args = json::parse(whole.calls()[0].arguments);
    check(args["path"] == "/tmp/a" && args["content"] == "hello \\\"world\\\"\nline2",
          "string arguments");
    check(args["mode"] == 7 && args["flag"] == true && args["items"].size() == 2,
          "schema coercion");

    ids = 0;
    json closed = tools();
    closed[0]["function"]["parameters"]["additionalProperties"] = false;
    toolparse::StreamParser bytewise(closed, make_id);
    std::string streamed_args;
    bool opened_before_close = false;
    for (size_t i = 0; i < raw.size(); ++i) {
        for (const auto& event : bytewise.feed(std::string_view(raw).substr(i, 1))) {
            if (event.type == toolparse::EventType::ArgumentsDelta) streamed_args += event.data;
            if (event.type == toolparse::EventType::CallStart &&
                i < raw.find("</function>"))
                opened_before_close = true;
        }
    }
    bytewise.finish();
    check(opened_before_close, "closed non-edit XML call opens incrementally");
    check(bytewise.calls().size() == 1 && streamed_args == bytewise.calls()[0].arguments,
          "streamed arguments equal final JSON");

    const std::string code = "    if (ready) {\n        write();\n    }  \n\n";
    const std::string code_call =
        "<tool_call>\n<function=write_file>\n<parameter=content>\n" + code +
        "\n</parameter>\n</function>\n</tool_call>";
    toolparse::StreamParser code_whole(tools(), make_id);
    code_whole.feed(code_call);
    code_whole.finish();
    check(code_whole.calls().size() == 1 &&
              json::parse(code_whole.calls()[0].arguments)["content"] == code,
          "code indentation and trailing whitespace preserved");
    toolparse::StreamParser code_stream(tools(), make_id);
    std::string code_deltas;
    for (char character : code_call)
        for (const auto& event : code_stream.feed(std::string(1, character)))
            if (event.type == toolparse::EventType::ArgumentsDelta) code_deltas += event.data;
    for (const auto& event : code_stream.finish())
        if (event.type == toolparse::EventType::ArgumentsDelta) code_deltas += event.data;
    check(code_stream.calls().size() == 1 &&
              code_deltas == code_stream.calls()[0].arguments &&
              json::parse(code_deltas)["content"] == code,
          "bytewise code arguments match final content");

    json union_tools = tools();
    union_tools[0]["function"]["parameters"]["properties"]["content"]["type"] =
        json::array({"integer", "string"});
    toolparse::StreamParser union_parser(union_tools, make_id);
    union_parser.feed("<tool_call>\n<function=write_file>\n"
                      "<parameter=content>\n  text  \n</parameter>\n"
                      "</function>\n</tool_call>");
    union_parser.finish();
    check(union_parser.calls().size() == 1 &&
              json::parse(union_parser.calls()[0].arguments)["content"] == "  text  ",
          "union string argument retains whitespace");

    const std::string inline_tag =
        "<tool_call>\n<function=write_file>\n<parameter=content>\n"
        "const tag = \"</parameter>\";\n</parameter>\n</function>\n</tool_call>";
    toolparse::StreamParser inline_parser(tools(), make_id);
    inline_parser.feed(inline_tag);
    inline_parser.finish();
    check(inline_parser.calls().size() == 1 &&
              json::parse(inline_parser.calls()[0].arguments)["content"] ==
                  "const tag = \"</parameter>\";",
          "inline closing tag remains file content");

    const std::string ambiguous_tag =
        "<tool_call>\n<function=write_file>\n<parameter=content>\n"
        "before\n</parameter>\nafter\n</parameter>\n</function>\n</tool_call>";
    toolparse::StreamParser ambiguous(tools(), make_id);
    ambiguous.feed(ambiguous_tag);
    ambiguous.finish();
    check(ambiguous.has_partial_call() && ambiguous.calls().empty(),
          "ambiguous closing line does not return a truncated call");

    const std::string crlf_call =
        "<tool_call>\r\n<function=write_file>\r\n<parameter=content>\r\n"
        "  line\r\n\r\n</parameter>\r\n</function>\r\n</tool_call>";
    toolparse::StreamParser crlf(tools(), make_id);
    for (char character : crlf_call) crlf.feed(std::string(1, character));
    crlf.finish();
    check(crlf.calls().size() == 1 &&
              json::parse(crlf.calls()[0].arguments)["content"] == "  line\r\n",
          "CRLF framing preserves content");

    ids = 0;
    toolparse::StreamParser partial(closed, make_id);
    std::string partial_args;
    const std::string unfinished =
        "<tool_call>\n<function=write_file>\n<parameter=content>\n" +
        std::string(200, 'x');
    for (const auto& event : partial.feed(unfinished))
        if (event.type == toolparse::EventType::ArgumentsDelta) partial_args += event.data;
    check(partial.can_resume_call(), "unfinished parameter can resume before finalization");
    for (const auto& event : partial.finish())
        if (event.type == toolparse::EventType::ArgumentsDelta) partial_args += event.data;
    check(partial.has_partial_call() && partial.calls().empty(), "incomplete call state");
    check(partial_args.size() > 150, "incomplete string streams early");

    toolparse::StreamParser open_partial(tools(), make_id);
    check(open_partial.feed(unfinished).empty() && open_partial.can_resume_call() &&
          open_partial.finish().empty() && open_partial.has_partial_call(),
          "open XML call withholds partial strings even when the tool has typed properties");

    toolparse::StreamParser empty_partial(tools(), make_id);
    empty_partial.feed("<tool_call>\n<function=write_file>\n<parameter=content>\n");
    empty_partial.finish();
    check(empty_partial.has_partial_call() && empty_partial.calls().empty(),
          "empty unfinished parameter is incomplete");

    toolparse::StreamParser missing_tail(tools(), make_id);
    missing_tail.feed("<tool_call>\n<function=read_file>\n</function>\n");
    missing_tail.finish();
    check(missing_tail.has_partial_call() && missing_tail.calls().empty(),
          "missing tool close is incomplete");

    toolparse::StreamParser partial_second(tools(), make_id);
    partial_second.feed("<tool_call>\n<function=read_file>\n</function>\n</tool_call>"
                        "<tool_call>\n<function=write_file>\n<parameter=content>\npartial");
    partial_second.finish();
    check(partial_second.calls().size() == 1 && partial_second.has_partial_call(),
          "later incomplete call does not hide a partial result");

    json required_tools = tools();
    required_tools[0]["function"]["parameters"]["required"] =
        json::array({"path", "content"});
    toolparse::StreamParser missing_required(required_tools, make_id);
    missing_required.feed("<tool_call>\n<function=write_file>\n"
                          "<parameter=path>\n/tmp/a\n</parameter>\n"
                          "</function>\n</tool_call>");
    missing_required.finish();
    check(missing_required.has_partial_call() && missing_required.calls().empty(),
          "missing required argument is not returned as a complete call");
    check(!missing_required.can_resume_call(), "schema error cannot trigger resume");
    toolparse::StreamParser bare_open(tools(), make_id);
    bare_open.feed("<tool_call>");
    check(bare_open.can_resume_call(), "bare opener can resume");
    bare_open.feed("garbage");
    check(!bare_open.can_resume_call(), "broken framing cannot resume");

    toolparse::StreamParser unknown_tool(tools(), make_id);
    unknown_tool.feed("<tool_call>\n<function=delete_file>\n</function>\n</tool_call>");
    unknown_tool.finish();
    check(unknown_tool.has_partial_call() && unknown_tool.calls().empty(),
          "unknown function is not returned as a complete call");

    json messages = json::array(
        {{{"role", "assistant"},
          {"tool_calls",
           json::array({{{"id", "a"},
                         {"function", {{"name", "write_file"}, {"arguments", "{\"mode\":7}"}}}},
                        {{"id", "b"},
                         {"function", {{"name", "read_file"}, {"arguments", "{}"}}}}})}},
         {{"role", "tool"}, {"tool_call_id", "b"}, {"content", "second"}},
         {{"role", "tool"}, {"tool_call_id", "a"}, {"content", "first"}}});
    std::string error;
    check(toolparse::normalize_messages(&messages, &error), "normalize history");
    check(messages[0]["tool_calls"][0]["function"]["arguments"].is_object(),
          "history arguments parsed");
    check(messages[1]["tool_call_id"] == "a" && messages[2]["tool_call_id"] == "b",
          "tool results reordered");

    toolparse::ToolChoice choice;
    json required = "required";
    check(toolparse::parse_tool_choice(&required, json::array({tools()[0]}), &choice, &error) &&
              choice.name == "write_file" && !choice.parser_prefix().empty(),
          "required single choice");
    json named = {{"type", "function"}, {"function", {{"name", "read_file"}}}};
    check(toolparse::parse_tool_choice(&named, tools(), &choice, &error) &&
              choice.name == "read_file",
          "named choice");


    check(unknown_tool.error().find("delete_file") != std::string::npos,
          "unknown tool diagnostic names the rejected function");
    check(missing_required.error().find("content") != std::string::npos,
          "missing argument diagnostic identifies the schema property");
    auto validate = [&](const json& schema, const std::string& value, bool accepted,
                        const char* name) {
        json defs = json::array({{{"type", "function"}, {"function", {
            {"name", "submit"}, {"parameters", {{"type", "object"},
            {"properties", {{"result", schema}}}, {"required", json::array({"result"})},
            {"additionalProperties", false}}}}}}});
        std::string call = "<tool_call>\n<function=submit>\n<parameter=result>\n" + value +
                           "\n</parameter>\n</function>\n</tool_call>";
        for (bool bytes : {false, true}) {
            toolparse::StreamParser parser(defs, make_id);
            if (bytes) for (char c : call) parser.feed(std::string(1, c));
            else parser.feed(call);
            parser.finish();
            check((parser.calls().size() == 1) == accepted &&
                  parser.has_partial_call() != accepted, name);
            if (!accepted) check(!parser.error().empty(), "invalid argument has diagnostic");
        }
    };
    validate({{"type","integer"}}, "not-an-integer", false, "reject invalid integer");
    validate({{"type","integer"}}, "7", true, "accept coerced integer");
    validate({{"type","boolean"}}, "maybe", false, "reject invalid boolean");
    validate({{"type","number"}}, "nan", false, "reject nonfinite number");
    validate({{"type","number"}}, "9223372036854775808", true, "large number avoids signed cast overflow");
    validate({{"type","string"},{"enum",json::array({"test","replace"})}}, "delete", false, "reject bad enum");
    validate({{"type","string"},{"enum",json::array({"test","replace"})}}, "test", true, "accept enum");
    const json literal = json::parse(R"({"a":[{"x":1,"y":false},null],"b":"ok"})");
    for (const char* keyword : {"const", "enum"}) {
        const json constraint = {{keyword, std::string(keyword) == "const"
                                           ? literal : json::array({nullptr, literal})}};
        const json schema = {{"type", "object"}, {"allOf", json::array({constraint})}};
        validate(schema, R"({"b":"ok","a":[{"y":false,"x":1},null]})", true,
                 "object order is irrelevant at every level");
        validate(schema, R"({"b":"ok","a":[null,{"x":1,"y":false}]})", false,
                 "array order remains significant");
        validate(schema, R"({"a":[{"x":"1","y":false},null],"b":"ok"})", false,
                 "nested string and number remain distinct");
        validate(schema, R"({"a":[{"x":1,"y":0},null],"b":"ok"})", false,
                 "nested boolean and number remain distinct");
        validate(schema, R"({"a":[{"x":1,"y":false},null],"c":"ok"})", false,
                 "different keys with identical values are not equal");
    }
    validate({{"type","object"},{"properties",{{"n",{{"type","integer"}}}}},
              {"required",json::array({"n"})},{"additionalProperties",false}},
             "{\"n\":\"secret-value\"}", false, "reject nested wrong type");
    validate({{"type","object"},{"properties",{{"n",{{"type","integer"}}}}},
              {"additionalProperties",false}}, "{\"n\":2,\"extra\":3}", false, "reject additional property");
    validate({{"type","array"},{"items",{{"type","integer"}}}}, "[1,\"bad\"]", false, "reject wrong array item");
    validate({{"type","array"},{"items",{{"type","integer"}}}}, "[1,2]", true, "accept array items");
    validate({{"type","object"},{"properties",{{"n",{{"oneOf",json::array({json{{"type","integer"}},json{{"type","boolean"}}})}}}}}},
             "{\"n\":true}", true, "accept oneOf branch");
    validate({{"type","object"},{"properties",{{"n",{{"oneOf",json::array({json{{"type","integer"}},json{{"type","boolean"}}})}}}}}},
             "{\"n\":\"bad\"}", false, "reject unmatched oneOf");
    validate({{"type","object"},{"oneOf",json::array({json{{"$ref","#/$defs/a"}},json{{"$ref","#/$defs/b"}}})}},
             "{}", true, "unresolved refs do not produce false oneOf rejection");

    // Recorded Harness failure: a valid call followed by present.files[2].status.
    json present = json::parse(R"({"type":"function","function":{"name":"present",
        "parameters":{"type":"object","properties":{"files":{"type":"array",
            "items":{"type":"object","additionalProperties":false,
                "properties":{"path":{"type":"string"},"description":{"type":"string"}},
                "required":["path"]}}},"required":["files"]}}})");
    json diagnostic_tools = tools();
    diagnostic_tools.push_back(present);
    const std::string good_call = "<tool_call>\n<function=read_file>\n</function>\n</tool_call>";
    auto present_call = [](const json& files) {
        return "<tool_call>\n<function=present>\n<parameter=files>\n" + files.dump() +
               "\n</parameter>\n</function>\n</tool_call>";
    };
    json files = json::array({json{{"path", "secret-value-a"}},
                              json{{"path", "secret-value-b"}},
                              json{{"path", "secret-value-c"}, {"status", "secret-value"}}});
    for (bool bytes : {false, true}) {
        toolparse::StreamParser parser(diagnostic_tools, make_id);
        const std::string input = good_call + present_call(files);
        if (bytes) for (char c : input) parser.feed(std::string(1, c));
        else parser.feed(input);
        parser.finish();
        const json& d = parser.error_details();
        check(parser.has_partial_call() && parser.calls().size() == 1 &&
              d["tool"] == "present" && d["call_index"] == 1 &&
              d["path"] == "$.files[2].status" && d["keyword"] == "additionalProperties" &&
              d["unexpected_property"] == "status" &&
              d["allowed_properties"] == json::array({"path", "description"}),
              "present diagnostic identifies second call and third array item");
        check(parser.error().find("present") != std::string::npos &&
              parser.error().find("undeclared property") != std::string::npos &&
              parser.error().find("description") != std::string::npos &&
              parser.error().find("secret-value") == std::string::npos &&
              d.dump().find("secret-value") == std::string::npos,
              "readable schema diagnostic omits argument values");
    }
    files[2].erase("status");
    toolparse::StreamParser corrected(diagnostic_tools, make_id);
    corrected.feed(present_call(files)); corrected.finish();
    check(!corrected.has_partial_call() && corrected.calls().size() == 1 &&
          corrected.error().empty() && corrected.error_details().is_null() &&
          json::parse(corrected.calls()[0].arguments)["files"] == files,
          "corrected present call remains valid and unmodified");

    auto diagnose = [&](const json& schema, const std::string& input) {
        json defs = tools();
        defs[0]["function"]["parameters"]["properties"]["items"] = schema;
        toolparse::StreamParser parser(defs, make_id);
        parser.feed("<tool_call>\n<function=write_file>\n<parameter=items>\n" + input +
                    "\n</parameter>\n</function>\n</tool_call>");
        parser.finish();
        check(parser.has_partial_call() && parser.calls().empty(), "diagnostic does not accept bad call");
        return parser.error_details();
    };
    json type_error = diagnose({{"type", "array"}, {"items", {{"type", "string"}}}},
                               "[\"ok\",{\"private\":\"secret-value\"}]");
    check(type_error["path"] == "$.items[1]" && type_error["keyword"] == "type" &&
          type_error["expected_types"] == json::array({"string"}) &&
          type_error["actual_type"] == "object" &&
          type_error.dump().find("secret-value") == std::string::npos,
          "array type mismatch reports expected and actual type only");
    json required_error = diagnose({{"type", "object"}, {"required", json::array({"a.b"})}}, "{}");
    check(required_error["path"] == "$.items[\"a.b\"]" &&
          required_error["keyword"] == "required" && required_error["missing_property"] == "a.b",
          "missing property path escapes punctuation without implying nesting");
    json false_error = diagnose({{"type", "object"}, {"properties", {{"blocked", false}}}},
                                "{\"blocked\":\"secret-value\"}");
    check(false_error["path"] == "$.items.blocked" && false_error["keyword"] == "falseSchema",
          "false property schema is distinct from an undeclared property");
    json allowed_error = diagnose({{"type", "object"}, {"additionalProperties", false},
        {"properties", {{"blocked", false}, {"path", {{"type", "string"}}}}}}, "{\"extra\":1}");
    check(allowed_error["allowed_properties"] == json::array({"path"}),
          "allowed property hint excludes explicitly forbidden properties");
    json many_properties = json::object();
    for (int i = 0; i < 20; ++i)
        many_properties[std::to_string(i) + std::string(200, 'x')] = {{"type", "string"}};
    json bounded = diagnose({{"type", "object"}, {"properties", many_properties},
                             {"additionalProperties", false}}, "{\"extra\":\"secret-value\"}");
    check(bounded["allowed_properties"].size() == 8 &&
          bounded["allowed_properties_truncated"] == true && bounded.dump().size() < 2000,
          "large schema diagnostics have bounded property names and count");
    toolparse::StreamParser duplicate(tools(), make_id);
    duplicate.feed("<tool_call>\n<function=write_file>\n<parameter=path>\na\n</parameter>\n"
                   "<parameter=path>\nb\n</parameter>\n</function>\n</tool_call>");
    duplicate.finish();
    check(duplicate.calls().empty() && duplicate.has_partial_call() &&
          duplicate.error().find("Duplicate") != std::string::npos &&
          duplicate.error_details()["tool"] == "write_file" &&
          duplicate.error_details()["keyword"] == "duplicateParameter" &&
          duplicate.error_details()["path"] == "$.path",
          "duplicate XML parameters are rejected instead of last-key-wins");

    toolparse::StreamParser unicode_name(tools(), make_id);
    unicode_name.feed("<tool_call>\n<function=" + std::string(127, 'x') +
                      "\xe4\xb8\xad>\n</function>\n</tool_call>");
    unicode_name.finish();
    check(unicode_name.has_partial_call() && unicode_name.error().size() < 200,
          "bounded UTF-8 diagnostic does not split or throw");
    // Strict mode must not emit tool events before both the XML frame and
    // the arguments have been validated, even with byte-oriented input.
    const toolparse::Validation strict{true, true, {}};
    auto wire = [](const std::string& key, const std::string& text) {
        return "<tool_call>\n<function=write_file>\n<parameter=" + key + ">\n" +
               text + "\n</parameter>\n</function>\n</tool_call>";
    };
    const std::string body(128 * 1024, 'x');
    const std::string large = wire("content", body);
    toolparse::StreamParser atomic(tools(), make_id, true, strict);
    bool premature = false;
    for (size_t i = 0; i + 1 < large.size(); ++i)
        if (!atomic.feed(std::string_view(large).substr(i, 1)).empty()) premature = true;
    check(!premature && atomic.calls().empty() && atomic.can_resume_call(),
          "strict call waits for last delimiter byte");
    auto events = atomic.feed(">");
    check(events.size() == 3 && events[0].type == toolparse::EventType::CallStart &&
          events[1].type == toolparse::EventType::ArgumentsDelta &&
          events[2].type == toolparse::EventType::CallEnd &&
          events[0].id == events[2].id && events[1].data == events[2].data &&
          json::parse(events[1].data)["content"] == body && atomic.finish().empty(),
          "128 KiB strict argument delivered intact in order");
    auto reject_strict = [&](const std::string& key, const std::string& text,
                             const char* keyword, const char* path) {
        toolparse::StreamParser p(tools(), make_id, true, strict);
        check(p.feed(wire(key, text)).empty() && p.finish().empty() && !p.can_resume_call() &&
              p.calls().empty() && p.has_partial_call() && p.error_details()["keyword"] == keyword &&
              p.error_details()["path"] == path && p.error_details()["call_index"] == 0,
              keyword);
    };
    reject_strict("items", R"([{"a.b":1,"a\u002eb":2}])", "duplicateParameter", "$.items[0][\"a.b\"]");
    reject_strict("items", std::string(70, '[') + std::string(70, ']'), "validationDepth", "$.items");
    reject_strict("mode", "01", "type", "$.mode");
    reject_strict("flag", "TRUE", "type", "$.flag");
    reject_strict("flag", "True", "type", "$.flag");
    auto xml35 = strict;
    xml35.qwen4_xml_boolean = true;
    for (const std::string raw : {"true", "false", "True", "False"}) {
        toolparse::StreamParser p(tools(), make_id, true, xml35);
        for (char c : wire("flag", raw)) p.feed(std::string(1, c));
        p.finish();
        check(p.calls().size() == 1 && json::parse(p.calls()[0].arguments)["flag"] ==
              (raw == "True" || raw == "true"), "typed XML boolean");
    }
    for (const std::string raw : {"TRUE","FALSE","tRuE","1","0","\"True\"","\"true\"","yes","null","TrueX"}) {
        toolparse::StreamParser p(tools(), make_id, true, xml35);
        check(p.feed(wire("flag", raw)).empty() && p.finish().empty() &&
              p.calls().empty() && p.has_partial_call(), "invalid XML boolean rejected");
    }
    toolparse::StreamParser literal_bool(tools(), make_id, true, xml35);
    literal_bool.feed(wire("content", "True"));
    literal_bool.finish();
    check(literal_bool.calls().size() == 1 &&
          json::parse(literal_bool.calls()[0].arguments)["content"] == "True", "preserve string");
    auto constrained = tools();
    constrained[0]["function"]["parameters"]["properties"]["flag"]["const"] = false;
    toolparse::StreamParser reject_true(constrained, make_id, true, xml35);
    check(reject_true.feed(wire("flag", "True")).empty() && reject_true.calls().empty() &&
          reject_true.error_details()["keyword"] == "const", "boolean still checks const");
    reject_strict("flag", "1", "type", "$.flag");
    reject_strict("items", "[True]", "type", "$.items");
    toolparse::StreamParser truncated(tools(), make_id, true, strict);
    check(truncated.feed("<tool_call>\n<function=write_file>\n<parameter=path>\nprivate").empty() &&
          truncated.finish().empty() && truncated.error_details()["keyword"] == "framing",
          "incomplete strict call emits no partial payload");
    auto choice_tools = tools();
    auto& props = choice_tools[0]["function"]["parameters"]["properties"];
    props["mode"] = json::parse(R"({"oneOf":[{"type":"integer"},{"type":"null"}]})");
    for (const std::string& text : {std::string("7"), std::string("null")}) {
        toolparse::StreamParser p(choice_tools, make_id, true, strict);
        p.feed(wire("mode", text));
        p.finish();
        check(p.calls().size() == 1 && json::parse(p.calls()[0].arguments)["mode"] == json::parse(text),
              "strict oneOf accepts exactly one alternative");
    }
    toolparse::StreamParser strings(tools(), make_id, true, strict);
    strings.feed(wire("path", "null"));
    strings.finish();
    check(strings.calls().size() == 1 && json::parse(strings.calls()[0].arguments)["path"] == "null",
          "declared string null stays text");

    toolparse::Validation as_json;
    as_json.json_calls = true;
    auto frame = [](const std::string& s) { return "<tool_call>\n" + s + "\n</tool_call>"; };
    auto bad_json = [&](const std::string& payload, const char* keyword) {
        toolparse::StreamParser p(tools(), make_id, true, as_json);
        check(p.feed(frame(payload)).empty() && p.finish().empty() &&
              p.has_partial_call() && p.calls().empty() && !p.can_resume_call() &&
              p.error_details()["keyword"] == keyword && p.error_details()["call_index"] == 0 &&
              p.error().find("DO_NOT_ECHO") == std::string::npos, keyword);
    };
    bad_json(R"({"name":"write_file","arguments":{"path":"DO_NOT_ECHO","pa\u0074h":2}})", "duplicateParameter");
    bad_json(R"({"name":"read_file","name":"write_file","arguments":{}})", "duplicateParameter");
    bad_json(R"({"name":"read_file"})", "argumentsObject");
    bad_json(R"({"name":"read_file","arguments":"{}"})", "argumentsObject");
    bad_json(R"({"name":"read_file","arguments":null})", "argumentsObject");
    bad_json(R"({"name":"write_file","arguments":{"mode":"7"}})", "type");
    bad_json(R"({"name":"bogus","arguments":{}})", "unknownTool");
    bad_json(R"({"name":"write_file","arguments":{},"extra":1})", "additionalProperties");
    bad_json(R"({"name":"read_file","arguments":{},})", "invalidJson");
    bad_json(R"(oops {"name":"read_file","arguments":{}})", "framing");
    bad_json(R"({"name":"read_file","arguments":{}}{})", "framing");
    bad_json(R"({"name":"read_file","arguments":{"a":)" + std::string(70, '['), "validationDepth");
    bad_json(R"({"name":"read_file","arguments":{"a":")" + std::string(1024 * 1024, 'x'), "frameLimit");
    json many = json::object();
    for (int i = 0; i < 4100; ++i) many[std::to_string(i)] = i;
    bad_json(json{{"name", "read_file"}, {"arguments", many}}.dump(), "keyLimit");

    const json json_args = {{"content", body + " escaped \\\" }</tool_call> 中文"},
                            {"mode", 7}, {"flag", true}, {"items", {1, nullptr, 3}}};
    const auto object = json{{"name", "write_file"}, {"arguments", json_args}}.dump();
    const auto complete = frame(object);
    toolparse::StreamParser chunks(tools(), make_id, true, as_json);
    bool early = false;
    for (size_t i = 0; i + 1 < complete.size(); ++i)
        if (!chunks.feed(std::string_view(complete).substr(i, 1)).empty()) early = true;
    auto received = chunks.feed(">");
    check(!early && received.size() == 3 && received[0].id == received[2].id &&
          json::parse(received[1].data) == json_args && chunks.finish().empty() &&
          chunks.calls().size() == 1, "JSON 128 KiB bytewise, escaped closer and typed arguments");
    toolparse::StreamParser partial_json(tools(), make_id, true, as_json);
    partial_json.feed("<tool_call>{\"name\":\"read_file\",\"arguments\":{\"x\":\"abc");
    check(!partial_json.can_resume_call() && partial_json.finish().empty() &&
          partial_json.has_partial_call(), "never resume inside JSON payload");
    toolparse::StreamParser full_json(tools(), make_id, true, as_json);
    full_json.feed("<tool_call>" + object);
    check(full_json.calls().empty() && full_json.can_resume_call() &&
          full_json.feed("</tool_call>").size() == 3, "resume validated JSON missing only closing tag");
    toolparse::StreamParser limit(tools(), make_id, true, as_json);
    for (int i = 0; i < 65; ++i) limit.feed(frame(R"({"name":"read_file","arguments":{}})"));
    check(limit.calls().size() == 64 && limit.error_details()["keyword"] == "callLimit",
          "bounded number of JSON calls");

    // Empty file replacement needs client confirmation. The parser must not
    // release any prefix to streaming clients, even without strict validation.
    json edits = json::parse(R"([{"type":"function","function":{"name":"edit_file","parameters":{
        "type":"object","properties":{"path":{"type":"string"},"old_string":{"type":"string"},
        "new_string":{"type":"string"}}}}}])");
    const std::string erase =
        "<tool_call>\n<function=edit_file>\n<parameter=path>\na.txt\n</parameter>\n"
        "<parameter=old_string>\nprivate text\n</parameter>\n"
        "<parameter=new_string>\n\n</parameter>\n</function>\n</tool_call>";
    toolparse::StreamParser blocked(edits, make_id);
    bool leaked = false;
    for (char c : erase)
        if (!blocked.feed(std::string_view(&c, 1)).empty()) leaked = true;
    check(!leaked && blocked.finish().empty() && blocked.calls().empty() &&
          blocked.has_partial_call() && !blocked.can_resume_call() &&
          blocked.error_details()["keyword"] == "emptyReplacement" &&
          blocked.error_details()["path"] == "$.new_string" &&
          blocked.error_details().dump().find("private text") == std::string::npos,
          "unconfirmed bytewise edit blocked with no events and no sensitive data");

    std::string custom = erase;
    custom.replace(custom.find("edit_file"), 9, "my_patch");
    for (const char* schema : {
             "null", "{}", R"({"type":"object","additionalProperties":true})",
             R"({"additionalProperties":{"type":"string"}})",
             R"({"properties":{"path":{"type":"string"}}})",
             R"({"allOf":[{"type":"object"}]})", R"({"anyOf":[{}]})", R"({"oneOf":[{}]})",
             R"({"patternProperties":{".*":{"type":"string"}},"additionalProperties":false})"}) {
        json fn = {{"name", "my_patch"}};
        if (std::string(schema) != "null") fn["parameters"] = json::parse(schema);
        const json defs = json::array({{{"type", "function"}, {"function", fn}}});
        toolparse::StreamParser denied(defs, make_id);
        bool early_event = false;
        for (char c : custom)
            if (!denied.feed(std::string_view(&c, 1)).empty()) early_event = true;
        check(!early_event && denied.finish().empty() && denied.calls().empty() &&
              denied.error_details()["keyword"] == "emptyReplacement",
              "unknown edit shape cannot publish any XML tool event");
    }

    // Ordinary content and a previous valid call have independent lifetimes.
    json combined = closed;
    combined.push_back(json::parse(R"({"type":"function","function":{"name":"my_patch"}})"));
    toolparse::StreamParser mixed(combined, make_id);
    auto plain = mixed.feed("ready");
    check(plain.size() == 1 && plain[0].type == toolparse::EventType::Content,
          "plain content streams without waiting for the next tool");
    auto prior = mixed.feed(code_call);
    check(!prior.empty() && mixed.calls().size() == 1 && mixed.feed(custom).empty() &&
          mixed.finish().empty() && mixed.calls().size() == 1 &&
          mixed.error_details()["call_index"] == 1,
          "late rejection publishes no second call and preserves the first");

    std::string safe = custom;
    safe.insert(safe.rfind("\n</parameter>"), "updated");
    toolparse::StreamParser delayed(combined, make_id);
    check(delayed.feed(safe.substr(0, safe.size() - 1)).empty() && delayed.calls().empty(),
          "open nonempty edit waits for the final delimiter byte");
    const auto batch = delayed.feed(">");
    check(batch.size() == 3 && batch[0].type == toolparse::EventType::CallStart &&
          batch[1].type == toolparse::EventType::ArgumentsDelta &&
          batch[2].type == toolparse::EventType::CallEnd && delayed.calls().size() == 1 &&
          batch[1].data == delayed.calls()[0].arguments &&
          json::parse(batch[1].data)["new_string"] == "updated" && delayed.finish().empty(),
          "open nonempty edit publishes one complete validated call");

    toolparse::StreamParser standalone(combined, make_id);
    standalone.feed("<tool_call>\n<function=my_patch>\n<parameter=new_string>\n\n"
                    "</parameter>\n</function>\n</tool_call>");
    standalone.finish();
    check(standalone.calls().size() == 1 &&
          json::parse(standalone.calls()[0].arguments)["new_string"] == "",
          "deferring an open schema must not turn standalone text into a deletion");

    toolparse::Validation approved;
    approved.confirmed_empty_edit = toolparse::EmptyEdit{"edit_file", "a.txt", "private text"};
    toolparse::StreamParser once(edits, make_id, true, approved);
    auto first_edit = once.feed(erase);
    check(first_edit.size() == 3 && once.feed(erase).empty() &&
          once.error_details()["call_index"] == 1 && once.calls().size() == 1,
          "one deletion confirmation cannot cover a second edit");
    toolparse::StreamParser wrong_tool(edits, make_id, true, [] {
        toolparse::Validation v;
        v.confirmed_empty_edit = toolparse::EmptyEdit{"another_tool", "a.txt", "private text"};
        return v;
    }());
    check(wrong_tool.feed(erase).empty() && wrong_tool.has_partial_call(), "confirmation binds tool name");

    toolparse::Validation json_edit;
    json_edit.json_calls = true;
    toolparse::StreamParser misplaced(edits, make_id, true, json_edit);
    check(misplaced.feed(frame(R"({"name":"edit_file","arguments":{},"path":"a.txt","old_string":"x","new_string":"y"})")).empty() &&
          misplaced.error_details()["keyword"] == "additionalProperties" && misplaced.calls().empty(),
          "never flatten misplaced sibling arguments into an executable edit");
    // Only the optional Qwen4 renderer uses json_call. Keep the same
    // validation boundary even when the closer or a UTF-8 value is split.
    auto dual = json_edit;
    dual.strict = true;
    dual.frame.qwen4_json = true;
    const std::string envelope =
        R"({"name":"write_file","arguments":{"path":"中</json_call>","items":[1,true,null]}})";
    const std::string block = "<json_call>\n" + envelope + "\n</json_call>";
    for (size_t cut = 1; cut < block.size(); ++cut) {
        toolparse::StreamParser p(closed, make_id, true, dual);
        check(p.feed(block.substr(0, cut)).empty() && p.calls().empty(), "dual JSON premature event");
        p.feed(block.substr(cut));
        p.finish();
        check(p.error().empty() && p.calls().size() == 1 &&
              json::parse(p.calls()[0].arguments) == json::parse(envelope)["arguments"],
              "dual JSON split frame");
    }
    toolparse::StreamParser dual_partial(closed, make_id, true, dual);
    dual_partial.feed("<json_call>\n" + envelope);
    check(dual_partial.can_resume_call() && dual_partial.calls().empty(), "dual JSON resume");
    toolparse::StreamParser legacy_tag(closed, make_id, true, dual);
    for (char c : frame(envelope))
        check(legacy_tag.feed(std::string(1, c)).empty(), "legacy delimiter exposed");
    check(!legacy_tag.error().empty() && legacy_tag.calls().empty(), "wrong protocol");
    toolparse::StreamParser dual_empty(edits, make_id, true, dual);
    dual_empty.feed(R"(<json_call>{"name":"edit_file","arguments":{"path":"a.txt","old_string":"x","new_string":""}}</json_call>)");
    check(dual_empty.error_details()["keyword"] == "emptyReplacement" && dual_empty.calls().empty(),
          "dual JSON deletion guard");
    toolparse::StreamParser empty_object(edits, make_id, true, json_edit);
    check(empty_object.feed(frame(R"({"name":"edit_file","arguments":{"path":"a.txt","old_string":"x","new_string":""}})")).empty() &&
          empty_object.error_details()["keyword"] == "emptyReplacement" && !empty_object.can_resume_call(),
          "JSON empty edit rejected before resume");

    std::puts("RESULT PASS");
    return 0;
}
