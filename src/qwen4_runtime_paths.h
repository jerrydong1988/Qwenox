#pragma once
#include <cctype>
#include <string>

namespace qwen4_35b {
inline constexpr const char* backend = "qwen4_35b_gguf";
inline constexpr const char* hgn_backend = "qwen4_35b_hgn";
inline bool uses_companion(const std::string& name) {
    return name == backend || name == hgn_backend;
}
inline bool is_gguf_path(const std::string& path) {
    if (path.size() < 5) return false;
    auto ext = path.substr(path.size() - 5);
    for (char& c : ext) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return ext == ".gguf";
}
inline constexpr const char* directory = "build/qwen4-35b-v0.1.8";
inline constexpr const char* engine = "qwenox-engine-win.exe";
inline constexpr const char* api = "qwenox-api-win.exe";
}  // namespace qwen4_35b
