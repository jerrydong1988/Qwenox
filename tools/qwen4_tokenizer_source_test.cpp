// CPU-only regression for the Qwen4-35B Uncensored directory and matching GGUF.
#include "../src/api/tokenizer.h"
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>

namespace fs = std::filesystem;

static void check(bool ok, const std::string& message) {
    if (!ok) throw std::runtime_error(message);
}

int main(int argc, char** argv) {
    if (argc != 4) {
        std::cerr << "Usage: qwen4_tokenizer_source_test TOKENIZER_DIR MATCHING_GGUF NEW_TEMP_DIR\n";
        return 2;
    }
    try {
        gdec::Tokenizer tok;
        std::string err;
        auto load = [&](const std::string& source) {
            if (!tok.load_preferred(source, argv[1], argv[1], &err)) throw std::runtime_error(err);
        };
        load(argv[2]);
        const std::string embedded = tok.chat_template();
        const std::string prompt = u8"<|im_start|>user\n计算 17 + 25。<|im_end|>\n<|fim_prefix|>";
        const auto ids = tok.encode(prompt);
        const int prefix = tok.added_token_id("<|fim_prefix|>");
        check(!embedded.empty() && prefix >= 0 && tok.is_special_token(prefix), "invalid reference GGUF");
        load(argv[1]);
        check(tok.chat_template() == embedded, "directory and embedded templates differ");
        check(tok.encode(prompt) == ids && tok.added_token_id("<|fim_prefix|>") == prefix, "token IDs differ");
        check(!tok.is_special_token(prefix) && tok.decode({prefix}, true) == "<|fim_prefix|>",
              "directory must preserve the HF added-token special flag");

        const auto dir = fs::u8path(argv[3]);
        check(fs::create_directory(dir), "fixture directory already exists");
        struct Cleanup {
            fs::path dir;
            ~Cleanup() {
                std::error_code ec;
                fs::remove(dir/"chat_template.jinja", ec);
                fs::remove(dir/"tokenizer.json", ec);
                fs::remove(dir, ec);
            }
        } cleanup{dir};
        std::ofstream(dir/"tokenizer.json") << R"({"model":{"vocab":{"a":0},"merges":[]},"added_tokens":[]})";
        auto rejects_template = [&]() {
            check(!tok.load_preferred(dir.u8string(), argv[1], argv[1], &err) &&
                  err.find("chat_template.jinja") != std::string::npos, "expected a directory template error");
        };
        rejects_template();  // The valid fallback directories cannot supply a missing template.
        std::ofstream(dir/"chat_template.jinja", std::ios::binary) << "\xEF\xBB\xBF \t\r\n";
        rejects_template();
        check(tok.encode(prompt) == ids && tok.chat_template() == embedded, "failed load changed the tokenizer");

        std::ofstream(dir/"chat_template.jinja", std::ios::binary) << "\xEF\xBB\xBF{{ 42 }}\r\nx\ry";
        load(dir.u8string());
        check(tok.chat_template() == "{{ 42 }}\nx\ny" && tok.encode("a") == std::vector<int>{0},
              "expected the selected directory's vocabulary and newline-normalized template");
        load(argv[2]);
        check(tok.chat_template() == embedded && tok.is_special_token(prefix), "GGUF failed after directory selection");
        std::cout << "PASS explicit HF and GGUF sources, special flags, template selection and failed reloads\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
