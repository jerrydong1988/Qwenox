#pragma once
// Both Windows launchers are rooted at the installation directory. Never infer
// a packaged engine's generation from a marketing name or a directory scan.
#include "qwen4_runtime_paths.h"
#include "../third_party/nlohmann/json.hpp"
#include <windows.h>
#include <wincrypt.h>
#include <cstdlib>
#include <fstream>
#include <stdexcept>
#include <string>

namespace win_runtime {
struct Selection {
    std::string directory, engine, api, version;
    bool current = false;
    bool engine_ok = false, api_ok = false, kernels_ok = false;
    std::string error;
    bool ready() const { return error.empty() && engine_ok && api_ok && kernels_ok; }
};

inline bool plain(const std::string& path, bool directory = false) {
    const DWORD attrs = GetFileAttributesA(path.c_str());
    return attrs != INVALID_FILE_ATTRIBUTES && !(attrs & FILE_ATTRIBUTE_REPARSE_POINT)
        && bool(attrs & FILE_ATTRIBUTE_DIRECTORY) == directory;
}

inline std::string sha256(const std::string& path) {
    struct Provider {
        HCRYPTPROV context = 0;
        HCRYPTHASH hash = 0;
        ~Provider() {
            if (hash) CryptDestroyHash(hash);
            if (context) CryptReleaseContext(context, 0);
        }
    } p;
    if (!CryptAcquireContextW(&p.context, nullptr, nullptr, PROV_RSA_AES, CRYPT_VERIFYCONTEXT) ||
        !CryptCreateHash(p.context, CALG_SHA_256, 0, 0, &p.hash))
        throw std::runtime_error("Cannot initialize Windows SHA-256");
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("Cannot read " + path);
    char buf[65536];
    while (in) {
        in.read(buf, sizeof buf);
        if (in.gcount() && !CryptHashData(p.hash, reinterpret_cast<const BYTE*>(buf),
                                         static_cast<DWORD>(in.gcount()), 0))
            throw std::runtime_error("Cannot hash " + path);
    }
    BYTE digest[32];
    DWORD size = sizeof digest;
    if (!in.eof() || !CryptGetHashParam(p.hash, HP_HASHVAL, digest, &size, 0) || size != sizeof digest)
        throw std::runtime_error("Incomplete hash for " + path);
    std::string out;
    for (BYTE b : digest) {
        constexpr char hex[] = "0123456789abcdef";
        out += hex[b >> 4];
        out += hex[b & 15];
    }
    return out;
}

// Native startup and --check validate the complete selected executable/DLL set.
// Web preflight only checks layout and presence, avoiding repeated large reads.
inline Selection resolve(const std::string& backend, bool verify) {
    Selection s;
    const bool q4 = qwen4_35b::uses_companion(backend);
    const bool flash = backend == "flash_hgn" || backend == "flash_gguf";
    const bool legacy = std::getenv("QWENOX_FLASH_LEGACY") != nullptr;
    try {
        if (GetFileAttributesA("runtime.json") == INVALID_FILE_ATTRIBUTES &&
            GetLastError() == ERROR_FILE_NOT_FOUND &&
            GetFileAttributesA("build/runtime") == INVALID_FILE_ATTRIBUTES &&
            GetFileAttributesA("build/legacy") == INVALID_FILE_ATTRIBUTES) {
            // Unpackaged developer builds still use the outputs of build_win.sh.
            s.directory = "build";
            s.engine = plain("build/qwenox-engine-win.exe") ? "build/qwenox-engine-win.exe" : "build/gdec-win.exe";
            s.api = plain("build/qwenox-win.exe") ? "build/qwenox-win.exe" : "build/gdec-api-win.exe";
            if (q4) throw std::runtime_error("35B requires a versioned runtime.json");
            s.engine_ok = plain(s.engine);
            s.api_ok = plain(s.api);
            s.kernels_ok = plain("build/rocblas/library", true) && plain("build/hipblaslt/library", true);
        } else {
            if (!plain("runtime.json") || !plain("build", true))
                throw std::runtime_error("Missing or redirected runtime.json / build");
            std::ifstream input("runtime.json", std::ios::binary | std::ios::ate);
            if (!input || input.tellg() <= 0 || input.tellg() > 1024 * 1024)
                throw std::runtime_error("Invalid runtime.json size");
            input.seekg(0);
            const auto m = nlohmann::json::parse(input, nullptr, false);
            if (!m.is_object() || m.at("schema_version") != 1 || m.at("gpu_arch") != "gfx1151")
                throw std::runtime_error("Invalid runtime.json schema or GPU architecture");
            s.version = m.at("version").get<std::string>();
            const std::string rev = m.at("upstream_commit").get<std::string>();
            if (rev.size() != 40 || rev.find_first_not_of("0123456789abcdef") != std::string::npos ||
                s.version.size() < 7 || s.version.size() > rev.size() || rev.rfind(s.version, 0) != 0)
                throw std::runtime_error("Invalid runtime.json version");
            s.current = q4 || (flash && !legacy);
            const auto& bundle = m.at(s.current ? "active" : "legacy");
            s.directory = bundle.at("directory").get<std::string>();
            if (s.directory != (s.current ? "build/runtime/" + s.version : "build/legacy") ||
                (s.current && !plain("build/runtime", true)) || !plain(s.directory, true))
                throw std::runtime_error("Invalid or unavailable runtime directory");
            const auto component = [&](const char* role, const char* expected) {
                if (bundle.at(role) != expected)
                    throw std::runtime_error(std::string("Invalid runtime component: ") + role);
                return s.directory + "/" + expected;
            };
            s.engine = component("engine", s.current ? "qwenox-engine-win.exe" : "gdec-win.exe");
            s.api = q4 ? component("api_35b", "qwenox-api-35b-win.exe")
                       : component("api_flash", "qwenox-api-flash-win.exe");
            const auto& hashes = m.at("sha256");
            const auto check = [&](const std::string& path) {
                if (!plain(path) || !hashes.contains(path)) return false;
                if (verify && hashes.at(path) != sha256(path))
                    throw std::runtime_error("SHA-256 mismatch: " + path);
                return true;
            };
            s.engine_ok = check(s.engine);
            s.api_ok = check(s.api);
            s.kernels_ok = true;
            for (const char* lib : {"rocblas", "hipblaslt"}) {
                const std::string dir = s.directory + "/" + lib;
                if (!plain(dir, true) || !plain(dir + "/library", true) ||
                    !plain(dir + "/library/gfx1151", true)) s.kernels_ok = false;
            }
            for (const char* dll : {"amdhip64_7.dll", "amd_comgr.dll", "libhipblaslt.dll",
                                    "msvcp140.dll", "origami.dll", "rocblas.dll", "rocm_kpack.dll",
                                    "vcruntime140.dll", "vcruntime140_1.dll"}) {
                if (!check(s.directory + "/" + dll)) s.kernels_ok = false;
            }
        }
        if (!s.engine_ok) s.error = "Missing engine: " + s.engine;
        else if (!s.api_ok) s.error = "Missing API: " + s.api;
        else if (!s.kernels_ok) s.error = "Missing kernel database or DLL in " + s.directory;
    } catch (const std::exception& ex) {
        s.error = std::string("Runtime configuration: ") + ex.what();
    }
    return s;
}
} // namespace win_runtime
