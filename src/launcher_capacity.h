// Launcher policy only; engine wire ctx remains a per-sequence limit.
#pragma once
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <string>
#include "service_conf.h"

namespace launcher_capacity {
inline bool qwen27(const std::string& path) {
    // HGN header: model_name starts at byte 40, independent of filename.
    unsigned char header[104] = {};
    if (FILE* f = fopen(path.c_str(), "rb")) {
        const size_t n = fread(header, 1, sizeof header, f); fclose(f);
        if (n == sizeof header)
            return !memcmp(header, "HGN1", 4) &&
                   !memcmp(header + 40, "Qwen3.8-27B", sizeof("Qwen3.8-27B") - 1);
    }
    return false;
}
struct Policy {
    long context = 0, parallel = 0, paged = 0, pool = 0, required = 0;
    bool dense27 = false, automatic = true;
    std::string error;
};
inline Policy evaluate(const svcconf::Conf& c, const std::string& model_path) {
    Policy p;
    p.dense27 = qwen27(model_path);
    auto integer = [&](const char* key, const char* fallback, long* out) {
        if (!svcconf::parse_int(svcconf::cfg(c, key, fallback), out)) p.error = std::string(key) + " must be an integer";
    };
    integer("MAX_CONTEXT", "262144", &p.context); integer("PARALLEL", "1", &p.parallel);
    integer("KV_PAGED", "1", &p.paged); integer("KV_POOL_TOKENS", "0", &p.pool);
    const std::string mode = svcconf::cfg(c, "KV_POOL_MODE", "auto");
    p.automatic = mode == "auto";
    if (mode != "auto" && mode != "shared") p.error = "KV_POOL_MODE must be auto or shared";
    if (!p.error.empty()) return p;
    if (p.context < 1024 || p.context > 1048576 || p.parallel < 1 || p.parallel > 8 || p.pool < 0 || p.pool > 16777216 || (p.paged != 0 && p.paged != 1)) {
        p.error = "Context/concurrency/KV values are outside their supported ranges"; return p;
    }
    p.required = p.context * p.parallel;
    if (p.dense27) {
        long chunk=0; integer("PREFILL_CHUNK", "0", &chunk);
        if (p.context > 262144) p.error = "27B HGN supports at most 256K (262144) tokens per request";
        else if (p.parallel != 1) p.error = "27B HGN supports one concurrent request; set PARALLEL=1";
        else if (p.paged != 0 || p.pool != 0) p.error = "27B HGN uses dedicated KV; set KV_PAGED=0 and KV_POOL_TOKENS=0";
        else if (chunk < 0 || chunk > 512) p.error = "27B HGN prefill chunk must be 0 (default) or 1..512";
        p.pool = 0;
    } else {
        if (p.parallel > 1 && !p.paged) p.error = "Concurrency requires paged KV";
        if (p.paged) p.pool = p.automatic ? p.required : std::max(p.context, p.pool);
        else p.pool = 0;
        if (std::max(p.pool, p.context) > 524288)
            p.error = "Required KV pool exceeds 512K (524288); reduce context/concurrency or choose a shared pool";
    }
    return p;
}
} // namespace launcher_capacity
