// Windows companion runtime for the official Qwen4-35B-A3B geometry.
// The memory terms follow the BF16 layout of Qwenox v0.1.8's launcher.
#pragma once

#include "gguf.h"
#include "hgn.h"
#include "qwen4_runtime_paths.h"
#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <initializer_list>
#include <stdexcept>
#include <string>

namespace qwen4_35b {
inline constexpr int native_context = 1048576;
inline constexpr uint64_t MiB = 1024 * 1024;

inline bool matches(const gguf::File& f) {
    return f.arch() == "qwen4exp" && f.kv_i("qwen4exp.embedding_length", 0) == 2048 &&
           f.kv_i("qwen4exp.expert_count", 0) == 256 && f.kv_i("qwen4exp.expert_used_count", 0) == 8 &&
           f.kv_i("qwen4exp.expert_feed_forward_length", 0) == 512;
}

inline bool shape(const hgn::Tensor* tensor, std::initializer_list<uint64_t> dims) {
    return tensor && tensor->ndims == dims.size() && std::equal(dims.begin(), dims.end(), tensor->dims);
}

inline bool matches(const hgn::Checkpoint& base) {
    return shape(base.find("embed_tokens.weight"), {248320, 2048}) &&
           shape(base.find("layers.39.mlp.experts.down_proj.weight"), {256, 2048, 512}) &&
           shape(base.find("layers.39.mlp.experts.gate_up_proj.weight"), {256, 1024, 2048}) &&
           !base.find("layers.40.mlp.experts.down_proj.weight");
}

inline uint64_t resident(const hgn::Checkpoint& model) {
    uint64_t total = 0;
    for (const auto& entry : model.tensors()) {
        const auto& t = entry.second;
        // These tables stay mapped on the host in the companion engine.
        if (t.dtype == 4 || t.name == "layers.1.ple.ngram_embedding.weight" ||
            t.name.rfind("mtp.spec_cost.", 0) == 0) continue;
        total += (t.data_size + 255) & ~uint64_t(255);
    }
    return total;
}

inline uint64_t hgn_weights(hgn::Checkpoint& base, const std::string& ngram, const std::string& draft,
                            const std::string& vision, const std::string& overlay) {
    if (!overlay.empty()) base.add_overlay(overlay.c_str());
    if (!ngram.empty()) base.add_overlay(ngram.c_str());
    const auto* table = base.find("layers.1.ple.ngram_embedding.weight");
    if (!table || table->ndims != 3 || table->dims[0] != 128 || table->dims[2] != 128)
        throw std::runtime_error("Qwen4-35B HGN requires its matching PLE n-gram table");
    if (!draft.empty()) {
        // The base can already contain an MTP head. Check the selected sidecar itself.
        const auto* old = base.find("mtp.fc_hidden.weight");
        const auto* old_data = old ? old->data : nullptr;
        base.add_overlay(draft.c_str());
        const auto* fc = base.find("mtp.fc_hidden.weight");
        if (!shape(fc, {2048, 2048}) || fc->data == old_data ||
            !shape(base.find("mtp.layers.0.mlp.experts.gate_up_proj.weight"), {256, 1024, 2048}))
            throw std::runtime_error("Incompatible Qwen4-35B HGN draft head");
    }
    uint64_t total = resident(base);
    if (!vision.empty()) {
        struct Tower : hgn::Checkpoint {
            using hgn::Checkpoint::Checkpoint;
            ~Tower() { close(); }
        } tower(vision.c_str());
        const auto* out = tower.find("visual.merger.linear_fc2.weight");
        if (!out || out->ndims != 2 || out->dims[0] != 2048)
            throw std::runtime_error("Qwen4-35B requires a 2048-dimensional vision projector");
        total += resident(tower);
    }
    return total;
}

inline uint64_t resident(const gguf::File& f) {
    uint64_t total = 0;
    for (const auto& entry : f.tensors()) {
        // The PLE table is accessed through the mapped file, including on split weights.
        if (entry.first != "per_layer_token_embd.weight")
            total += (entry.second.nbytes + 255) & ~uint64_t(255);
    }
    return total;
}

// The official embedder replaces gate/up/down with a fused gate-up matrix
// and a down matrix, and stores rotation scales as separate F16 tensors.
inline bool embedded_ht4r_experts(const gguf::File& base) {
    if (!base.has_ht4r()) return false;
    const auto layers = base.kv_i("qwenox.ht4r.layers", 0);
    const bool mtp = base.kv_i("qwenox.ht4r.mtp", 0) != 0;
    if (base.kv_i("qwenox.ht4r.version", 0) != 1 || (layers != 0 && layers != 40) ||
        ((layers || mtp) && base.kv_i("qwenox.ht4r.experts", 0) != 256))
        throw std::runtime_error("Unsupported Qwen4-35B HT4R metadata");

    auto scales = [&](const std::string& name, uint64_t elements) {
        const auto& t = base.at(name);
        if (t.type != gguf::F16 || t.numel() != elements)
            throw std::runtime_error("Invalid HT4R rotation scales: " + name);
    };
    int64_t dense = 0, experts = 0;
    for (const auto& entry : base.tensors()) {
        const auto& t = entry.second;
        if (t.type != gguf::QWENOX_HT4R) continue;
        const auto suffix = t.name.rfind(".weight");
        if (suffix == std::string::npos || suffix + 7 != t.name.size())
            throw std::runtime_error("Invalid HT4R weight name: " + t.name);
        const std::string stem = t.name.substr(0, suffix);
        if (t.nd == 2) ++dense;
        else ++experts;
        if (t.nd == 3 && !base.find(stem + ".suh"))
            scales(stem.substr(0, stem.rfind('.')) + ".su", t.ne[0]);
        else
            scales(stem + ".suh", t.ne[2] * t.ne[0]);
        scales(stem + ".svh", t.ne[2] * t.ne[1]);
    }
    if (dense != base.kv_i("qwenox.ht4r.dense", 0) || experts != 2 * (layers + mtp))
        throw std::runtime_error("Incomplete Qwen4-35B HT4R tensor set");
    for (int i = 0; i < layers + mtp; ++i) {
        const std::string prefix = (i == layers ? "mtp.layers.0" : "layers." + std::to_string(i)) + ".mlp.experts.";
        const auto& gu = base.at(prefix + "gate_up_proj.weight");
        const auto& down = base.at(prefix + "down_proj.weight");
        if (gu.type != gguf::QWENOX_HT4R || gu.ne[0] != 2048 || gu.ne[1] != 1024 || gu.ne[2] != 256 ||
            down.type != gguf::QWENOX_HT4R || down.ne[0] != 512 || down.ne[1] != 2048 || down.ne[2] != 256)
            throw std::runtime_error("Invalid Qwen4-35B HT4R expert geometry: " + prefix);
    }
    return layers != 0;
}

inline uint64_t weights(const gguf::File& base, const gguf::File* draft, const std::string& vision) {
    const auto layers = base.kv_i("qwen4exp.block_count", 0);
    const auto& embedding = base.at("token_embd.weight");
    if ((layers != 40 && layers != 41) || embedding.ne[0] != 2048 || embedding.ne[1] != 248320 ||
        base.at("per_layer_token_embd.weight").ne[0] != 128)
        throw std::runtime_error("Unsupported Qwen4-35B trunk or PLE geometry");
    if (!embedded_ht4r_experts(base)) {
        const auto& gate = base.at("blk.39.ffn_gate_exps.weight");
        if (gate.ne[0] != 2048 || gate.ne[1] != 512 || gate.ne[2] != 256)
            throw std::runtime_error("Unsupported Qwen4-35B routed expert geometry");
    }
    uint64_t size = resident(base) + 205 * MiB;
    if (draft) {
        if (!matches(*draft) || draft->at("blk.40.nextn.eh_proj.weight").ne[0] != 4096 ||
            draft->at("blk.40.ffn_gate_exps.weight").ne[2] != 256)
            throw std::runtime_error("Incompatible Qwen4-35B MTP sidecar");
        size += resident(*draft) + 300 * MiB;
    }
    if (!vision.empty()) {
        gguf::File tower(vision);
        if (tower.arch() != "clip" || tower.kv_i("clip.vision.projection_dim", 0) != 2048)
            throw std::runtime_error("Qwen4-35B requires a 2048-dimensional vision projector");
        size += resident(tower);
    }
    return size;
}

struct WorkingMemory { uint64_t kv, workspace; };

inline WorkingMemory working_memory(int context, int slots, bool paged, int pool,
                                    int chunk, int concurrent_chunk, bool mtp, bool vision) {
    const uint64_t pages = (uint64_t(pool) + 255) / 256;
    const uint64_t rows = paged ? (pages + 1) * 256 : uint64_t(context);
    const uint64_t blocks = (uint64_t(context) + 3) / 4;
    const uint64_t index_rows = paged ? (pages + 1) * 64 : blocks;
    // 10 QSA layers, K/V plus transposed V, and separate MTP K/V. BF16, width 512.
    uint64_t kv = 10 * rows * 3 * 512 * 2 + (mtp ? rows * 2 * 512 * 2 : 0);
    kv += (10 + unsigned(mtp)) * index_rows * 132;
    int batch = std::min(context, chunk > 0 ? chunk : 8192);
    if (slots > 1 && concurrent_chunk > 0) batch = std::min(batch, concurrent_chunk);
    const uint64_t bp = uint64_t(batch);
    uint64_t work = uint64_t(std::min(context, 256)) * 4 * blocks * 4 + bp * 512 * 4;
    work += (bp / 4 + 1) * 2052 * 6;
    // FP32/BF16 prefill activations, router and top-8 MoE tiles, and MTP taps.
    work += bp * (10*8192*4 + 6*2048*4 + 256*4 + 2*4096*4 + 2*32*4 +
                  8192*4 + 2*4096*4 + 3*512*4 + 532 + 8*2048*2 + 8*512*4 +
                  (8192 + 2*4096 + 8192)*2 + 8*28 + (mtp ? 3*8192*4 : 0));
    work += uint64_t(2)*30*32*128*128*4*slots + uint64_t(248320)*4*65;
    work += (8+192+520+800)*MiB;
    if (vision) work += 1536*MiB;
    return {kv,work};
}
}  // namespace qwen4_35b
