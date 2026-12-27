// Mirrors the deployed Flash allocator, including cache-layout and workspace flags.
// tools/launcher_memory_parity_test.py checks this against the engine formula.
#pragma once
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
namespace launcher_memory {
using Env=std::map<std::string,std::string>;
struct FlashShape { int layers=48,branches=4,d=2560,vocab=248320,topk=10,moe_mid=640,experts=512; };
inline uint64_t flash_workspace(const Env& env,int maxctx,bool has_mtp,bool i4r) {
  const FlashShape g_cfg;
  auto getenv=[&](const char* k)->const char* {auto it=env.find(k);return it==env.end()?nullptr:it->second.c_str();};
  auto integer=[&](const char* k,int fallback){const char* p=getenv(k);return p?atoi(p):fallback;};
  auto eff_parallel=[&](){return std::max(1,std::min(8,integer("GDEC_PARALLEL",1)));};
  auto eff_maxbatch=[&](int c){int n=integer("GDEC_PREFILL_CHUNK",8192);n=n>0?std::min(c,n):c;
    int concurrent=integer("GDEC_CONC_PREFILL_CHUNK",0);if(eff_parallel()>1&&concurrent>0)n=std::min(n,concurrent);return n;};
  auto eff_tail_slack=[&](){return std::max(0,integer("GDEC_PREFILL_TAIL_SLACK",0));};
  auto moe_q4w_env=[&](){const char* p=getenv("GDEC_MOE_Q4W");return !(p&&*p=='0');};
  auto guvb_f16_env=[&](){
    const char* backend=getenv("GDEC_V2_EXPERT_BACKEND");bool upstream=backend&&std::string(backend).rfind("upstream",0)==0;
    return upstream && integer("GDEC_W4B_PAIRS_F16",1)!=0 && integer("GDEC_V2_PAIRS_F16",1)!=0 && moe_q4w_env() &&
      !getenv("GDEC_MOE_NAIVE") && !getenv("GDEC_MOE_ATOMIC") && !getenv("GDEC_MOE_HOST_ROUTE") && !getenv("GDEC_MOE_ORDERED") &&
      !getenv("GDEC_MOE_UNTILED") && !getenv("GDEC_GGUF") && integer("GDEC_MOE_NAIVE_MAX",16)<=16;
  };
  constexpr int KV_PAGE=256,KV_PAGE_BLOCKS=64,INDEX_BATCH=1024,INDEX_BUDGET=512,QSA_DEC_NSPLIT=32,QSA_UCAP=2052,GDN_SPLIT_WS_FLOATS=20544;
  auto kv_pool_pages_for=[&](int c){return (std::max<int64_t>(c,integer("GDEC_KV_POOL_TOKENS",0))+255)/256;};
  uint64_t total=0;auto add=[&](uint64_t b){total+=(b+255)&~uint64_t(255);};
  const bool qsa_dense = getenv("GDEC_QSA_DENSE") != nullptr;
  if(i4r) {
    add(size_t(16)*g_cfg.d*4);
    add(size_t(16)*g_cfg.topk*g_cfg.d*4);
    add(size_t(16)*g_cfg.topk*2*g_cfg.moe_mid*4);
    add(size_t(16)*g_cfg.topk*g_cfg.moe_mid*4);
  }
  const bool kv_fp32 = getenv("GDEC_QSA_KV_BF16") == nullptr;
  const bool index_f32 = getenv("GDEC_INDEX_BF16") == nullptr;
  const bool btv = getenv("GDEC_QSA_WMMA") && !kv_fp32 &&
                   getenv("GDEC_QSA_WMMA_BTV");
  const bool fused = getenv("GDEC_PREFILL_UNFUSED") == nullptr;
  const bool moe_det = getenv("GDEC_MOE_ATOMIC") == nullptr;  // 与 40_model.inc 同步
  const bool moe_lt_ok = getenv("GDEC_MOE_LT") && !moe_q4w_env() && g_cfg.topk == 10 && moe_det &&
                         !getenv("GDEC_MOE_HOST_ROUTE") &&
                         !getenv("GDEC_MOE_ORDERED");
  const bool lt_cmp = getenv("GDEC_MOE_LT_CMP") != nullptr;
  const bool lt_ovl = getenv("GDEC_MOE_LT_OVL") != nullptr;
  const bool gdn_split =
      !getenv("GDEC_GDN_NOSPLIT") && !getenv("GDEC_GDN_LOOP") &&
      !getenv("GDEC_GDN_FUSED");
  const bool gdn_str = getenv("GDEC_GDN_STREAM") != nullptr;
  const bool gdn_pipe = getenv("GDEC_GDN_PIPE") != nullptr;
  const int gdn_window_chunks = [&] {
    const char* e = getenv("GDEC_GDN_WINDOW_CHUNKS");
    return e ? std::max(1, atoi(e)) : 4;
  }();
  const size_t mc = (size_t)maxctx,
               BP = (size_t)(eff_maxbatch(maxctx) + eff_tail_slack());
  const size_t ngdn = g_cfg.layers - g_cfg.layers / 4, nqsa = g_cfg.layers / 4;
  const size_t ib = (mc + 3) / 4, rb = (size_t)g_cfg.branches * g_cfg.d;
  // GDEC_KV_PAGED：KV/ik（BF16 时含 d_vcbt）按整页（256 token）取整，另加页表与
  // ik gather 缓冲。BF16 KV 的可分页条件与构造函数一致（A1c）
  const char* kvpe = getenv("GDEC_KV_PAGED");
  const bool kv_bf16_pg_ok =
      qsa_dense || (getenv("GDEC_QSA_WMMA") && !(btv && getenv("GDEC_QSA_WMMA6")));
  const bool kv_paged = (kv_fp32 || kv_bf16_pg_ok) && kvpe && atoi(kvpe) != 0;
  const size_t kvpg = (mc + KV_PAGE - 1) / KV_PAGE;
  // A2/A3：物理页池 = kv_pool_pages_for(mc) 页（默认 kvpg，GDEC_KV_POOL_TOKENS 可加大）
  // + 1 个 guard 页；页表仍是每序列 kvpg 项
  const size_t kvpool = (size_t)kv_pool_pages_for((int)mc);
  const size_t kv_rows = kv_paged ? (kvpool + 1) * KV_PAGE : mc;
  const size_t ik_rows = kv_paged ? (kvpool + 1) * KV_PAGE_BLOCKS : ib;
  // MTP draft head（构造函数同款开启条件）
  const bool moe_default = moe_det && !getenv("GDEC_MOE_ORDERED") &&
                           !getenv("GDEC_MOE_HOST_ROUTE") &&
                           !getenv("GDEC_MOE_UNTILED") &&
                           !getenv("GDEC_MOE_FP32_IO");
  const bool mtp_on = has_mtp && moe_default;
  // B0：MTP 层是 KV/ik 数组的第 nqsa 层（与 trunk 共用页池，无 d_vcbt）
  const size_t nkv = nqsa + (mtp_on ? 1 : 0);
  if (kv_paged) add(kvpg * 4);  // d_ptab
  add((size_t)64 << 20);  // decode 单行小缓冲合计（d_R..d_logits 等）
  // Match the opt-in row-batched aligned split-attention scratch allocation.
  // The base row is included in the existing single-row estimate above.
  const char* spec_policy = getenv("GDEC_SPEC_PRECISION");
  const char* spec_rows = getenv("GDEC_SPEC_QSA_BATCH");
  if (spec_policy && !strcmp(spec_policy, "aligned") && spec_rows &&
      strcmp(spec_rows, "0")) {
    const size_t rows = std::max<size_t>(1, std::min<size_t>(65, std::min(mc, BP)));
    add((rows - 1) * 2 * QSA_DEC_NSPLIT * 12 * 256 * sizeof(float));
    add((rows - 1) * 2 * QSA_DEC_NSPLIT * 12 * 2 * sizeof(float));
  }
  add(ngdn * 48 * 128 * 128 * 4);           // d_S
  add(ngdn * 3 * 10240 * 4);                // d_convst
  add(ngdn * 10240 * 4 * 4);                // d_convw
  add((size_t)g_cfg.vocab * 4 * 65);        // d_logits_b
  add(ngdn * 48 * 128 * 128 * 4 + ngdn * 3 * 10240 * 4 + 9 * 10240 * 4 +
      (qsa_dense ? 0 : nqsa * 4 * 128 * 4));  // d_ckpt
  add((size_t)48 * 2 * 64 * 128 * 4);       // d_gdn_ws
  if (gdn_split)
    add((gdn_str ? std::min<size_t>(gdn_window_chunks, (BP + 63) / 64)
                 : (BP + 63) / 64) * 48 *
        (size_t)GDN_SPLIT_WS_FLOATS * 4 * (gdn_pipe ? 2 : 1));
  add((size_t)64 << 20);                    // d_wbf16
  add((size_t)64 << 20);                    // d_ltws
  if (!qsa_dense) {
    const size_t bc = std::min(mc, BP);     // maxbatch_cap（A1b：按 chunk 定尺寸）
    add(bc * 640 * 4);                      // d_iproj
    add(bc * 512 * 4);                      // d_iq
    add(nkv * ik_rows * 128 * 4);           // d_ik（含 MTP 层）
    if (kv_paged) add(ib * 128 * 4);        // d_ikg
    // C1 f16 twins（与 40_model.inc 的分配门控同步）
    if (!(getenv("GDEC_INDEX_F16") && getenv("GDEC_INDEX_F16")[0] == '0' &&
          getenv("GDEC_INDEX_F16")[1] == 0) &&
        !(getenv("GDEC_INDEX_SCORE64") &&
          getenv("GDEC_INDEX_SCORE64")[0] == '0' &&
          getenv("GDEC_INDEX_SCORE64")[1] == 0) &&
        !(getenv("GDEC_INDEX_SEL2P") && getenv("GDEC_INDEX_SEL2P")[0] == '0' &&
          getenv("GDEC_INDEX_SEL2P")[1] == 0) &&
        getenv("GDEC_INDEX_OLDSEL") == nullptr) {
      add(bc * 512 * 2);                // d_iqh
      add(nkv * ik_rows * 128 * 2);     // d_ikh
      if (kv_paged) add(ib * 128 * 2);  // d_ikgh
    }
    add(nqsa * 4 * 128 * 4);                // d_iraw
    add(nqsa * 256 * 4);                    // d_inorm
    if (index_f32) add(nqsa * 640 * 2560 * 4);  // d_iw
    add((size_t)std::min(mc, (size_t)INDEX_BATCH) * 4 * ib * 4);  // d_iscores
    add(bc * INDEX_BUDGET * 4);             // d_iselected
  }
  if (kv_fp32) {
    add(2 * nkv * kv_rows * 512 * 4);       // d_kc + d_vc（含 MTP 层）
  } else {
    add(2 * nkv * kv_rows * 512 * 2);       // d_kcb + d_vcb（含 MTP 层）
    if (btv) add(nqsa * ((kv_rows + 3) / 4) * 2 * 256 * 4 * 2);  // d_vcbt
    // GDEC_QSA_UNION: d_ublk + d_umask + d_ucount（按单 chunk 组数）
    const char* union_flag = getenv("GDEC_QSA_UNION");
    if (btv && union_flag && strcmp(union_flag, "0") != 0) {
      const size_t ng = (size_t)BP / 4 + 1;
      add(ng * QSA_UCAP * (sizeof(uint32_t) + sizeof(uint16_t)) + ng * sizeof(int));
    }
  }
  add(2 * mc * 4);                          // d_posarr + d_ringarr
  // prefill 批缓冲（BP 维）
  add(10 * BP * 10240 * 4);   // Rb Rhatb Gb qkvb convb keysb qnb Ub Unb convoutb
  add(6 * BP * 2560 * 4);     // xb yb moeaccb eyb eb plevb
  add(BP * 320 * 4);          // t320b
  add(BP * 6144 * 4 * 2);     // zb attnb
  add(BP * 48 * 4 * 2);       // g48b beta48b
  add(BP * 12288 * 4);        // qgb
  add(BP * 6144 * 4 * 2);     // qsb gsb
  add(BP * 512 * 4 * 3);      // kbb vbb routerb
  add(BP * 32 * 8);  // ropecs
  add(BP * 4 * 4 + BP * 16 * 4 * 2 + BP * 4);  // w4b topidsb topwb sgb
  add(BP * 16 * 4 * 2);       // injp[2] (HC inject fusion partials)
  add(BP * g_cfg.topk * (moe_det ? 2560 : 1280) * (guvb_f16_env() ? 2 : 4));  // guvb
  add(BP * g_cfg.topk * 640 * 4);                    // hidb
  add(BP * 10240 * 2 + BP * 6144 * 2);               // xbf16 xbf16b
  // d_skx（B3 split-K，与 GpuModel::gemm_splitk_on 同步）
  if (getenv("GDEC_GEMM_WMMA") && !getenv("GDEC_GEMM_NO_K64") &&
      !getenv("GDEC_GEMM_RB") &&
      !(getenv("GDEC_GEMM_SPLITK") && getenv("GDEC_GEMM_SPLITK")[0] == '0' &&
        getenv("GDEC_GEMM_SPLITK")[1] == 0))
    add(BP * 6144 * 2);
  if (fused) add(BP * 10240 * 2);                    // Rhatbf16
  add(BP * g_cfg.topk * 4 * 2);                      // tokidx pweight
  add((g_cfg.experts + 1) * 4);                      // eoff
  if (moe_det) add(BP * g_cfg.topk * 4);             // pairids
  add(4 * BP * g_cfg.topk * 4 + ((size_t)8 << 20));  // moe_routing keys + scratch
  add(((BP * g_cfg.topk + 63) / 64 + g_cfg.experts) * 12 + 4);  // moetiles
  if (moe_lt_ok) {
    add(BP * g_cfg.topk * g_cfg.d * 2);         // moexg
    add((size_t)4 * 2 * g_cfg.moe_mid * g_cfg.d * 2 * (lt_ovl ? 2 : 1));  // moewup
    add((size_t)4 * g_cfg.d * g_cfg.moe_mid * 2 * (lt_ovl ? 2 : 1));      // moewdn
    if (lt_cmp) {
      add(BP * g_cfg.topk * g_cfg.moe_mid * 2);  // hidb2
      add(BP * g_cfg.topk * g_cfg.d * 4);        // pairs2
      add(8);                                    // cmpi
    }
  }
  add(BP * 4 + BP * 8);            // tokarr img_inj
  // 额外序列槽（GpuModel::slots_init，仅分页 KV）：每槽一份序列状态
  if (kv_paged)
    for (int i = 1; i < eff_parallel(); i++) {
      add(rb * 4);                                     // d_R
      add(ngdn * 48 * 128 * 128 * 4);                  // d_S
      add(ngdn * 3 * 10240 * 4);                       // d_convst
      add(9 * 10240 * 4);                              // d_ring
      add(4); add(4); add(4);                          // d_pos d_ringpos d_rdelta
      if (!qsa_dense) add(nqsa * 4 * 128 * 4);         // d_iraw
      add(kvpg * 4);                                   // d_ptab
      if (mtp_on) {
        add(4);                                        // d_mpos
        if (!qsa_dense) add(4 * 128 * 4);              // d_miraw（MTP KV/ik 在页池里）
      }
    }
  if (mtp_on) {
    add(rb * 4 * 3 + (size_t)g_cfg.d * 4 * 5 + 8);  // mR mRhat mh me meo mt mnorm_*
    add(3 * BP * 10240 * 4);                        // mRb mRhatb mtap
    add(512 * 4);                                   // mring_ckpt
    add(9 * ngdn * 48 * 128 * 128 * 4);             // Ssnap
    add(9 * ngdn * 3 * 10240 * 4);                  // csnap
    add(nqsa * 9 * 128 * 4);                        // iproj_snap
    if (!qsa_dense) {
      add(4 * 128 * 4 + 256 * 4);                   // miraw minorm
      if (index_f32) add((size_t)640 * 2560 * 4);   // miw
    }
  }
  add((size_t)1536 << 20);  // vision tower 权重（dup_dev 进 arena）约 1.5 GiB
  return total;
}
} // namespace launcher_memory
