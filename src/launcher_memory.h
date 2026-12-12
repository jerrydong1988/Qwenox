// Read-only host-side memory planning. The arena cap is not a total allocation
// ceiling: the deployed engine falls back to additional hipMalloc allocations.
#pragma once
#include "launcher_capacity.h"
#include "launcher_flash_memory.h"
#include "hgn.h"
#include "gguf_map.h"
#include "qwen4_35b.h"
#include <filesystem>
#include <memory>
#include <mutex>
#include <sstream>
#include <iomanip>

namespace launcher_memory {
constexpr uint64_t GiB=uint64_t(1)<<30;
inline uint64_t align256(uint64_t n){return (n+255)&~uint64_t(255);}
struct Device { uint64_t dedicated=0,installed=0,host_available=0; std::string name; };
inline Device device() {
  Device d;
#ifdef _WIN32
  ULONGLONG kb=0;if(GetPhysicallyInstalledSystemMemory(&kb))d.installed=kb*1024;
  MEMORYSTATUSEX ms{};ms.dwLength=sizeof ms;if(GlobalMemoryStatusEx(&ms))d.host_available=ms.ullAvailPhys;
  // Read the installed adapter's 64-bit memory size without loading DXGI or
  // initializing a graphics device in the long-lived launcher process.
  HKEY adapters=nullptr;
  if(RegOpenKeyExW(HKEY_LOCAL_MACHINE,L"SYSTEM\\CurrentControlSet\\Control\\Class\\{4d36e968-e325-11ce-bfc1-08002be10318}",0,KEY_READ,&adapters)!=ERROR_SUCCESS)return d;
  for(DWORD i=0;;++i){
    wchar_t subkey[256]{};DWORD chars=256;
    const LONG status=RegEnumKeyExW(adapters,i,subkey,&chars,nullptr,nullptr,nullptr,nullptr);
    if(status==ERROR_NO_MORE_ITEMS)break;
    if(status!=ERROR_SUCCESS)continue;
    HKEY adapter=nullptr;if(RegOpenKeyExW(adapters,subkey,0,KEY_READ,&adapter)!=ERROR_SUCCESS)continue;
    wchar_t name[256]{};DWORD bytes=sizeof name;uint64_t memory=0;DWORD size=sizeof memory,type=0;
    const bool named=RegGetValueW(adapter,nullptr,L"DriverDesc",RRF_RT_REG_SZ,nullptr,name,&bytes)==ERROR_SUCCESS;
    const bool sized=RegQueryValueExW(adapter,L"HardwareInformation.qwMemorySize",nullptr,&type,reinterpret_cast<BYTE*>(&memory),&size)==ERROR_SUCCESS;
    if(named&&sized&&size==sizeof memory&&(type==REG_QWORD||type==REG_BINARY)&&wcsstr(name,L"AMD")&&memory>d.dedicated){
      d.dedicated=memory;char text[1024]{};
      WideCharToMultiByte(CP_UTF8,0,name,-1,text,sizeof text,nullptr,nullptr);d.name=text;
    }
    RegCloseKey(adapter);
  }
  RegCloseKey(adapters);
#endif
  return d;
}

// Mirror the native supervisor's child environment, including forced defaults.
inline Env environment(const svcconf::Conf& c,bool gguf) {
  Env env;
#ifdef _WIN32
  LPCH block=GetEnvironmentStringsA();
  if(block){for(const char* p=block;*p;p+=strlen(p)+1){const char* eq=strchr(p,'=');if(eq&&std::string(p,eq).rfind("GDEC_",0)==0)env[std::string(p,eq)]=eq+1;}FreeEnvironmentStringsA(block);}
#endif
  for(const char* k:{"GDEC_QSA_KV_BF16","GDEC_QSA_WMMA","GDEC_QSA_WMMA_BTV","GDEC_MOE_LT","GDEC_MOE_LT_BF16","GDEC_GR_BF16","GDEC_GDN_STREAM","GDEC_GDN_WAVE","GDEC_NOWARMUP","GDEC_GEMM_WMMA","GDEC_GDN_FUSED","GDEC_INDEX_FUSED2","GDEC_PP_MOE_OUT","GDEC_INDEX_STREAM_SELECT"})env[k]="1";
  for(const auto& item:c)if(item.first.rfind("GDEC_",0)==0 && !std::getenv(item.first.c_str()))env[item.first]=item.second;
  for(const char* k:{"SPEC_PRECISION","SPEC_SERIAL_ORDER_MR","V2_MOE","V2_NATIVE_HT","V2_DENSE_BACKEND","V2_EXPERT_BACKEND","V2_HT_ORDERED"}){
    auto v=svcconf::cfg_optional(c,k,"");if(!v.empty())env[std::string("GDEC_")+k]=v;
  }
  auto p=launcher_capacity::evaluate(c,gguf?"":svcconf::cfg(c,"MODEL_FILE",""));
  env["GDEC_PARALLEL"]=std::to_string(p.parallel);
  if(p.paged){env["GDEC_KV_PAGED"]="1";env["GDEC_KV_POOL_TOKENS"]=std::to_string(p.pool);}else{env.erase("GDEC_KV_PAGED");env.erase("GDEC_KV_POOL_TOKENS");}
  long chunk=0;svcconf::parse_int(svcconf::cfg(c,"PREFILL_CHUNK","0"),&chunk);if(chunk>0)env["GDEC_PREFILL_CHUNK"]=std::to_string(chunk);
  if(gguf)env["GDEC_GGUF"]=svcconf::cfg(c,"GGUF_FILE","");
  env.erase("GDEC_API_KEY");env.erase("GDEC_API_ADMIN_KEY");
  return env;
}
struct Metadata { uint64_t weights=0;bool mtp=false,i4r=false;std::string backend; };
inline std::string file_id(const std::string& path) {
  if(path.empty())return "<empty>";
  std::error_code ec;auto p=std::filesystem::u8path(path);auto size=std::filesystem::file_size(p,ec);
  if(ec)return path+":missing";
  auto time=std::filesystem::last_write_time(p,ec);return path+":"+std::to_string(size)+":"+std::to_string(time.time_since_epoch().count());
}
inline Metadata metadata(const svcconf::Conf& c,bool gguf,bool q27,const Env& env) {
  static std::mutex mutex;static std::map<std::string,Metadata> cache;
  std::lock_guard<std::mutex> lock(mutex);
  auto path=[&](const char* k){return svcconf::cfg_optional(c,k,"");};
  std::string identity=(gguf?"gguf:":q27?"q27:":"hgn:");
  for(const char* k:{"MODEL_FILE","NGRAM_FILE","OVERLAY_FILE","MTP_FILE","VISION_FILE","GGUF_FILE","GGUF_MTP_FILE","GGUF_VISION_FILE"})identity+=file_id(path(k))+";";
  // Include every shard; changing a non-first shard invalidates the cache.
  if(gguf){std::string first=path("GGUF_FILE");auto pos=first.rfind("-of-");if(pos!=std::string::npos&&pos>=5){int n=atoi(first.substr(pos+4,5).c_str());if(n<1||n>1024)throw std::runtime_error("Invalid GGUF shard count");for(int i=1;i<=n;++i){char suffix[40];snprintf(suffix,sizeof suffix,"%05d-of-%05d.gguf",i,n);identity+=file_id(first.substr(0,pos-5)+suffix);}}}
  for(const auto& item:env)identity+=item.first+"="+item.second+";";
  auto cached=cache.find(identity);if(cached!=cache.end())return cached->second;
  Metadata m;m.backend=q27?"qwen27":gguf?"flash_gguf":"flash_hgn";
  auto value=[&](const char* k,const char* fallback){auto it=env.find(k);return it==env.end()?std::string(fallback):it->second;};
  const bool mtp27=value("GDEC_QWEN27_MTP","0")=="1",df27=value("GDEC_QWEN27_DFLASH","0")=="1";
  std::unique_ptr<hgn::Checkpoint> ck;
  struct CheckpointScope { std::unique_ptr<hgn::Checkpoint>& ck;~CheckpointScope(){if(ck)ck->close();} } checkpoint_scope{ck};
  std::unique_ptr<gguf::File> base,draft;
  struct MappingScope { bool meta=gguf_map::g_metadata_only,native=gguf_map::g_native_dense;~MappingScope(){gguf_map::g_metadata_only=meta;gguf_map::g_native_dense=native;} } scope;
  if(gguf){
    if(env.count("GDEC_GGUF_DENSE_FILTER"))throw std::runtime_error("Memory estimation does not support filtered GGUF tensors");
    base=std::make_unique<gguf::File>();base->open(path("GGUF_FILE"), /*allow_ht4r=*/true);
    auto sidecar=path("GGUF_MTP_FILE");if(!sidecar.empty()){draft=std::make_unique<gguf::File>();draft->open(sidecar);}
    if(qwen4_35b::matches(*base)){
#ifdef _WIN32
      m.backend=qwen4_35b::backend;m.mtp=bool(draft);
      m.weights=qwen4_35b::weights(*base,draft.get(),path("GGUF_VISION_FILE"));
      if(cache.size()>=12)cache.clear();
      cache[identity]=m;return m;
#else
      throw std::runtime_error("This launcher requires the Windows Qwen4-35B companion runtime");
#endif
    }
    if (base->has_ht4r()) {
      // The local Flash backend has no HT4R kernels. Report the footprint
      // without feeding the replaced tensors into the standard GGUF mapper.
      const FlashShape flash;
      if (base->arch() != "qwen4exp" || base->kv_i("qwen4exp.embedding_length", 0) != flash.d ||
          base->kv_i("qwen4exp.expert_count", 0) != flash.experts ||
          base->kv_i("qwen4exp.expert_feed_forward_length", 0) != flash.moe_mid)
        throw std::runtime_error("Unsupported Flash HT4R model geometry");
      m.backend = "flash_gguf_ht4r";
      m.mtp = bool(draft) || base->kv_i("qwenox.ht4r.mtp", 0) > 0;
      m.weights = qwen4_35b::resident(*base);
      if (draft) m.weights += qwen4_35b::resident(*draft);
      if (cache.size() >= 12) cache.clear();
      cache[identity] = m;
      return m;
    }
    ck=std::make_unique<hgn::Checkpoint>();gguf_map::g_metadata_only=true;gguf_map::g_native_dense=value("GDEC_GGUF_NATIVE","1")!="0";
    gguf_map::build(*ck,*base,draft.get());
    gguf_map::add_ple_table(*ck,*base);
    auto experts=[&](const gguf::File& file,int start,int end){for(int i=start;i<end;++i)for(const char* part:{"gate","up","down"})m.weights+=align256(file.at("blk."+std::to_string(i)+".ffn_"+part+"_exps.weight").nbytes);};
    experts(*base,0,48);if(draft)experts(*draft,48,49);
  }else{
    // Construct first so failed parsing still destroys mapped files.
    ck=std::make_unique<hgn::Checkpoint>();ck->add_overlay(path("MODEL_FILE").c_str());
#ifdef _WIN32
    if(qwen4_35b::matches(*ck)){
      m.backend=qwen4_35b::hgn_backend;
      m.mtp=!path("MTP_FILE").empty();
      const auto ngram=path("NGRAM_FILE");
      m.weights=qwen4_35b::hgn_weights(*ck,ngram==path("MODEL_FILE")?"":ngram,path("MTP_FILE"),
                                        path("VISION_FILE"),path("OVERLAY_FILE"));
      if(cache.size()>=12)cache.clear();
      cache[identity]=m;return m;
    }
#endif
    if(!q27)for(const char* k:{"OVERLAY_FILE","NGRAM_FILE","MTP_FILE"}){auto p=path(k);if(!p.empty()&&std::filesystem::is_regular_file(std::filesystem::u8path(p)))ck->add_overlay(p.c_str());}
  }
  const auto& embedding=ck->at("embed_tokens.weight");
  if(embedding.ndims!=2||embedding.dims[0]!=248320||embedding.dims[1]!=(q27?5120:2560))throw std::runtime_error("Unsupported model geometry for memory estimation");
  ck->at(q27?"layers.63.mlp.down_proj.weight":"layers.47.mlp.shared_expert.down_proj.weight");
  const bool dense_upstream=value("GDEC_V2_DENSE_BACKEND","fork")=="upstream",reference_head=value("GDEC_V2_REFERENCE_HEAD","0")=="1";
  for(const auto& entry:ck->tensors()){
    const auto& t=entry.second;
    if(q27){
      if(t.name.size()>4&&t.name.compare(t.name.size()-4,4,".i4l")==0)continue;
      if(t.name=="draft_vocab_map"||t.name=="draft_lm_head.weight")continue; // launcher uses full-vocabulary DFlash2
      bool ismtp=t.name.rfind("mtp.",0)==0,isdraft=t.name.rfind("drafter.",0)==0||t.name=="draft_lm_head.weight";
      if((ismtp&&(!mtp27||df27))||(isdraft&&!df27)||t.name.find("config")!=std::string::npos)continue;
      // Candidate embedding tables are read on the host by DFlash2.
      if(t.name.find("candidate_selector.predecessor")!=std::string::npos||t.name.find("candidate_selector.successor")!=std::string::npos)continue;
      m.weights+=align256(t.ndims==2?t.data_size:t.numel()*4);
    }else{
      if(hgn::flash_host_only_dtype(t.dtype))continue;
      m.weights+=align256(t.data_size);
      if((t.dtype==16||t.dtype==24)&&(!dense_upstream||(reference_head&&t.name=="lm_head.weight")))m.weights+=align256(t.numel()*2);
    }
  }
  m.mtp=ck->find("mtp.fc_hidden.weight")!=nullptr;
  auto* routed=ck->find("layers.0.mlp.experts.gate_up_proj.weight");m.i4r=routed&&routed->dtype==23;
  if(cache.size()>=12)cache.clear();cache[identity]=m;return m;
}

struct Plan {
  bool available=false,allowed=false,within_arena_budget=false;
  std::string backend,kv_precision,error,device_name;
  uint64_t weights=0,kv=0,workspace=0,reserve=0,required=0,budget=0,dedicated=0;
};
inline std::string gib(uint64_t bytes){std::ostringstream s;s<<std::fixed<<std::setprecision(2)<<double(bytes)/GiB;return s.str();}
inline Plan evaluate(const svcconf::Conf& c,const std::string& wv,Device hardware=device()) {
  Plan out;const bool gguf=wv=="gguf";
  const auto policy=launcher_capacity::evaluate(c,gguf?"":svcconf::cfg(c,"MODEL_FILE",""));
  out.backend=policy.dense27?"qwen27":gguf?"flash_gguf":"flash_hgn";
  out.device_name=hardware.name;out.dedicated=hardware.dedicated;
  try {
    if(!policy.error.empty()){out.error=policy.error;return out;}
    auto env=environment(c,gguf);
    auto integer=[&](const char* k,int fallback){auto it=env.find(k);return it==env.end()?fallback:atoi(it->second.c_str());};
    double cap=95,slack=4;
    for(auto item:{std::pair<const char*,double*>{"GDEC_ARENA_CAP_GB",&cap},{"GDEC_ARENA_SLACK_GB",&slack}}){
      auto it=env.find(item.first);
      // Switching profiles clears the previous model's numeric overrides.
      if(it!=env.end()&&!it->second.empty()&&!svcconf::parse_double(it->second,item.second))
        throw std::runtime_error("Invalid device memory budget");
    }
    if(!std::isfinite(cap)||cap<1||cap>4096||!std::isfinite(slack)||slack<0||slack>64)throw std::runtime_error("Invalid device memory budget");
    out.budget=uint64_t(cap*GiB);
    if(hardware.dedicated)out.budget=std::min(out.budget,hardware.dedicated);
    const auto model=metadata(c,gguf,policy.dense27,env);out.weights=model.weights;out.backend=model.backend;
    const uint64_t rows=policy.paged?((policy.pool+255)/256+1)*256:policy.context;
    if(qwen4_35b::uses_companion(model.backend)){
      if(policy.context>qwen4_35b::native_context)throw std::runtime_error("Qwen4-35B context exceeds its native 1M limit");
      const auto work=qwen4_35b::working_memory(int(policy.context),int(policy.parallel),policy.paged,int(policy.pool),
          integer("GDEC_PREFILL_CHUNK",0),integer("GDEC_CONC_PREFILL_CHUNK",0),model.mtp,
          !svcconf::cfg_optional(c,gguf?"GGUF_VISION_FILE":"VISION_FILE","").empty());
      out.kv_precision="BF16 + BTV";out.kv=work.kv;out.workspace=work.workspace;
      const uint64_t total=model.weights+work.kv+work.workspace;
      out.reserve=std::min<uint64_t>(uint64_t(slack*GiB),total<out.budget?out.budget-total:0);
      out.required=total+out.reserve;
    }else if(policy.dense27){
      const bool df=integer("GDEC_QWEN27_DFLASH",0)==1,mtp=!df&&integer("GDEC_QWEN27_MTP",0)==1;
      const uint64_t planes=16+(df?5:mtp?1:0),padded=policy.paged?((policy.pool+255)/256+policy.parallel)*256:policy.context;
      out.kv_precision="FP32";out.kv=planes*padded*1024*4*2;
      // Per-slot persistent states + bounded GEMM/WMMA and split attention work.
      uint64_t slot=uint64_t(48)*(48*128*128+3*10240)*4;
      slot+=uint64_t(5120)*17408*6+uint64_t(512)*17408*4+64*1024*1024;
      slot+=uint64_t(512)*24*((policy.context+4095)/4096)*258*4;
      slot+=uint64_t(24)*policy.context*4+256*1024*1024;
      if(df||mtp)slot+=uint64_t(df?7:3)*48*(48*128*128+3*10240)*4;
      if(df)slot+=256*1024*1024;else if(mtp)slot+=64*1024*1024;
      out.workspace=slot*policy.parallel;
      out.reserve=GiB;out.required=out.weights+out.kv+out.workspace+out.reserve;
    }else{
      const bool fp32=!env.count("GDEC_QSA_KV_BF16"),btv=!fp32&&env.count("GDEC_QSA_WMMA")&&env.count("GDEC_QSA_WMMA_BTV");
      if(policy.paged&&!fp32&&!env.count("GDEC_QSA_DENSE")&&
         (!env.count("GDEC_QSA_WMMA")||(btv&&env.count("GDEC_QSA_WMMA6"))))
        throw std::runtime_error("Selected KV layout does not support paging; disable the conflicting attention option");
      const bool mtp=model.mtp&&!env.count("GDEC_MOE_ATOMIC")&&!env.count("GDEC_MOE_ORDERED")&&!env.count("GDEC_MOE_HOST_ROUTE")&&!env.count("GDEC_MOE_UNTILED")&&!env.count("GDEC_MOE_FP32_IO");
      out.kv_precision=fp32?"FP32":btv?"BF16 + BTV":"BF16";
      out.kv=2*(12+(mtp?1:0))*rows*512*(fp32?4:2)+(btv?12*((rows+3)/4)*2*256*4*2:0);
      const auto work=flash_workspace(env,int(policy.context),model.mtp,model.i4r);
      if(work<out.kv)throw std::runtime_error("Unsupported KV/workspace layout");
      out.workspace=work-out.kv;
      // The deployed allocator clamps optional slack to the arena budget. Keep
      // that behavior. Extra hipMalloc allocations can exceed the arena cap.
      out.reserve=std::min<uint64_t>(uint64_t(slack*GiB),out.weights+work<out.budget?out.budget-out.weights-work:0);
      out.required=out.weights+work+out.reserve;
    }
    out.available = true;
    out.allowed = model.backend != "flash_gguf_ht4r";
    out.within_arena_budget = out.required <= out.budget;
    if (!out.allowed)
      out.error = "Embedded HT4R GGUF is estimate-only on the Flash backend. Startup requires HT4R kernels.";
    else if(!out.within_arena_budget)out.error="Memory estimate "+gib(out.required)+" GiB exceeds the "+gib(out.budget)+" GiB main arena budget; additional allocations may use shared memory. Startup is allowed; actual allocation determines success.";
  }catch(const std::exception& e){
    std::string detail=e.what();
#ifdef _WIN32
    // File mapping errors can contain ACP-encoded Windows messages. Never
    // allow an unreadable path to break the JSON configuration endpoint.
    if(!detail.empty()&&!MultiByteToWideChar(CP_UTF8,MB_ERR_INVALID_CHARS,detail.data(),int(detail.size()),nullptr,0))
      detail="Cannot read model metadata; check file paths and access permissions";
#endif
    out.error="Model memory estimate unavailable: "+detail;
  }
  return out;
}
} // namespace launcher_memory
