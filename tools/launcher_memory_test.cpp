// Metadata-only tests using real checkpoints. Does not initialize a GPU.
#include "../src/launcher_memory.h"
#include <cassert>
#include <iostream>
#include <fstream>
int main(int argc,char** argv){
  assert(argc==4);
  using namespace launcher_memory;
  for(int i=1;i<=3;++i){
    svcconf::Conf c;svcconf::load_conf(argv[i],&c);
    const auto wv=svcconf::conf_marker(argv[i],"# start_win: weights=");
    auto p=evaluate(c,wv);assert(p.available&&p.allowed&&p.weights>GiB);
    const auto original=p;
    if(i<3){
      c["MAX_CONTEXT"]="524288";c["PARALLEL"]="2";c["KV_POOL_MODE"]="auto";
      p=evaluate(c,wv);assert(p.available&&p.allowed&&!p.within_arena_budget&&p.kv>original.kv);
      c["GDEC_ARENA_CAP_GB"]="256";
      p=evaluate(c,wv,Device{256*GiB,256*GiB,256*GiB,"test device"});
      assert(p.available&&p.allowed&&p.within_arena_budget);
      c["GDEC_QSA_UNION"]="1";p=evaluate(c,wv);assert(!p.available);
    }else{
      assert(p.kv_precision=="FP32");
      c["GDEC_QWEN27_MTP"]="0";c["GDEC_QWEN27_DFLASH"]="0";
      p=evaluate(c,wv);assert(p.available&&p.kv<original.kv);
      c["GDEC_QWEN27_DFLASH"]="1";p=evaluate(c,wv);assert(p.available&&p.kv>original.kv);
      c["KV_POOL_MODE"]="shared";c["KV_POOL_TOKENS"]="1048576";
      p=evaluate(c,wv);assert(!p.available&&p.error.find("27B FP32")!=std::string::npos);
    }
  }
  Env env{{"GDEC_KV_PAGED","1"},{"GDEC_KV_POOL_TOKENS","1048576"},{"GDEC_PARALLEL","2"}};
  const auto fp32=flash_workspace(env,32768,false,false);
  env["GDEC_QSA_KV_BF16"]="1";env["GDEC_QSA_WMMA"]="1";
  const auto bf16=flash_workspace(env,32768,false,false);
  assert(fp32-bf16==uint64_t(2)*12*(1048576+256)*512*2);
  env["GDEC_QSA_WMMA_BTV"]="1";
  assert(flash_workspace(env,32768,false,false)>bf16);
#ifdef _WIN32
  // The launcher is long lived: metadata inspection must not retain file
  // handles or mappings, including failed parses and empty-file failures.
  svcconf::Conf config;svcconf::load_conf(argv[1],&config);
  const auto model=svcconf::cfg(config,"MODEL_FILE","");
  {hgn::Checkpoint warm(model.c_str());warm.close();}
  const auto invalid=std::filesystem::temp_directory_path()/
      ("qwenox-memory-invalid-"+std::to_string(GetCurrentProcessId())+".hgn");
  assert(!std::filesystem::exists(invalid));
  DWORD before=0,after=0;GetProcessHandleCount(GetCurrentProcess(),&before);
  for(int i=0;i<20;++i){
    config["GDEC_MEMORY_TEST_REV"]=std::to_string(i);
    assert(evaluate(config,"v2").available);
    {std::ofstream file(invalid,std::ios::binary);if(i%2)file<<"invalid checkpoint";}
    try{hgn::Checkpoint malformed(invalid.string().c_str());assert(false);}catch(const std::exception&){}
  }
  GetProcessHandleCount(GetCurrentProcess(),&after);
  std::filesystem::remove(invalid);assert(after<=before+1);
#endif
  std::cout<<"PASS real checkpoint admission, 1M budget, precision and separate 27B policy\n";
}
