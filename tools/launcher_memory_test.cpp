// Metadata-only tests using real checkpoints. Does not initialize a GPU.
#include "../src/launcher_memory.h"
#include <cassert>
#include <iostream>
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
  std::cout<<"PASS real checkpoint admission, 1M budget, precision and separate 27B policy\n";
}
