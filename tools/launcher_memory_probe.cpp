#include "../src/launcher_memory.h"
#include <nlohmann/json.hpp>
#include <fstream>
#include <iostream>
int main(int argc,char** argv){
  try{
    svcconf::Conf c;std::string wv;const bool ipc=argc==4&&std::string(argv[1])=="--request";
    if(ipc){
      std::ifstream input(argv[2]);nlohmann::json request;input>>request;
      wv=request.at("weights_ver").get<std::string>();c=request.at("values").get<svcconf::Conf>();
      for(const auto& item:c)if(item.first.find("KEY")!=std::string::npos)throw std::runtime_error("Credentials are not memory planning fields");
    }else{
      if(argc!=2)return 2;svcconf::load_conf(argv[1],&c);wv=svcconf::conf_marker(argv[1],"# start_win: weights=");
    }
    const auto p=launcher_memory::evaluate(c,wv);const double unit=double(launcher_memory::GiB);
    nlohmann::json j={{"available",p.available},{"allowed",p.allowed},{"within_arena_budget",p.within_arena_budget},{"backend",p.backend},{"kv_precision",p.kv_precision},
      {"weights_gib",p.weights/unit},{"kv_gib",p.kv/unit},{"workspace_gib",p.workspace/unit},{"reserve_gib",p.reserve/unit},
      {"required_gib",p.required/unit},{"budget_gib",p.budget/unit},{"device_gib",p.dedicated/unit},{"device",p.device_name},{"error",p.error}};
    if(ipc){std::ofstream output(argv[3]);output<<j.dump();if(!output)return 2;return 0;}
    std::cout<<j.dump()<<std::endl;return p.available?0:1;
  }catch(const std::exception& e){std::cerr<<e.what()<<std::endl;return 2;}
}
