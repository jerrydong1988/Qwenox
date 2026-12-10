// A one-shot worker releases all inspection state before engine startup.
json memory_for(const svcconf::Conf& conf,const std::string& wv) {
    auto unavailable=[](const char* reason){return json{{"available",false},{"allowed",false},{"error",reason}};};
#ifdef _WIN32
    static std::mutex mutex;static std::map<std::string,json> cache;
    std::lock_guard<std::mutex> lock(mutex);
    const std::string executable=g_root+"\\build\\qwenox-memory-probe.exe";
    if(!file_exists(executable))return unavailable("Memory inspection helper is missing; install the complete launcher update");
    json values=json::object();
    for(const auto& kv:conf){const auto& k=kv.first;
        if(k.find("KEY")!=std::string::npos||k.rfind("GDEC_API_",0)==0)continue;
        if(k=="MODEL_FILE"||k=="NGRAM_FILE"||k=="OVERLAY_FILE"||k=="MTP_FILE"||k=="GGUF_FILE"||k=="GGUF_MTP_FILE"||k=="GGUF_VISION_FILE"||k=="MAX_CONTEXT"||k=="PARALLEL"||k=="KV_PAGED"||k=="KV_POOL_MODE"||k=="KV_POOL_TOKENS"||k=="PREFILL_CHUNK"||k=="CONC_PREFILL_CHUNK"||k.rfind("GDEC_",0)==0||k.rfind("SPEC_",0)==0||k.rfind("V2_",0)==0)values[k]=kv.second;
    }
    const json request={{"weights_ver",wv},{"values",values}};std::string identity=request.dump();
    auto stamp=[&](const std::string& path){std::error_code ec;const auto p=std::filesystem::u8path(path);
        identity+=":"+path+":"+std::to_string(std::filesystem::file_size(p,ec));
        identity+=":"+std::to_string(std::filesystem::last_write_time(p,ec).time_since_epoch().count());};
    stamp(executable);
    for(const char* k:{"MODEL_FILE","NGRAM_FILE","OVERLAY_FILE","MTP_FILE","GGUF_FILE","GGUF_MTP_FILE","GGUF_VISION_FILE"}){
        const auto path=svcconf::cfg_optional(conf,k,"");if(!path.empty())stamp(path);
        if(std::string(k)=="GGUF_FILE"){
            const auto pos=path.rfind("-of-");if(pos!=std::string::npos&&pos>=5){const int n=atoi(path.substr(pos+4,5).c_str());
                if(n<1||n>1024)return unavailable("Invalid GGUF shard count");
                for(int i=1;i<=n;++i){char suffix[40];snprintf(suffix,sizeof suffix,"%05d-of-%05d.gguf",i,n);stamp(path.substr(0,pos-5)+suffix);}
            }
        }
    }
    const auto found=cache.find(identity);if(found!=cache.end())return found->second;
    ensure_dir("data");static std::atomic<unsigned long> seq{0};
    const std::string stem=g_root+"\\data\\memory-ipc-"+std::to_string(GetCurrentProcessId())+"-"+std::to_string(++seq);
    const std::string input=stem+".request.json",output=stem+".result.json";
    struct Cleanup{std::string a,b;~Cleanup(){DeleteFileA(a.c_str());DeleteFileA(b.c_str());}} cleanup{input,output};
    FILE* file=fopen(input.c_str(),"wb");if(!file)return unavailable("Cannot create memory inspection request");
    const auto body=request.dump();const bool written=fwrite(body.data(),1,body.size(),file)==body.size();fclose(file);
    if(!written)return unavailable("Cannot write memory inspection request");
    std::string command="\""+executable+"\" --request \""+input+"\" \""+output+"\"";
    std::vector<char> line(command.begin(),command.end());line.push_back(0);
    STARTUPINFOA si{};si.cb=sizeof si;si.dwFlags=STARTF_USESHOWWINDOW;si.wShowWindow=SW_HIDE;PROCESS_INFORMATION pi{};
    if(!CreateProcessA(executable.c_str(),line.data(),nullptr,nullptr,FALSE,CREATE_NO_WINDOW,nullptr,g_root.c_str(),&si,&pi))return unavailable("Cannot start memory inspection helper");
    CloseHandle(pi.hThread);const DWORD waited=WaitForSingleObject(pi.hProcess,30000);
    if(waited!=WAIT_OBJECT_0){TerminateProcess(pi.hProcess,1);WaitForSingleObject(pi.hProcess,5000);}
    DWORD code=1;GetExitCodeProcess(pi.hProcess,&code);CloseHandle(pi.hProcess);
    if(waited!=WAIT_OBJECT_0)return unavailable("Memory inspection timed out");
    std::string text;if(code!=0||!svcconf::read_text_file(output,&text)||text.size()>1048576)return unavailable("Memory inspection helper failed");
    json result=json::parse(text,nullptr,false);
    if(!result.is_object()||!result.contains("available"))return unavailable("Invalid memory inspection response");
    if(cache.size()>=24)cache.clear();cache[identity]=result;return result;
#else
    (void)conf;(void)wv;return unavailable("Device memory inspection is currently available on Windows");
#endif
}
