// Included in launcher_settings.cpp's anonymous namespace after config routes.
bool g_harness_local = false;

json harness_desired() {
    const std::string wv = weights_ver();
    std::lock_guard<std::mutex> lk(g_conf_mtx);
    const auto p = launcher_capacity::evaluate(g_conf, wv == "gguf" ? "" : resolved(g_conf, "MODEL_FILE"));
    if (!p.error.empty()) http::fail(400, p.error);
    long port = 0;
    if (!svcconf::parse_int(resolved(g_conf, "API_PORT"), &port) || port < 1 || port > 65535)
        http::fail(400, "Invalid API port");
    const std::string host = engine_net::connect_host(resolved(g_conf, "API_HOST"));
    if (host != "127.0.0.1") http::fail(400, "Harness synchronization requires a local API");
    return {{"model", resolved(g_conf, "API_MODEL")}, {"context", p.context},
            {"base_url", "http://127.0.0.1:" + std::to_string(port) + "/v1"}};
}

json run_harness_helper(const json& request) {
#ifdef _WIN32
    const std::string executable = g_root + "\\build\\qwenox-harness-sync.exe";
    if (!file_exists(executable)) http::fail(503, "Harness sync helper is missing; reinstall the complete launcher update");
    ensure_dir("data");
    static std::atomic<unsigned long> seq{0};
    const std::string stem = g_root + "\\data\\harness-ipc-" + std::to_string(GetCurrentProcessId()) + "-" + std::to_string(++seq);
    const std::string input = stem + ".request.json", output = stem + ".result.json";
    struct Cleanup { std::string a,b; ~Cleanup() { DeleteFileA(a.c_str()); DeleteFileA(b.c_str()); } } cleanup{input,output};
    const std::string body = request.dump();
    FILE* f = fopen(input.c_str(), "wb");
    if (!f) http::fail(500, "Cannot create synchronization request");
    const bool written = fwrite(body.data(),1,body.size(),f)==body.size(); fclose(f);
    if (!written) http::fail(500, "Cannot write synchronization request");
    // Every argument is an application-owned absolute path; never invoke a shell.
    std::string command = "\"" + executable + "\" --request \"" + input + "\" --result \"" + output + "\" --root \"" + g_root + "\"";
    std::vector<char> line(command.begin(),command.end()); line.push_back(0);
    STARTUPINFOA si{}; si.cb=sizeof(si); si.dwFlags=STARTF_USESHOWWINDOW; si.wShowWindow=SW_HIDE;
    PROCESS_INFORMATION pi{};
    HANDLE job=CreateJobObjectW(nullptr,nullptr);
    JOBOBJECT_EXTENDED_LIMIT_INFORMATION limits{};
    limits.BasicLimitInformation.LimitFlags=JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
    if (!job || !SetInformationJobObject(job,JobObjectExtendedLimitInformation,&limits,sizeof(limits))) {
        if(job)CloseHandle(job);http::fail(500,"Cannot create sync process group");
    }
    if(!CreateProcessA(executable.c_str(),line.data(),nullptr,nullptr,FALSE,CREATE_NO_WINDOW|CREATE_SUSPENDED,nullptr,g_root.c_str(),&si,&pi)) {
        CloseHandle(job);http::fail(500,"Cannot launch Harness sync helper");
    }
    if(!AssignProcessToJobObject(job,pi.hProcess)) {
        TerminateProcess(pi.hProcess,1);CloseHandle(pi.hThread);CloseHandle(pi.hProcess);CloseHandle(job);http::fail(500,"Cannot manage Harness sync helper");
    }
    ResumeThread(pi.hThread);CloseHandle(pi.hThread);
    const DWORD wait=WaitForSingleObject(pi.hProcess,45000);
    DWORD code=1;GetExitCodeProcess(pi.hProcess,&code);
    if(wait!=WAIT_OBJECT_0) { TerminateJobObject(job,1);WaitForSingleObject(pi.hProcess,5000); }
    CloseHandle(pi.hProcess);CloseHandle(job);
    if(wait!=WAIT_OBJECT_0)http::fail(504,"Harness sync timed out; inspect backups and preview again");
    std::string result;
    if(code!=0 || !svcconf::read_text_file(output,&result) || result.size()>1048576)http::fail(500,"Harness sync helper failed; preview again");
    json parsed=json::parse(result,nullptr,false);
    if(parsed.is_discarded() || !parsed.is_object())http::fail(500,"Invalid sync helper response");
    if(parsed.contains("error"))http::fail(409,parsed["error"].get<std::string>());
    return parsed;
#else
    (void)request;http::fail(501,"Harness synchronization is available on Windows");
    return json::object();
#endif
}

void handle_harness(const http::Request& q,http::Response* r,http::Stream*) {
    if(!g_harness_local)http::fail(403,"Harness synchronization requires a loopback-only launcher");
    std::string host=q.header("host");
    std::transform(host.begin(),host.end(),host.begin(),[](unsigned char ch){return std::tolower(ch);});
    const std::string suffix=":"+std::to_string(g_listen_port);
    if(host!="127.0.0.1"+suffix && host!="localhost"+suffix &&
       !(g_listen_port==80 && (host=="127.0.0.1" || host=="localhost")))
        http::fail(403,"Harness synchronization requires a loopback Host header");
    std::unique_lock<std::mutex> sync(g_harness_mtx,std::try_to_lock);
    if(!sync.owns_lock())http::fail(409,"Another synchronization is in progress");
    reload_conf();
    const json desired=harness_desired();
    json request={{"operation",q.path=="/api/harness/preview" ? "preview" : "apply"},{"desired",desired}};
    if(q.path=="/api/harness/apply") {
        json body=json::parse(q.body,nullptr,false);
        if(!body.is_object() || !body.contains("desired") || body["desired"]!=desired)
            http::fail(409,"Saved configuration changed; preview again");
        if(!body.contains("clients") || !body["clients"].is_array() || !body.contains("fingerprints") || !body["fingerprints"].is_object())
            http::fail(400,"Select clients from a fresh preview");
        {
            std::lock_guard<std::mutex> lk(g_mtx);
            if(state_active(g_svc.state)) {
                if(g_svc.state!="running" || g_svc.running_health.value("model",std::string())!=desired["model"].get<std::string>() ||
                   g_svc.running_health.value("context",0L)!=desired["context"].get<long>() ||
                   g_svc.running_api_url+"v1"!=desired["base_url"].get<std::string>())
                    http::fail(409,"Restart to apply the saved model and context before synchronizing clients");
            }
        }
        request["clients"]=body["clients"];request["fingerprints"]=body["fingerprints"];
    }
    const json result=run_harness_helper(request);
    if(request["operation"]=="apply")log_event("Harness 容量同步完成；结果和备份见客户端同步页");
    send_json(r,result);
}
