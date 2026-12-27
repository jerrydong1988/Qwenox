// Local management bridge. Targets are pinned to the running service, never
// supplied by the browser or taken from the selected next-start profile.
bool g_console_local=false;
int g_console_port=0;
std::mutex g_console_write;
struct ConsoleTarget { std::string host,key,id,model; int port=0; uint64_t gen=0; long context=0; };

void console_local(const http::Request& q) {
    const auto host=http::to_lower(q.header("host"));
    const auto suffix=":"+std::to_string(g_console_port);
    if(!g_console_local || (host!="127.0.0.1"+suffix && host!="localhost"+suffix))
        http::fail(403,"Console tools require a loopback-only launcher and local Host header");
}
ConsoleTarget console_target(const http::Request& q) {
    console_local(q);
    ConsoleTarget t;
    static const auto instance=std::to_string(std::chrono::steady_clock::now().time_since_epoch().count());
    { std::lock_guard<std::mutex> lock(g_mtx);
      if(g_svc.state!="running" || !g_svc.api_up)http::fail(409,"Start a model before using runtime tools");
      t.host=g_svc.owned_api_host;t.port=g_svc.owned_api_port;t.gen=g_gen;
      t.model=g_svc.running_health.value("model",std::string());
      t.context=g_svc.running_health.value("context",0L);
    }
    if(engine_net::connect_host(t.host)!="127.0.0.1" || t.port<=0)http::fail(403,"Runtime tools require a local API");
    t.key=api_request_key();t.id=instance+":"+std::to_string(t.gen);return t;
}
void console_current(const ConsoleTarget& t) {
    std::lock_guard<std::mutex> lock(g_mtx);
    if(g_gen!=t.gen || g_svc.state!="running" || !g_svc.api_up || g_svc.owned_api_host!=t.host || g_svc.owned_api_port!=t.port)
        http::fail(409,"Running service changed; reload this page before retrying");
}
json console_identity(const ConsoleTarget& t) { return {{"id",t.id},{"model",t.model},{"context",t.context}}; }
#ifdef _WIN32
json console_fetch(const ConsoleTarget& t,const std::string& path) {
    console_current(t);
    auto result=http_call("GET",t.host,t.port,path,"",5000,4u*1024*1024);
    console_current(t);
    const auto data=json::parse(result.body,nullptr,false);
    if(result.status!=200 || !data.is_object())http::fail(result.status>=400?result.status:502,"Runtime API request failed; check service status and authentication");
    return data;
}
#endif
void handle_console_read(const http::Request& q,http::Response* r,http::Stream*) {
    const auto t=console_target(q);
#ifdef _WIN32
    json data;
    if(q.path=="/api/console/requests") {
        std::string dates;
        for(const auto* key:{"from","to"}) {
            const auto value=query_param(q,key);
            if(value.empty())continue;
            if(value.size()!=10 || value[4]!='-' || value[7]!='-')http::fail(400,"Dates must be YYYY-MM-DD (UTC)");
            for(size_t i=0;i<value.size();++i)if(i!=4 && i!=7 && !std::isdigit(static_cast<unsigned char>(value[i])))http::fail(400,"Invalid date");
            dates+=(dates.empty()?"?":"&")+std::string(key)+"="+value;
        }
        const auto count=query_param(q,"n");long n=100;
        if(!count.empty() && (!svcconf::parse_int(count,&n)||n<1||n>1000))http::fail(400,"Record limit must be 1-1000");
        data={{"summary",console_fetch(t,"/reqstat/summary"+dates)},
              {"recent",console_fetch(t,"/reqstat/tail?n="+std::to_string(n))}};
    } else if(q.path=="/api/console/memory") {
        const auto health=console_fetch(t,"/health");
        if(health.value("busy",false)||health.value("in_flight",0)>0)http::fail(409,"Memory is collected while the engine is idle; retry after generation");
        data=console_fetch(t,"/memory");
    } else if(q.path=="/api/console/kv") data=console_fetch(t,"/kv");
    else if(q.path=="/api/console/presets") data=console_fetch(t,"/admin/presets");
    else data=console_fetch(t,"/admin/overrides");
    send_json(r,{{"target",console_identity(t)},{"data",data}});
#else
    http::fail(501,"Runtime tools are available on Windows");
#endif
}
void handle_console_overrides(const http::Request& q,http::Response* r,http::Stream*) {
    std::unique_lock<std::mutex> serial(g_console_write,std::try_to_lock);
    if(!serial.owns_lock())http::fail(409,"Another parameter update is in progress");
    const auto t=console_target(q);const auto body=json::parse(q.body,nullptr,false);
    if(!body.is_object() || !body.contains("target") || !body["target"].is_string() || body["target"]!=t.id)http::fail(409,"Running service changed; reload the parameter table");
    if(!body.contains("overrides")||!body["overrides"].is_object() || !body.contains("previous")||!body["previous"].is_object())http::fail(400,"Expected parameter table and original values");
    if(body.contains("admin_key")&&!body["admin_key"].is_string())http::fail(400,"Invalid management key");
    const auto admin=body.value("admin_key",std::string());
    if(!api_key::valid(admin))http::fail(400,"Invalid management key");
#ifdef _WIN32
    if(console_fetch(t,"/admin/overrides")["overrides"]!=body["previous"])http::fail(409,"Parameters changed elsewhere; reload before saving");
    std::string path="/admin/overrides";
    json payload=body["overrides"];
    if (q.path=="/api/console/presets") {
        const auto action=body.value("action",std::string());
        if(action!="save" && action!="delete" && action!="apply") http::fail(400,"Invalid preset action");
        path="/admin/presets";
        payload={{"name",body.value("name",std::string())}};
        if(action=="save") payload["table"]=body["overrides"];
        else path+="/"+action;
    }
    auto result=http_call("POST",t.host,t.port,path,payload.dump(),5000,2u*1024*1024,admin);
    console_current(t);r->status=result.status?result.status:502;r->body=result.body;
    if(!result.status)r->body=http::error_json("Runtime API unavailable");
    r->set("Cache-Control","no-store");
#else
    http::fail(501,"Runtime tools are available on Windows");
#endif
}

#ifdef _WIN32
// Bounded HTTP/1.1 reader for chunked SSE. Poll the browser connection while
// waiting for prefill; closing the upstream socket propagates cancellation.
struct ConsoleWire {
    sock_t socket=INVALID_SOCKET;std::string pending;const ConsoleTarget& target;http::Stream* browser;
    std::chrono::steady_clock::time_point deadline=std::chrono::steady_clock::now()+std::chrono::minutes(60);
    ConsoleWire(const ConsoleTarget& t,http::Stream* b):target(t),browser(b) {socket=sock_open();}
    ~ConsoleWire(){if(socket!=INVALID_SOCKET)sock_close(socket);}
    void wait(bool write=false) {
        for(;;) {
            console_current(target);
            if(browser->disconnected())http::fail(499,"Chat cancelled");
            if(std::chrono::steady_clock::now()>deadline)http::fail(504,"Chat request timed out");
            fd_set fds;FD_ZERO(&fds);FD_SET(socket,&fds);timeval tv{0,100000};
            const auto n=select(0,write?nullptr:&fds,write?&fds:nullptr,nullptr,&tv);
            if(n>0)return;if(n<0)http::fail(502,"API socket failed");
        }
    }
    void connect_send(const std::string& body) {
        if(socket==INVALID_SOCKET)http::fail(502,"Cannot create API connection");
        sockaddr_in addr{};if(!engine_net::address("127.0.0.1",target.port,&addr))http::fail(502,"Invalid API address");
        u_long nb=1;ioctlsocket(socket,FIONBIO,&nb);
        if(connect(socket,reinterpret_cast<sockaddr*>(&addr),sizeof(addr))!=0) {
            if(WSAGetLastError()!=WSAEWOULDBLOCK)http::fail(502,"Cannot connect to API");
            wait(true);int error=0;socklen_t len=sizeof(error);getsockopt(socket,SOL_SOCKET,SO_ERROR,reinterpret_cast<char*>(&error),&len);
            if(error)http::fail(502,"Cannot connect to API");
        }
        std::string request="POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1:"+std::to_string(target.port)+"\r\nConnection: close\r\nContent-Type: application/json\r\n";
        if(!target.key.empty())request+="Authorization: Bearer "+target.key+"\r\n";
        request+="Content-Length: "+std::to_string(body.size())+"\r\n\r\n"+body;
        for(size_t pos=0;pos<request.size();) {
            wait(true);const int n=send(socket,request.data()+pos,static_cast<int>(request.size()-pos),0);
            if(n>0)pos+=n;else if(WSAGetLastError()!=WSAEWOULDBLOCK)http::fail(502,"Cannot send chat request");
        }
    }
    void more() {
        char buf[8192];for(;;) {
            wait();const int n=recv(socket,buf,sizeof(buf),0);
            if(n>0){pending.append(buf,n);return;}
            if(n==0 || WSAGetLastError()!=WSAEWOULDBLOCK)http::fail(502,"API stream ended unexpectedly");
        }
    }
    std::string line() {
        for(;;) {const auto pos=pending.find("\r\n");if(pos!=std::string::npos){auto s=pending.substr(0,pos);pending.erase(0,pos+2);return s;}
            if(pending.size()>32768)http::fail(502,"API header too large");more();}
    }
    std::string take(size_t n) {
        if(n>4u*1024*1024)http::fail(502,"API chunk too large");
        while(pending.size()<n)more();auto out=pending.substr(0,n);pending.erase(0,n);return out;
    }
};
#endif
void handle_console_chat(const http::Request& q,http::Response* r,http::Stream* stream) {
    const auto t=console_target(q);auto body=json::parse(q.body,nullptr,false);
    if(q.body.size()>1024u*1024)http::fail(413,"Chat input exceeds 1 MiB");
    if(!body.is_object()||!body.contains("target")||!body["target"].is_string()||body["target"]!=t.id)http::fail(409,"Running service changed; clear the conversation and retry");
    body.erase("target");
    for(auto it=body.begin();it!=body.end();++it)
        if(it.key()!="messages"&&it.key()!="temperature"&&it.key()!="max_tokens"&&it.key()!="enable_thinking"&&it.key()!="reasoning_effort"&&it.key()!="seed"&&it.key()!="top_p"&&it.key()!="top_k"&&it.key()!="min_p"&&it.key()!="presence_penalty"&&it.key()!="frequency_penalty")http::fail(400,"Unsupported chat option");
    if(!body.contains("messages")||!body["messages"].is_array()||body["messages"].empty()||body["messages"].size()>100)http::fail(400,"Provide 1-100 chat messages");
    body["model"]=t.model;body["stream"]=true;body["stream_options"]={{"include_usage",true}};
#ifdef _WIN32
    ConsoleWire upstream(t,stream);upstream.connect_send(body.dump());
    const auto statusline=upstream.line();const auto sp=statusline.find(' ');const int status=sp==std::string::npos?0:atoi(statusline.c_str()+sp+1);
    std::map<std::string,std::string> headers;size_t header_bytes=0;
    for(;;){auto line=upstream.line();if(line.empty())break;header_bytes+=line.size();if(header_bytes>32768)http::fail(502,"API headers too large");
        const auto colon=line.find(':');if(colon!=std::string::npos){auto value=line.substr(colon+1);while(!value.empty()&&value[0]==' ')value.erase(0,1);headers[http::to_lower(line.substr(0,colon))]=value;}}
    if(status!=200) {
        const auto length=headers.find("content-length");size_t size=0;
        if(length!=headers.end())size=static_cast<size_t>(strtoull(length->second.c_str(),nullptr,10));
        r->status=status>=400&&status<=599?status:502;r->body=size?upstream.take(size):http::error_json("Chat API request failed");return;
    }
    if(headers["content-type"].find("text/event-stream")==std::string::npos || http::to_lower(headers["transfer-encoding"])!="chunked")http::fail(502,"Expected a chunked event stream");
    r->sse=true;r->set("Cache-Control","no-store");
    if(headers.count("x-gdec-overrides"))r->set("X-Gdec-Overrides",headers["x-gdec-overrides"]);
    size_t total=0;
    for(;;) {
        const auto line=upstream.line();const auto end=line.find(';');const auto digits=line.substr(0,end);
        if(digits.empty()||digits.size()>8||!std::all_of(digits.begin(),digits.end(),[](unsigned char c){return std::isxdigit(c);}))http::fail(502,"Invalid API chunk");
        const size_t size=static_cast<size_t>(strtoull(digits.c_str(),nullptr,16));
        if(!size)break;if((total+=size)>16u*1024*1024)http::fail(502,"Chat output exceeds limit");
        auto data=upstream.take(size);if(upstream.take(2)!="\r\n")http::fail(502,"Invalid API chunk ending");
        if(!stream->send_raw(data))return;
    }
#else
    http::fail(501,"Runtime tools are available on Windows");
#endif
}
