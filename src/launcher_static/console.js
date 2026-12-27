/* Runtime tools share the launcher's shell; no credentials are stored here. */
(function(root){
  "use strict";
  const fields=[
    ["enable_thinking","思考开关","Thinking","bool",null,null,false,"启用或关闭思考输出。","Enable or disable reasoning."],
    ["preserve_thinking","保留历史思考","Preserve reasoning","bool",null,null,false,"是否保留历史消息中的思考内容。","Keep reasoning in conversation history."],
    ["reasoning_effort","思考强度","Reasoning effort","effort",null,null,"medium","思考开关开启时生效。","Applies when reasoning is enabled."],
    ["temperature","温度","Temperature","number",0,2,1,"0 为贪心解码。","0 selects greedy decoding."],
    ["top_p","top_p","top_p","number",0,1,0.95,"累计概率采样阈值。","Cumulative probability threshold."],
    ["top_k","top_k","top_k","int",0,2147483647,20,"0 表示不限制候选数量。","0 disables the candidate limit."],
    ["min_p","min_p","min_p","number",0,1,0,"相对最高概率的最低阈值。","Minimum probability relative to the most likely token."],
    ["presence_penalty","存在惩罚","Presence penalty","number",-2,2,0,"抑制已出现的 token。","Penalize tokens already present."],
    ["frequency_penalty","频率惩罚","Frequency penalty","number",-2,2,0,"按出现频率调整惩罚。","Penalize repeated tokens by frequency."],
    ["max_tokens","输出 token 上限","Output token limit","int",1,2147483647,512,"强制模式只压低上限，保留客户端给出的更小值。","Force mode caps output; a smaller client limit is retained."]
  ];
  function valueOf(f,value){
    if(f[3]==="bool")return value==="true";
    if(f[3]==="effort")return value;
    const n=Number(value);if(String(value).trim()===""||!Number.isFinite(n)||(f[3]==="int"&&!Number.isInteger(n))||n<f[4]||n>f[5])throw new Error(f[0]+": "+f[4]+" – "+f[5]);return n;
  }
  function sseParser(onEvent){let pending="";return {push(text){pending=(pending+text).replace(/\r\n/g,"\n");let pos;while((pos=pending.indexOf("\n\n"))>=0){const frame=pending.slice(0,pos);pending=pending.slice(pos+2);const data=frame.split("\n").filter(x=>x.startsWith("data:")).map(x=>x.slice(5).trimStart()).join("\n");if(data)onEvent(data);}},finish(){if(pending.trim())throw new Error("Incomplete event stream");}};}
  function create({el,say,api,service,tab,toast}){
    const st={pane:null,view:"",epoch:0,target:null,request:{n:"100",from:"",to:"",data:null},memory:null,
      override:{loaded:false,dirty:false,pending:false,base:{},draft:{},target:null,admin:""},
      chat:{turns:[],input:"",system:"",params:{max_tokens:"512",enable_thinking:"false"},target:null,busy:false,controller:null,status:"",error:""}};
    const isTab=id=>["q","c","u","p"].includes(id);
    const clone=v=>JSON.parse(JSON.stringify(v));
    const button=(text,fn,disabled=false,primary=false)=>el("button",{type:"button",class:"btn "+(primary?"":"ghost"),text,disabled,onclick:fn});
    const num=(n,d=1)=>typeof n==="number"&&Number.isFinite(n)?n.toLocaleString(undefined,{maximumFractionDigits:d}):"—";
    const finishLabel=n=>({stop:say("完成","Completed"),length:say("达到上限","Length limit"),cancelled:say("已取消","Cancelled"),error:say("错误","Error")}[n]||n);
    const pct=n=>typeof n==="number"?num(n*100)+"%":"—";
    const gib=n=>typeof n==="number"?num(n/1073741824,2)+" GiB":"—";
    function status(message,error=false){const box=st.pane?.querySelector(".runtime-status-main");if(box){box.textContent=message;box.classList.toggle("runtime-error",error);}}
    function identity(target){st.target=target;const box=st.pane?.querySelector(".runtime-identity");if(box)box.textContent=say("当前运行：","Running: ")+target.model+" · "+num(target.context,0)+say(" tokens / 请求"," tokens / request");}
    function active(){return service().state==="running"&&service().api?.up;}
    function field(label,input){return el("label",{class:"runtime-field"},[el("span",{text:label}),input]);}
    function note(text){return el("p",{class:"runtime-status",text});}
    function inputFor(f,value,onchange){
      let input;
      if(f[3]==="bool"||f[3]==="effort"){
        const options=f[3]==="bool"?[["true",say("开启","On")],["false",say("关闭","Off")]]:["minimal","low","medium","high","xhigh"].map(v=>[v,v]);
        input=el("select",{"aria-label":say(f[1],f[2]),onchange:ev=>onchange(ev.target.value)},options.map(([value,text])=>el("option",{value,text})));
      }else input=el("input",{type:"number",min:f[4],max:f[5],step:f[3]==="int"?"1":"any","aria-label":say(f[1],f[2]),oninput:ev=>onchange(ev.target.value)});
      input.value=String(value??"");return input;
    }
    function shell(pane,id){
      st.pane=pane;st.view=id;pane.classList.add("runtime-page");
      const titles={q:["请求记录","Request history"],c:["对话测试","Chat test"],u:["内存资源","Memory resources"],p:["请求参数覆盖","Request overrides"]};
      pane.append(el("div",{class:"runtime-heading"},el("div",{},[el("h2",{text:say(...titles[id])}),el("p",{class:"runtime-identity",text:active()?say("正在读取当前服务…","Reading running service…"):say("模型未启动","No model is running")})])));
      pane.append(el("div",{class:"runtime-status runtime-status-main",role:"status"}));
      if(!active()){
        pane.append(el("div",{class:"runtime-empty",text:say("先从左侧选择方案并启动模型。这些工具操作实际运行的服务，已保存的模型配置保持独立。","Select a profile and start a model. Runtime tools address the running service; saved model settings remain separate.")}));return false;
      }return true;
    }
    function render(pane,id){const epoch=++st.epoch;if(!shell(pane,id))return;
      if(id==="q")requests(epoch);if(id==="u")memory(epoch);if(id==="p")overrides(epoch);if(id==="c")chat(epoch);
    }
    function detach(){st.epoch++;st.pane=null;}
    let lastService="";
    function serviceChanged(){const s=service(),signature=[s.state,s.api?.pid,s.health?.model].join(":");if(signature!==lastService){lastService=signature;st.override.admin="";
      if(st.chat.busy&&!active())st.chat.controller?.abort();
      if(st.pane&&isTab(tab())){const pane=st.pane;pane.replaceChildren();render(pane,tab());}
    }}
    async function requests(epoch){
      const q=st.request;const toolbar=el("div",{class:"runtime-toolbar"});
      for(const [key,zh,en] of [["from","开始日期（UTC）","From (UTC)"],["to","结束日期（UTC）","To (UTC)"]])toolbar.append(field(say(zh,en),el("input",{type:"date",value:q[key],onchange:e=>q[key]=e.target.value})));
      const count=el("select",{"aria-label":say("最近记录数量","Recent record limit"),onchange:e=>q.n=e.target.value},[20,100,500,1000].map(n=>el("option",{value:String(n),text:String(n)})));count.value=q.n;
      toolbar.append(field(say("最近记录数","Recent records"),count));
      const refresh=button(say("查询","Refresh"),load);toolbar.append(refresh);st.pane.append(toolbar,
        note(say("日期按 UTC 统计。汇总覆盖所选日期的全部记录；下表为最近 N 条与该日期范围的交集。记录不包含提示词或回答正文。","Dates use UTC. Totals cover all records in the range; the table shows the intersection with the last N records. Prompt and answer text are not stored here.")),el("div",{id:"runtime-request-results"}));
      async function load(){refresh.disabled=true;status(say("正在读取请求记录…","Loading request history…"));try{
        const params=new URLSearchParams({n:q.n});if(q.from)params.set("from",q.from);if(q.to)params.set("to",q.to);
        const reply=await api("/api/console/requests?"+params);if(epoch!==st.epoch)return;identity(reply.target);q.data=reply.data;
        const box=st.pane.querySelector("#runtime-request-results");box.replaceChildren();const s=reply.data.summary;
        box.append(el("div",{class:"runtime-facts"},[[say("请求数","Requests"),num(s.requests,0)],[say("输入速度","Prefill"),num(s.prefill_tok_per_s)+" tok/s"],[say("生成速度","Decode"),num(s.decode_tok_per_s)+" tok/s"],["TTFT P50",num(s.ttft?.p50_ms)+" ms"],["TTFT P95",num(s.ttft?.p95_ms)+" ms"],[say("缓存命中","Cache hit"),pct(s.cache_hit_rate)]].map(([k,v])=>el("span",{},[k,el("b",{text:v})]))));
        const from=q.from?Date.parse(q.from+"T00:00:00Z"):-Infinity,to=q.to?Date.parse(q.to+"T00:00:00Z")+86400000:Infinity;
        const records=reply.data.recent.records.filter(r=>r.ts_ms>=from&&r.ts_ms<to).sort((a,b)=>b.ts_ms-a.ts_ms);
        if(!records.length)box.append(el("div",{class:"runtime-empty",text:say("该范围内没有最近请求记录。可调整日期或增加记录数量。","No recent records in this range. Adjust dates or increase the record limit.")}));
        else {const table=el("table",{class:"runtime-table"});table.append(el("thead",{},el("tr",{},[say("时间 / 请求详情","Time / request details"),say("结束原因","Finish"),say("输入 / 缓存","Input / cached"),say("输出","Output"),"TTFT",say("输入速度","Prefill"),say("生成速度","Decode"),say("草稿接受率","Acceptance")].map(text=>el("th",{scope:"col",text})))));
          const body=el("tbody");for(const r of records){const fresh=Math.max(0,r.prompt_tokens-r.cached_tokens),pp=r.prefill_ms>0?fresh*1000/r.prefill_ms:null,tg=r.decode_ms>0?r.output_tokens*1000/r.decode_ms:null;
            const details=el("details",{},[el("summary",{text:new Date(r.ts_ms).toLocaleString()+" · #"+r.req_seq}),el("div",{class:"request-details"},[
              note(say("起草器：","Drafter: ")+r.drafter+say("；视觉输入：","; vision: ")+(r.vision?say("是","Yes"):say("否","No"))),
              note(say("预填充耗时：","Prefill time: ")+num(r.prefill_ms)+" ms · "+say("生成耗时：","Decode time: ")+num(r.decode_ms)+" ms"),
              note(say("提出 / 提交 / 轮数：","Proposed / committed / rounds: ")+[r.proposed,r.commit,r.rounds].map(n=>num(n,0)).join(" / "))])]);
            body.append(el("tr",{},[el("td",{},details),...[finishLabel(r.finish),num(r.prompt_tokens,0)+" / "+num(r.cached_tokens,0),num(r.output_tokens,0),r.ttft_ms>0?num(r.ttft_ms)+" ms":"—",num(pp)+" tok/s",num(tg)+" tok/s",pct(r.acceptance)].map(text=>el("td",{class:"numeric",text}))]));}
          table.append(body);box.append(el("div",{class:"runtime-table-wrap"},table));}
        status(say("已读取 ","Read at ")+new Date().toLocaleTimeString()+(s.bad_crc?say("；部分损坏记录已跳过：","; corrupt records skipped: ")+s.bad_crc:""));
      }catch(e){if(epoch===st.epoch)status(e.message,true);}finally{refresh.disabled=false;}}
      await load();
    }
    async function memory(epoch){
      const kv=el("section",{class:"runtime-memory"});
      st.pane.append(kv);
      async function snapshot(){
        if(epoch!==st.epoch||!kv.isConnected)return;
        try {
          const r=await api("/api/console/kv");
          if(epoch!==st.epoch)return;
          const k=r.data;
          const bar=el("progress",{max:Math.max(1,k.pool_tokens),value:k.used_tokens});
          bar.style.width="100%";
          kv.replaceChildren(el("div",{},[
            el("h3",{text:say("KV 页池","KV pool")+" · "+k.kv_type+" · "+num(k.used_tokens,0)+" / "+num(k.pool_tokens,0)+" tokens"}),
            bar,note(say("共享页 ","Shared pages ")+k.shared_pages+say(" · 检查点独占页 "," · Checkpoint-only pages ")+k.rckpt_only_pages),
            ...k.slots.map(x=>el("div",{class:"memory-row",text:say("槽位 ","Slot ")+(x.slot+1)+" · "+x.stage+" · "+num(x.tokens,0)+" / "+num(x.max_tokens,0)}))
          ]));
          setTimeout(snapshot,1500);
        }catch(error){if(epoch===st.epoch)kv.replaceChildren(note(say("KV 快照不可用","KV snapshot unavailable")+" · "+error.message));}
      }
      snapshot();
      const refresh=button(say("采集内存","Collect memory"),load);st.pane.append(note(say("仅在引擎空闲时采集，查询会使用引擎控制通道。分配记账、进程驻留和 HIP 状态是不同口径；UMA 共享内存不能当成额外独立显存相加。","Collect while the engine is idle. Allocations, process residency and HIP state are distinct measures; UMA shared memory is not additional dedicated VRAM.")),el("div",{class:"runtime-actions"},refresh),el("div",{class:"runtime-memory",id:"runtime-memory-values"}));
      async function load(){refresh.disabled=true;status(say("正在采集…","Collecting…"));try{const reply=await api("/api/console/memory");if(epoch!==st.epoch)return;identity(reply.target);st.memory=reply;
        const box=st.pane.querySelector("#runtime-memory-values");box.replaceChildren();
        const groups=[[["引擎分配记账","Engine allocations"],[["device_current_bytes","设备分配当前值","Current device allocations"],["device_peak_bytes","设备分配峰值","Peak device allocations"],["registered_mmap_bytes","已注册权重映射","Registered weight mappings"],["pinned_host_current_bytes","锁页内存当前值","Current pinned host memory"],["pinned_host_peak_bytes","锁页内存峰值","Peak pinned host memory"],["gpu_accessible_committed_bytes","GPU 可访问记账总量","GPU-accessible accounted memory"]]],[["系统与 HIP","System and HIP"],[["process_rss_bytes","进程驻留内存","Process resident memory"],["process_locked_bytes","进程锁定内存","Process locked memory"],["hip_total_bytes","HIP 报告总量","HIP-reported total"],["hip_free_bytes","HIP 报告可用量","HIP-reported free"],["hip_used_since_engine_start_bytes","启动后 HIP 用量增量","HIP usage change since startup"]]]];
        for(const [title,rows] of groups)box.append(el("section",{},[el("h3",{text:say(...title)}),el("dl",{},rows.map(([key,zh,en])=>el("div",{class:"memory-row"},[el("dt",{text:say(zh,en)}),el("dd",{text:gib(reply.data[key])})])))]));
        status(say("采集于 ","Collected at ")+new Date().toLocaleTimeString());
      }catch(e){if(epoch===st.epoch)status(e.message,true);}finally{refresh.disabled=false;}}
      await load();
    }
    function overrides(epoch){
      const o=st.override;st.pane.append(note(say("立即影响当前服务的所有客户端请求，与模型启动参数分开保存。跟随客户端：不改写；默认值：客户端未传时补齐；强制：覆盖客户端值。切换模型后，持久化规则仍可能生效。","Applies immediately to all clients of this service, separately from model launch settings. Client leaves requests unchanged; Default fills omitted values; Force overrides supplied values. Persisted rules can remain active after a model switch.")));
      const actions=el("div",{class:"runtime-actions"});const reload=button(say("重新读取","Reload"),()=>load(false));const clear=button(say("全部跟随客户端","Follow client for all"),()=>{if(!o.loaded)return;o.draft={};o.dirty=true;draw();});
      const save=button(say("保存并立即生效","Save and apply"),saveOverrides,false,true);actions.append(save,reload,clear);st.pane.append(actions,el("div",{id:"runtime-overrides"}));
      async function load(initial){if(o.pending)return;if(o.dirty&&!initial&&!window.confirm(say("放弃未保存的请求覆盖修改并重新读取？","Discard unsaved override edits and reload?")))return;
        o.pending=true;controls();status(say("正在读取覆盖规则…","Loading overrides…"));try{const reply=await api("/api/console/overrides");if(epoch!==st.epoch)return;identity(reply.target);o.target=reply.target;o.state=reply.data;o.base=clone(reply.data.overrides);o.draft=clone(o.base);o.dirty=false;o.loaded=true;draw();status(say("已读取当前服务规则。","Loaded current service rules."));}catch(e){if(epoch===st.epoch)status(e.message,true);}finally{o.pending=false;controls();}}
      function controls(){save.disabled=o.pending||!o.loaded||!o.dirty;reload.disabled=o.pending;clear.disabled=o.pending||!o.loaded;st.pane?.querySelectorAll("#runtime-overrides input,#runtime-overrides select").forEach(i=>i.disabled=o.pending||i.dataset.follow==="true");}
      function draw(){if(epoch!==st.epoch)return;const box=st.pane.querySelector("#runtime-overrides");box.replaceChildren();const table=el("table",{class:"runtime-table runtime-override-table"});table.append(el("thead",{},el("tr",{},[say("参数","Parameter"),say("模式","Mode"),say("值","Value"),say("说明","Meaning")].map(text=>el("th",{scope:"col",text})))));const body=el("tbody");
        for(const f of fields){const entry=o.draft[f[0]];let value=entry?.value??f[6];const input=inputFor(f,value,v=>{o.draft[f[0]]={mode:mode.value,value:v};o.dirty=true;input.removeAttribute("aria-invalid");controls();});
          const mode=el("select",{"aria-label":say(f[1],f[2])+say("覆盖模式"," override mode"),onchange:()=>{if(mode.value==="client")delete o.draft[f[0]];else o.draft[f[0]]={mode:mode.value,value:input.value};input.dataset.follow=String(mode.value==="client");o.dirty=true;controls();}},[["client",say("跟随客户端","Client")],["default",say("默认值","Default")],["force",f[0]==="max_tokens"?say("强制上限","Force cap"):say("强制","Force")]].map(([value,text])=>el("option",{value,text})));
          mode.value=entry?.mode||"client";input.dataset.follow=String(mode.value==="client");input.dataset.parameter=f[0];body.append(el("tr",{},[el("td",{text:say(f[1],f[2]),title:f[0]}),el("td",{},mode),el("td",{},input),el("td",{text:say(f[7],f[8])})]));}
        table.append(body);box.append(el("div",{class:"runtime-table-wrap"},table));
        if(o.state?.admin_key_required){const key=el("input",{type:"password",autocomplete:"off",value:o.admin,oninput:e=>o.admin=e.target.value});box.append(field(say("管理密钥（仅本页使用）","Management key (this page only)"),key));}
        box.append(note(o.state?.persist_path?say("规则保存位置：","Rules file: ")+o.state.persist_path:say("当前服务仅在内存中保存规则。","This service stores rules in memory only.")));controls();}
      const presets=el("select",{"aria-label":say("采样方案","Sampling preset")});
      const group=el("div",{class:"runtime-actions"});
      actions.before(group);
      async function refreshPresets(){
        try {
          const r=await api("/api/console/presets");
          if(epoch!==st.epoch)return;
          presets.replaceChildren(...Object.keys(r.data.presets).map(name=>el("option",{value:name,text:name})));
          if(r.data.active)presets.value=r.data.active;
        }catch(err){if(epoch===st.epoch)status(err.message,true);}
      }
      async function manage(action){
        if(o.pending||!o.loaded||epoch!==st.epoch)return;
        const name=action==="save"?window.prompt(say("另存为采样方案","Save as sampling preset"))?.trim():presets.value;
        if(!name)return;
        if(action==="delete"&&!window.confirm(say("删除方案 ","Delete preset ")+name+"?"))return;
        if(action==="apply"&&o.dirty&&!window.confirm(say("放弃未保存修改并应用方案？","Discard edits and apply preset?")))return;
        o.pending=true;controls();
        try {
          const table=clone(o.draft);
          if(action==="save")for(const f of fields)if(table[f[0]])table[f[0]].value=valueOf(f,String(table[f[0]].value));
          const r=await api("/api/console/presets","POST",{target:o.target.id,previous:o.base,overrides:table,admin_key:o.admin,name,action});
          if(epoch!==st.epoch)return;
          if(action==="apply"){o.state=r.applied;o.base=clone(r.applied.overrides);o.draft=clone(o.base);o.dirty=false;draw();}
          await refreshPresets();
          if(action==="save")presets.value=name;
          status(r.save_error||say("已完成","Done"),!!r.save_error);
        }catch(err){if(epoch===st.epoch)status(err.message,true);}finally{o.pending=false;controls();}
      }
      group.append(presets,button(say("应用方案","Apply preset"),()=>manage("apply")),button(say("另存方案","Save as preset"),()=>manage("save")),button(say("删除方案","Delete preset"),()=>manage("delete")));
      refreshPresets();
      st.drawOverrides=draw;st.overrideControls=controls;
      if(o.loaded&&o.dirty){identity(o.target);draw();status(say("有未保存的请求覆盖修改；如果服务已重启，请先重新读取。","Unsaved override edits. Reload first if the service restarted."));}else load(true);
    }
    async function saveOverrides(){const o=st.override;if(o.pending||!o.loaded||!o.dirty||st.view!=="p")return;const epoch=st.epoch;let table=clone(o.draft);
      try{for(const f of fields)if(table[f[0]]){try{table[f[0]].value=valueOf(f,String(table[f[0]].value));}catch(e){const input=st.pane.querySelector('[data-parameter="'+f[0]+'"]');input?.setAttribute("aria-invalid","true");input?.focus();throw e;}}}catch(e){status(e.message,true);return;}
      o.pending=true;st.overrideControls?.();status(say("正在应用…","Applying…"));try{const result=await api("/api/console/overrides","POST",{target:o.target.id,previous:o.base,overrides:table,admin_key:o.admin});o.base=clone(result.overrides);o.draft=clone(o.base);o.state=result;o.dirty=false;o.admin="";
        if(epoch===st.epoch){st.drawOverrides?.();status(result.saved===false?say("已在运行服务生效，但写入文件失败：","Applied to the running service, but persistence failed: ")+result.save_error:say("已保存，对后续请求立即生效。","Saved; applies immediately to subsequent requests."),result.saved===false);}
      }catch(e){if(epoch===st.epoch)status(e.message,true);}finally{o.pending=false;st.overrideControls?.();}}
    function chat(epoch){
      const c=st.chat;const layout=el("div",{class:"runtime-chat"});const main=el("section");const log=el("div",{class:"runtime-chat-log","aria-label":say("对话记录","Conversation")});
      const compose=el("textarea",{rows:"3",value:c.input,placeholder:say("输入消息，Ctrl / ⌘ + Enter 发送","Enter a message; Ctrl / ⌘ + Enter to send"),oninput:e=>c.input=e.target.value,onkeydown:e=>{if((e.ctrlKey||e.metaKey)&&e.key==="Enter"){e.preventDefault();send();}}});
      compose.value=c.input;
      const sendButton=button(say("发送消息","Send message"),send,false,true),stop=button(say("停止生成","Stop generation"),()=>c.controller?.abort(),!c.busy);
      const clear=button(say("清空对话","Clear conversation"),()=>{c.turns=[];c.target=null;c.status="";c.error="";paint();},c.busy);
      const message=el("div",{class:"runtime-status",role:"status"});main.append(log,el("div",{class:"runtime-compose"},[field(say("测试消息","Test message"),compose),el("div",{class:"runtime-actions"},[sendButton,stop,clear]),message]));
      const params=el("section",{class:"runtime-chat-params"},[el("h3",{text:say("本次请求参数","Request parameters")}),note(say("留空表示跟随服务端；请求仍受参数覆盖规则影响。对话仅保留在当前页面。","Blank uses server defaults; override rules still apply. Conversation stays in this page only."))]);
      for(const f of fields.filter(f=>f[0]!=="preserve_thinking")){
        const control=inputFor(f,c.params[f[0]],v=>c.params[f[0]]=v);if(f[3]==="bool"||f[3]==="effort"){control.prepend(el("option",{value:"",text:say("跟随服务端","Server default")}));control.value=c.params[f[0]]||"";}params.append(field(say(f[1],f[2]),control));}
      const seed=el("input",{type:"number",min:0,max:2147483647,step:1,value:c.params.seed||"",oninput:e=>c.params.seed=e.target.value});params.append(field("seed",seed));
      const system=el("textarea",{rows:"4",oninput:e=>c.system=e.target.value,"aria-label":say("系统提示词","System prompt")});system.value=c.system;params.append(el("details",{},[el("summary",{text:say("系统提示词","System prompt")}),system]));layout.append(main,params);st.pane.append(layout);
      const views=new Map();
      function paint(){if(epoch!==st.epoch)return;const follow=log.scrollHeight-log.scrollTop-log.clientHeight<32;
        if(!c.turns.length){views.clear();log.replaceChildren(el("div",{class:"runtime-empty",text:say("发送一条短消息，检查当前模型的真实流式回复。思考与回答分开展示。","Send a short message to check real streaming output. Reasoning and answers are displayed separately.")}));}
        else log.querySelector(".runtime-empty")?.remove();
        for(const turn of c.turns){let view=views.get(turn);
          if(!view){const reasoning=el("pre"),content=el("pre"),tools=el("pre"),meta=note("");
            const reasoningBox=el("details",{},[el("summary",{text:say("思考过程","Reasoning")}),reasoning]),toolsBox=el("details",{},[el("summary",{text:say("工具调用","Tool calls")}),tools]);
            const article=el("article",{class:"chat-turn"},[el("h3",{text:say("你","You")}),el("pre",{text:turn.user}),el("h3",{text:say("模型回答","Model answer")}),reasoningBox,content,toolsBox,meta]);
            view={reasoning,content,tools,meta,reasoningBox,toolsBox};views.set(turn,view);log.append(article);
          }
          // Keep details and focused nodes alive across streaming updates.
          const text=turn.content||(c.busy&&turn===c.turns.at(-1)?say("等待回答…","Waiting for answer…"):"—");
          if(view.content.textContent!==text)view.content.textContent=text;
          if(view.reasoning.textContent!==turn.reasoning)view.reasoning.textContent=turn.reasoning;
          if(view.tools.textContent!==turn.tools)view.tools.textContent=turn.tools;
          view.reasoningBox.hidden=!turn.reasoning;view.toolsBox.hidden=!turn.tools;view.meta.textContent=turn.meta||"";view.meta.hidden=!turn.meta;
        }
        if(follow)log.scrollTop=log.scrollHeight;
        message.textContent=c.error||c.status;message.classList.toggle("runtime-error",!!c.error);sendButton.disabled=c.busy||!active();stop.disabled=!c.busy;clear.disabled=c.busy;compose.disabled=c.busy;params.querySelectorAll("input,select,textarea").forEach(e=>e.disabled=c.busy);
      }
      st.paintChat=paint;paint();
      api("/api/console/overrides").then(reply=>{if(epoch===st.epoch)identity(reply.target);}).catch(e=>{if(epoch===st.epoch)status(e.message,true);});
      async function send(){if(c.busy||!c.input.trim())return;c.error="";c.busy=true;c.controller=new AbortController();c.status=say("正在连接当前模型…","Connecting to the running model…");paint();const user=c.input;let turn;const start=performance.now();let first=null,usage=null,finish="",done=false;
        try{const info=await fetch("/api/console/overrides",{signal:c.controller.signal});const reply=await info.json();if(!info.ok)throw new Error(reply.error?.message||"HTTP "+info.status);if(epoch!==st.epoch)return;identity(reply.target);
          if(c.target&&c.target.id!==reply.target.id&&c.turns.length)throw new Error(say("运行服务已变化，请清空旧对话后再发送。","Running service changed. Clear the old conversation before sending."));
          const payload={target:reply.target.id,messages:[]};if(c.system.trim())payload.messages.push({role:"system",content:c.system});
          for(const old of c.turns.filter(t=>t.complete)){payload.messages.push({role:"user",content:old.user},{role:"assistant",content:old.content});}payload.messages.push({role:"user",content:user});
          for(const f of fields)if(c.params[f[0]]!==undefined&&c.params[f[0]]!=="")payload[f[0]]=valueOf(f,c.params[f[0]]);
          if(c.params.seed)payload.seed=valueOf(["seed","","","int",0,2147483647],c.params.seed);
          c.target=reply.target;c.input="";compose.value="";turn={user,content:"",reasoning:"",tools:"",complete:false};c.turns.push(turn);c.status=say("正在等待模型…","Waiting for model…");paint();
          const response=await fetch("/api/console/chat",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(payload),signal:c.controller.signal});
          if(!response.ok){const error=await response.json();throw new Error(error.error?.message||"HTTP "+response.status);}
          const overridden=response.headers.get("X-Gdec-Overrides");const reader=response.body.getReader(),decoder=new TextDecoder();
          const parser=sseParser(data=>{if(data==="[DONE]"){done=true;return;}const packet=JSON.parse(data);if(packet.error)throw new Error(packet.error.message||"Stream error");if(packet.usage)usage=packet.usage;
            const choice=packet.choices?.[0],delta=choice?.delta;if(choice?.finish_reason)finish=choice.finish_reason;if(!delta)return;
            if(first===null&&(delta.content||delta.reasoning_content||delta.tool_calls))first=performance.now();turn.content+=delta.content||"";turn.reasoning+=delta.reasoning_content||"";if(delta.tool_calls)turn.tools+=JSON.stringify(delta.tool_calls)+"\n";c.status=say("生成中…","Generating…");paint();});
          for(;;){const {value,done:ended}=await reader.read();if(ended)break;parser.push(decoder.decode(value,{stream:true}));}parser.push(decoder.decode());parser.finish();if(!done)throw new Error(say("流式连接提前结束。","Stream ended before completion."));
          turn.complete=true;turn.meta=say("结束：","Finish: ")+(finish||"stop")+" · "+say("总耗时 ","Total ")+num((performance.now()-start)/1000)+" s · TTFT "+(first===null?"—":num((first-start)/1000)+" s")+(usage?" · "+usage.prompt_tokens+" / "+usage.completion_tokens+" tokens":"")+(overridden?say(" · 已覆盖："," · Overrides: ")+overridden:"");c.status=say("请求已完成。","Request completed.");
        }catch(e){if(e.name==="AbortError"){c.status=say("已停止生成；部分输出保留，不用于后续上下文。","Generation stopped. Partial output is retained but excluded from subsequent context.");if(turn)turn.meta=c.status;}else c.error=e.message;}
        finally{c.controller?.abort();c.busy=false;c.controller=null;st.paintChat?.();}
      }
    }
    return {isTab,render,detach,serviceChanged,dirty:()=>st.override.dirty||st.chat.busy,save:()=>{if(tab()==="p")saveOverrides();}};
  }
  const exported={create,sseParser,valueOf,fields};if(typeof module!=="undefined")module.exports=exported;root.QwenoxConsole=exported;
})(typeof globalThis!=="undefined"?globalThis:this);
