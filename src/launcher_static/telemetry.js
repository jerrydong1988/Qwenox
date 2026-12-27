/* Shared counter semantics for the launcher and its regression test. */
(function(root){
  const numeric = x => typeof x === "number" && Number.isFinite(x) && x >= 0;
  function observe(previous, sample){
    if (!sample || typeof sample.session !== "string" || !numeric(sample.sample_ms) ||
        !Array.isArray(sample.active) ||
        !["prefill_estimated_tokens_total", "output_tokens_total"].every(k => numeric(sample[k])))
      throw new Error("Invalid live telemetry");
    const dt = previous ? (sample.sample_ms - previous.sample_ms) / 1000 : 0;
    const continuous = previous && previous.session === sample.session && dt > 0 && dt < 5;
    const rate = k => continuous && sample[k] >= previous[k] ? (sample[k] - previous[k]) / dt : null;
    return {sample, reset:!continuous, decode:rate("output_tokens_total"),
      prefill:sample.active.some(r => !r.prefill_reported) ? null : rate("prefill_estimated_tokens_total"),
      requests:sample.active.length, output:sample.output_tokens_total};
  }
  function acceptance(summary){
    let accepted=0, proposed=0;
    for (const d of Object.values(summary?.drafters || {})) {
      if (numeric(d.accepted) && numeric(d.proposed) && d.accepted <= d.proposed) {
        accepted += d.accepted; proposed += d.proposed;
      }
    }
    return proposed ? accepted/proposed : null;
  }
  function connection(service={}, values={}, pageHost=root.location?.hostname){
    const active=service.api?.up || ["spawning","waiting_engine","waiting_api","running","stopping"].includes(service.state);
    function base(address){
      try{const u=new URL(address);if(!["http:","https:"].includes(u.protocol)||u.username||u.password)return "";
        if(u.hostname==="0.0.0.0")u.hostname=pageHost && pageHost!=="0.0.0.0" ? pageHost : "127.0.0.1";
        u.search="";u.hash="";u.pathname=u.pathname.replace(/\/+$/,"").replace(/\/v1$/,"")+"/v1";return u.href;
      }catch{return "";}
    }
    if(active){
      const model=service.api?.up&&typeof service.health?.model==="string"?service.health.model:"";
      return {mode:model?"running":"waiting",model,url:service.api?.up?base(service.console_url):""};
    }
    const host=values.API_HOST||"127.0.0.1",port=String(values.API_PORT||"");
    return {mode:"saved",model:typeof values.API_MODEL==="string"?values.API_MODEL:"",
      url:/^\d+$/.test(port)&&Number(port)>0&&Number(port)<=65535?base("http://"+host+":"+port):""};
  }
  const api = {observe, acceptance, numeric, connection};
  if (typeof module === "object" && module.exports) module.exports=api;
  else root.QwenoxTelemetry=api;
})(typeof globalThis === "object" ? globalThis : this);
