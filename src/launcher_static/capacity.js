(function(root){
  "use strict";
  function evaluate(v, backend){
    const num=k=>/^\d+$/.test(String(v[k]))?Number(v[k]):NaN;
    const context=num("MAX_CONTEXT"), parallel=num("PARALLEL"), raw=num("KV_POOL_TOKENS");
    const paged=String(v.KV_PAGED)==="1", automatic=(v.KV_POOL_MODE||"auto")==="auto";
    const dense27=backend==="qwen27", required=context*parallel, errors={};
    if(!Number.isFinite(context)||!Number.isFinite(parallel)||!Number.isFinite(raw))return {valid:false,errors};
    let pool=paged?(automatic?required:Math.max(context,raw)):0;
    if(dense27){
      pool=0;
      if(context>262144)errors.MAX_CONTEXT="q27_context";
      if(parallel!==1)errors.PARALLEL="q27_parallel";
      if(paged)errors.KV_PAGED="q27_kv";
      if(raw!==0)errors.KV_POOL_TOKENS="q27_kv";
      if(v.PREFILL_CHUNK!==undefined && (!Number.isFinite(num("PREFILL_CHUNK")) || num("PREFILL_CHUNK")>512))errors.PREFILL_CHUNK="q27_chunk";
    } else {
      if(parallel>1&&!paged)errors.PARALLEL="paged_required";
      if(Math.max(context,pool)>524288)errors.KV_POOL_TOKENS="pool_limit";
    }
    return {valid:Object.keys(errors).length===0,errors,context,parallel,pool,required,automatic,dense27,shared:paged&&pool<required};
  }
  const api={evaluate};root.QwenoxCapacity=api;if(typeof module!=="undefined")module.exports=api;
})(typeof globalThis!=="undefined"?globalThis:this);
