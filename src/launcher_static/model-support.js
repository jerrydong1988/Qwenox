(function(root){
  "use strict";
  // Mirrors Qwen27's startup precedence without changing the saved values.
  function draftState(values){
    const enabled=k=>String(values[k]??"").trim()==="1";
    const gamma=(k,fallback)=>String(values[k]??"").trim()||fallback;
    const mtp=enabled("GDEC_QWEN27_MTP"), dflash=enabled("GDEC_QWEN27_DFLASH");
    return {mtp,dflash,mtpGamma:gamma("GDEC_QWEN27_MTP_GAMMA","3"),
      dflashGamma:gamma("GDEC_QWEN27_DFLASH_GAMMA","4"),
      effective:dflash?"DFlash2":mtp?"MTP":"serial"};
  }
  function unsupported(dense27,key){
    return dense27 && ["VISION_FILE","MAX_IMAGES","MTP_FILE"].includes(key);
  }
  const api={draftState,unsupported};
  if(typeof module==="object"&&module.exports)module.exports=api;
  else root.QwenoxModelSupport=api;
})(typeof globalThis!=="undefined"?globalThis:this);
