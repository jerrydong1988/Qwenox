const assert=require('node:assert/strict');
const {draftState,selectDraftMode,unsupported}=require('../src/launcher_static/model-support.js');
// The file's existence and an external path must not enable embedded drafting.
assert.equal(draftState({MTP_FILE:'external.hgn',MODEL_FILE:'qwen3.8-27b.hgn'}).effective,'serial');
assert.equal(draftState({GDEC_DRAFTER:'mtp'}).effective,'serial');
assert.equal(draftState({GDEC_QWEN27_MTP:'1',MTP_FILE:''}).effective,'MTP');
assert.equal(draftState({GDEC_QWEN27_DFLASH:'1'}).effective,'DFlash2');
const saved=Object.freeze({GDEC_QWEN27_MTP:'1',GDEC_QWEN27_MTP_GAMMA:'2',GDEC_QWEN27_DFLASH:'1',GDEC_QWEN27_DFLASH_GAMMA:'7',VISION_FILE:'preserve-vision.hgn',MTP_FILE:'preserve-draft.hgn'});
assert.deepEqual(draftState(saved),{mtp:true,dflash:true,mtpGamma:'2',dflashGamma:'7',effective:'DFlash2'});
assert.equal(saved.VISION_FILE,'preserve-vision.hgn');
assert.equal(saved.MTP_FILE,'preserve-draft.hgn');
assert.equal(draftState({GDEC_QWEN27_MTP:'0',GDEC_QWEN27_DFLASH:'0'}).effective,'serial');
for(const key of ['VISION_FILE','MAX_IMAGES','MTP_FILE']){
  assert.equal(unsupported(true,key),true);
  assert.equal(unsupported(false,key),false);
}
assert.equal(unsupported(true,'GGUF_VISION_FILE'),false);
assert.equal(unsupported(true,'GDEC_QWEN27_MTP'),false);
console.log('PASS embedded-drafter precedence, sidecar isolation and preserved values');
for(const mode of ['serial','MTP','DFlash2']){
  const changed=selectDraftMode(saved,mode);
  assert.equal(draftState(changed).effective,mode);
  assert.notEqual(changed.GDEC_QWEN27_MTP+changed.GDEC_QWEN27_DFLASH,'11');
  assert.equal(changed.GDEC_QWEN27_MTP_GAMMA,'2');
  assert.equal(changed.GDEC_QWEN27_DFLASH_GAMMA,'7');
  assert.equal(changed.VISION_FILE,saved.VISION_FILE);
}
assert.deepEqual(selectDraftMode({},'DFlash2'),{GDEC_QWEN27_MTP:'0',GDEC_QWEN27_DFLASH:'1',GDEC_QWEN27_MTP_GAMMA:'3',GDEC_QWEN27_DFLASH_GAMMA:'4'});
assert.throws(()=>selectDraftMode(saved,'unknown'));
console.log('PASS exclusive selection, per-mode lengths and untouched model settings');
