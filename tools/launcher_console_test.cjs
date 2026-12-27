const assert=require('node:assert/strict');
const {sseParser,valueOf,fields}=require('../src/launcher_static/console.js');
const frames=['{"choices":[{"delta":{"content":"你好"}}]}','[DONE]'];
for(const newline of ['\n','\r\n']){
  const stream=frames.map(s=>'data: '+s+newline+newline).join('');
  for(let split=1;split<stream.length;split++){
    const received=[],parser=sseParser(x=>received.push(x));
    parser.push(stream.slice(0,split));parser.push(stream.slice(split));parser.finish();assert.deepEqual(received,frames);
  }
}
const parser=sseParser(()=>{});parser.push('data: incomplete');assert.throws(()=>parser.finish());
const output=fields.find(f=>f[0]==='max_tokens');assert.throws(()=>valueOf(output,'1.5'));assert.throws(()=>valueOf(output,''));assert.throws(()=>valueOf(output,'0'));assert.equal(valueOf(output,'512'),512);
assert.equal(valueOf(fields[0],'false'),false);
console.log('PASS SSE split boundaries, CRLF, truncation and parameter validation');
