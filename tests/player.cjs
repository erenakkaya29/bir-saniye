// Verify the player with the shipped PCM clips and a controllable Web Audio clock.
const fs = require("node:fs");
const vm = require("node:vm");
const path = require("node:path");
const assert = require("node:assert/strict");
const dist = path.join(__dirname, "../dist");
const html = fs.readFileSync(path.join(dist, "index.html"), "utf8");
class Element {
  constructor(){this.children=[]; this.disabled=false; this.hidden=false; this.textContent=""; this.clientWidth=480; this.clientHeight=80;}
  append(...children){this.children.push(...children);}
  replaceChildren(...children){this.children=children;}
  setAttribute(name,value){this[name]=value;}
  getContext(){return {scale(){},fillRect(){}};}
}
const elements=Object.fromEntries(Array.from(html.matchAll(/\bid="([^"]+)"/g),m=>[m[1],new Element()]));
const window={addEventListener(){}};
const document={getElementById:id=>elements[id],createElement:()=>new Element()};
let active,interval,nodes=[];
class AudioContext {
  constructor(){this.currentTime=0;active=this;}
  resume(){return Promise.resolve();}
  createBufferSource(){const node={connect(){},start(){this.started=true;},disconnect(){},stop(){this.stopped=true;}};nodes.push(node);return node;}
}
class OfflineAudioContext {
  async decodeAudioData(buf){
    const raw=Buffer.from(buf);
    let data,fmt;
    for(let i=12;i+8<=raw.length;){
      const length=raw.readUInt32LE(i+4),key=raw.toString("ascii",i,i+4);
      if(key==="data")data=raw.subarray(i+8,i+8+length);
      if(key==="fmt ")fmt=raw.subarray(i+8,i+8+length);
      i+=8+length+(length%2);
    }
    const rate=fmt.readUInt32LE(4);
    assert.equal(fmt.readUInt16LE(2),1);
    assert.equal(fmt.readUInt16LE(14),16);
    const pcm=Float32Array.from({length:data.length/2},(_,i)=>data.readInt16LE(2*i)/32768);
    return {getChannelData:()=>pcm,sampleRate:rate,duration:pcm.length/rate};
  }
}
const fetch=async p=>({ok:true,arrayBuffer:async()=>fs.readFileSync(path.join(dist,p))});
const sandbox=vm.createContext({window,document,AudioContext,OfflineAudioContext,fetch,AbortSignal,
  location:{protocol:"http:"},setInterval:fn=>{interval=fn;return 1;},clearInterval:()=>{interval=null;}});
for(const name of ["data.js","app.js"])vm.runInContext(fs.readFileSync(path.join(dist,name),"utf8"),sandbox);
async function main(){
  const examples=window.BIR_SANIYE.examples;
  assert.equal(elements.playlist.children.length,examples.length);
  for(let i=0;i<examples.length;i++){
    elements.playlist.children[i].onclick();
    assert.equal(elements.ref.textContent,examples[i].reference);
    await elements.start.onclick();
    const hello=nodes.at(-1);
    assert.equal(elements.interrupt.disabled,false);
    elements.interrupt.onclick();
    assert.ok(hello.started && !hello.stopped,"Interrupt click must only start caller");
    const caller=nodes.at(-1);
    let iterations=0;
    const before=active.currentTime;
    while(!hello.stopped && active.currentTime-before<caller.buffer.duration){
      active.currentTime+=.015;
      interval();
      iterations++;
    }
    assert.ok(iterations>=4 && hello.stopped);
    assert.match(elements.latency.textContent,/ms$/);
    console.log(examples[i].id,"first confirmed block",Math.round((active.currentTime-before)*1000),"ms; latency",elements.latency.textContent);
    caller.onended();
    assert.ok(!elements.start.disabled && elements.interrupt.disabled);
  }
  elements.value1.value="on yedi";elements.value2.value="17";
  let count=nodes.length;
  elements.tryRule.onclick();
  assert.equal(nodes.length,count);
  elements.value2.value="18";
  elements.tryRule.onclick();
  await new Promise(resolve=>setImmediate(resolve));
  assert.equal(nodes.length,count+1);
  elements.stop.onclick();
  assert.ok(nodes.at(-1).stopped);
  console.log("Player, selection, transcripts and confirmation checks passed");
}
main().catch(e=>{console.error(e);process.exitCode=1;});
