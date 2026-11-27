"use strict";
(() => {
  const $ = id => document.getElementById(id);
  const text = (id, value) => { $(id).textContent = value ?? ""; };
  const data = window.BIR_SANIYE;
  if (!data?.examples?.length) {
    text("status", "Bu pakette örnek kaydı bulunamadı.");
    $("start").disabled = $("listen").disabled = true;
    return;
  }
  const benchmark = data.mode === "benchmark";
  const fmt = (n, digits=2) => n.toLocaleString("tr-TR", {maximumFractionDigits:digits});
  const clock = s => [Math.floor(s/60),Math.floor(s%60)].map(n=>String(n).padStart(2,"0")).join(":");
  const seconds = n => Number.isFinite(n) ? fmt(n)+" sn" : "Ölçülmedi";
  let selected, token=0, ctx, clip, greeting, caller, confirmation, tick=0, running=false;
  let clipStart=0, peaks=[], cut=false;
  const buffers=new Map();
  const onlineRows=new Map();
  const canListen=() => Boolean(selected?.audio || Number.isInteger(selected?.fleursRow));
  const norm=s=>s.normalize("NFC").toLocaleLowerCase("tr").replace(/[^\p{L}\p{M}\p{N}\s]/gu,"").trim().replace(/\s+/g," ");
  async function clipURL(example){
    if(example.audio) return example.audio;
    if(!Number.isInteger(example.fleursRow)) throw new Error("Bu örneğin sesi arşivde bulunmuyor.");
    if(onlineRows.has(example.fleursRow)) return onlineRows.get(example.fleursRow);
    const url=new URL("https://datasets-server.huggingface.co/rows");
    url.search=new URLSearchParams({dataset:"google/fleurs",config:"tr_tr",split:"test",offset:example.fleursRow,length:1});
    const response=await fetch(url,{signal:AbortSignal.timeout(14000)});
    if(!response.ok) throw new Error("FLEURS ses bağlantısı şu anda yanıt vermiyor.");
    const row=(await response.json()).rows?.[0]?.row;
    if(!row || norm(row.transcription)!==norm(example.reference)) throw new Error("FLEURS referansı doğrulanamadı. Bu kaydın metnini inceleyebilirsin.");
    const src=Array.isArray(row.audio) ? row.audio[0]?.src : row.audio?.src;
    if(!src || new URL(src).protocol!=="https:") throw new Error("Bu kayıt için geçerli ses bağlantısı bulunamadı.");
    onlineRows.set(example.fleursRow,src);
    return src;
  }
  async function audioBuffer(path){
    if(buffers.has(path)) return buffers.get(path);
    const promise=(async()=>{
      const location=window.BIR_AUDIO?.[path] || path;
      const resp=await fetch(location,{signal:AbortSignal.timeout(20000)});
      if(!resp.ok) throw new Error("Ses dosyası açılamadı.");
      const raw=await resp.arrayBuffer();
      const decoder=new OfflineAudioContext(1,1,44100);
      const buffer = await decoder.decodeAudioData(raw);
      if (!path.startsWith("voice/")) {
        const pcm = buffer.getChannelData(0);
        let peak = 0;
        for (const sample of pcm) peak = Math.max(peak, Math.abs(sample));
        if (peak > 0) {
          const gain = Math.min(64, 0.8 / peak);
          for (let i = 0; i < pcm.length; i++) pcm[i] *= gain;
        }
      }
      return buffer;
    })();
    buffers.set(path,promise);
    try {return await promise;} catch(err){buffers.delete(path);throw err;}
  }
  function waveform(buffer) {
    const pcm=buffer.getChannelData(0), bins=240, chunk=Math.max(1,Math.floor(pcm.length/bins));
    const values=Array.from({length:bins},(_,i)=>{
      let sum=0; for(let j=i*chunk;j<Math.min(pcm.length,(i+1)*chunk);j+=4) sum+=pcm[j]*pcm[j];
      return Math.sqrt(sum/Math.max(1,chunk/4));
    });
    const max=Math.max(.001,...values);
    return values.map(v=>v/max);
  }
  function draw(position=0){
    const canvas=$("wave"), ratio=Math.min(2,window.devicePixelRatio || 1);
    const w=canvas.clientWidth,h=canvas.clientHeight;
    canvas.width=w*ratio;canvas.height=h*ratio;
    const brush=canvas.getContext("2d");brush.scale(ratio,ratio);
    brush.fillStyle="#72947a";brush.fillRect(0,h/2,w,1);
    const span=w/Math.max(1,peaks.length);
    peaks.forEach((v,i)=>{
      brush.fillStyle=i/peaks.length<=position ? "#c6f56a" : "#86af90";
      const height=Math.max(2,v*h*.9);
      brush.fillRect(i*span,(h-height)/2,Math.max(1,span-.8),height);
    });
    if(position>0){brush.fillStyle="#f1ffe4";brush.fillRect(w*position-1,0,2,h);}
  }
  function words(text){return text?.trim().split(/\s+/).filter(Boolean) || [];}
  function sharedWords(a,b) {
    const lengths=Array.from({length:a.length+1},()=>new Uint16Array(b.length+1));
    for(let i=a.length-1;i>=0;i--) for(let j=b.length-1;j>=0;j--)
      lengths[i][j]=norm(a[i])===norm(b[j]) ? 1+lengths[i+1][j+1] : Math.max(lengths[i+1][j],lengths[i][j+1]);
    const left=new Set(),right=new Set();
    for(let i=0,j=0;i<a.length && j<b.length;){
      if(norm(a[i])===norm(b[j])){left.add(i++);right.add(j++);}
      else if(lengths[i+1][j]>=lengths[i][j+1]) i++; else j++;
    }
    return [left,right];
  }
  function transcripts(){
    const a=words(selected.small?.text), b=words(selected.medium?.text), common=sharedWords(a,b);
    for(const [idx,id,list] of [[0,"sm",a],[1,"md",b]]){
      const target=$(id);target.replaceChildren();
      if(!list.length){target.textContent="Bu transkript arşivde kayıtlı değil.";continue;}
      list.forEach((word,i)=>{
        const el=document.createElement(a.length && b.length && !common[idx].has(i)?"mark":"span");
        el.textContent=word;target.append(el," ");
      });
    }
  }
  function stopNode(node){if(node){node.onended=null;try{node.stop();}catch{}node.disconnect();}}
  function clearAudio(){token++;clearInterval(tick);stopNode(greeting);stopNode(caller);stopNode(confirmation);greeting=caller=confirmation=null;running=false;}
  function idle(){running=false;$("start").disabled=$("listen").disabled=!canListen();$("interrupt").disabled=$("stop").disabled=true;}
  function sourceNode(buffer){const node=ctx.createBufferSource();node.buffer=buffer;node.connect(ctx.destination);node.start();return node;}
  async function context(){if(!ctx)ctx=new AudioContext();await ctx.resume();}
  function select(index){
    clearAudio();selected=data.examples[index];clip=null;peaks=[];cut=false;draw();idle();
    const turn=token;
    [...$("playlist").children].forEach((el,i)=>el.setAttribute("aria-pressed",String(index===i)));
    text("sample-title",selected.title);text("elapsed","00:00");text("duration","–");text("latency","–");
    text("sTime",seconds(selected.small?.seconds));text("mTime",seconds(selected.medium?.seconds));
    text("ref",selected.reference);transcripts();
    text("decision-title",!benchmark?"Arşiv gözlemi":selected.routed?"Karar · Medium ile tekrar dinle":"Karar · Small okumasını kullan");
    const signal=Number.isFinite(selected.small?.confidence) && Number.isFinite(data.threshold)
      ? " Small sinyali "+fmt(selected.small.confidence,3)+" · Eşik "+fmt(data.threshold,3)+"." : "";
    text("reason",selected.reason || signal);
    const names = selected.nameReview?.length ? " İncelenen özel isimler: " + selected.nameReview.join(", ") + "." : "";
    text("caption",(selected.caption || "") + names);
    text("critical",selected.sameWrongNumber?"Her iki model aynı yanlış sayıyı verdi. Anlaşmazlık kuralı bu hatayı kaçırdı.":
      (selected.numberConflict===true && selected.routed===true)?"İki okuma sayıda ayrıştı. Asistan teyit isteyecek.":"");
    $("ask").hidden=!(selected.routed===true && selected.numberConflict===true);
    text("attr",selected.attribution || "Google FLEURS · CC BY 4.0");
    text("status",canListen()?"Görüşmeyi başlat, karşılama sırasında araya gir.":"Bu kaydın metinleri aşağıda. Arşivde ses yok.");
    if(canListen()){
      clipURL(selected).then(audioBuffer).then(buffer=>{
        if(turn!==token)return;
        clip=buffer;peaks=waveform(buffer);draw();text("duration",clock(buffer.duration));
      }).catch(()=>{if(turn===token)text("status","Ses erişimi için bağlantını kontrol et veya diğer kaydı seç. Metinler aşağıda.");});
    }
  }
  function interrupted(onset){
    if(!greeting)return;
    const issued=ctx.currentTime;
    stopNode(greeting);greeting=null;cut=true;
    text("latency",fmt((issued-onset)*1000,0)+" ms");
    text("status","Konuşma algılandı. Asistan sustu; kayıt oynuyor.");
  }
  function playClip(asInterrupt){
    const turn=token;
    const pcm=clip.getChannelData(0);
    const frame=Math.round(clip.sampleRate*.020);
    let cursor=0,count=0,onset=null;
    clipStart=ctx.currentTime;caller=sourceNode(clip);
    $("interrupt").disabled=true;
    function process(){
      const played=Math.min(clip.duration,ctx.currentTime-clipStart);
      const end=Math.min(pcm.length,Math.floor(played*clip.sampleRate));
      while(asInterrupt && greeting && cursor+frame<=end){
        let energy=0;
        for(let i=cursor;i<cursor+frame;i++)energy+=pcm[i]*pcm[i];
        if(Math.sqrt(energy/frame)>=.012){
          if(!count)onset=clipStart+cursor/clip.sampleRate;
          count++;
          if(count>=3)interrupted(onset);
        }else{count=0;onset=null;}
        cursor+=frame;
      }
      text("elapsed",clock(played));draw(played/clip.duration);
    }
    tick=setInterval(process,15);
    caller.onended=()=>{
      if(turn!==token)return;
      clearInterval(tick);process();caller.disconnect();caller=null;stopNode(greeting);greeting=null;
      text("elapsed",clock(clip.duration));draw(1);idle();
      text("status",asInterrupt && !cut?"Kayıt bitti. Karşılama sırasında kesinti gözlenmedi.":"Kayıt bitti. Transkriptleri aşağıda karşılaştırabilirsin.");
      if(asInterrupt && selected.routed===true && selected.numberConflict===true)playConfirm();
    };
  }
  function failed(err){
    clearAudio();idle();text("status","Ses açılamadı. "+(location.protocol==="file:"?"Tek HTML sürümünü veya yerel sunucuyu kullan.":err.message));
  }
  async function begin(withGreeting){
    clearAudio();const turn=token;cut=false;running=true;
    $("start").disabled=$("listen").disabled=true;$("stop").disabled=false;
    text("status","Ses hazırlanıyor…");text("latency","–");text("elapsed","00:00");
    try{
      await context();
      const [buffer,hello]=await Promise.all([clipURL(selected).then(audioBuffer),withGreeting?audioBuffer("voice/greeting.wav"):null]);
      if(turn!==token)return;
      clip=buffer;peaks=waveform(clip);draw();text("duration",clock(clip.duration));
      if(!withGreeting){text("status","Konuşmacı kaydı oynuyor.");playClip(false);return;}
      greeting=sourceNode(hello);$("interrupt").disabled=false;text("status","Asistan konuşuyor. Şimdi araya girebilirsin.");
      greeting.onended=()=>{
        if(turn!==token)return;
        greeting.disconnect();greeting=null;$("interrupt").disabled=true;
        if(!caller){idle();text("status","Karşılama bitti. Araya girmek için görüşmeyi tekrar başlat.");}
      };
    }catch(err){if(turn===token)failed(err);}
  }
  async function playConfirm(){
    clearAudio();const turn=token;
    try{
      await context();const sound=await audioBuffer("voice/confirm.wav");if(turn!==token)return;
      confirmation=sourceNode(sound);$("stop").disabled=false;text("status","Asistan: Sayıyı tekrar söyleyebilir misiniz?");
      confirmation.onended=()=>{confirmation.disconnect();confirmation=null;idle();};
    }catch(err){if(turn===token)failed(err);}
  }
  $("start").onclick=()=>begin(true);$("listen").onclick=()=>begin(false);
  $("interrupt").onclick=()=>{if(greeting && !caller){text("status","Konuşmacı kaydı başladı; ses kareleri dinleniyor.");playClip(true);}};
  $("stop").onclick=()=>{clearAudio();idle();text("status","Oynatma durduruldu.");};
  $("ask").onclick=playConfirm;
  function sandboxNumber(input) {
    const word = input.normalize("NFC").trim().toLocaleLowerCase("tr").replace(/\s+/g," ");
    if (/^\d{1,2}$/.test(word)) return Number(word);
    const units = "sıfır bir iki üç dört beş altı yedi sekiz dokuz".split(" ");
    const tens = ["","on","yirmi","otuz","kırk","elli","altmış","yetmiş","seksen","doksan"];
    if (units.includes(word)) return units.indexOf(word);
    const parts = word.split(" "), ten = tens.indexOf(parts[0]);
    if (ten <= 0 || parts.length > 2) return null;
    if (parts.length === 1) return ten * 10;
    const unit = units.indexOf(parts[1]);
    return unit > 0 ? ten * 10 + unit : null;
  }
  $("tryRule").onclick=()=>{
    const a=sandboxNumber($("value1").value), b=sandboxNumber($("value2").value);
    if(a===null || b===null){text("ruleResult","İki kutuya da 0–99 arasında bir sayı gir.");return;}
    clearAudio();idle();
    text("ruleResult",a===b?"İki değer eşleşti; teyit sorusu tetiklenmedi.":"Değerler farklı. Asistan: Sayıyı tekrar söyleyebilir misiniz?");
    if(a!==b)playConfirm();
  };
  data.examples.forEach((example,index)=>{
    const button=document.createElement("button");button.className="choice";
    const num=document.createElement("i");num.textContent=String(index+1).padStart(2,"0");
    const title=document.createElement("b");title.textContent=example.title;
    button.append(num,title);button.onclick=()=>select(index);$("playlist").append(button);
  });
  text("count",data.examples.length+" örnek");text("mode",benchmark?"Deney çıktısı":"Arşiv kaydı");
  text("source",benchmark ? "FLEURS Türkçe validation · Eşiği sabitledikten sonra ayrılmış kayıtlarda ölçüldü." : data.source);
  const coverage = data.critical;
  if(benchmark && coverage?.policies){
    const section = document.createElement("section");
    const title = document.createElement("h3");
    title.textContent = "Sayılar ve özel isimler";
    const intro = document.createElement("p");
    intro.textContent = "İnsan tarafından incelenen kayıtlar: " + coverage.reviewed + "/" + coverage.holdout + ".";
    section.append(title, intro);
    for (const [name, counts] of Object.entries(coverage.policies)) {
      const line = document.createElement("p");
      line.textContent = name + " · Sayı dizisi doğru: " + counts.numericListsCorrect + "/" + counts.numericUtterances
        + " kayıt. Tam eşleşen özel isim: " + counts.nameHits + "/" + counts.nameMentions + ".";
      section.append(line);
    }
    $("metrics").append(section);
  }
  for(const item of data.metrics || []){
    $("metrics").hidden=false;
    const tr=document.createElement("tr");
    for(const value of [item.policy,Number.isFinite(item.wer)?"%"+fmt(item.wer*100):"–",Number.isFinite(item.cer)?"%"+fmt(item.cer*100):"–",seconds(item.seconds),item.mediumCalls??"–"]){
      const td=document.createElement("td");td.textContent=value;tr.append(td);
    }
    $("results").append(tr);
  }
  window.addEventListener("resize",()=>{if(!running)draw();});
  window.addEventListener("pagehide",clearAudio);
  select(0);
})();
