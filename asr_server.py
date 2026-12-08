#!/usr/bin/env python3
"""asr-edge v2: OpenThai2.1 ASR Edge on redsv :1246 (CPU ONNX).
POST /transcribe      body = audio bytes -> {"text","seconds","wall","rtf"}
GET  /health          -> {"status":"ok",...}
GET  /scripts         -> list of saved scripts (id, name, ts, seconds, chars)
GET  /scripts/<id>    -> full record (text, segments)
POST /scripts         {"name","text","seconds","segments"?} -> {"id"}
DELETE /scripts/<id>  -> delete
GET  /export/<id>?fmt=txt|srt -> file download
GET  / -> full page (record / upload / history / save / export)
Storage: BASE/scripts/<id>.json ; history capped at 200 entries.
"""
import json, os, re, sys, time, subprocess, tempfile, uuid
import numpy as np
import soundfile as sf
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(BASE, "model", "onnx"))
import onnxruntime as ort  # noqa: F401
import sentencepiece as spm  # noqa: F401
from edge_onnx import EdgeASR, transcribe_long

THREADS = int(os.environ.get("ASR_THREADS", "4"))
MODEL_DIR = os.path.join(BASE, "model", "onnx")
SCRIPTS_DIR = os.path.join(BASE, "scripts")
OCR_DIR = os.path.join(BASE, "ocr-text")
os.makedirs(SCRIPTS_DIR, exist_ok=True)

print("[asr-edge] loading OCR (OpenThai2.2-OCR-Text)...", flush=True)
try:
    sys.path.insert(0, OCR_DIR)
    from runtime.line_engine import LineOCR
    OCR = LineOCR(OCR_DIR, threads=4)
    print("[asr-edge] OCR ready", flush=True)
except Exception as e:
    OCR = None
    print("[asr-edge] OCR load failed (continuing without): %s" % str(e)[:120], flush=True)

print("[asr-edge] loading model (threads=%d)..." % THREADS, flush=True)
_t0 = time.time()
ASR = EdgeASR(MODEL_DIR, head="tdt", threads=THREADS)
print("[asr-edge] model ready in %.1fs" % (time.time() - _t0), flush=True)

# ---------------- audio ----------------

def decode_audio(data):
    with tempfile.NamedTemporaryFile(suffix=".bin", delete=False) as f:
        f.write(data); src = f.name
    try:
        out = src + ".wav"
        r = subprocess.run(["ffmpeg", "-y", "-i", src, "-ar", "16000", "-ac", "1", out],
                           capture_output=True, timeout=300)
        if r.returncode != 0:
            raise RuntimeError("ffmpeg failed: " + r.stderr.decode()[-200:])
        x, sr = sf.read(out, dtype="float32")
        if x.ndim > 1:
            x = x.mean(1)
        return x
    finally:
        os.unlink(src)

import url_translate
from timed_asr import TimedASR

DIARIZE_URL = "http://100.77.237.11:8465/diarize"  # redrevival GPU

# timed ASR (timestamps) — replaces plain transcribe for the page
print("[asr-edge] loading timed ASR...", flush=True)
TASR = TimedASR(MODEL_DIR, threads=THREADS)
print("[asr-edge] timed ASR ready", flush=True)

def _ts(sec):
    sec = max(0.0, sec)
    h, m = int(sec // 3600), int(sec % 3600 // 60)
    s = sec % 60
    return f"{h:02d}:{m:02d}:{s:04.1f}".replace(".", ",")

def transcribe_timed_any(data, diarize=False):
    """-> (text, dur, wall, segments_with_speaker)"""
    x = decode_audio(data)
    dur = len(x) / 16000.0
    t0 = time.time()
    segs = TASR.transcribe_timed(x)
    wall = time.time() - t0
    speakers = None
    if diarize:
        try:
            import requests as _rq
            tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
            sf.write(tmp.name, x, 16000)
            try:
                with open(tmp.name, "rb") as fh:
                    print("[asr-edge] calling diarize at %s..." % DIARIZE_URL, flush=True)
                    rd = _rq.post(DIARIZE_URL, data=fh.read(), timeout=900).json()
                speakers = rd.get("segments") or []
                print("[asr-edge] diarize returned %d segments" % len(speakers), flush=True)
            finally:
                os.unlink(tmp.name)
        except Exception as e:
            print("[asr-edge] diarize call failed: %s" % str(e)[:150], flush=True)
            speakers = None
    if speakers:
        order = {}
        for d in speakers:
            if d.get("speaker") not in order:
                order[d["speaker"]] = len(order) + 1
        for s in segs:
            mid = (s["start"] + s["end"]) / 2
            sp = next((d["speaker"] for d in speakers if d["start"] <= mid <= d["end"]), None)
            s["speaker"] = f"SPEAKER {order.get(sp, '?')}" if sp else "SPK?"
    text = "\n".join((f"{s['speaker']} ({_ts(s['start'])}): " if s.get("speaker") else "") + s["text"] for s in segs)
    return text.strip(), dur, wall, segs

def transcribe_any(data, diarize=False):
    return transcribe_timed_any(data, diarize=diarize)

def transcribe_any_plain(data):
    x = decode_audio(data)
    dur = len(x) / 16000.0
    t0 = time.time()
    segs = TASR.transcribe_timed(x)
    wall = time.time() - t0
    text = "\n".join(s["text"] for s in segs)
    return text.strip(), dur, wall, segs

# ---------------- storage ----------------

def _srt_for(rec):
    segs = rec.get("segments") or []
    if not segs:
        dur = rec.get("seconds") or 0
        segs = [{"start": 0.0, "end": dur, "text": rec.get("text", "")}]
    out = []
    for i, s in enumerate(segs, 1):
        out.append(f"{i}\n{_ts(s['start'])} --> {_ts(s['end'])}\n{s['text'].strip()}\n")
    return "\n".join(out)

def _save_rec(name, text, seconds, segments=None):
    rid = uuid.uuid4().hex[:12]
    rec = {"id": rid, "name": name or f"script-{time.strftime('%Y%m%d-%H%M%S')}",
           "text": text, "seconds": seconds,
           "segments": segments or [], "ts": time.time()}
    with open(os.path.join(SCRIPTS_DIR, rid + ".json"), "w") as f:
        json.dump(rec, f, ensure_ascii=False)
    return rec

def _list_recs():
    out = []
    for fn in os.listdir(SCRIPTS_DIR):
        if not fn.endswith(".json"):
            continue
        try:
            r = json.load(open(os.path.join(SCRIPTS_DIR, fn)))
            out.append({"id": r["id"], "name": r.get("name"), "ts": r.get("ts", 0),
                        "seconds": r.get("seconds"), "chars": len(r.get("text", ""))})
        except Exception:
            continue
    out.sort(key=lambda r: -r.get("ts", 0))
    return out[:200]

def _get_rec(rid):
    if not rid.replace("-", "").isalnum():
        return None
    p = os.path.join(SCRIPTS_DIR, rid + ".json")
    if not os.path.isfile(p):
        return None
    return json.load(open(p))

# ---------------- page ----------------

def _pages_txt(jid):
    rec = url_translate._load(jid)
    return (rec.get("text") or "").encode()

def _pages_pdf(jid):
    return url_translate.export_pdf(jid)

def _pages_md(jid):
    return url_translate.export_md(jid)

PAGE = r"""<!doctype html><html><head><meta charset=utf-8><title>asr-edge</title>
<meta name=viewport content="width=device-width,initial-scale=1">
<style>
body{font-family:system-ui;background:#0d1117;color:#e6edf3;margin:0;padding:14px;font-size:14px}
h1{font-size:16px;margin:0 0 12px}h1 span{color:#8b949e;font-size:12px}
button{background:#238636;color:#fff;border:0;border-radius:6px;padding:6px 14px;cursor:pointer;font-size:12.5px;margin-right:6px}
button.rec{background:#da3633}button.sec{background:#30363d}button.warn{background:#8b3230}
input,select{background:#0d1117;color:#e6edf3;border:1px solid #30363d;border-radius:6px;padding:6px 8px;font-size:12.5px}
textarea{background:#0d1117;color:#e6edf3;border:1px solid #30363d;border-radius:8px;padding:10px;font-size:13.5px;width:100%;min-height:130px;box-sizing:border-box;line-height:1.6}
#out{background:#161b22;border:1px solid #30363d;border-radius:8px;padding:12px;margin-top:10px;line-height:1.7;min-height:60px;white-space:pre-wrap}
#stat{color:#8b949e;font-size:12px;margin-top:6px;min-height:16px}
.row{display:flex;gap:8px;align-items:center;flex-wrap:wrap;margin-top:10px}
#hist{margin-top:14px;border:1px solid #30363d;border-radius:8px;overflow:hidden}
.hrow{display:flex;align-items:center;gap:8px;padding:7px 10px;border-bottom:1px solid #21262d;font-size:12.5px;cursor:pointer}
.hrow:hover{background:#161b22}.hrow:last-child{border-bottom:0}
.hrow .nm{flex:1;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.hrow .meta{color:#8b949e;font-size:11px;white-space:nowrap}
audio{width:100%;margin-top:8px}
label{color:#8b949e;font-size:12px}
.tabs{display:flex;gap:6px;margin-bottom:12px}
.tabs button{background:#161b22;color:#8b949e;border:1px solid #30363d;border-radius:8px;padding:8px 20px;font-size:13px}
.tabs button.on{background:#238636;color:#fff;border-color:#238636}
.tab{display:none}.tab.on{display:block}
.bar{height:6px;background:#21262d;border-radius:3px;margin-top:8px;overflow:hidden}
.bar i{display:block;height:100%;background:#4f8cff;width:0}
.pageframe{width:100%;height:70vh;border:1px solid #30363d;border-radius:8px;margin-top:10px;background:#fff}
</style></head><body>
<h1>Thai AI Tools <span>· redsv :1246 · ASR + OCR (cpu) · translate (typhoon)</span></h1>
<div class=tabs>
 <button id=tab-w class="on" onclick="tab('w')">WRITE</button>
 <button id=tab-p onclick="tab('p')">TRANSLATE</button>
 <button id=tab-o onclick="tab('o')">OCR</button>
 <button id=tab-t onclick="tab('t')">TRANSCRIBE</button>
</div>
<div id=view-w class="tab on">
 <textarea id=txen placeholder="paste text here (en/any) -> translate to thai"></textarea>
 <div class=row><button onclick="trText(this)">translate text</button>
  <button class=sec onclick="expText('txt')">export .txt</button>
  <button class=sec onclick="expText('md')">export .md</button>
  <button class=sec onclick="expText('pdf')">export .pdf</button></div>
 <div id=out>translation appears here…</div>
</div>
<div id=view-p class="tab">
 <div class=row><input id=purl style="flex:1;min-width:300px" placeholder="https://web page url -> mirrored page in thai">
 <button onclick="goPage(this)">translate page</button>
 <label style="margin-left:10px">BOOST</label> <input type=checkbox id=pboost checked>
</div>
 <div id=pstat class=stat></div><div class=bar id=pbar><i></i></div>
 <div id=pframe></div>
 <h1 style="margin-top:18px;font-size:14px">PAGES HISTORY</h1>
 <div id=hist2></div>
</div>
<div id=view-o class="tab">
 <div class=row>
  <input type=file id=fimg multi accept="image/*" multiple onchange="qAdd(this.files)">
  <label>batch queue: upload many images, results below. every image → thai+en text</label>
 </div>
 <div class=row id=qctl style="display:none">
  <button class=rec id=qstop onclick="qStop()">■ stop</button>
  <button class=sec onclick="qSkip()">skip current</button>
  <button class=sec onclick="qClear()">clear finished</button>
 </div>
 <div id=qlist></div>
</div>
<div id=view-t class="tab">
<div class=row>
  <button id=rec class=rec onclick="toggleRec(this)">● record</button>
  <input type=file id=f accept="audio/*,video/*" onchange="upFile(this.files[0])">
  <label>who is speaking</label> <input type=checkbox id=diar>
  <label>auto-save</label> <input type=checkbox id=autosave checked>
</div>
<audio id=play controls style="display:none;margin-top:8px"></audio>
<div id=out>transcript appears here…</div>
<div id=stat></div>
<div class=row>
  <input id=nm placeholder="script name">
  <button class=sec onclick="saveCur()">save</button>
  <button class=sec onclick="expCur('txt')">export .txt</button>
  <button class=sec onclick="expCur('srt')">export .srt</button>
  <button class=warn onclick="delCur()">delete</button>
</div>
<h1 style="margin-top:18px;font-size:14px">HISTORY</h1>
<div id=hist></div>
<script>
let CUR=null;
const $=id=>document.getElementById(id);
const esc=s=>(s||'').replace(/&/g,'&amp;').replace(/</g,'&lt;');
function stat(t){$('stat').textContent=t||''}
function show(d){CUR={id:d.id,name:d.name||$('nm').value,text:d.text,seconds:d.seconds,segments:d.segments||[]};
 $('out').textContent=d.text||('error: '+(d.error||'?'));
 if(d.name&&!$('nm').value)$('nm').value=d.name;
 stat(d.seconds?('audio '+d.seconds.toFixed(1)+'s · decoded '+d.wall.toFixed(2)+'s · '+Math.round(d.seconds/Math.max(d.wall,.01))+'x RT'):'');
 if($('autosave').checked&&d.text&&!d.id)saveCur(true);}
let mr,chunks,recOn=false;
async function toggleRec(b){
 if(!recOn){try{const st=await navigator.mediaDevices.getUserMedia({audio:true});
  mr=new MediaRecorder(st);chunks=[];mr.ondataavailable=e=>chunks.push(e.data);
  mr.onstop=()=>upBlob(new Blob(chunks));mr.start();recOn=true;
  b.textContent='■ stop';b.classList.remove('rec');}catch(e){stat('mic denied: '+e.message)}}
 else{mr.stop();recOn=false;b.textContent='● record';b.classList.add('rec');}}
async function upBlob(blob){stat('transcribing…');$('play').src=URL.createObjectURL(blob);$('play').style.display='block';
 const r=await fetch('/transcribe',{method:'POST',body:await blob.arrayBuffer()});
 show(await r.json());hist();}
async function upFile(f){stat('transcribing '+f.name+'…');
 const r=await fetch('/transcribe',{method:'POST',body:await f.arrayBuffer()});
 show(await r.json());hist();}
async function saveCur(silent){if(!CUR||!CUR.text)return;
 CUR.name=$('nm').value||CUR.name;
 const r=await fetch('/scripts',{method:'POST',headers:{'Content-Type':'application/json'},
  body:JSON.stringify({name:CUR.name,text:CUR.text,seconds:CUR.seconds,segments:CUR.segments})});
 const d=await r.json();CUR.id=d.id;if(!silent){stat('saved as '+d.id);hist();}}
async function expCur(fmt){if(!CUR||!CUR.text)return;
 const r=await fetch('/scripts',{method:'POST',headers:{'Content-Type':'application/json'},
  body:JSON.stringify({name:$('nm').value||'script',text:CUR.text,seconds:CUR.seconds,segments:CUR.segments})});
 const d=await r.json();location='/export/'+d.id+'?fmt='+fmt;}
async function delCur(){if(!CUR||!CUR.id)return;if(!confirm('delete saved script?'))return;
 await fetch('/scripts/'+CUR.id,{method:'DELETE'});CUR=null;$('out').textContent='deleted.';hist();}
async function hist(){const r=await fetch('/scripts');const l=await r.json();
 $('hist').innerHTML=l.length?l.map(x=>`<div class=hrow onclick="loadOne('${x.id}')">
  <span class=nm>${esc(x.name)}</span><span class=meta>${x.seconds?Math.round(x.seconds)+'s · ':''}${x.chars} ch</span>
  <button class=sec onclick="event.stopPropagation();location='/export/${x.id}?fmt=txt'">txt</button>
  <button class=sec onclick="event.stopPropagation();location='/export/${x.id}?fmt=srt'">srt</button>
  <button class=warn onclick="event.stopPropagation();delOne('${x.id}')">✕</button></div>`).join('')
  :'<div style="padding:10px;color:#8b949e;font-size:12px">no saved scripts yet</div>';}
async function loadOne(id){const r=await fetch('/scripts/'+id);const d=await r.json();
 CUR={id:d.id,name:d.name,text:d.text,seconds:d.seconds,segments:d.segments||[]};
 $('nm').value=d.name;$('out').textContent=d.text;stat('loaded '+d.id+' · '+Math.round(d.seconds||0)+'s');window.scrollTo({top:0,behavior:'smooth'});}
async function delOne(id){if(!confirm('delete?'))return;await fetch('/scripts/'+id,{method:'DELETE'});hist();}
hist();
</script></div>
<div id=view-p class="tab">
 <div class=row><input id=purl style="flex:1;min-width:300px" placeholder="https://web page url -> mirrored page in thai">
 <button onclick="goPage(this)">translate page</button>
 <label style="margin-left:10px">BOOST</label> <input type=checkbox id=pboost checked>
</div>
 <div id=pstat class=stat></div><div class=bar id=pbar><i></i></div>
 <div id=pframe></div>
</div>
<div id=view-o class="tab">
 <div class=row>
  <input type=file id=fimg multiple accept="image/*" onchange="qAdd(this.files)">
  <span class=label style="color:#8b949e;font-size:12px">batch: pick many images -> queue runs top to bottom</span>
 </div>
 <div class=row id=qctl style="display:none">
  <button class=rec id=qstop onclick="qStop()">■ stop</button>
  <button class=sec onclick="qSkip()">skip current</button>
  <button class=sec onclick="qClear()">clear finished</button>
  <button class=sec onclick="qExpTxt()">all results .txt</button>
 </div>
 <div id=qlist></div>
</div>
<div id=view-t class="tab">
 <div class=row>
  <button id=rec class=rec onclick="toggleRec(this)">● record</button>
  <input type=file id=f accept="audio/*,video/*" onchange="upFile(this.files[0])">
  <label>who is speaking</label> <input type=checkbox id=diar>
  <label>auto-save</label> <input type=checkbox id=autosave checked>
 </div>
 <audio id=play controls style="display:none;margin-top:8px"></audio>
 <div id=out>transcript appears here…</div>
 <div id=stat></div>
 <div class=row>
  <input id=nm placeholder="script name">
  <button class=sec onclick="saveCur()">save</button>
  <button class=sec onclick="expCur('txt')">export .txt</button>
  <button class=sec onclick="expCur('srt')">export .srt</button>
  <button class=warn onclick="delCur()">delete</button>
 </div>
 <h1 style="margin-top:18px;font-size:14px">HISTORY</h1>
 <div id=hist></div>
</div>
<script>
function tab(w){for(const v of ['w','p','o','t']){$('view-'+v).className='tab'+(v===w?' on':'');$('tab-'+v).className=v===w?'on':''}
 if(w==='p')hist2(); if(w==='t')hist();}
</script>
<script>
async function trText(b){b.disabled=true;b.textContent='…';
 try{const r=await fetch('/translate-text',{method:'POST',body:$('txen').value});
 const d=await r.json();$('out').textContent=d.th||('error: '+(d.error||'?'));}
 catch(e){$('out').textContent='error: '+e}b.disabled=false;b.textContent='translate text';}
function dlBody(body,name,ct){const a=document.createElement('a');
 a.href=URL.createObjectURL(new Blob([body],{type:ct}));a.download=name;a.click();}
async function expText(fmt){const t=$('out').textContent;if(!t||t.startsWith('error'))return stat('nothing to export');
 const r=await fetch('/export-text?fmt='+fmt,{method:'POST',body:t});
 if(fmt==='pdf'){dlBody(await r.arrayBuffer(),'translation.pdf','application/pdf')}
 else if(fmt==='md'){dlBody(await r.text(),'translation.md','text/markdown')}
 else dlBody(await r.text(),'translation.txt','text/plain')}
async function goPage(b){const u=$('purl').value.trim();if(!u)return;
 b.disabled=true;$('pstat').textContent='queued…';$('pbar').firstElementChild.style.width='0';
 try{const r=await fetch('/pages',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({url:u,boost:$('pboost').checked})});
 const d=await r.json();watch(d.id,b);}catch(e){$('pstat').textContent='error: '+e;b.disabled=false;}}
async function upImg(f){if(!f)return;const o=$('ocrout');o.style.display='block';o.textContent='OCR…';
 const r=await fetch('/ocr',{method:'POST',body:await f.arrayBuffer()});
 const d=await r.json();o.textContent=d.text||('error: '+(d.error||'?'));}
async function watch(id,b){const r=await fetch('/pages/'+id);const d=await r.json();
 $('pstat').textContent=d.status+' · '+d.done+'/'+d.blocks+' blocks';
 $('pbar').firstElementChild.style.width=(d.pct||0)+'%';
 if(d.status==='done'){$('pstat').textContent='done — mirrored page below + exports';
  $('pframe').innerHTML='<iframe class=pageframe src=\"/pages/'+id+'/html\"></iframe>'+
   '<div class=row><a href="/pages/'+id+'/export?fmt=txt"><button class=sec>.txt</button></a>'+
   '<a href="/pages/'+id+'/export?fmt=md"><button class=sec>.md</button></a>'+
   '<a href="/pages/'+id+'/export?fmt=pdf"><button class=sec>.pdf</button></a>'+
   '<a href="/pages/'+id+'/html" target=_blank><button class=sec>open full</button></a></div>';
  b.disabled=false;hist2();return;}
 if(d.status==='error'){$('pstat').textContent='error: '+(d.error||'?');b.disabled=false;return;}
 setTimeout(()=>watch(id,b),1500);}
async function hist2(){const r=await fetch('/pages/list');const l=await r.json();
 $('hist2').innerHTML=l.length?l.map(x=>`<div class=hrow onclick="reopen('${x.id}')">
  <span class=nm>${esc(x.title||x.url||x.id)}</span>
  <button class=sec onclick="event.stopPropagation();location='/pages/${x.id}/export?fmt=txt'">txt</button>
  <button class=sec onclick="event.stopPropagation();location='/pages/${x.id}/export?fmt=pdf'">pdf</button></div>`).join('')
  :'<div style="padding:10px;color:#8b949e;font-size:12px">no pages yet</div>';}
function reopen(id){fetch('/pages/'+id).then(d=>{watch(id,{disabled:false})});$('purl').value='';window.scrollTo({top:0,behavior:'smooth'});}
const _esc=s=>(s||'').replace(/&/g,'&amp;').replace(/</g,'&lt;');
</script>
<script>
/* ---------- OCR batch queue ---------- */
let Q=[], qi=0, qRun=false, qAbort=false;
async function qAdd(files){
 const imgs=[...files].filter(f=>f.type.startsWith('image/'));
 if(!imgs.length)return;
 for(const f of imgs) Q.push({name:f.name, file:f, status:'queued', text:''});
 $('qctl').style.display='flex'; qRender();
 if(!qRun) qLoop();
}
function qRender(){
 $('qlist').innerHTML=Q.map((x,i)=>{
  const ic={queued:'⏳',running:'<span style=color:#4f8cff>▶</span>',done:'<span style=color:#22c55e>✓</span>',error:'<span style=color:#ef4444>✕</span>',skipped:'<span style=color:#8b949e>–</span>'}[x.status]||'';
  const btn=x.status==='done'?`<button class=sec onclick="qCopy(${i})">copy</button>`:
           x.status==='queued'?`<button class=sec onclick="qMove(${i},-1)">↑</button><button class=sec onclick="qMove(${i},1)">↓</button><button class=warn onclick="qDel(${i})">✕</button>`:'';
  return `<div class=hrow style="${i===qi&&qRun?'background:#1c2d4a':''}">
   <span style="width:20px">${ic}</span><span class=nm>${esc(x.name)}</span>
   <span class=meta>${x.text?x.text.length+' ch':''}</span>${btn}</div>`+
   (x.text&&x.status==='done'?`<div style="padding:2px 10px 8px 34px;color:#c9d1d9;font-size:12px;white-space:pre-wrap;border-bottom:1px solid #21262d">${esc(x.text.slice(0,400))}${x.text.length>400?'…':''}</div>`:'');
 }).join('')||'<div style="padding:10px;color:#8b949e;font-size:12px">queue empty</div>';
}
function qMove(i,d){const j=i+d;if(j<0||j>=Q.length||Q[i].status==='running')return;
 [Q[i],Q[j]]=[Q[j],Q[i]];qRender();}
function qDel(i){if(Q[i].status==='running')return;Q.splice(i,1);qRender();}
function qStop(){qAbort=true;stat2('stopping after current…');}
function qSkip(){qAbort='skip';}
function qClear(){Q=Q.filter(x=>x.status!=='done'&&x.status!=='skipped');qRender();}
function qCopy(i){navigator.clipboard.writeText(Q[i].text);}
function qExpTxt(){dlBody(Q.filter(x=>x.text).map(x=>'=== '+x.name+' ===\n'+x.text).join('\n\n'),'ocr-results.txt','text/plain')}
function stat2(t){let e=document.getElementById('qstat');if(!e){e=document.createElement('div');e.id='qstat';e.className='stat';document.getElementById('qlist').before(e);}e.textContent=t||''}
async function qLoop(){
 qRun=true;
 while(qi<Q.length){
  if(qAbort===true){stat2('stopped');break;}
  const item=Q[qi];
  if(item.status!=='queued'){qi++;continue;}
  item.status='running';qRender();stat2('OCR: '+item.name);
  try{
   const r=await fetch('/ocr',{method:'POST',body:await item.file.arrayBuffer()});
   const d=await r.json();
   if(qAbort==='skip'){item.status='skipped';qAbort=false;qRender();qi++;continue;}
   item.text=d.text||'';item.status=d.text?'done':'error';
  }catch(e){item.status='error';item.text=e.message||String(e);}
  qRender();
  if(qAbort===true)break;
  qi++;
 }
 if(qi>=Q.length)stat2('queue finished ✓');qRun=false;qRender();
}
</script></body></html>"""

class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def _send(self, code, body, ctype="application/json", extra=None):
        data = body.encode() if isinstance(body, str) else body
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Access-Control-Allow-Origin", "*")
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)
    def do_GET(self):
        parts = self.path.split("?"); p = parts[0]; q = parts[1] if len(parts) > 1 else ""
        if p in ("/", "/asr"):
            return self._send(200, PAGE, "text/html; charset=utf-8")
        if p == "/health":
            return self._send(200, json.dumps({"status": "ok", "model": "openthai2.1-asr-edge", "threads": THREADS}))
        if p == "/scripts":
            return self._send(200, json.dumps(_list_recs(), ensure_ascii=False))
        if p.startswith("/scripts/"):
            rid = p.split("/", 2)[2]
            rec = _get_rec(rid)
            if not rec:
                return self._send(404, '{"error":"not found"}')
            return self._send(200, json.dumps(rec, ensure_ascii=False))
        if p.startswith("/export/"):
            rid = p.split("/", 2)[2]
            rec = _get_rec(rid)
            if not rec:
                return self._send(404, "not found")
            fmt = "srt" if "fmt=srt" in q else "txt"
            if fmt == "srt":
                body = _srt_for(rec).encode()
                ctype = "application/x-subrip"
            else:
                body = rec.get("text", "").encode()
                ctype = "text/plain; charset=utf-8"
            fname = (rec.get("name") or rid).replace('"', "")
            return self._send(200, body, ctype, {"Content-Disposition": f'attachment; filename="{fname}.{fmt}"'})
        if p == "/pages/list":
            return self._send(200, json.dumps(url_translate.list_pages(), ensure_ascii=False))
        m = re.fullmatch(r"/pages/([0-9a-f]+)/html", p)
        if m:
            html = url_translate.get_page(m.group(1))
            if not html:
                return self._send(404, "not found")
            return self._send(200, html, "text/html; charset=utf-8")
        m = re.fullmatch(r"/pages/([0-9a-f]+)/export", p)
        if m:
            jid = m.group(1)
            fmt = "srt" if "fmt=srt" in q else ("md" if "fmt=md" in q else ("pdf" if "fmt=pdf" in q else "txt"))
            try:
                if fmt == "pdf":
                    body, ct = _pages_pdf(jid), "application/pdf"
                elif fmt == "md":
                    body, ct = _pages_md(jid), "text/markdown; charset=utf-8"
                else:
                    body, ct = _pages_txt(jid), "text/plain; charset=utf-8"
            except Exception as e:
                return self._send(500, str(e)[:200])
            return self._send(200, body, ct, {"Content-Disposition": f'attachment; filename="{jid}.{fmt}"'})
        m = re.fullmatch(r"/pages/([0-9a-f]+)", p)
        if m:
            with url_translate._JOBS_LOCK:
                j = url_translate._JOBS.get(m.group(1))
            if not j:
                return self._send(404, '{"error":"no such job"}')
            return self._send(200, json.dumps(j, ensure_ascii=False))
        return self._send(404, "{}")
    def do_POST(self):
        p = self.path.split("?")[0]
        if p == "/translate-text":
            n = int(self.headers.get("Content-Length", 0))
            text = self.rfile.read(n).decode("utf-8", "replace").strip()
            if not text:
                return self._send(400, '{"error":"empty"}')
            try:
                th = url_translate.typhoon_th(text)
            except Exception as e:
                return self._send(502, json.dumps({"error": str(e)[:200]}))
            return self._send(200, json.dumps({"th": th}, ensure_ascii=False))
        if p == "/export-text":
            n = int(self.headers.get("Content-Length", 0))
            text = self.rfile.read(n).decode("utf-8", "replace")
            fmt = "pdf" if "fmt=pdf" in self.path else ("md" if "fmt=md" in self.path else "txt")
            if fmt == "md":
                body = ("# Translation\n\n" + text).encode()
                return self._send(200, body, "text/markdown; charset=utf-8",
                                  {"Content-Disposition": 'attachment; filename="translation.md"'})
            if fmt == "pdf":
                from fpdf import FPDF
                import url_translate as _u
                pdf = FPDF(); pdf.add_page()
                pdf.add_font("sarabun", "", _u.FONT)
                pdf.set_font("sarabun", size=12); pdf.set_auto_page_break(auto=True, margin=15)
                for para in text.split("\n"):
                    if para.strip():
                        pdf.multi_cell(0, 7, para.strip())
                return self._send(200, bytes(pdf.output()), "application/pdf",
                                  {"Content-Disposition": 'attachment; filename="translation.pdf"'})
            return self._send(200, text.encode(), "text/plain; charset=utf-8",
                              {"Content-Disposition": 'attachment; filename="translation.txt"'})
        if p == "/pages":
            n = int(self.headers.get("Content-Length", 0))
            try:
                b = json.loads(self.rfile.read(n).decode())
            except Exception:
                return self._send(400, '{"error":"bad json"}')
            url = (b.get("url") or "").strip()
            if not url.startswith(("http://", "https://")):
                return self._send(400, '{"error":"need http(s) url"}')
            url_translate.BOOST_WAIT["flag"] = bool(b.get("boost", False))
            jid = url_translate.submit_page(url, boost=bool(b.get("boost", False)))
            return self._send(200, json.dumps({"id": jid}))
        if p == "/ocr":
            n = int(self.headers.get("Content-Length", 0))
            data = self.rfile.read(n)
            if OCR is None:
                return self._send(503, '{"error":"ocr not loaded"}')
            try:
                x = decode_audio.__globals__["sf"]  # noqa - keep sf import alive
            except Exception:
                pass
            try:
                # image bytes -> temp file -> LineOCR
                with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as f:
                    f.write(data); src = f.name
                try:
                    t0 = time.time()
                    r = OCR.read(src)
                    wall = time.time() - t0
                    return self._send(200, json.dumps({"text": r.get("text", ""),
                        "lines": len(r.get("lines", [])), "wall": round(wall, 2)}, ensure_ascii=False))
                finally:
                    os.unlink(src)
            except Exception as e:
                return self._send(500, json.dumps({"error": str(e)[:200]}))
        if p == "/transcribe":
            n = int(self.headers.get("Content-Length", 0))
            data = self.rfile.read(n)
            try:
                diarize = "diarize=1" in self.path
                print("[asr-edge] /transcribe path=%r diarize=%s" % (self.path, diarize), flush=True)
                text, dur, wall, segs = transcribe_any(data, diarize=diarize)
                return self._send(200, json.dumps({"text": text, "seconds": round(dur, 2),
                    "wall": round(wall, 2), "rtf": round(dur / max(wall, .01), 0),
                    "segments": segs}, ensure_ascii=False))
            except Exception as e:
                return self._send(500, json.dumps({"error": str(e)[:200]}))
        if p == "/scripts":
            n = int(self.headers.get("Content-Length", 0))
            try:
                b = json.loads(self.rfile.read(n).decode())
            except Exception:
                return self._send(400, '{"error":"bad json"}')
            rec = _save_rec(b.get("name"), b.get("text", ""), b.get("seconds"), b.get("segments"))
            return self._send(200, json.dumps({"id": rec["id"]}, ensure_ascii=False))
        return self._send(404, "{}")
    def do_DELETE(self):
        p = self.path.split("?")[0]
        if p.startswith("/scripts/"):
            rid = p.split("/", 2)[2]
            fp = os.path.join(SCRIPTS_DIR, rid + ".json")
            if rid.replace("-", "").isalnum() and os.path.isfile(fp):
                os.unlink(fp)
                return self._send(200, '{"ok":true}')
            return self._send(404, '{"error":"not found"}')
        return self._send(404, "{}")

if __name__ == "__main__":
    ThreadingHTTPServer(("0.0.0.0", 1246), H).serve_forever()
