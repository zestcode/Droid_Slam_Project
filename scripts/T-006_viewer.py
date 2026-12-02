"""T-006: single-file interactive frame-graph viewer (graph_viewer.html, data embedded, no network).

Slider over all BA calls of the T-004 probe_r0 dump (gids fe / be1 / be2 / fill<b>); arc diagram per call
(x = fid; i<j above, i>j below; colour = age, red = new in this unit, grey = inactive edge used in the BA,
line width ~ weight_mean, blue band = BA window [t0, t1)); click a node to list its edges.
"""
import importlib.util
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("t006lib", HERE / "T-006_lib.py")
L = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(L)


def build_data(d):
    gids, phases, kfl, kfl_id = [], [], [], {}
    rows = []
    for k, r in enumerate(d.rows):
        if r["gid"] not in gids:
            gids.append(r["gid"])
        if r["phase"] not in phases:
            phases.append(r["phase"])
        key = tuple(r["kf"])
        if key not in kfl_id:
            kfl_id[key] = len(kfl)
            kfl.append(list(key))
        rows.append(dict(
            c=r["call"], ev=r["ev"], g=gids.index(r["gid"]), p=phases.index(r["phase"]), s=r["step"], it=r["iter"],
            t0=r["t0"], t1=r["t1"], k=kfl_id[key],
            e=[f for e in r["active"] for f in e],
            a=r["age"],
            w=[int(round(1000 * w)) for w in r["weight_mean"]],
            n="".join("1" if x else "0" for x in d.row_info[k]["new"]),
            x=[f for e in r["inactive_used"] for f in e],
        ))
    tags = {t: d.tag_row[t] for t in L.TAGS}
    starts = {}
    for k, r in enumerate(d.rows):
        g = "fill" if r["gid"].startswith("fill") else r["gid"]
        name = "init" if r["phase"] == "init" else ("frontend" if g == "fe" else g)
        starts.setdefault(name, k)
    fid_max = max(e["fid"] for e in d.events if e["type"] == "frame_in")
    age_max = max(max(r["age"]) if r["age"] else 0 for r in d.rows if r["gid"] == "fe")
    meta = dict(seq="V1_01_easy", source="results/T-004/probe_r0/probe (probe_spec v1, L1)", n_rows=len(rows),
                fid_max=max(fid_max, max(max(x) for x in kfl)), age_max=age_max,
                tag_steps=d.tag_steps)
    return dict(meta=meta, gids=gids, phases=phases, kfl=kfl, rows=rows, tags=tags, starts=starts)


HTML = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<title>T-006 frame-graph viewer (V1_01_easy, T-004 probe_r0)</title>
<style>
 body{font-family:Segoe UI,Arial,sans-serif;margin:8px;background:#fafafa;color:#222}
 #bar{display:flex;flex-wrap:wrap;gap:8px;align-items:center;margin-bottom:6px}
 #slider{flex:1;min-width:300px}
 #info{font-family:Consolas,monospace;font-size:13px;background:#fff;border:1px solid #ddd;padding:5px 8px;margin-bottom:6px;white-space:pre-wrap}
 #wrap{display:flex;gap:8px}
 #cv{background:#fff;border:1px solid #ccc;cursor:crosshair}
 #side{width:340px;min-width:340px;height:640px;overflow:auto;background:#fff;border:1px solid #ccc;padding:6px;font-size:12px}
 #side table{border-collapse:collapse;width:100%} #side td,#side th{border-bottom:1px solid #eee;padding:1px 4px;text-align:right}
 .lg{display:inline-block;width:22px;height:4px;vertical-align:middle;margin:0 3px 0 10px}
 button,select{font-size:13px} small{color:#666}
</style></head><body>
<div id="bar">
 <b>T-006 frame-graph viewer</b>
 <button id="prev" title="previous BA call (Left; Shift = 10)">&#9664;</button>
 <input type="range" id="slider" min="0" max="0" value="0" step="1">
 <button id="next" title="next BA call (Right; Shift = 10)">&#9654;</button>
 <button id="play">play</button>
 <select id="tag"></select>
 <label><input type="checkbox" id="fit" checked> fit view to this graph</label>
 <label><input type="checkbox" id="inac" checked> inactive edges</label>
</div>
<div id="info"></div>
<div style="font-size:12px;margin-bottom:4px">
 <span class="lg" style="background:#e31a1c"></span>new in this unit (same frontend step; whole build for init / be / fill)
 <span class="lg" style="background:linear-gradient(90deg,#440154,#31688e,#35b779,#fde725)"></span>age 0 .. <span id="amax"></span> (BA calls since added)
 <span class="lg" style="background:#8c8c8c"></span>inactive edge used in this BA
 <span class="lg" style="background:rgba(31,120,180,.25);height:10px"></span>BA window [t0, t1)
 &nbsp; line width ~ weight_mean; i&lt;j above, i&gt;j below; orange nodes = non-keyframes (filler)
 <br><small>Wheel = zoom, drag = pan, double-click = reset view, click a node = list its edges (selection follows the fid across calls).</small>
</div>
<div id="wrap"><canvas id="cv"></canvas><div id="side"><i>Click a node.</i></div></div>
<script type="application/json" id="data">__DATA__</script>
<script>
"use strict";
const D = JSON.parse(document.getElementById('data').textContent);
const cv = document.getElementById('cv'), ctx = cv.getContext('2d');
const slider = document.getElementById('slider'), info = document.getElementById('info'), side = document.getElementById('side');
const fitBox = document.getElementById('fit'), inacBox = document.getElementById('inac'), tagSel = document.getElementById('tag');
document.getElementById('amax').textContent = D.meta.age_max;
slider.max = D.rows.length - 1;
let cur = 0, sel = null, view = null, playing = null, W = 0, H = 0, X0 = 0, X1 = 1, nodePx = [];
const PAD = 30, OVH = 26;
const VIR = [[68,1,84],[72,40,120],[62,73,137],[49,104,142],[38,130,142],[31,158,137],[53,183,121],[110,206,88],[253,231,37]];
function vir(t){ t=Math.max(0,Math.min(1,t)); const s=t*(VIR.length-1), i=Math.min(Math.floor(s),VIR.length-2), f=s-i;
  const c=VIR[i].map((v,k)=>Math.round(v+(VIR[i+1][k]-v)*f)); return `rgb(${c[0]},${c[1]},${c[2]})`; }
function opt(v, t){ const o=document.createElement('option'); o.value=v; o.textContent=t; tagSel.appendChild(o); }
opt('', 'jump to ...');
for (const [t, k] of Object.entries(D.tags)) opt(k, `key moment ${t} (call ${D.rows[k].c})`);
for (const [t, k] of Object.entries(D.starts)) opt(k, `start of ${t} (call ${D.rows[k].c})`);
tagSel.onchange = () => { if (tagSel.value !== '') go(+tagSel.value); tagSel.value = ''; };
function edges(r){ const out=[]; for(let m=0;m<r.e.length/2;m++) out.push({i:r.e[2*m], j:r.e[2*m+1], a:r.a[m], w:r.w[m]/1000, n:r.n[m]==='1'}); return out; }
function inac(r){ const out=[]; for(let m=0;m<r.x.length/2;m++) out.push({i:r.x[2*m], j:r.x[2*m+1]}); return out; }
function win(r){ const kf=D.kfl[r.k]; const a=Math.min(Math.max(r.t0,0),kf.length-1), b=Math.min(Math.max(r.t1,1),kf.length); return [kf[a], kf[b-1]]; }
function resize(){ const dpr=window.devicePixelRatio||1; W=Math.max(500, window.innerWidth-380); H=640;
  cv.width=W*dpr; cv.height=H*dpr; cv.style.width=W+'px'; cv.style.height=H+'px'; ctx.setTransform(dpr,0,0,dpr,0,0); draw(); }
function sx(f){ return PAD + (f - X0) / (X1 - X0) * (W - 2*PAD); }
function fitRange(r){ const E=edges(r), I=inacBox.checked?inac(r):[]; const w=win(r); let lo=Math.min(w[0],w[1]), hi=Math.max(w[0],w[1]);
  for(const e of E.concat(I)){ lo=Math.min(lo,e.i,e.j); hi=Math.max(hi,e.i,e.j); }
  const span=Math.max(hi-lo,40); return [lo-0.05*span, hi+0.05*span]; }
function draw(){
  const r=D.rows[cur]; if(!r) return; const kf=D.kfl[r.k], g=D.gids[r.g], isFill=g.startsWith('fill');
  if (view) [X0,X1]=view; else if (fitBox.checked) [X0,X1]=fitRange(r); else [X0,X1]=[-30, D.meta.fid_max+30];
  ctx.clearRect(0,0,W,H);
  // overview strip: whole sequence
  const ox=f=>PAD+(f+30)/(D.meta.fid_max+60)*(W-2*PAD);
  ctx.fillStyle='#f0f0f0'; ctx.fillRect(PAD,4,W-2*PAD,OVH-8);
  ctx.strokeStyle='#555'; ctx.lineWidth=1; ctx.beginPath(); for(const f of kf){ ctx.moveTo(ox(f),6); ctx.lineTo(ox(f),OVH-6);} ctx.stroke();
  ctx.strokeStyle='#1f78b4'; ctx.lineWidth=1.5; ctx.strokeRect(ox(X0),3,Math.max(2,ox(X1)-ox(X0)),OVH-6);
  const y0=OVH+(H-OVH)/2, wn=win(r);
  ctx.fillStyle='rgba(31,120,180,0.13)'; ctx.fillRect(sx(wn[0]),OVH,Math.max(2,sx(wn[1])-sx(wn[0])),H-OVH);
  const E=edges(r), I=inacBox.checked?inac(r):[];
  let maxR=1; for(const e of E.concat(I)){ const a=sx(e.i), b=sx(e.j); if(Math.min(a,b)>-W && Math.max(a,b)<2*W) maxR=Math.max(maxR,Math.abs(b-a)/2); }
  const ys=Math.min(1,((H-OVH)/2-14)/maxR);
  const dense=E.length>400, hasSel=sel!==null && kf.includes(sel);
  function arc(e, col, lw, alpha){ const a=sx(e.i), b=sx(e.j); ctx.globalAlpha=alpha; ctx.strokeStyle=col; ctx.lineWidth=lw; ctx.beginPath();
    if(e.i===e.j){ ctx.arc(a, y0-7, 7, 0, 2*Math.PI); }
    else { const cx=(a+b)/2, rx=Math.abs(b-a)/2, ry=rx*ys; if(e.i<e.j) ctx.ellipse(cx,y0,rx,Math.max(ry,0.5),0,Math.PI,2*Math.PI); else ctx.ellipse(cx,y0,rx,Math.max(ry,0.5),0,0,Math.PI); }
    ctx.stroke(); }
  const touch=e=>hasSel && (e.i===sel || e.j===sel);
  const dim=hasSel?0.12:1;
  for(const e of I) arc(e,'#8c8c8c',0.8,(touch(e)?0.9:(dense?0.3:0.7))*(touch(e)?1:dim));
  const lw=w=>(dense?0.55:1)*(0.35+2.4*Math.min(Math.max(w,0)/0.8,1));
  for(const e of E) if(!e.n) arc(e,vir(e.a/D.meta.age_max),lw(e.w),(dense?0.35:0.9)*(touch(e)?1/(dense?0.35:0.9):dim));
  for(const e of E) if(e.n) arc(e,'#e31a1c',lw(e.w),(dense?0.35:0.9)*(touch(e)?1/(dense?0.35:0.9):dim));
  ctx.globalAlpha=1;
  // baseline, nodes, ticks
  ctx.strokeStyle='#000'; ctx.lineWidth=0.5; ctx.beginPath(); ctx.moveTo(PAD,y0); ctx.lineTo(W-PAD,y0); ctx.stroke();
  nodePx=[]; const nKF = isFill ? kf.length - (r.t1 - r.t0) : kf.length;
  const vis=kf.filter(f=>sx(f)>=PAD-2 && sx(f)<=W-PAD+2);
  kf.forEach((f,q)=>{ const x=sx(f); if(x<PAD-2||x>W-PAD+2) return; nodePx.push([x,f,q]);
    const inW=f>=Math.min(wn[0],wn[1]) && f<=Math.max(wn[0],wn[1]);
    ctx.fillStyle = (isFill && q>=nKF) ? '#ff7f0e' : (inW ? '#1f78b4' : '#000');
    ctx.beginPath(); ctx.arc(x,y0,(f===sel)?6:(vis.length>120?2:3.2),0,2*Math.PI); ctx.fill();
    if(f===sel){ ctx.strokeStyle='#e31a1c'; ctx.lineWidth=2; ctx.stroke(); } });
  ctx.fillStyle='#333'; ctx.font='10px Consolas,monospace'; ctx.textAlign='center';
  if (vis.length<=60) { for(const f of vis){ ctx.save(); ctx.translate(sx(f),H-4); ctx.rotate(-Math.PI/2); ctx.textAlign='left'; ctx.fillText(String(f),0,3); ctx.restore(); } }
  else { const st=Math.pow(10,Math.floor(Math.log10((X1-X0)/8))); const step=[1,2,5,10].map(m=>m*st).find(s=>(X1-X0)/s<=12)||st*10;
    for(let f=Math.ceil(X0/step)*step; f<=X1; f+=step) ctx.fillText(String(Math.round(f)), sx(f), H-4); }
  ctx.textAlign='left'; ctx.fillStyle='#777'; ctx.fillText('i<j', 4, OVH+12); ctx.fillText('i>j', 4, H-16);
  // info
  const nNew=E.filter(e=>e.n).length, maxAge=E.reduce((m,e)=>Math.max(m,e.a),0);
  const tagNames=Object.entries(D.tags).filter(([t,k])=>k===cur).map(([t])=>t);
  info.textContent=`row ${cur+1}/${D.rows.length}  call ${r.c}  ev ${r.ev}  gid ${g}  phase ${D.phases[r.p]}  step ${r.s}  iter ${r.it}`+
    (tagNames.length?`  [key moment: ${tagNames.join(', ')}]`:'')+
    `\nactive ${E.length} (new ${nNew}, max age ${maxAge})  inactive used ${r.x.length/2}  kf list ${kf.length}`+
    `  BA window [t0,t1)=[${r.t0},${r.t1}) = fid ${wn[0]}..${wn[1]}`+`  view fid ${Math.round(X0)}..${Math.round(X1)}`;
  slider.value=cur; showSide();
}
function showSide(){
  const r=D.rows[cur], kf=D.kfl[r.k];
  if(sel===null){ side.innerHTML='<i>Click a node to list its edges.</i>'; return; }
  const q=kf.indexOf(sel);
  if(q<0){ side.innerHTML=`<b>fid ${sel}</b> is not in this graph's kf list (call ${r.c}).`; return; }
  const E=edges(r).filter(e=>e.i===sel||e.j===sel), I=inac(r).filter(e=>e.i===sel||e.j===sel), wn=win(r);
  const isFill=D.gids[r.g].startsWith('fill'), nKF=isFill?kf.length-(r.t1-r.t0):kf.length;
  let h=`<b>fid ${sel}</b> &nbsp; buffer index ${q} ${isFill&&q>=nKF?'(non-keyframe, filler slot)':''}<br>`+
        `in BA window [t0,t1): ${(q>=r.t0&&q<r.t1)?'yes':'no'} &nbsp; call ${r.c}<br>`+
        `active edges touching it: ${E.length} (out ${E.filter(e=>e.i===sel).length}, in ${E.filter(e=>e.j===sel).length}); inactive used: ${I.length}`;
  h+='<table><tr><th>dir</th><th>other fid</th><th>span</th><th>age</th><th>weight</th><th>new</th></tr>';
  const pos=new Map(kf.map((f,k)=>[f,k]));
  E.sort((a,b)=>(a.i===sel?a.j:a.i)-(b.i===sel?b.j:b.i));
  for(const e of E){ const o=e.i===sel?e.j:e.i; h+=`<tr><td>${e.i===sel?'out &rarr;':'in &larr;'}</td><td>${o}</td><td>${Math.abs(pos.get(e.i)-pos.get(e.j))}</td><td>${e.a}</td><td>${e.w.toFixed(3)}</td><td>${e.n?'yes':''}</td></tr>`; }
  for(const e of I){ const o=e.i===sel?e.j:e.i; h+=`<tr style="color:#888"><td>${e.i===sel?'out':'in'} (inact.)</td><td>${o}</td><td>${Math.abs(pos.get(e.i)-pos.get(e.j))}</td><td></td><td></td><td></td></tr>`; }
  side.innerHTML=h+'</table>';
}
function go(k){ cur=Math.max(0,Math.min(D.rows.length-1,k)); draw(); }
slider.oninput=()=>go(+slider.value);
document.getElementById('prev').onclick=e=>go(cur-(e.shiftKey?10:1));
document.getElementById('next').onclick=e=>go(cur+(e.shiftKey?10:1));
document.getElementById('play').onclick=function(){ if(playing){ clearInterval(playing); playing=null; this.textContent='play'; }
  else { playing=setInterval(()=>{ if(cur>=D.rows.length-1){ clearInterval(playing); playing=null; return;} go(cur+1); }, 60); this.textContent='stop'; } };
fitBox.onchange=()=>{ view=null; draw(); }; inacBox.onchange=draw;
document.addEventListener('keydown',e=>{ if(e.target.tagName==='SELECT') return; if(e.key==='ArrowLeft'){ go(cur-(e.shiftKey?10:1)); e.preventDefault(); }
  if(e.key==='ArrowRight'){ go(cur+(e.shiftKey?10:1)); e.preventDefault(); } });
cv.addEventListener('wheel',e=>{ e.preventDefault(); const rect=cv.getBoundingClientRect(); const mx=e.clientX-rect.left;
  const f=X0+(mx-PAD)/(W-2*PAD)*(X1-X0); const z=e.deltaY>0?1.25:0.8; view=[f-(f-X0)*z, f+(X1-f)*z]; draw(); },{passive:false});
let drag=null, moved=false;
cv.addEventListener('mousedown',e=>{ drag=[e.clientX,X0,X1]; moved=false; });
window.addEventListener('mouseup',()=>{ drag=null; });
cv.addEventListener('mousemove',e=>{ if(!drag) return; const dx=e.clientX-drag[0]; if(Math.abs(dx)>3) moved=true; if(!moved) return;
  const df=dx/(W-2*PAD)*(drag[2]-drag[1]); view=[drag[1]-df, drag[2]-df]; draw(); });
cv.addEventListener('dblclick',()=>{ view=null; draw(); });
cv.addEventListener('click',e=>{ if(moved) return; const rect=cv.getBoundingClientRect(); const mx=e.clientX-rect.left, my=e.clientY-rect.top;
  const y0=OVH+(H-OVH)/2; let best=null, bd=9;
  if(Math.abs(my-y0)<40){ for(const [x,f] of nodePx){ const dd=Math.abs(x-mx); if(dd<bd){ bd=dd; best=f; } } }
  sel=best; draw(); });
window.addEventListener('resize',resize);
function fromHash(){ // deep link: #tag=be1 | #call=959 | #row=10, optional &fid=1500 (selected node)
  const h=new URLSearchParams(location.hash.slice(1)); let k=(D.tags.fe50!==undefined)?D.tags.fe50:0;
  if(h.has('row')) k=+h.get('row');
  if(h.has('call')){ const c=+h.get('call'); const q=D.rows.findIndex(r=>r.c===c); if(q>=0) k=q; }
  if(h.has('tag') && D.tags[h.get('tag')]!==undefined) k=D.tags[h.get('tag')];
  if(h.has('fid')) sel=+h.get('fid');
  go(k); }
window.addEventListener('hashchange',fromHash);
resize(); fromHash();
</script></body></html>
"""


def main():
    d = L.Dump()
    data = build_data(d)
    js = json.dumps(data, separators=(",", ":")).replace("</", "<\\/")
    html = HTML.replace("__DATA__", js)
    out = L.FIG / "graph_viewer.html"
    L.FIG.mkdir(parents=True, exist_ok=True)
    out.write_text(html, encoding="utf-8")
    mb = out.stat().st_size / 2 ** 20
    print(f"wrote {out} {mb:.2f} MB, rows {len(data['rows'])}, unique kf lists {len(data['kfl'])}")
    return 0 if mb < 20 else 1


if __name__ == "__main__":
    sys.exit(main())
