"""Animated scenes for the video, rendered frame by frame (smooth, deterministic, no screen recording).

Each scene is an HTML page whose ``render(t)`` function places every element as a pure function of time ``t``
(seconds). ``render_scene`` steps t at 30 fps, screenshots each frame with headless Chromium and pipes the frames
into ffmpeg. Because positions are computed in floating point by the browser, motion is sub-pixel smooth (ffmpeg's
zoompan filter, used before, rounds to whole pixels and shakes).

Declarative animation attributes, handled by the shared engine:
  data-in="t" [data-dur] [data-out] [data-fx=up|left|right|scale|fade]   element appears at t (and leaves at out)
  data-kf='[[t, x, y, scale], ...]'                                     camera move (translate + scale) on an element
  data-count='[t0, t1, from, to, decimals]'                             number counting up
  data-grow='[t0, t1, percent]'                                         bar width growing to percent
  data-growh='[t0, t1, percent]'                                        bar height growing to percent
Scene-specific motion goes in ``window.custom = t => {...}``.
"""

from __future__ import annotations

import base64
import json
import mimetypes
import subprocess
from pathlib import Path

W, H, FPS = 1920, 1080, 30
VIDEO = Path("video")

CSS = """
:root{--bg:#0e1726;--card:#16233a;--card2:#1c2c47;--ink:#e8eef7;--muted:#93a4bd;--blue:#5b9bff;--green:#34c47c;
--red:#ff6b6b;--grey:#9aa6b2;--amber:#f5b942;--violet:#b48cff}
*{box-sizing:border-box}
html,body{margin:0;width:1920px;height:1080px;overflow:hidden;background:var(--bg);color:var(--ink);
font-family:'Segoe UI',system-ui,sans-serif}
.stage{position:absolute;inset:0;padding:70px 110px}
h1{font-size:64px;margin:0 0 18px;line-height:1.1;font-weight:700}
h2{font-size:52px;margin:0 0 30px;color:var(--blue);font-weight:700}
.kicker{font-size:26px;letter-spacing:.12em;text-transform:uppercase;color:var(--muted);margin-bottom:14px}
.muted{color:var(--muted)} .pos{color:var(--green)} .neg{color:var(--red)} .neu{color:var(--grey)}
.card{background:var(--card);border-radius:22px;padding:30px 36px}
.big{font-size:120px;font-weight:800;line-height:1}
.pill{display:inline-block;padding:8px 20px;border-radius:999px;background:var(--card2);font-size:26px;margin:0 10px 10px 0}
.tag{display:inline-block;padding:4px 14px;border-radius:10px;font-weight:700;color:#fff}
.tag.pos{background:var(--green)} .tag.neg{background:var(--red)} .tag.neu{background:#6b7686}
.foot{position:absolute;left:110px;right:110px;bottom:40px;display:flex;justify-content:space-between;
font-size:22px;color:var(--muted)}
.row{display:flex;gap:40px;align-items:flex-start}
.col{flex:1}
.mono{font-family:Consolas,'Cascadia Code',monospace}
.take{position:absolute;left:110px;right:110px;bottom:100px;background:#1f3357;border-radius:16px;padding:22px 30px;
font-size:32px;font-weight:600;color:#dbe8ff}
.bar{height:44px;border-radius:8px;width:0}
.lbl{font-size:26px;color:var(--muted)}
.shot{position:absolute;border-radius:14px;box-shadow:0 30px 80px rgba(0,0,0,.55);transform-origin:0 0}
.frame{position:absolute;overflow:hidden;border-radius:18px;box-shadow:0 30px 80px rgba(0,0,0,.55)}
.hl{position:absolute;border:5px solid var(--amber);border-radius:12px;box-shadow:0 0 0 9999px rgba(10,15,25,.45)}
.strike{position:relative}
.strike:after{content:'';position:absolute;left:-4px;right:-4px;top:52%;height:4px;background:var(--red);
transform-origin:0 50%;transform:scaleX(var(--s,0))}
"""

ENGINE = """
const E=x=>x<=0?0:x>=1?1:(x<.5?4*x*x*x:1-Math.pow(-2*x+2,3)/2);
const seg=(t,a,b)=>E((t-a)/Math.max(1e-6,b-a));
window.render=function(t){
 const st=document.querySelector('.stage');if(st&&window.DUR){const u=t/window.DUR;st.style.transformOrigin='50% 45%';
  st.style.transform=`scale(${1+0.03*u}) translateY(${-6*u}px)`;}
 document.querySelectorAll('[data-in]').forEach(el=>{
  const a=+el.dataset.in,d=+(el.dataset.dur||.7),o=el.dataset.out?+el.dataset.out:1e9;
  const p=seg(t,a,a+d),q=1-seg(t,o,o+.5),v=Math.min(p,q),fx=el.dataset.fx||'up',k=(1-p)*40;
  el.style.opacity=v;
  el.style.transform=fx=='up'?`translateY(${k}px)`:fx=='left'?`translateX(${-k}px)`:fx=='right'?`translateX(${k}px)`
   :fx=='scale'?`scale(${.85+.15*p})`:'none';});
 document.querySelectorAll('[data-kf]').forEach(el=>{
  const k=JSON.parse(el.dataset.kf);let i=0;while(i<k.length-1&&t>k[i+1][0])i++;
  const A=k[i],B=k[Math.min(i+1,k.length-1)],u=B[0]==A[0]?1:seg(t,A[0],B[0]);
  const L=j=>A[j]+(B[j]-A[j])*u;el.style.transform=`translate(${L(1)}px,${L(2)}px) scale(${L(3)})`;});
 document.querySelectorAll('[data-count]').forEach(el=>{const[a,b,f,to,dec]=JSON.parse(el.dataset.count);
  el.textContent=(f+(to-f)*seg(t,a,b)).toFixed(dec);});
 document.querySelectorAll('[data-grow]').forEach(el=>{const[a,b,w]=JSON.parse(el.dataset.grow);
  el.style.width=(w*seg(t,a,b))+'%';});
 document.querySelectorAll('[data-growh]').forEach(el=>{const[a,b,h]=JSON.parse(el.dataset.growh);
  el.style.height=(h*seg(t,a,b))+'%';});
 document.querySelectorAll('[data-strike]').forEach(el=>el.style.setProperty('--s',seg(t,+el.dataset.strike,+el.dataset.strike+.6)));
 if(window.custom)window.custom(t);};
"""


def data_uri(path: Path) -> str:
    """Embed a local image so the scene page needs no file access."""
    mime = mimetypes.guess_type(str(path))[0] or "image/png"
    return f"data:{mime};base64,{base64.b64encode(path.read_bytes()).decode()}"


def page(body: str, js: str = "", foot: str = "") -> str:
    """A complete scene page."""
    f = f'<div class="foot"><span>{foot}</span><span>Gronier · Saty · ABSA SemEval-2014</span></div>' if foot else ""
    return (f"<!doctype html><html><head><meta charset='utf-8'><style>{CSS}</style></head><body>"
            f"<div class='stage'>{body}</div>{f}<script>{ENGINE}{js};render(0)</script></body></html>")


# ----------------------------------------------------------------------------------------------- generic scenes
def image_pan(img: str, seconds: float, kf: list, title: str = "", caption: str = "", boxes: list | None = None,
              foot: str = "", width: int = 1700) -> str:
    """A screenshot or image with a smooth camera move, optional highlight boxes [t_in, t_out, x, y, w, h] and caption.

    ``kf`` is [[t, x, y, scale], ...] applied to the image (x, y in px, scale 1 = ``width`` px wide).
    """
    src = data_uri(VIDEO / img)
    boxes = boxes or []
    # boxes are in image pixels (at ``width``) and live inside the moving layer, so they stay on their target
    hl = "".join(f'<div data-in="{b[0]}" data-out="{b[1]}" data-fx="fade" style="position:absolute;left:{b[2]}px;top:{b[3]}px;'
                 f'width:{b[4]}px;height:{b[5]}px;border:5px solid var(--amber);border-radius:10px;'
                 f'box-shadow:0 0 0 4000px rgba(8,12,20,.45)"></div>' for b in boxes)
    head = f'<h2 data-in="0.1">{title}</h2>' if title else ""
    top = 190 if title else 70
    cap = f'<div class="take" data-in="{seconds * 0.35:.1f}">{caption}</div>' if caption else ""
    return page(f"""{head}<div class="frame" style="left:110px;top:{top}px;width:1700px;height:{1000 - top - (150 if caption else 60)}px">
      <div class="shot" style="width:{width}px;left:0;top:0" data-kf='{json.dumps(kf)}'><img src="{src}" style="width:{width}px;display:block">{hl}</div></div>{cap}""",
                foot=foot)


def still(img: str) -> str:
    """A full-frame image (code card, figure) on the scene background; the global drift gives the motion."""
    src = data_uri(VIDEO / img)
    if img.startswith("figures/"):  # report figures: light background, so they sit on a large white card
        return page(f'<div data-in="0" data-dur="0.6" data-fx="fade" style="position:absolute;left:50%;top:50%;translate:-50% -50%;'
                    f'background:#fff;border-radius:18px;padding:30px"><img src="{src}" style="display:block;width:1640px;'
                    f'max-height:900px;object-fit:contain"></div>')
    return page(f'<img src="{src}" data-in="0" data-dur="0.6" data-fx="fade" style="position:absolute;left:50%;top:50%;'
                f'max-width:1820px;max-height:1000px;transform-origin:center;translate:-50% -50%;border-radius:12px">')


def gh_results() -> str:
    """The results table, as it is in the repository."""
    return image_pan("screens/github_results.jpg", 14, [[0, -280, -80, 1.0], [12, -370, -284, 1.3]],
                     title="The same numbers, in the repository", foot="results/tables_roberta-base.md",
                     boxes=[[5, 99, 310, 424, 1260, 52]], width=1900)


def gh_tuning() -> str:
    """The tuning grid, as it is in the repository."""
    return image_pan("screens/github_tuning.jpg", 13, [[0, -200, -60, 1.0], [11, 78, -123, 1.35]],
                     title="Every grid point is published", foot="results/tuning_roberta-base.md",
                     boxes=[[5, 99, 310, 290, 525, 48]], width=1900)


# ----------------------------------------------------------------------------------------------- bespoke scenes
def s_intro() -> str:
    return page("""
<div style="position:absolute;left:110px;top:250px;width:1700px">
 <div class="kicker" data-in="0.2">NLP final project · option 7 · SemEval-2014 Task 4</div>
 <h1 style="font-size:96px" data-in="0.5">Aspect-Based<br>Sentiment Analysis</h1>
 <div style="font-size:40px" class="muted" data-in="1.2">What does each review say about <i>each</i> feature?</div>
 <div style="margin-top:60px;font-size:34px" data-in="2.0">Pollux Gronier · Saty</div>
 <div style="margin-top:30px" data-in="2.6"><span class="pill">BIO tagger</span><span class="pill">pair classifier</span>
  <span class="pill">joint model</span><span class="pill">ELECTRA-small · RoBERTa-base</span><span class="pill">error analysis</span></div>
</div>
<div id="glow" style="position:absolute;width:900px;height:900px;border-radius:50%;right:-200px;top:-150px;
 background:radial-gradient(circle,rgba(91,155,255,.25),transparent 65%)"></div>""",
                js="window.custom=t=>{document.getElementById('glow').style.transform=`translate(${-40*Math.sin(t/3)}px,${30*Math.cos(t/4)}px)`}")


def s_hard_cases() -> str:
    cards = [("43%", "of laptop test aspects never appear in training", "a word list cannot work"),
             ("not", "<i>“Did not enjoy Windows 8”</i>", "negation flips the opinion"),
             ("2+", "<i>“great battery, dim screen”</i>", "several opinions in one sentence"),
             ("→ service", "<i>“we waited an hour”</i>", "an implicit aspect, never named")]
    html = "".join(f'<div class="card" data-in="{0.8 + i * 1.6}" style="flex:1;min-height:420px;padding:40px"><div class="big" style="font-size:88px;color:var(--amber)">{b}</div>'
                   f'<div style="font-size:36px;margin:28px 0 14px">{m}</div><div class="muted" style="font-size:30px">{s}</div></div>'
                   for i, (b, m, s) in enumerate(cards))
    return page(f'<h2 data-in="0.1">What makes it hard</h2><div class="row" style="margin-top:120px">{html}</div>'
                '<div class="take" data-in="8">And a single score per review would hide all of it.</div>',
                foot="1 · Problem")


def s_data() -> str:
    return page("""
<h2 data-in="0.1">Data: SemEval-2014 Task 4</h2>
<div class="row">
 <div class="col">
  <div class="card" data-in="0.6"><div class="lbl">training sentences per domain</div>
   <div class="big">~<span data-count='[0.6,2.4,0,3000,0]'>0</span></div></div>
  <div class="card" style="margin-top:30px" data-in="3"><div class="lbl">split</div>
   <div style="display:flex;height:60px;margin-top:16px;border-radius:10px;overflow:hidden">
    <div style="background:var(--blue);width:0" data-grow='[3.3,4.6,81]'></div>
    <div style="background:var(--amber);width:0" data-grow='[4.6,5.4,9]'></div>
    <div style="background:#5b6b80;width:0" data-grow='[5.4,6.2,10]'></div></div>
   <div style="font-size:26px;margin-top:14px"><span style="color:var(--blue)">■ train</span> &nbsp;
    <span style="color:var(--amber)">■ dev: every choice</span> &nbsp; <span class="muted">■ test: read once per run</span></div></div>
  <div class="card" style="margin-top:30px" data-in="7"><div style="font-size:30px">✔ every annotated offset checked against the text</div></div>
 </div>
 <div class="col">
  <div class="card" data-in="9"><div class="lbl">test aspects that are positive</div>
   <div style="background:#263a5c;border-radius:10px;margin-top:14px"><div class="bar" style="background:var(--green)" data-grow='[9.4,11,65]'></div></div>
   <div style="font-size:28px;margin-top:10px">53% laptops · 65% restaurants</div></div>
  <div class="card" style="margin-top:30px" data-in="12"><div class="lbl">a model that always answers “positive”</div>
   <div class="row" style="margin-top:14px;gap:60px">
    <div><div class="big" style="font-size:96px;color:var(--green)"><span data-count='[12.3,14,0,65,0]'>0</span>%</div><div class="lbl">accuracy</div></div>
    <div data-in="14.5"><div class="big" style="font-size:96px;color:var(--red)"><span data-count='[14.6,16.2,0,26,0]'>0</span></div><div class="lbl">macro-F1</div></div>
   </div></div>
 </div>
</div>
<div class="take" data-in="17">Macro-F1 weighs the three classes equally: you cannot win it by ignoring negative and neutral.</div>""",
                foot="2 · Data and metric")


def s_plan() -> str:
    def col(t, title, items, color):
        lis = "".join(f'<div style="font-size:28px;margin:12px 0" data-in="{t + 0.5 + i * 0.5}">{x}</div>' for i, x in enumerate(items))
        return f'<div class="card col" data-in="{t}" style="border-top:6px solid {color}"><div style="font-size:34px;font-weight:700;margin-bottom:10px">{title}</div>{lis}</div>'
    return page(f"""
<h2 data-in="0.1">Simple first, complexity only if it pays</h2>
<div class="row">
 {col(0.8, "1 · Baselines", ["lexicon of training terms", "token logistic regression", "VADER, TF-IDF + LR", "prompted LLM, no training"], "var(--grey)")}
 <div style="font-size:60px;margin-top:120px" data-in="4.5">→</div>
 {col(5, "2 · Fine-tuned encoders", ["BIO tagger (+ CRF)", "(sentence ‖ aspect) classifier", "implicit categories", "ELECTRA-small & RoBERTa-base"], "var(--blue)")}
 <div style="font-size:60px;margin-top:120px" data-in="9">→</div>
 {col(9.5, "3 · Joint model", ["one encoder", "two heads: aspects + polarity", "one pass for the whole task"], "var(--green)")}
</div>
<div class="card" style="margin-top:40px" data-in="14"><span class="muted" style="font-size:28px">Considered, not chosen: </span>
 <span class="strike" data-strike="15" style="font-size:28px;margin-right:30px">LSTM / graph networks from scratch</span>
 <span class="strike" data-strike="16" style="font-size:28px;margin-right:30px">commercial LLM API</span>
 <span class="strike" data-strike="17" style="font-size:28px">span enumeration</span>
 <div class="muted" style="font-size:24px;margin-top:10px" data-in="18">3,000 sentences are too few to learn English from scratch · the brief forbids API-only work · BIO is simpler for 1–3 word terms</div>
</div>""", foot="3 · Approach")


def s_bio() -> str:
    words = [("The", "O"), ("touchpad", "B"), ("is", "O"), ("great", "O"), ("but", "O"), ("battery", "B"), ("life", "I"), ("is", "O"), ("short", "O")]
    w = "".join(f'<div style="text-align:center"><div class="card" style="padding:14px 22px;font-size:40px" data-in="{0.4 + i * 0.15}">{x}</div>'
                f'<div id="sub{i}" style="margin-top:20px;font-size:26px;height:44px" class="mono muted"></div>'
                f'<div style="margin-top:16px;font-size:44px;font-weight:800;color:{"var(--blue)" if tg == "B" else "var(--violet)" if tg == "I" else "#5b6b80"}" data-in="{6 + i * 0.35}" data-fx="scale">{tg}</div></div>'
                for i, (x, tg) in enumerate(words))
    js = """window.custom=t=>{const s=document.getElementById('sub1');s.innerHTML=t>3?'<span style="color:#f5b942">touch | pad</span>':'';
      s.style.opacity=Math.min(1,Math.max(0,(t-3)/.6));const o=document.getElementById('off');o.style.opacity=Math.min(1,Math.max(0,(t-4)/.6));
      const a=document.getElementById('asp');a.style.opacity=Math.min(1,Math.max(0,(t-10)/.8));}"""
    return page(f"""
<h2 data-in="0.1">Finding aspects: one tag per word piece</h2>
<div style="display:flex;gap:22px;margin-top:40px">{w}</div>
<div id="off" class="card mono" style="margin-top:30px;font-size:26px;opacity:0">tokenizer offsets: <span style="color:var(--amber)">touch → chars 4–9 · pad → chars 9–12</span> → both inside the gold span “touchpad” → B, I</div>
<div id="asp" style="margin-top:30px;font-size:40px;opacity:0">The <span class="tag" style="background:var(--blue)">touchpad</span> is great but
 <span class="tag" style="background:var(--blue)">battery life</span> is short</div>
<div class="take" data-in="13">B = begins an aspect · I = inside · O = outside. Offsets make labels exact; spans are snapped to whole words.</div>""",
                js=js, foot="3 · Extraction")


def s_joint() -> str:
    js = """window.custom=t=>{const c=document.getElementById('dots');let h='';for(let k=0;k<6;k++){const p=((t*.45+k/6)%1);
      const show=t>3;h+=`<div style="position:absolute;left:${300+p*700}px;top:${298+(p>.86?(k%2?-1:1)*(p-.86)*900:0)}px;width:14px;height:14px;border-radius:50%;
      background:#5b9bff;opacity:${show?1-Math.abs(p-.5)*1.2:0}"></div>`;}c.innerHTML=h;
      const g=document.getElementById('gold'),pr=document.getElementById('pred');const train=(Math.floor(Math.max(0,t-12)/4)%2)==0;
      g.style.opacity=t>12?(train?1:.25):0;pr.style.opacity=t>12?(train?.25:1):0;}"""
    def box(x, y, w, h, txt, t, col="var(--card)"):
        return (f'<div class="card" data-in="{t}" style="position:absolute;left:{x}px;top:{y}px;width:{w}px;height:{h}px;'
                                                             f'background:{col};display:flex;align-items:center;justify-content:center;text-align:center;font-size:30px"><div>{txt}</div></div>')
    return page(f"""
<h2 data-in="0.1">The joint model: one encoder, two heads</h2>
<div style="position:absolute;left:110px;top:200px;width:1700px;height:640px">
 {box(0, 240, 300, 130, "review text", 0.6)}
 {box(380, 120, 520, 370, "shared encoder<br><span class='muted' style='font-size:24px'>ELECTRA-small / RoBERTa-base</span>", 1.4, "var(--card2)")}
 {box(1000, 40, 620, 170, "<b>tagging head</b><br><span class='muted' style='font-size:24px'>B / I / O per word piece → aspect spans</span>", 4)}
 {box(1000, 390, 620, 170, "<b>polarity head</b><br><span class='muted' style='font-size:24px'>mean of the span's vectors → MLP → pos / neg / neu</span>", 6)}
 <svg style="position:absolute;left:0;top:0" width="1700" height="640" data-in="3" data-fx="fade">
  <path d="M300 305 L380 305" stroke="#3a4b66" stroke-width="4"/><path d="M900 250 L1000 125" stroke="#3a4b66" stroke-width="4"/>
  <path d="M900 360 L1000 475" stroke="#3a4b66" stroke-width="4"/></svg>
 <div id="dots"></div>
 <div class="mono" style="position:absolute;left:380px;top:540px;font-size:34px" data-in="8.5">L = λ · L<sub>tag</sub> + (1 − λ) · L<sub>pol</sub></div>
</div>
<div style="position:absolute;left:110px;top:800px;font-size:30px">
 <div id="gold" style="opacity:0">training → polarity head reads the <b class="pos">gold</b> spans (teacher forcing)</div>
 <div id="pred" style="opacity:0;margin-top:8px">test → it reads the spans the tagging head <b style="color:var(--blue)">predicted</b></div>
</div>
<div class="take" data-in="20">One pass through the network solves the whole task, instead of two models in a chain.</div>""",
                js=js, foot="3 · Joint model")


def s_training() -> str:
    pts = [(0, 0.0), (0.1, 1.0), (1, 0.0)]
    js = f"""const P={json.dumps(pts)};window.custom=t=>{{const u=Math.min(1,Math.max(0,(t-4)/4));let d='';
      for(let i=0;i<=100*u;i++){{const x=i/100;const y=x<.1?x/.1:1-(x-.1)/.9;d+=(i?'L':'M')+(40+x*620)+' '+(220-y*170)+' ';}}
      document.getElementById('lr').setAttribute('d',d);
      const v=Math.min(1,Math.max(0,(t-10)/4));const dev=[.72,.77,.76,.79,.80];let e='';
      for(let i=0;i<5&&i<=v*4;i++)e+=(i?'L':'M')+(60+i*150)+' '+(230-(dev[i]-.7)*1500)+' ';
      document.getElementById('dev').setAttribute('d',e);document.getElementById('best').style.opacity=t>14.5?1:0;}}"""
    return page("""
<h2 data-in="0.1">Training: one loop, every task, choices made on dev</h2>
<div class="row">
 <div class="col">
  <div class="card mono" data-in="0.6" style="font-size:26px;line-height:1.6">
   <div class="muted"># configs/config.yaml</div>task: atsc<br>model_name: roberta-base<br>lr: 2.0e-5 <span class="muted"># encoder</span><br>
   head_lr: 2.0e-4 <span class="muted"># new heads, ×10</span><br>warmup_ratio: 0.1<br><span id="ab" style="background:rgba(245,185,66,.25)" data-in="16">input_mode: sentence <span class="muted"># ← an ablation = one line</span></span></div>
  <div class="card" data-in="18" style="margin-top:30px;font-size:28px">Our own short training loop instead of the Hugging Face Trainer:
   <span class="muted">two learning rates, a joint loss, the same code for 4 tasks.</span></div>
 </div>
 <div class="col">
  <div class="card" data-in="3.5"><div class="lbl">learning rate: warm-up, then linear decay</div>
   <svg width="700" height="240"><path id="lr" fill="none" stroke="#5b9bff" stroke-width="5"/></svg></div>
  <div class="card" data-in="9.5" style="margin-top:30px"><div class="lbl">dev score per epoch → keep the best epoch</div>
   <svg width="700" height="250"><path id="dev" fill="none" stroke="#34c47c" stroke-width="5"/>
    <circle id="best" cx="660" cy="80" r="14" fill="#f5b942" style="opacity:0"/></svg></div>
 </div>
</div>""", js=js, foot="4 · Training")


def s_bootstrap() -> str:
    js = """let seed=7;const R=()=>{seed=(seed*16807)%2147483647;return seed/2147483647};
    const N=48;const sent=[...Array(N)].map(()=>R()<.76);const hist=new Array(24).fill(0);const draws=[];
    for(let k=0;k<160;k++){let c=0;for(let i=0;i<N;i++)if(sent[Math.floor(R()*N)])c++;draws.push(c/N);}
    window.custom=t=>{const g=document.getElementById('grid');let h='';const k=Math.floor(Math.max(0,t-3)*8);
     const pick=new Set();if(t>3&&t<14){let s2=k*977+13;for(let i=0;i<N;i++){s2=(s2*16807)%2147483647;pick.add(s2%N);}}
     for(let i=0;i<N;i++)h+=`<div style="width:46px;height:46px;border-radius:10px;background:${sent[i]?'#34c47c':'#ff6b6b'};
      opacity:${pick.size&&!pick.has(i)?.18:1};transform:scale(${pick.has(i)?1.08:1})"></div>`;g.innerHTML=h;
     const n=Math.min(160,Math.floor(Math.max(0,t-3)*14));hist.fill(0);for(let i=0;i<n;i++){hist[Math.min(23,Math.max(0,Math.floor((draws[i]-.5)*48)))]++;}
     let b='';const m=Math.max(1,...hist);hist.forEach((v,i)=>b+=`<div style="flex:1;margin:0 2px;background:#5b9bff;border-radius:4px 4px 0 0;height:${v/m*100}%"></div>`);
     document.getElementById('hist').innerHTML=b;document.getElementById('n').textContent=n;
     const ci=document.getElementById('ci');ci.style.opacity=t>15?1:0;}"""
    return page("""
<h2 data-in="0.1">Is a gain real? Bootstrap over sentences</h2>
<div class="row">
 <div class="col"><div class="lbl" data-in="0.5">48 test sentences (green = correct), resampled with replacement</div>
  <div id="grid" style="display:grid;grid-template-columns:repeat(8,46px);gap:14px;margin-top:20px"></div></div>
 <div class="col"><div class="lbl" data-in="3">score of each resample · <span id="n">0</span> / 1,000</div>
  <div id="hist" style="display:flex;align-items:flex-end;height:360px;margin-top:20px;border-bottom:2px solid #3a4b66"></div>
  <div id="ci" style="opacity:0;margin-top:20px;font-size:30px">middle 95% of resamples = <b style="color:var(--amber)">confidence interval</b></div></div>
</div>
<div class="card" data-in="18" style="margin-top:30px;font-size:28px">Whole sentences, not single aspects: two aspects of one sentence share context.
 <span class="muted">Paired test: both systems on the same resamples, p = share where the better one loses.</span></div>""",
                js=js, foot="4 · Statistics")


def bars(rows: list, t0: float, unit: str = "", maxv: float = 100) -> str:
    """Horizontal bar rows: (label, value, color)."""
    out = ""
    for i, (lab, v, colr) in enumerate(rows):
        t = t0 + i * 0.6
        out += (f'<div style="display:flex;align-items:center;gap:20px;margin:12px 0" data-in="{t}">'
                f'<div style="width:330px;font-size:27px">{lab}</div><div style="flex:1;min-width:300px;background:#1c2c47;border-radius:8px">'
                f'<div class="bar" style="background:{colr}" data-grow=\'[{t + .2},{t + 1.6},{v / maxv * 100:.1f}]\'></div></div>'
                f'<div style="width:120px;font-size:32px;font-weight:700;text-align:right"><span data-count=\'[{t + .2},{t + 1.6},0,{v},1]\'>0</span>{unit}</div></div>')
    return out


def s_results() -> str:
    grey, light, blue = "#6b7686", "#86acd9", "#5b9bff"
    return page(f"""
<h2 data-in="0.1">Results on the test sets (laptops)</h2>
<div class="row" style="gap:70px">
 <div class="col"><div class="lbl" data-in="0.4">find the aspects · span F1</div>{bars([("best baseline", 57.8, grey), ("ELECTRA-small, CPU", 82.9, light), ("RoBERTa-base, GPU", 84.2, blue), ("RoBERTa tuned on dev", 87.1, "var(--green)")], 0.6)}
  <div class="lbl" style="margin-top:30px" data-in="4">opinion on each aspect · macro-F1</div>{bars([("best baseline", 60.4, grey), ("ELECTRA-small", 70.9, light), ("RoBERTa-base", 76.3, blue)], 4.2)}</div>
 <div class="col"><div class="lbl" data-in="7">both at once · end-to-end F1</div>{bars([("pipeline baseline", 40.8, grey), ("ELECTRA-small joint", 61.8, light), ("RoBERTa-base joint", 65.5, blue), ("RoBERTa joint tuned", 68.6, "var(--green)")], 7.2)}
  <div class="card" data-in="11" style="margin-top:36px;font-size:28px">Restaurants: 73.2 → <b>90.8</b> extraction · 64.4 → <b>81.1</b> opinion · 57.2 → <b>76.6</b> end to end</div></div>
</div>
<div class="take" data-in="14">Every fine-tuned gain: p &lt; 0.001. The small CPU model keeps 93–98% of RoBERTa's score: it runs the demo.</div>""",
                foot="5 · Results")


def s_llm() -> str:
    return page(f"""
<h2 data-in="0.1">Is a prompted LLM enough?</h2>
<div class="row" style="gap:70px">
 <div class="col"><div class="lbl" data-in="0.4">opinion, laptops · macro-F1</div>{bars([("Qwen 1.5B, 0-shot", 61.8, "#6b7686"), ("Qwen 1.5B, 3 examples", 76.5, "var(--amber)"), ("RoBERTa-base fine-tuned", 76.3, "#5b9bff")], 0.6)}
  <div class="lbl" style="margin-top:30px" data-in="4">opinion, restaurants</div>{bars([("Qwen 1.5B, 3 examples", 70.4, "var(--amber)"), ("RoBERTa-base fine-tuned", 78.4, "#5b9bff")], 4.2)}</div>
 <div class="col" style="padding-top:40px">
  <div class="card" data-in="7" style="font-size:30px;margin-bottom:22px">3 examples in the prompt = <b style="color:var(--amber)">+15 points</b></div>
  <div class="card" data-in="9" style="font-size:30px;margin-bottom:22px">12× bigger than RoBERTa, needs a GPU</div>
  <div class="card" data-in="11" style="font-size:30px;margin-bottom:22px">cannot find aspects by itself</div>
  <div class="card" data-in="13" style="font-size:30px">open model, run locally: reproducible, no API</div></div>
</div>""", foot="5 · LLM baseline")


def s_tuning() -> str:
    pts = [("span, 3e-5", 80.0, 75.2, 1), ("cls, 2e-5", 79.3, 78.7, 0), ("cls, 3e-5", 78.8, 77.4, 0), ("span, 2e-5", 78.0, 79.3, 2),
           ("cls, 1e-5", 77.7, 74.1, 0), ("span, 1e-5", 75.2, 78.9, 0)]
    dots = ""
    for i, (lab, dev, test, kind) in enumerate(pts):
        x, y = 90 + (dev - 75.0) * 125, 545 - (test - 73.8) * 72
        col = "var(--amber)" if kind == 1 else "var(--green)" if kind == 2 else "#5b9bff"
        dots += (f'<div data-in="{1 + i * 0.7}" data-fx="scale" style="position:absolute;left:{x - 16}px;top:{y - 16}px;width:32px;height:32px;'
                 f'border-radius:50%;background:{col}"></div><div data-in="{1 + i * 0.7}" style="position:absolute;left:{x + 24}px;top:{y - 18}px;'
                 f'font-size:22px" class="muted">{lab}</div>')
    return page(f"""
<h2 data-in="0.1">Tuning on dev only: 30 runs</h2>
<div class="row">
 <div style="position:relative;width:900px;height:600px" class="card" data-in="0.4">
  <div class="lbl" style="position:absolute;left:30px;top:18px">opinion, laptops: each dot = one setting</div>
  <div class="lbl" style="position:absolute;right:30px;bottom:14px">dev score →</div>
  <div class="lbl" style="position:absolute;left:14px;top:70px;writing-mode:vertical-rl;transform:rotate(180deg)">test score →</div>
  {dots}
  <div data-in="6" style="position:absolute;left:440px;top:390px;font-size:26px;color:var(--amber)">chosen on dev → 75.2 on test ↘</div>
  <div data-in="8" style="position:absolute;left:250px;top:62px;font-size:26px;color:var(--green)">best on test: 79.3 ↘</div>
 </div>
 <div class="col">
  <div class="card" data-in="10" style="font-size:28px;margin-bottom:20px">Joint model: <b>λ 0.7, 8 epochs</b><br>end to end 65.5 → <b class="pos">68.6</b> · 74.2 → <b class="pos">76.6</b></div>
  <div class="card" data-in="12" style="font-size:28px;margin-bottom:20px">Extraction: 84.2 → <b class="pos">87.1</b> · Opinion, restaurants: 78.4 → <b class="pos">81.1</b></div>
  <div class="card" data-in="14" style="font-size:28px">225 dev aspects cannot rank settings one point apart.<br><b>We report 75.2, not 79.3.</b></div>
 </div>
</div>""", foot="5 · Tuning")


def s_ablation() -> str:
    return page("""
<h2 data-in="0.1">What really matters</h2>
<div class="row" style="gap:60px">
 <div class="col">
  <div class="card" data-in="0.5"><div class="lbl">freeze the encoder, train only the head</div>
   <div class="row" style="gap:50px;margin-top:10px"><div><div class="big neg" style="font-size:90px">−<span data-count='[1,2.5,0,26,0]'>0</span></div><div class="lbl">ELECTRA-small</div></div>
   <div><div class="big neg" style="font-size:90px">−<span data-count='[1.5,3,0,50,0]'>0</span></div><div class="lbl">RoBERTa-base</div></div></div></div>
  <div class="card" data-in="20" style="margin-top:30px"><div class="lbl">average the aspect's own vectors instead of the first token (RoBERTa)</div>
   <div class="big pos" style="font-size:80px;margin-top:8px">+3.0</div><div class="lbl">the best design changes with model size</div></div>
 </div>
 <div class="col">
  <div class="card" data-in="5"><div class="lbl">don't tell the model which aspect to judge</div>
   <div class="big" style="font-size:80px;margin:8px 0">−1.3 <span class="lbl" style="font-size:28px">on average… p = 0.27</span></div>
   <div data-in="9" style="margin-top:20px"><div style="font-size:28px">533 aspects in <b>single-opinion</b> sentences</div>
    <div class="muted" style="font-size:26px">all aspects share the sentence's polarity → knowing the aspect is useless</div></div>
   <div data-in="13" style="margin-top:24px"><div style="font-size:28px">105 aspects in <b>mixed-opinion</b> sentences</div>
    <div class="big pos" style="font-size:96px">+<span data-count='[13.5,15.5,0,18.6,1]'>0</span> <span class="lbl" style="font-size:28px">p &lt; 0.001</span></div></div></div>
 </div>
</div>""", foot="6 · Ablations")


def s_errors() -> str:
    cats = [("neutral involved", 100, 110), ("several opinions", 74, 57), ("negation", 61, 47), ("contrast", 48, 33), ("comparative", 20, 16), ("implicit", 20, 11)]
    rows = ""
    for i, (c, a, b) in enumerate(cats):
        rows += (f'<div style="display:flex;align-items:center;gap:16px;margin:16px 0" data-in="{0.6 + i * .4}"><div style="width:300px;font-size:28px">{c}</div>'
                 f'<div style="flex:1"><div class="bar" style="height:26px;background:#86acd9" data-grow=\'[{1 + i * .4},{2.4 + i * .4},{a / 1.2:.1f}]\'></div>'
                 f'<div class="bar" style="height:26px;margin-top:6px;background:#5b9bff" data-grow=\'[{6 + i * .3},{7.4 + i * .3},{b / 1.2:.1f}]\'></div></div>'
                 f'<div style="width:150px;font-size:28px;font-weight:700;color:{"var(--red)" if b > a else "var(--green)"}" data-in="{8 + i * .3}">{a} → {b}</div></div>')
    ex = [("“Did not enjoy the new Windows 8”", "✗ positive", "✓ negative"), ("“They don't just look good”", "✗ negative", "✓ positive"),
          ("“I wanted a computer with great performance”", "positive", "positive (it's a wish)"), ("“this OS beats Windows easily”", "Windows ✗", "Windows ✗")]
    exs = "".join(f'<div style="font-size:24px;margin:10px 0" data-in="{12 + i * 1.5}">{s}<br><span class="muted">ELECTRA {a} · RoBERTa {b}</span></div>' for i, (s, a, b) in enumerate(ex))
    return page(f"""
<h2 data-in="0.1">Every test error, categorised and read</h2>
<div class="row"><div style="flex:1.3"><div class="lbl" data-in="0.3"><span style="color:#86acd9">■ ELECTRA-small (335 errors)</span> &nbsp; <span style="color:#5b9bff">■ RoBERTa-base (281)</span></div>{rows}</div>
<div class="card" style="flex:1" data-in="11">{exs}</div></div>
<div class="take" data-in="18">A bigger model fixes <b>scope</b> (negation, contrast), not <b>neutrality</b>: mentioned ≠ evaluated.</div>""",
                foot="7 · Error analysis")


def s_fixes() -> str:
    return page("""
<h2 data-in="0.1">Two fixes we tried, and why they failed</h2>
<div class="row">
 <div class="card col" data-in="0.5"><div style="font-size:34px;font-weight:700;margin-bottom:16px">CRF layer, written from scratch</div>
  <div class="mono" style="font-size:34px;margin:16px 0" data-in="2">O → <span style="color:var(--violet)">I</span> <span class="neg" data-in="3">✗ invalid</span></div>
  <div class="mono" style="font-size:34px;margin:16px 0" data-in="4">O → <span style="color:var(--blue)">B</span> → <span style="color:var(--violet)">I</span> <span class="pos">✓</span></div>
  <div style="font-size:30px;margin-top:24px" data-in="6">result: <b>−0.1 to +1.2</b> F1, never significant</div>
  <div class="muted" style="font-size:26px;margin-top:12px" data-in="8">the tagger almost never produced invalid sequences; the real question is where “battery life” ends</div></div>
 <div class="card col" data-in="11"><div style="font-size:34px;font-weight:700;margin-bottom:16px">Negation augmentation</div>
  <div style="font-size:32px;margin:16px 0" data-in="12.5">“the screen is great” <span class="tag pos">pos</span></div>
  <div style="font-size:32px;margin:16px 0" data-in="14">“the screen is <b style="color:var(--amber)">not</b> great” <span class="tag neg">neg</span></div>
  <div style="font-size:30px;margin-top:24px" data-in="16">small model: <b class="neg">−3 to −5</b> · RoBERTa: no change</div>
  <div class="muted" style="font-size:26px;margin-top:12px" data-in="18">it learned the shortcut “not = negative”; real negations rarely look like the template</div></div>
</div>
<div class="take" data-in="21">A failure we can explain tells us where to look next: better data, not more rules.</div>""",
                foot="7 · Fixes")


def s_engineering() -> str:
    repo = data_uri(VIDEO / "screens" / "github_repo.jpg")
    ci = data_uri(VIDEO / "screens" / "github_ci_run.jpg")
    return page(f"""
<h2 data-in="0.1">Built to be re-run and checked</h2>
<div class="frame" data-in="0.5" style="left:110px;top:190px;width:1040px;height:380px"><img class="shot" src="{repo}" style="width:1040px" data-kf='[[0,0,0,1],[14,-80,-60,1.15]]'></div>
<div class="frame" data-in="6" style="left:110px;top:600px;width:1040px;height:330px"><img class="shot" src="{ci}" style="width:1040px" data-kf='[[6,0,-120,1],[20,-150,-200,1.4]]'></div>
<div style="position:absolute;left:1220px;top:190px;width:590px">
 <div class="card" data-in="1.5" style="font-size:26px;margin-bottom:16px">one YAML config per run · every number regenerated by a script</div>
 <div class="card" data-in="3" style="font-size:26px;margin-bottom:16px">28 unit tests · docstrings enforced by the linter</div>
 <div class="card" data-in="6.5" style="font-size:26px;margin-bottom:16px">every push: lint, tests, Docker build, demo health check <span class="pos">✓</span></div>
 <div class="card" data-in="9" style="font-size:26px">results, predictions and configs of every run are in the repo</div>
</div>""", foot="8 · Engineering")


def s_conclusion() -> str:
    pts = ["Fine-tuning a pretrained encoder is the decisive step", "Knowing the aspect matters exactly where ABSA is needed (+18.6)",
           "Bigger models fix scope (negation, contrast), not neutrality", "Report the noise: dev-only choices, bootstrap, paired tests, negative results"]
    lis = "".join(f'<div class="card" data-in="{0.6 + i * 2.5}" style="font-size:34px;margin:18px 0">{i + 1}. {p}</div>' for i, p in enumerate(pts))
    return page(f'<h2 data-in="0.1">What we learned</h2>{lis}<div class="take" data-in="12">Next: extract opinion words too, to separate “mentioned” from “evaluated”.</div>',
                foot="9 · Conclusion")


def s_outro() -> str:
    return page("""<div style="position:absolute;left:110px;top:330px">
<h1 style="font-size:84px" data-in="0.3">Thank you</h1>
<div style="font-size:36px;margin-top:20px" class="muted" data-in="1">github.com/Polluxgnr/nlp-absa-semeval2014</div>
<div style="font-size:30px;margin-top:40px" data-in="1.8">code · data · results · report.pdf · demo · Docker</div>
<div style="font-size:30px;margin-top:20px" data-in="2.4">Pollux Gronier · Saty</div></div>""")


SCENES = {f.__name__[2:]: f for f in (s_intro, s_hard_cases, s_data, s_plan, s_bio, s_joint, s_training, s_bootstrap,
                                     s_results, s_llm, s_tuning, s_ablation, s_errors, s_fixes, s_engineering, s_conclusion,
                                     s_outro)}
SCENES.update({"gh_results": gh_results, "gh_tuning": gh_tuning})


# ----------------------------------------------------------------------------------------------- rendering
def render_html(browser, html: str, seconds: float, out: Path, fps: int = FPS) -> None:
    """Step ``render(t)`` frame by frame and encode the screenshots to an H.264 MP4."""
    import imageio_ffmpeg

    tmp = out.with_suffix(".html")
    tmp.write_text(html, encoding="utf-8")
    page_ = browser.new_page(viewport={"width": W, "height": H})
    page_.goto(tmp.resolve().as_uri())
    page_.wait_for_load_state("load")
    page_.evaluate(f"window.DUR={seconds}")
    proc = subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "image2pipe",
                             "-framerate", str(fps), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "17",
                             "-preset", "medium", str(out)], stdin=subprocess.PIPE)
    for f in range(round(seconds * fps)):
        page_.evaluate(f"render({f / fps})")
        proc.stdin.write(page_.screenshot(type="jpeg", quality=93))  # type: ignore[union-attr]
    proc.stdin.close()  # type: ignore[union-attr]
    proc.wait()
    page_.close()
    tmp.unlink()
