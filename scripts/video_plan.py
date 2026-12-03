"""Render report/video_plan.yaml into the script (report/VIDEO_SCRIPT.md) and the editing page (video/index.html).

One source, two views, so the script you rehearse and the page you edit from can never disagree.

    python -m scripts.video_plan
"""

from __future__ import annotations

import html
import sys
from pathlib import Path

import yaml

PLAN = Path("report/video_plan.yaml")
SCRIPT = Path("report/VIDEO_SCRIPT.md")
PAGE = Path("video/index.html")
GITHUB = "https://github.com/Polluxgnr/nlp-absa-semeval2014"


def timecode(seconds: int) -> str:
    """Seconds as m:ss."""
    return f"{seconds // 60}:{seconds % 60:02d}"


def with_times(shots: list[dict]) -> list[dict]:
    """Add start and end timecodes from the cumulative target lengths."""
    t, out = 0, []
    for s in shots:
        out.append({**s, "start": timecode(t), "end": timecode(t + s["seconds"])})
        t += s["seconds"]
    return out


def render_script(plan: dict) -> str:
    """The rehearsal script in Markdown."""
    shots = with_times(plan["shots"])
    total = sum(s["seconds"] for s in shots)
    md = [f"# Script de la vidéo · {timecode(total)} (le sujet demande 10 à 15 minutes)", "",
          "> Généré depuis `report/video_plan.yaml` par `python -m scripts.video_plan` : modifiez le YAML, pas ce fichier.",
          "",
          "Écrit comme on parle. Ne le lisez pas mot à mot : lisez-le deux ou trois fois, puis dites-le avec vos mots.",
          "Chacun doit pouvoir expliquer chaque phrase, y compris celles de l'autre : le prof peut poser des questions.",
          "",
          "- 🎤 qui parle · ⏱️ quand · 🖼️ ce qu'on voit (fichiers du dossier `video/`)",
          "- La page `video/index.html` montre les mêmes plans avec les images et les clips, dans l'ordre du montage.",
          "", "## Plans", ""]
    section = None
    for s in shots:
        if s["section"] != section:
            section = s["section"]
            md += [f"### {section}", ""]
        md.append(f"**⏱️ {s['start']} → {s['end']} · 🎤 {s['speaker']}** · 🖼️ "
                  + ", ".join(f"`{a.replace('@', ' · ')} s`" if "@" in a else f"`{a}`" for a in s["assets"]))
        if s.get("show"):
            md.append(f"_{s['show']}_")
        md += ["", "> " + s["say"].strip(), ""]
    md += ["## Questions possibles", "", "| Question | Réponse courte |", "|---|---|"]
    md += [f"| {q} | {a} |" for q, a in plan.get("questions", [])]
    return "\n".join(md) + "\n"


def asset_html(entry: str) -> str:
    """Thumbnail for an image, a player for a clip, a placeholder if the file is not built yet."""
    path, _, secs = entry.partition("@")
    exists = (PAGE.parent / path).exists()
    if not exists:
        return f'<div class="missing">{html.escape(path)}<br><small>run make video</small></div>'
    if path.endswith(".mp4"):
        return (f'<figure><video src="{path}" controls preload="metadata"></video>'
                f'<figcaption>{path}{" · " + secs + " s" if secs else ""}</figcaption></figure>')
    return (f'<figure><a href="{path}" target="_blank"><img src="{path}" loading="lazy" alt=""></a>'
            f'<figcaption>{path}{" · " + secs + " s" if secs else ""}</figcaption></figure>')


def render_page(plan: dict) -> str:
    """The editing page: every shot with its assets and its voice-over."""
    shots = with_times(plan["shots"])
    total = timecode(sum(s["seconds"] for s in shots))
    cards = []
    for i, s in enumerate(shots, start=1):
        show = f'<p class="show">{html.escape(s["show"])}</p>' if s.get("show") else ""
        cards.append(f"""<article class="shot {s['speaker'].split(',')[0].split()[0].lower()}">
  <header><span class="num">{i:02d}</span><span class="tc">{s['start']} → {s['end']}</span>
  <span class="who">{html.escape(s['speaker'])}</span><span class="sec">{html.escape(s['section'])}</span></header>
  <div class="assets">{''.join(asset_html(a) for a in s['assets'])}</div>{show}
  <blockquote>{html.escape(s['say'].strip())}</blockquote></article>""")
    links = [("Rapport (PDF)", "../report.pdf"), ("Diapositives (PDF)", "../report/slides.pdf"),
             ("Script (Markdown)", "../report/VIDEO_SCRIPT.md"), ("Démo locale", "http://localhost:8501"),
             ("Dépôt GitHub", GITHUB), ("README", f"{GITHUB}#readme"),
             ("models/advanced.py", f"{GITHUB}/blob/main/models/advanced.py"),
             ("src/training.py", f"{GITHUB}/blob/main/src/training.py"),
             ("src/evaluation.py", f"{GITHUB}/blob/main/src/evaluation.py"),
             ("Résultats RoBERTa", f"{GITHUB}/blob/main/results/tables_roberta-base.md"),
             ("Analyse d'erreurs", f"{GITHUB}/tree/main/results/error_analysis"),
             ("CI (GitHub Actions)", f"{GITHUB}/actions")]
    link_html = "".join(f'<a href="{u}" target="_blank">{html.escape(t)}</a>' for t, u in links)
    return f"""<!doctype html>
<html lang="fr"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Montage vidéo ABSA</title>
<style>
:root {{ --bg:#f6f7f9; --card:#fff; --ink:#16202e; --muted:#5b6676; --line:#dde2ea; --blue:#2a5d9f; --saty:#7a4fa0; }}
@media (prefers-color-scheme: dark) {{ :root {{ --bg:#0f1318; --card:#171c23; --ink:#e6ebf2; --muted:#9aa5b4; --line:#2a313b; --blue:#7fb2ff; --saty:#c39bea; }} }}
* {{ box-sizing:border-box; }}
body {{ margin:0; background:var(--bg); color:var(--ink); font:16px/1.5 "Segoe UI",system-ui,sans-serif; }}
main {{ max-width:1180px; margin:0 auto; padding:28px 16px 80px; }}
h1 {{ font-size:28px; margin:0 0 4px; }} h2 {{ font-size:20px; margin:28px 0 10px; }}
.sub {{ color:var(--muted); margin:0 0 16px; }}
.links {{ display:flex; flex-wrap:wrap; gap:8px; }}
.links a {{ border:1px solid var(--line); background:var(--card); border-radius:8px; padding:6px 12px; color:var(--ink); text-decoration:none; font-size:14px; }}
.links a:hover {{ border-color:var(--blue); }}
ol.steps li {{ margin-bottom:6px; }}
.shot {{ background:var(--card); border:1px solid var(--line); border-radius:12px; padding:16px; margin:14px 0; }}
.shot header {{ display:flex; flex-wrap:wrap; gap:10px; align-items:baseline; margin-bottom:10px; }}
.num {{ font-weight:700; color:var(--muted); }} .tc {{ font-variant-numeric:tabular-nums; font-weight:600; }}
.who {{ font-size:13px; border-radius:20px; padding:2px 10px; background:var(--blue); color:#fff; }}
.saty .who {{ background:var(--saty); }} .sec {{ color:var(--muted); font-size:14px; }}
.assets {{ display:grid; grid-template-columns:repeat(auto-fill,minmax(260px,1fr)); gap:10px; }}
figure {{ margin:0; }} img, video {{ width:100%; border-radius:6px; border:1px solid var(--line); display:block; }}
figcaption {{ font:12px Consolas,monospace; color:var(--muted); margin-top:3px; word-break:break-all; }}
.missing {{ border:1px dashed var(--line); border-radius:6px; padding:20px; text-align:center; color:var(--muted); font:13px Consolas,monospace; }}
blockquote {{ margin:12px 0 0; padding:10px 14px; background:var(--bg); border-radius:8px; }}
.show {{ color:var(--muted); font-style:italic; margin:8px 0 0; }}
</style></head><body><main>
<h1>{html.escape(plan['title'])}</h1>
<p class="sub">{len(shots)} plans · {total} au total · Pollux en bleu, Saty en violet. Cliquez une image pour l'ouvrir en grand.</p>
<div class="links">{link_html}</div>
<h2>Monter la vidéo dans CapCut (ou Canva)</h2>
<ol class="steps">
<li><b>Le plus rapide.</b> <code>video/shots/</code> contient un MP4 par plan, déjà à la bonne durée (images avec un léger zoom, clips de démo accélérés si besoin), et <code>video/rough_cut.mp4</code> les met bout à bout. Nouveau projet CapCut 16:9, importez les fichiers de <code>shots/</code> et posez-les dans l'ordre (01, 02, …).</li>
<li>Enregistrez la voix plan par plan (<i>Voix off</i>, micro) en lisant le texte sous chaque plan ci-dessous. Un plan raté se refait seul.</li>
<li>Calez chaque plan sur sa voix : tirez le bord du clip pour l'allonger ou le raccourcir (clic droit → <i>Vitesse</i> pour un clip de démo).</li>
<li>Pour retoucher un plan, les fichiers sources sont dans <code>slides/</code>, <code>code/</code>, <code>figures/</code>, <code>demo/</code> et <code>report/</code> (pages du rapport).</li>
<li>Transitions : un fondu court entre les sections seulement. Musique : non, la voix suffit.</li>
<li>Export 1080p, 30 i/s, MP4. Vérifiez la durée (10 à 15 min), puis envoyez le lien au professeur.</li>
</ol>
<h2>Plans</h2>
{''.join(cards)}
</main></body></html>
"""


def main() -> None:
    """Write both outputs."""
    plan = yaml.safe_load(PLAN.read_text(encoding="utf-8"))
    SCRIPT.write_text(render_script(plan), encoding="utf-8")
    PAGE.parent.mkdir(exist_ok=True)
    PAGE.write_text(render_page(plan), encoding="utf-8")
    print(f"wrote {SCRIPT} and {PAGE}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
