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
          "- 🎤 qui parle · ⏱️ quand · 🖼️ ce qu'on voit à l'écran (le plan est déjà monté dans `video/shots/`)",
          "- Version imprimable avec une image par plan et de la place pour vos notes : `report/video_script.pdf`.",
          "- La page `video/index.html` montre les mêmes plans avec les images et les clips, dans l'ordre du montage.",
          "", "## Plans", ""]
    section = None
    for i, s in enumerate(shots, start=1):
        if s["section"] != section:
            section = s["section"]
            md += [f"### {section}", ""]
        md.append(f"**⏱️ {s['start']} → {s['end']} · 🎤 {s['speaker']}** · plan `shots/{i:02d}_{s['id']}.mp4`")
        md += [f"- 🖼️ {part_label(x)}" for x in s["assets"]]
        if s.get("show"):
            md.append(f"_{s['show']}_")
        md += ["", "> " + s["say"].strip(), ""]
    md += ["## Questions possibles", "", "| Question | Réponse courte |", "|---|---|"]
    md += [f"| {q} | {a} |" for q, a in plan.get("questions", [])]
    return "\n".join(md) + "\n"


# What each scene shows, in plain words (used on the editing page and in the printable script).
SCENE_TEXT = {
    "intro": "titre animé, noms, mots-clés", "hard_cases": "4 cartes : aspects jamais vus, négation, plusieurs opinions, aspect implicite",
    "data": "chiffres des données, découpage train / dev / test, accuracy 65 % contre macro-F1 26",
    "plan": "les 3 étapes (baselines → encodeurs fine-tunés → modèle joint) et les options écartées, barrées",
    "bio": "une phrase étiquetée B-I-O mot par mot, découpage « touch | pad » et positions en caractères",
    "joint": "schéma animé : texte → encodeur → deux têtes, formule de la perte, or (entraînement) / prédit (test)",
    "training": "config YAML (une ablation = une ligne), courbe du learning rate, courbe dev avec la meilleure époque",
    "bootstrap": "48 phrases tirées au hasard, histogramme des scores qui se remplit, intervalle de confiance",
    "results": "barres qui poussent : baseline, ELECTRA, RoBERTa, RoBERTa réglé", "gh_results": "le tableau de résultats sur GitHub, ligne RoBERTa encadrée",
    "llm": "barres LLM 0 et 3 exemples contre RoBERTa, et ses limites", "tuning": "nuage dev / test des 6 réglages, le choix dev et le meilleur test",
    "gh_tuning": "la grille de réglage sur GitHub, ligne choisie encadrée",
    "ablation": "encodeur gelé −26 / −50, puis −1,3 en moyenne qui se sépare en phrases à 1 opinion et +18,6 sur les phrases mélangées",
    "errors": "barres d'erreurs ELECTRA puis RoBERTa par catégorie, et 4 exemples", "fixes": "CRF et augmentation par négation, résultats",
    "engineering": "le dépôt GitHub et la CI verte (tests + Docker)", "conclusion": "les 4 leçons, une par une", "outro": "merci, lien du dépôt",
}


def part_label(entry: str) -> str:
    """Human-readable description of one part of a shot."""
    name, _, secs = entry.partition("@")
    kind, _, rest = name.partition(":")
    if kind == "scene":
        return f"animation · {SCENE_TEXT.get(rest, rest)} ({secs} s)"
    if kind == "image":
        return f"image · {rest} ({secs} s)"
    return f"clip de la démo · {name.split('/')[-1]} ({secs} s)"


def asset_html(entry: str) -> str:
    """Thumbnail for an image, a player for a clip, a placeholder if the file is not built yet."""
    if entry.split("@")[0].startswith(("scene:", "image:")):
        return ""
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
        shot_file = PAGE.parent / "shots" / f"{i:02d}_{s['id']}.mp4"
        preview = (f'<figure><video src="shots/{shot_file.name}" controls preload="metadata"></video>'
                   f'<figcaption>shots/{shot_file.name}</figcaption></figure>' if shot_file.exists()
                   else '<div class="missing">plan pas encore rendu<br><small>python -m scripts.rough_cut</small></div>')
        parts = "".join(f"<li>{html.escape(part_label(a))}</li>" for a in s["assets"])
        cards.append(f"""<article class="shot {s['speaker'].split(',')[0].split()[0].lower()}">
  <header><span class="num">{i:02d}</span><span class="tc">{s['start']} → {s['end']}</span>
  <span class="who">{html.escape(s['speaker'])}</span><span class="sec">{html.escape(s['section'])}</span></header>
  <div class="assets">{preview}<ul class="parts">{parts}</ul></div>{show}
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
figure {{ margin:0; }} .parts {{ margin:0; padding-left:18px; font-size:14px; color:var(--muted); }} img, video {{ width:100%; border-radius:6px; border:1px solid var(--line); display:block; }}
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


def poster(i: int, shot: dict) -> str:
    """A frame from the middle of the rendered shot, as a data URI (empty if the shot is not rendered yet)."""
    import base64
    import subprocess

    import imageio_ffmpeg

    src = PAGE.parent / "shots" / f"{i:02d}_{shot['id']}.mp4"
    if not src.exists():
        return ""
    out = PAGE.parent / "shots" / f"_poster_{i:02d}.jpg"
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-ss", str(shot["seconds"] * 0.6),
                    "-i", str(src), "-frames:v", "1", "-vf", "scale=640:-1", str(out)], check=True)
    uri = "data:image/jpeg;base64," + base64.b64encode(out.read_bytes()).decode()
    out.unlink()
    return uri


def render_print(plan: dict) -> str:
    """Printable script (A4): one block per shot with a frame of the shot, who speaks, and the text to say."""
    shots = with_times(plan["shots"])
    total = timecode(sum(s["seconds"] for s in shots))
    blocks = []
    for i, s in enumerate(shots, start=1):
        img = poster(i, s)
        pic = f'<img src="{img}">' if img else '<div class="noimg">plan à rendre</div>'
        parts = "".join(f"<li>{html.escape(part_label(a))}</li>" for a in s["assets"])
        who = "saty" if s["speaker"].startswith("Saty") else "pollux"
        blocks.append(f"""<section class="blk"><div class="side">{pic}<ul>{parts}</ul></div><div class="main">
<div class="hd"><b>{i:02d}</b> · {s['start']} → {s['end']} · <span class="{who}">{html.escape(s['speaker'])}</span> · {html.escape(s['section'])}</div>
<p class="say">{html.escape(s['say'].strip())}</p><div class="notes">Notes :</div></div></section>""")
    qa = "".join(f"<tr><td>{html.escape(q)}</td><td>{html.escape(a)}</td></tr>" for q, a in plan.get("questions", []))
    return f"""<!doctype html><html lang="fr"><head><meta charset="utf-8"><title>Script vidéo</title><style>
@page {{ size: A4; margin: 14mm 13mm; }}
body {{ font-family: 'Segoe UI', Arial, sans-serif; color:#111; font-size:11pt; }}
h1 {{ font-size:20pt; margin:0 0 4pt; }} .sub {{ color:#555; margin-bottom:10pt; }}
.blk {{ display:flex; gap:12pt; border-top:1px solid #ccc; padding:9pt 0; page-break-inside:avoid; }}
.side {{ width:62mm; flex:none; }} .side img {{ width:100%; border-radius:4pt; border:1px solid #ddd; }}
.side ul {{ margin:4pt 0 0; padding-left:12pt; font-size:8pt; color:#555; }}
.noimg {{ height:34mm; border:1px dashed #bbb; display:flex; align-items:center; justify-content:center; color:#888; }}
.hd {{ font-size:9.5pt; color:#444; margin-bottom:4pt; }} .pollux {{ color:#1f5fbf; font-weight:700; }} .saty {{ color:#7a3fb0; font-weight:700; }}
.say {{ font-size:12pt; line-height:1.55; margin:0; }} .notes {{ margin-top:6pt; height:14mm; border:1px dashed #ccc; border-radius:4pt;
  color:#999; font-size:8pt; padding:2pt 5pt; }}
table {{ border-collapse:collapse; font-size:9pt; width:100%; }} td {{ border-top:1px solid #ddd; padding:4pt; vertical-align:top; }}
td:first-child {{ width:38%; font-weight:600; }} h2 {{ font-size:14pt; margin:14pt 0 6pt; page-break-before:always; }}
</style></head><body>
<h1>{html.escape(plan['title'])} · script de la vidéo</h1>
<div class="sub">{len(shots)} plans · {total} · <span class="pollux">Pollux</span> et <span class="saty">Saty</span> alternent ·
lisez le texte deux ou trois fois puis dites-le avec vos mots · une image par plan, tirée de video/shots/</div>
{''.join(blocks)}<h2>Questions possibles après la vidéo</h2><table>{qa}</table></body></html>"""


def main() -> None:
    """Write the script (Markdown), the editing page, and the printable script (HTML + PDF)."""
    plan = yaml.safe_load(PLAN.read_text(encoding="utf-8"))
    SCRIPT.write_text(render_script(plan), encoding="utf-8")
    PAGE.parent.mkdir(exist_ok=True)
    PAGE.write_text(render_page(plan), encoding="utf-8")
    printable = Path("report/video_script.html")
    printable.write_text(render_print(plan), encoding="utf-8")
    import subprocess

    from report.build_report import chrome

    subprocess.run([chrome(), "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                    f"--print-to-pdf={Path('report/video_script.pdf').resolve()}", printable.resolve().as_uri()],
                   check=True, capture_output=True, timeout=180)
    print(f"wrote {SCRIPT}, {PAGE} and report/video_script.pdf")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
