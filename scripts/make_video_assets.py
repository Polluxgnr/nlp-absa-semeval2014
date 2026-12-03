"""Build every visual asset for the video: slides, code cards, figures, report pages and recorded demo clips.

Everything lands in video/ (git-ignored, it is generated): import the folder into CapCut (or Canva), follow
video/index.html, and record the voice-over on top. Re-run after the results change.

    python -m scripts.make_video_assets              # everything (starts the demo on port 8599)
    python -m scripts.make_video_assets --no-demo    # skip the screen recordings
"""

from __future__ import annotations

import argparse
import ast
import contextlib
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

OUT = Path("video")
W, H = 1920, 1080

# (file, qualified name, title, why, lines to highlight relative to the start, max lines shown)
CODE_CARDS = [
    ("models/advanced.py", "encode_tagging", "Aligning BIO labels with sub-tokens",
     "The tokenizer splits words; its character offsets tell us exactly which piece belongs to which gold span.", [], 28),
    ("models/advanced.py", "span_pool", "Span pooling",
     "Average the vectors of the aspect's own sub-tokens: the best pooling with RoBERTa (+3.0 macro-F1).", [], 12),
    ("models/advanced.py", "JointABSA", "The joint model",
     "One encoder, two heads. Loss = λ·tagging + (1−λ)·polarity; gold spans in training, predicted spans at test time.", [], 24),
    ("models/crf.py", "CRF.decode", "Viterbi decoding, written from scratch",
     "Keeps the best path to each tag at each step, then walks back: the output is always a valid tag sequence.", [], 30),
    ("src/training.py", "_fit", "One training loop for every task",
     "AdamW, warm-up, clipping, and the best epoch chosen on the dev set, never on test.", [], 26),
    ("src/evaluation.py", "macro_f1_stat", "Bootstrap over sentences, not aspects",
     "Aspects of one sentence share context: we resample whole sentences, otherwise the intervals are too narrow.", [], 24),
    ("src/evaluation.py", "paired_bootstrap", "Paired significance test",
     "Both systems are scored on the same resampled sentences; p = share of resamples where the better one loses.", [], 20),
    ("src/augmentation.py", "negate_example", "Negation augmentation (a fix that did not work)",
     "'the screen is great' → 'the screen is not great'. The small model learned 'not = negative' and lost 3–5 points.", [], 34),
    ("scripts/tune.py", "tune", "Tuning on dev only",
     "Every grid point is a normal run; the best dev score is selected, and only its test score is reported.", [], 30),
]


def function_source(path: str, qualname: str, max_lines: int) -> tuple[str, int]:
    """Source of a function or class (``Class.method`` allowed), cut to ``max_lines``, and its first line number."""
    src = Path(path).read_text(encoding="utf-8")
    node: ast.AST = ast.parse(src)
    for part in qualname.split("."):
        node = next(n for n in ast.walk(node) if isinstance(n, ast.FunctionDef | ast.ClassDef) and n.name == part)
    lines = src.split("\n")[node.lineno - 1:node.end_lineno]
    if len(lines) > max_lines:
        lines = lines[:max_lines] + ["    ..."]
    return "\n".join(lines), node.lineno


def code_card_html(path: str, qualname: str, title: str, why: str, max_lines: int) -> str:
    """A 1920×1080 HTML card: title, the code with syntax highlighting, and one line saying why."""
    from pygments import highlight
    from pygments.formatters import HtmlFormatter
    from pygments.lexers import PythonLexer

    code, start = function_source(path, qualname, max_lines)
    fmt = HtmlFormatter(style="github-dark", linenos="inline", linenostart=start, nowrap=False)
    body = highlight(code, PythonLexer(), fmt)
    return f"""<!doctype html><html><head><meta charset="utf-8"><style>
    {fmt.get_style_defs('.highlight')}
    body {{ margin:0; width:{W}px; height:{H}px; background:#0d1117; color:#e6edf3; font-family:'Segoe UI',Arial,sans-serif;
           display:flex; flex-direction:column; padding:56px 80px; box-sizing:border-box; }}
    h1 {{ font-size:46px; margin:0 0 6px; color:#7fb2ff; }}
    .path {{ font-family:Consolas,monospace; font-size:22px; color:#8b949e; margin-bottom:22px; }}
    .highlight {{ background:#161b22 !important; border-radius:12px; padding:18px 26px; flex:1; overflow:hidden; }}
    .highlight pre {{ font-family:Consolas,'Cascadia Code',monospace; font-size:{22 if max_lines > 30 else 25}px; line-height:1.38; margin:0; }}
    .why {{ margin-top:22px; font-size:28px; background:#1f2a3a; border-radius:10px; padding:16px 22px; color:#dbe7ff; }}
    </style></head><body><h1>{title}</h1><div class="path">{path} · {qualname}</div>{body}
    <div class="why">{why}</div></body></html>"""


def render_slides(page) -> None:
    """One PNG per slide of report/slides.html, at 1920×1080."""
    page.set_viewport_size({"width": 1280, "height": 720})
    page.goto((Path("report") / "slides.html").resolve().as_uri())
    for i, sec in enumerate(page.locator("section").all(), start=1):
        sec.screenshot(path=str(OUT / "slides" / f"slide_{i:02d}.png"))


def render_code_cards(page) -> None:
    """One PNG per entry of CODE_CARDS."""
    page.set_viewport_size({"width": W, "height": H})
    for i, (path, qual, title, why, _hl, max_lines) in enumerate(CODE_CARDS, start=1):
        html_path = OUT / "code" / f"code_{i:02d}.html"
        html_path.write_text(code_card_html(path, qual, title, why, max_lines), encoding="utf-8")
        page.goto(html_path.resolve().as_uri())
        page.screenshot(path=str(OUT / "code" / f"code_{i:02d}_{qual.replace('.', '_')}.png"))
        html_path.unlink()


def copy_figures_and_report() -> None:
    """Report figures as they are, and every report page as a 1080p image."""
    for f in Path("report/figures").glob("*.png"):
        shutil.copy(f, OUT / "figures" / f.name)
    import pymupdf

    doc = pymupdf.open("report.pdf")
    for i, page in enumerate(doc, start=1):
        page.get_pixmap(dpi=160).save(str(OUT / "report" / f"report_page_{i:02d}.png"))


def to_mp4(webm: Path, mp4: Path, skip: float = 0.0) -> None:
    """Re-encode a Playwright .webm to 1080p H.264 MP4, dropping the first ``skip`` seconds (page loading)."""
    import imageio_ffmpeg

    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-ss", f"{skip:.2f}", "-i", str(webm),
                    "-vf", f"scale={W}:{H}:flags=lanczos", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18",
                    "-r", "30", str(mp4)], check=True)
    webm.unlink()


# The app is recorded at 1440×810 and scaled to 1080p: text comes out about 33% larger than at native 1920.
REC_W, REC_H = 1440, 810


def settle(page, extra_ms: int = 800) -> None:
    """Wait until Streamlit has finished rerunning (its status widget disappears), then a short pause."""
    page.wait_for_timeout(300)
    status = page.locator("[data-testid='stStatusWidget']")
    with contextlib.suppress(Exception):  # the widget may never appear on a fast rerun
        status.wait_for(state="hidden", timeout=120_000)
    page.wait_for_timeout(extra_ms)


def record_demo(browser, url: str) -> None:
    """Scripted demo clips, typed at human speed, one MP4 per clip, loading time trimmed."""

    def clip(name: str, actions) -> None:
        ctx = browser.new_context(viewport={"width": REC_W, "height": REC_H},
                                  record_video_dir=str(OUT / "demo"), record_video_size={"width": REC_W, "height": REC_H})
        t0 = time.perf_counter()
        page = ctx.new_page()
        page.goto(url)
        page.get_by_label("Review", exact=True).wait_for(timeout=120_000)
        settle(page, 0)
        skip = max(0.0, time.perf_counter() - t0 - 0.3)
        page.wait_for_timeout(1200)
        actions(page)
        page.wait_for_timeout(1500)
        video = page.video.path()
        ctx.close()
        to_mp4(Path(video), OUT / "demo" / f"{name}.mp4", skip)
        print(f"  recorded {name} (trimmed {skip:.1f}s of loading)")

    def analyse(page, text: str) -> None:
        box = page.get_by_label("Review", exact=True)
        box.click()
        box.fill("")
        page.keyboard.type(text, delay=38)
        page.wait_for_timeout(600)
        page.get_by_role("button", name="Analyse").click()
        page.get_by_text("Inference time").wait_for(timeout=60_000)
        settle(page, 2500)

    def one_review(page) -> None:
        analyse(page, "The battery life is amazing but the screen is too dim and support never answered.")
        page.mouse.wheel(0, 420)
        page.wait_for_timeout(3500)
        page.mouse.wheel(0, 500)
        page.wait_for_timeout(3500)

    def explain(page) -> None:
        analyse(page, "The battery life is amazing but the screen is too dim and support never answered.")
        page.get_by_text("Why this polarity?").scroll_into_view_if_needed()
        page.wait_for_timeout(1500)
        page.locator("div[data-baseweb='select']").last.click()
        page.wait_for_timeout(900)
        page.get_by_role("option").filter(has_text="battery life").first.click()
        settle(page, 1500)
        page.get_by_text("Occlusion: each word").scroll_into_view_if_needed()
        page.mouse.wheel(0, 250)
        page.wait_for_timeout(6000)

    def restaurants(page) -> None:
        page.get_by_text("restaurants", exact=True).first.click()
        settle(page, 1500)
        analyse(page, "The food was delicious but the waiter was rude and we waited an hour.")
        page.mouse.wheel(0, 420)
        page.wait_for_timeout(3000)
        page.get_by_text("Implicit aspects (categories)").scroll_into_view_if_needed()
        page.wait_for_timeout(5000)

    def dashboard(page) -> None:
        page.get_by_role("tab", name="Analyse many reviews").click()
        page.wait_for_timeout(2500)
        page.get_by_role("button", name="Build the dashboard").click()
        page.get_by_text("reviews analysed").wait_for(timeout=120_000)
        settle(page, 2000)
        page.get_by_text("reviews analysed").scroll_into_view_if_needed()
        page.wait_for_timeout(5000)
        page.mouse.wheel(0, 450)
        page.wait_for_timeout(5000)

    def bad_input(page) -> None:
        page.get_by_label("Review", exact=True).click()
        page.wait_for_timeout(800)
        page.get_by_role("button", name="Analyse").click()
        settle(page, 4000)

    for name, fn in [("demo_01_one_review", one_review), ("demo_02_why_this_polarity", explain),
                     ("demo_03_restaurants_implicit", restaurants), ("demo_04_dashboard", dashboard),
                     ("demo_05_empty_input", bad_input)]:
        clip(name, fn)


def start_demo(port: int) -> subprocess.Popen:
    """Run the Streamlit app headless and wait until it answers its health check."""
    proc = subprocess.Popen([sys.executable, "-m", "streamlit", "run", "app.py", f"--server.port={port}",
                             "--server.headless=true", "--browser.gatherUsageStats=false"],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for _ in range(120):
        try:
            urllib.request.urlopen(f"http://localhost:{port}/_stcore/health", timeout=2)
            return proc
        except OSError:
            time.sleep(1)
    proc.kill()
    raise SystemExit("the demo did not start")


def main(demo: bool, port: int = 8599) -> None:
    """Build every asset into video/."""
    from playwright.sync_api import sync_playwright

    for sub in ("slides", "code", "figures", "report", "demo"):
        (OUT / sub).mkdir(parents=True, exist_ok=True)
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page(device_scale_factor=1.5)
        render_slides(page)
        print("slides done")
        page.close()
        page = browser.new_page()
        render_code_cards(page)
        print("code cards done")
        copy_figures_and_report()
        print("figures and report pages done")
        if demo:
            proc = start_demo(port)
            try:
                warm = browser.new_page()  # load both models once so the recordings start instantly
                warm.goto(f"http://localhost:{port}")
                warm.get_by_label("Review", exact=True).wait_for(timeout=180_000)
                warm.get_by_text("restaurants", exact=True).first.click()
                warm.get_by_label("Review", exact=True).wait_for(timeout=180_000)
                warm.wait_for_timeout(3000)
                warm.close()
                record_demo(browser, f"http://localhost:{port}")
            finally:
                proc.kill()
        browser.close()


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--no-demo", action="store_true")
    main(not parser.parse_args().no_demo)
