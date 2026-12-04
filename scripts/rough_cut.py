"""Assemble a silent rough cut of the video from report/video_plan.yaml and the assets in video/.

Each shot becomes one MP4 (video/shots/NN_<id>.mp4) at its target length. A shot is a list of parts:
  * ``scene:<name>@s``  an animated explanation from scripts/scenes.py, rendered frame by frame (smooth);
  * ``image:<path>@s``  a code card or figure on the scene background, with a slow drift;
  * ``demo/<clip>.mp4@s`` a recorded demo clip, sped up (at most 2×) to fit, last frame held if shorter.
All shots are then joined into video/rough_cut.mp4. Import the shot files into CapCut in order, record the voice-over
shot by shot, and stretch or trim each shot to the voice.

    python -m scripts.rough_cut
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import yaml

from scripts.scenes import SCENES, render_html
from scripts.scenes import still as still_scene

VIDEO = Path("video")
SHOTS = VIDEO / "shots"
FPS, W, H = 30, 1920, 1080
MAX_SPEED = 2.0


def ffmpeg(*args: str) -> None:
    """Run the bundled ffmpeg quietly; fail loudly."""
    import imageio_ffmpeg

    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", *args], check=True)


def duration(path: Path) -> float:
    """Length of a media file in seconds (parsed from ffmpeg's banner, no ffprobe needed)."""
    import imageio_ffmpeg

    out = subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-i", str(path)], capture_output=True, text=True).stderr
    h, m, s = out.split("Duration: ")[1].split(",")[0].split(":")
    return int(h) * 3600 + int(m) * 60 + float(s)


def clip(src: Path, seconds: float, out: Path) -> None:
    """Fit a clip into ``seconds``: speed up (≤ 2×), then freeze the last frame or cut the end."""
    speed = min(MAX_SPEED, max(1.0, duration(src) / seconds))
    vf = f"setpts=PTS/{speed:.3f},scale={W}:{H},fps={FPS},tpad=stop_mode=clone:stop_duration={seconds:.2f}"
    ffmpeg("-i", str(src), "-vf", vf, "-t", f"{seconds:.2f}", "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(out))


def build_shot(i: int, shot: dict, browser) -> Path:
    """One MP4 for one shot of the plan."""
    parts = []
    # "path@12" gives an asset its own length; the others share what is left of the shot.
    fixed = {a: float(a.split("@")[1]) for a in shot["assets"] if "@" in a}
    free = [a for a in shot["assets"] if "@" not in a]
    rest = max(1.0, shot["seconds"] - sum(fixed.values()))
    for k, asset in enumerate(shot["assets"]):
        share = fixed.get(asset, rest / max(1, len(free)))
        name = asset.split("@")[0]
        part = SHOTS / f"_part_{i:02d}_{k}.mp4"
        if name.startswith("scene:"):  # animated explanation, rendered frame by frame
            render_html(browser, SCENES[name[6:]](), share, part)
        elif name.startswith("image:"):  # a code card or a figure, with the scene background and drift
            render_html(browser, still_scene(name[6:]), share, part)
        else:  # a recorded demo clip
            src = VIDEO / name
            if not src.exists():
                raise SystemExit(f"missing asset {src}: run python -m scripts.make_video_assets first")
            clip(src, share, part)
        parts.append(part)
    out = SHOTS / f"{i:02d}_{shot['id']}.mp4"
    join(parts, out)
    for p in parts:
        p.unlink()
    return out


def join(parts: list[Path], out: Path) -> None:
    """Concatenate MP4 files that share codec settings, without re-encoding."""
    lst = out.with_suffix(".txt")
    lst.write_text("".join(f"file '{p.resolve().as_posix()}'\n" for p in parts), encoding="utf-8")
    ffmpeg("-f", "concat", "-safe", "0", "-i", str(lst), "-c", "copy", str(out))
    lst.unlink()


def main(only: list[str] | None = None) -> None:
    """Build every shot (or only the given shot ids, keeping the others), then the full rough cut."""
    from playwright.sync_api import sync_playwright

    plan = yaml.safe_load(Path("report/video_plan.yaml").read_text(encoding="utf-8"))
    SHOTS.mkdir(parents=True, exist_ok=True)
    if not only:
        for old in SHOTS.glob("*.mp4"):
            old.unlink()
    shots = []
    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        for i, shot in enumerate(plan["shots"], start=1):
            if only and shot["id"] not in only:
                shots.append(SHOTS / f"{i:02d}_{shot['id']}.mp4")
                continue
            shots.append(build_shot(i, shot, browser))
            print(f"  shot {i:02d} {shot['id']} ({shot['seconds']} s)", flush=True)
        browser.close()
    join(shots, VIDEO / "rough_cut.mp4")
    print(f"wrote {VIDEO / 'rough_cut.mp4'} ({duration(VIDEO / 'rough_cut.mp4') / 60:.1f} min)")


if __name__ == "__main__":
    import argparse

    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", nargs="*", help="shot ids to re-render (the others are reused)")
    main(parser.parse_args().only)
