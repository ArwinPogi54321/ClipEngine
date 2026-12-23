"""ClipEngine CLI.

    python main.py serve                         # start the web app (same as start.bat / start.sh)
    python main.py clip <url|file|folder> [opts]  # headless: analyze + render shorts
    python main.py radar                          # poll campaign sources once and print matches
    python main.py health                         # dependency check

Examples:
    python main.py clip "https://www.youtube.com/watch?v=..." --num-clips 3 --layout auto-speaker-crop
    python main.py clip C:\\videos\\podcast.mp4 --provider heuristic --output-json out.json
"""
from __future__ import annotations

import argparse
import json
import sys

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")


def cmd_clip(a: argparse.Namespace) -> int:
    from clipengine.engine import downloader, pipeline

    sources = [a.source]
    local = downloader.resolve_local(a.source)
    if local and __import__("os").path.isdir(local):
        sources = downloader.list_folder_videos(local)
    preset = json.load(open(a.preset_json, encoding="utf-8")) if a.preset_json else {}
    results = []
    for src in sources:
        def prog(p, m):
            print(f"\r  [{int(p * 100):3d}%] {m[:70]:<70}", end="", flush=True)

        print(f"\n== {src}")
        proj = pipeline.analyze(src, num_clips=a.num_clips, provider=a.provider, language=a.language,
                                min_s=a.min_seconds, max_s=a.max_seconds, progress=prog, log=lambda s: None)
        print(f"\n   {len(proj['highlights'])} highlights via {proj['provider']}")
        for h in proj["highlights"][: a.num_clips]:
            h = {**h, "hook_text": h.get("hook_title") or h.get("title")}
            r = pipeline.render_from_project(proj, h, preset=preset, layout=a.layout, render_opts={"fps": a.fps},
                                             progress=prog, log=lambda s: None, out_dir=a.out)
            pr = r["probe"]
            print(f"\n   ✓ score={h['score']:>3} {pr['width']}x{pr['height']} {pr['duration']:.1f}s  {r['path']}")
            results.append({"source": src, "highlight": h, "clip": r["path"], "metadata": r["metadata"]})
    if a.output_json:
        with open(a.output_json, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        print(f"\nWrote {a.output_json}")
    return 0


def cmd_radar(_a: argparse.Namespace) -> int:
    from clipengine import db
    from clipengine.radar.monitor import MONITOR

    for s in MONITOR.poll_once():
        print(f"{s['source']:<15} {s['state']:<9} {s.get('eligible', 0):>3}/{s['count']:<4} {s['message']}")
    print("\nMatching campaigns:")
    for c in db.list_campaigns(eligible_only=True)[:40]:
        cpm = f"${c['cpm']}/1K" if c.get("cpm") is not None else "?"
        print(f"  [{c['source']}] {c['title'][:60]:<60} {cpm:>9}  {c.get('url', '')}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="ClipEngine — local-first AI clipping engine + campaign radar")
    sub = ap.add_subparsers(dest="cmd")
    sub.add_parser("serve", help="start the web app")
    c = sub.add_parser("clip", help="analyze a source and render shorts")
    c.add_argument("source", help="YouTube/URL, direct video link, local file or folder")
    c.add_argument("--num-clips", type=int, default=3)
    c.add_argument("--provider", choices=["auto", "ollama", "openai", "gemini", "heuristic"], default=None)
    c.add_argument("--layout", choices=["auto-speaker-crop", "split-screen", "blurred-bg-fit"], default="auto-speaker-crop")
    c.add_argument("--fps", type=int, choices=[30, 60], default=30)
    c.add_argument("--min-seconds", type=float, default=None)
    c.add_argument("--max-seconds", type=float, default=None)
    c.add_argument("--language", default=None)
    c.add_argument("--preset-json", default=None, help="campaign preset JSON (watermark, hashtags, disclosure)")
    c.add_argument("--out", default=None, help="output folder")
    c.add_argument("--output-json", default=None)
    sub.add_parser("radar", help="poll campaign sources once")
    sub.add_parser("health", help="dependency check")
    a = ap.parse_args()
    if a.cmd == "clip":
        if a.provider == "auto":
            a.provider = None
        return cmd_clip(a)
    if a.cmd == "radar":
        return cmd_radar(a)
    if a.cmd == "health":
        from clipengine.health import check
        print(json.dumps(check(deep=True), indent=2))
        return 0
    from clipengine.server import main as serve
    serve()
    return 0


if __name__ == "__main__":
    sys.exit(main())
