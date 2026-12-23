"""Prepare a rendered 9:16 clip for visual QA (100% offline).

    python scripts/prep_qa.py "E:\\path with spaces\\clip.mp4"

Creates <clip_stem>_qa/ next to the clip with:
  frame_1.jpg .. frame_8.jpg  720px-wide keyframes sampled evenly across the
                              clip, with a cyan Y ruler every 10%, a thick red
                              line at 78% (TikTok/Reels UI dead zone), a dashed
                              magenta line at 86% X (right button rail) and a
                              "FRAME N (MM:SS.s)" badge.
  qa_sheet.png                4x2 contact sheet of the 8 frames.
  qa_meta.json                probe data, audio levels, silence gaps, captions
                              (.ass sidecar) + transcript, and automated
                              diagnostics: face boxes per frame, face_visible_pct
                              (every 0.5 s), caption bands from the .ass and
                              from pixels, and math_face_subtitle_overlap.

Exit codes: 0 ok, 2 ffprobe failed, 3 resolution is not 1080x1920.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _reexec_in_venv() -> None:
    """`python scripts/prep_qa.py` should work from any interpreter: hop into .venv."""
    if os.environ.get("CLIPENGINE_QA_NO_REEXEC"):
        return
    venv_py = ROOT / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    try:
        same = venv_py.exists() and Path(sys.executable).resolve() == venv_py.resolve()
    except OSError:
        same = False
    if venv_py.exists() and not same and sys.prefix == sys.base_prefix:
        env = dict(os.environ, CLIPENGINE_QA_NO_REEXEC="1")
        sys.exit(subprocess.call([str(venv_py), str(Path(__file__).resolve()), *sys.argv[1:]], env=env))


_reexec_in_venv()
sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

from clipengine import ffmpeg_utils as ff  # noqa: E402
from clipengine.engine import captionbox as cb  # noqa: E402
from clipengine.engine.framing import get_detector  # noqa: E402

FRAME_W = 720
N_FRAMES = 8


def _font(size: int, bold: bool = True):
    for name in (("arialbd.ttf", "DejaVuSans-Bold.ttf") if bold else ("arial.ttf", "DejaVuSans.ttf")):
        p = cb.font_path("arial") if name.startswith("arial") else None
        try:
            return ImageFont.truetype(p or name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def fmt_t(t: float) -> str:
    m = int(t // 60)
    return f"{m:02d}:{t - m * 60:04.1f}"


def probe(path: Path) -> dict:
    r = subprocess.run([ff.ffprobe(), "-v", "error", "-print_format", "json", "-show_format", "-show_streams", str(path)],
                       capture_output=True, text=True, creationflags=ff.CREATE_NO_WINDOW)
    if r.returncode != 0:
        raise RuntimeError(r.stderr.strip()[:500] or "ffprobe failed")
    d = json.loads(r.stdout)
    v = next((s for s in d.get("streams", []) if s.get("codec_type") == "video"), None)
    a = next((s for s in d.get("streams", []) if s.get("codec_type") == "audio"), None)
    if not v:
        raise RuntimeError("no video stream")
    num, _, den = (v.get("avg_frame_rate") or "0/1").partition("/")
    fps = float(num) / float(den or 1) if float(den or 1) else 0.0
    return {
        "width": int(v["width"]), "height": int(v["height"]), "fps": round(fps, 3),
        "duration": float(d["format"].get("duration") or v.get("duration") or 0),
        "video_codec": v.get("codec_name"), "pix_fmt": v.get("pix_fmt"),
        "audio_codec": a.get("codec_name") if a else None, "audio_sample_rate": int(a["sample_rate"]) if a else None,
        "size_bytes": int(d["format"].get("size") or 0),
    }


def audio_stats(path: Path, has_audio: bool) -> dict:
    if not has_audio:
        return {"mean_db": None, "max_db": None, "silence_gaps": []}
    r = subprocess.run([ff.ffmpeg(), "-hide_banner", "-nostats", "-i", str(path), "-vn",
                        "-af", "volumedetect,silencedetect=noise=-35dB:d=0.45", "-f", "null", "-"],
                       capture_output=True, text=True, errors="replace", creationflags=ff.CREATE_NO_WINDOW)
    err = r.stderr
    mean = re.search(r"mean_volume:\s*(-?[\d.]+) dB", err)
    mx = re.search(r"max_volume:\s*(-?[\d.]+) dB", err)
    gaps, cur = [], None
    for line in err.splitlines():
        m = re.search(r"silence_start:\s*(-?[\d.]+)", line)
        if m:
            cur = float(m.group(1))
        m = re.search(r"silence_end:\s*(-?[\d.]+)\s*\|\s*silence_duration:\s*([\d.]+)", line)
        if m:
            gaps.append({"start": round(max(0.0, cur if cur is not None else float(m.group(1)) - float(m.group(2))), 2),
                         "end": round(float(m.group(1)), 2), "duration": round(float(m.group(2)), 2)})
            cur = None
    if cur is not None:
        gaps.append({"start": round(cur, 2), "end": None, "duration": None, "note": "silence runs to the end"})
    # also pauses relative to the clip's own speech level (room noise can sit above -35 dB)
    from clipengine.engine.render import relative_quiet_gaps
    for qa_, qb in relative_quiet_gaps(str(path)):
        if not any(g.get("end") is not None and g["start"] - 0.1 <= qa_ and qb <= g["end"] + 0.1 for g in gaps):
            gaps.append({"start": qa_, "end": qb, "duration": round(qb - qa_, 2), "kind": "relative (24 dB under speech)"})
    return {"mean_db": float(mean.group(1)) if mean else None, "max_db": float(mx.group(1)) if mx else None,
            "silence_gaps": sorted([g for g in gaps if (g.get("duration") or 1) > 0.45], key=lambda g: g["start"])}


def read_frame(path: Path, t: float) -> np.ndarray:
    cap = cv2.VideoCapture(str(path))
    cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000.0)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        r = subprocess.run([ff.ffmpeg(), "-v", "error", "-ss", f"{t:.3f}", "-i", str(path), "-frames:v", "1",
                            "-f", "image2pipe", "-vcodec", "png", "-"], capture_output=True, creationflags=ff.CREATE_NO_WINDOW)
        frame = cv2.imdecode(np.frombuffer(r.stdout, np.uint8), cv2.IMREAD_COLOR)
    return frame


def faces_px(frame: np.ndarray) -> list:
    """Face boxes in canvas pixels (1080x1920 space)."""
    h, w = frame.shape[:2]
    small = cv2.resize(frame, (540, int(540 * h / w)))
    out = []
    for f in get_detector().detect(small, min_w=0.03):
        if f.score < 0.7:
            continue
        x0, y0 = (f.cx - f.w / 2) * cb.W, (f.cy - f.h / 2) * cb.H
        out.append({"box": [round(x0), round(y0), round(x0 + f.w * cb.W), round(y0 + f.h * cb.H)], "score": round(f.score, 2)})
    # a small detection on the torso/shoulders of a much larger face is clothing (armour emblem), not a person
    real = {tuple(b) for b in cb.drop_body_false_positives([tuple(o["box"]) for o in out])}
    return [o for o in out if tuple(o["box"]) in real]


def visual_caption_bands(frame: np.ndarray) -> list:
    """Find burned-in caption text by pixels: bright white/yellow fill hugging a black stroke."""
    h, w = frame.shape[:2]
    img = cv2.resize(frame, (540, int(540 * h / w)))
    b, g, r = [img[:, :, i].astype(np.int16) for i in range(3)]
    white = (r > 225) & (g > 225) & (b > 225)
    yellow = (r > 215) & (g > 190) & (b < 120)
    fill = (white | yellow).astype(np.uint8)
    black = ((r < 45) & (g < 45) & (b < 45)).astype(np.uint8)
    near_black = cv2.dilate(black, np.ones((5, 5), np.uint8))
    edge = fill & near_black
    # text strokes: many fill/black transitions along a row
    rows = edge.sum(axis=1).astype(np.float32)
    rows = np.convolve(rows, np.ones(5) / 5, mode="same")
    thr = max(18.0, 0.04 * img.shape[1])
    bands, start = [], None
    for y, v in enumerate(rows):
        if v >= thr and start is None:
            start = y
        elif v < thr and start is not None:
            if 10 <= y - start <= 140:
                cols = np.where(edge[start:y].sum(axis=0) > 0)[0]
                if cols.size:
                    sc = cb.H / img.shape[0]
                    bands.append([round(cols.min() * sc), round(start * sc), round(cols.max() * sc), round(y * sc)])
            start = None
    return bands


def annotate(frame: np.ndarray, idx: int, t: float) -> Image.Image:
    h, w = frame.shape[:2]
    img = Image.fromarray(cv2.cvtColor(cv2.resize(frame, (FRAME_W, int(FRAME_W * h / w)), interpolation=cv2.INTER_AREA),
                                       cv2.COLOR_BGR2RGB))
    W2, H2 = img.size
    d = ImageDraw.Draw(img)
    small, mid, big = _font(15), _font(17), _font(24)
    for p in range(10, 100, 10):
        y = round(H2 * p / 100)
        d.line([(0, y), (W2, y)], fill=(0, 255, 255), width=1)
        d.rectangle([0, y - 9, 42, y + 9], fill=(0, 0, 0))
        d.text((4, y - 8), f"{p}%", fill=(0, 255, 255), font=small)
    y78 = round(H2 * cb.DEAD_ZONE_Y)
    d.line([(0, y78), (W2, y78)], fill=(255, 0, 0), width=5)
    label = "78% TIKTOK/REELS UI DEAD ZONE"
    tw = d.textlength(label, font=mid)
    d.rectangle([W2 - tw - 14, y78 + 4, W2, y78 + 28], fill=(200, 0, 0))
    d.text((W2 - tw - 7, y78 + 6), label, fill=(255, 255, 255), font=mid)
    xr = round(W2 * cb.RIGHT_RAIL_X)
    for y in range(0, H2, 18):
        d.line([(xr, y), (xr, y + 9)], fill=(255, 0, 255), width=2)
    d.text((xr + 4, round(H2 * 0.125)), "86%", fill=(255, 0, 255), font=small)
    badge = f"FRAME {idx} ({fmt_t(t)})"
    bw = d.textlength(badge, font=big)
    d.rectangle([0, 0, bw + 20, 36], fill=(0, 0, 0))
    d.text((10, 5), badge, fill=(255, 235, 0), font=big)
    return img


def find_transcript(clip: Path, meta: dict) -> dict:
    """Words of the source span from the project the clip was rendered from."""
    src = meta.get("source")
    s0, s1 = meta.get("source_start"), meta.get("source_end")
    if not src or s0 is None or s1 is None:
        return {}
    for pj in (ROOT / "data" / "projects").glob("*/project.json"):
        try:
            p = json.loads(pj.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if os.path.normcase(str(p.get("source_path", ""))) != os.path.normcase(str(src)):
            continue
        words = [w for w in p.get("transcript", {}).get("words", []) if w["end"] > s0 and w["start"] < s1]
        return {"project_id": p.get("id"), "source_start": s0, "source_end": s1,
                "text": " ".join(w["word"].strip() for w in words),
                "words": [{"word": w["word"].strip(), "start": round(w["start"] - s0, 2), "end": round(w["end"] - s0, 2)} for w in words]}
    return {}


def main(argv: list) -> int:
    if len(argv) < 2:
        print(__doc__)
        return 1
    clip = Path(" ".join(argv[1:]).strip().strip('"')).expanduser().resolve()
    if not clip.exists():
        print(f"ERROR: clip not found: {clip}")
        return 2
    try:
        info = probe(clip)
    except Exception as e:  # noqa: BLE001
        print(f"ERROR: ffprobe failed: {e}")
        return 2
    out = clip.parent / f"{clip.stem}_qa"
    out.mkdir(exist_ok=True)

    meta_side = {}
    for cand in (clip.with_suffix(".json"),):
        if cand.exists():
            try:
                meta_side = json.loads(cand.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                pass
    layout_side = {}
    lp = clip.with_name(clip.stem + ".layout.json")
    if lp.exists():
        layout_side = json.loads(lp.read_text(encoding="utf-8"))
    scenes_out = layout_side.get("scenes") or []

    def expand(b, t):
        """expand_face, but a face inside a PiP's shared screen has no hair above that screen's
        top edge (the same geometry the renderer places captions with)."""
        e = list(cb.expand_face(tuple(b)))
        sc = next((x for x in scenes_out if x.get("out_start", 0) - 1e-6 <= t < x.get("out_end", 1e9)), None)
        pip = (sc or {}).get("pip") or {}
        if sc and sc.get("mode") == "pip" and pip.get("content_top") and b[1] >= pip.get("pane_h", 0):
            e[1] = max(e[1], float(pip["content_top"]))
        seam = ((sc or {}).get("multi") or {}).get("pane_h")
        if sc and sc.get("mode") == "multi" and seam and (b[1] + b[3]) / 2 > seam:
            e[1] = max(e[1], float(seam))      # the pane cuts the lower person's hair at the seam
        return tuple(e)
    ass = None
    for ext in (".ass",):
        p = clip.with_suffix(ext)
        if p.exists():
            ass = cb.parse_ass(p.read_text(encoding="utf-8"))
    srt_text = clip.with_suffix(".srt").read_text(encoding="utf-8") if clip.with_suffix(".srt").exists() else None

    dur = info["duration"]
    times = [round((i + 0.5) / N_FRAMES * dur, 2) for i in range(N_FRAMES)]
    frames_meta, tiles = [], []
    for i, t in enumerate(times, 1):
        fr = read_frame(clip, t)
        if fr is None:
            continue
        fr = cv2.resize(fr, (cb.W, cb.H)) if fr.shape[1] != cb.W else fr
        img = annotate(fr, i, t)
        img.save(out / f"frame_{i}.jpg", quality=92)
        tiles.append(img)
        faces = faces_px(fr)
        caps_ass = [ev for ev in (ass["events"] if ass else []) if ev["start"] <= t < ev["end"] and ev.get("box")]
        cap_boxes = [list(map(round, ev["box"])) for ev in caps_ass]
        vis = visual_caption_bands(fr)
        if ass:  # keep only bands that are a burned caption on screen now (screen-shared UI text is not)
            vis = [b for b in vis if any(min(b[3], c[3]) - max(b[1], c[1]) > 0 for c in cap_boxes)]
        face_boxes = [f["box"] for f in faces]
        exp = [expand(b, t) for b in face_boxes]
        frames_meta.append({
            "frame": i, "time": t, "file": f"frame_{i}.jpg",
            "faces": faces,
            "face_y_ranges_pct": [cb.pct_band(tuple(b)) for b in face_boxes],
            "captions_ass": [{"text": ev["text"], "style": ev["style"], "box": list(map(round, ev["box"])),
                              "y_range_pct": cb.pct_band(ev["box"]), "zone_violations": cb.zone_violations(ev["box"])}
                             for ev in caps_ass],
            "caption_bands_pixels": [{"box": b, "y_range_pct": cb.pct_band(tuple(b))} for b in vis],
            "overlap_ass_vs_face": cb.any_overlap([tuple(b) for b in cap_boxes], exp),
            "overlap_pixels_vs_face": cb.any_overlap([tuple(b) for b in vis], exp),
        })
    if tiles:
        tw, th = 360, int(360 * tiles[0].size[1] / tiles[0].size[0])
        sheet = Image.new("RGB", (tw * 4, th * 2), (0, 0, 0))
        for k, im in enumerate(tiles):
            sheet.paste(im.resize((tw, th), Image.LANCZOS), ((k % 4) * tw, (k // 4) * th))
        sheet.save(out / "qa_sheet.png")

    # dense scan: face visibility + overlap every 0.5 s
    cap = cv2.VideoCapture(str(clip))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step = max(1, int(round(fps * 0.5)))
    dense, fi = [], 0
    while True:
        ok = cap.grab()
        if not ok:
            break
        if fi % step == 0:
            ok, fr = cap.retrieve()
            if ok:
                t = fi / fps
                fr = cv2.resize(fr, (cb.W, cb.H)) if fr.shape[1] != cb.W else fr
                faces = [f["box"] for f in faces_px(fr)]
                caps = [ev["box"] for ev in (ass["events"] if ass else []) if ev["start"] <= t < ev["end"] and ev.get("box")]
                vis = visual_caption_bands(fr)
                if ass:  # only pixel bands that are a burned caption on screen now (screen-shared UI text is not)
                    vis = [b for b in vis if any(min(b[3], c[3]) - max(b[1], c[1]) > 0 for c in caps)]
                exp = [expand(b, t) for b in faces]
                edge = any(b[0] <= 4 or b[2] >= cb.W - 4 for b in faces)
                dense.append({"t": round(t, 2), "faces": len(faces), "face_at_edge": edge,
                              "overlap_ass": cb.any_overlap(caps, exp), "overlap_pixels": cb.any_overlap([tuple(b) for b in vis], exp),
                              "zone_violation": any(cb.zone_violations(b) for b in caps)})
        fi += 1
    cap.release()

    n = max(1, len(dense))
    speaking = _speaking_times(meta_side, layout_side, ass)
    def is_speaking(t):
        return any(a - 0.1 <= t <= b + 0.1 for a, b in speaking) if speaking else True
    sp = [d for d in dense if is_speaking(d["t"])]
    expected = [d for d in sp if _face_expected(layout_side, d["t"])]
    face_vis = 100.0 * sum(1 for d in dense if d["faces"]) / n
    face_vis_expected = 100.0 * sum(1 for d in expected if d["faces"]) / max(1, len(expected)) if expected else None
    overlap_ass = any(d["overlap_ass"] for d in dense) or any(f["overlap_ass_vs_face"] for f in frames_meta)
    overlap_px = any(d["overlap_pixels"] for d in dense) or any(f["overlap_pixels_vs_face"] for f in frames_meta)

    ass_bands = []
    if ass:
        for st in ("Caption", "Hook"):
            bx = [ev["box"] for ev in ass["events"] if ev["style"] == st and ev.get("box")]
            if bx:
                ass_bands.append({"style": st, "y_range_pct": f"{min(b[1] for b in bx) / cb.H * 100:.1f}%-{max(b[3] for b in bx) / cb.H * 100:.1f}%",
                                  "x_range_pct": f"{min(b[0] for b in bx) / cb.W * 100:.1f}%-{max(b[2] for b in bx) / cb.W * 100:.1f}%"})
    caption_events = [{"start": round(ev["start"], 2), "end": round(ev["end"], 2), "style": ev["style"], "text": ev["text"],
                       "words": len(ev["text"].split()), "box": list(map(round, ev["box"])) if ev.get("box") else None}
                      for ev in (ass["events"] if ass else [])]
    # de-duplicate the per-active-word events into caption "flashes"
    flashes = []
    for ev in caption_events:
        if ev["style"] != "Caption":
            continue
        if flashes and flashes[-1]["text"] == ev["text"] and abs(flashes[-1]["end"] - ev["start"]) < 0.02:
            flashes[-1]["end"] = ev["end"]
        else:
            flashes.append(dict(ev))
    a = audio_stats(clip, bool(info["audio_codec"]))
    qa = {
        "clip": str(clip),
        "resolution": f"{info['width']}x{info['height']}",
        "duration": round(dur, 2), "fps": info["fps"], "probe": info,
        "audio": {"mean_db": a["mean_db"], "max_db": a["max_db"]},
        "silence_gaps_over_0_45s": a["silence_gaps"],
        "frames": frames_meta,
        "captions": {
            "source": "ass sidecar" if ass else "none (pixel detection only)",
            "ass_y_bands": ass_bands,
            "flashes": flashes,
            "max_words_per_flash": max((f["words"] for f in flashes), default=0),
            "hook": [e for e in caption_events if e["style"] == "Hook"],
            "srt": srt_text,
        },
        "transcript": find_transcript(clip, meta_side),
        "clip_metadata": {k: meta_side.get(k) for k in ("title", "hook_title", "viral_score", "virality", "reason", "layout",
                                                         "layout_info", "source_start", "source_end", "dead_air_removed_s") if k in meta_side},
        "layout_plan": layout_side.get("scenes") if layout_side else None,
        "diagnostics": {
            "detector": get_detector().kind,
            "samples_every_0_5s": len(dense),
            "face_visible_pct": round(face_vis, 1),
            "face_visible_pct_speaking_face_scenes": None if face_vis_expected is None else round(face_vis_expected, 1),
            "face_at_frame_edge_pct": round(100.0 * sum(1 for d in dense if d["face_at_edge"]) / n, 1),
            "math_face_subtitle_overlap": bool(overlap_ass or overlap_px),
            "math_face_subtitle_overlap_ass": bool(overlap_ass),
            "math_face_subtitle_overlap_pixels": bool(overlap_px),
            "overlap_times": [d["t"] for d in dense if d["overlap_ass"] or d["overlap_pixels"]],
            "caption_zone_violation": any(d["zone_violation"] for d in dense) or any(f["captions_ass"] and any(c["zone_violations"] for c in f["captions_ass"]) for f in frames_meta),
            "caption_pixels_below_78pct": any(b["box"][3] > cb.DEAD_ZONE_Y * cb.H for f in frames_meta for b in f["caption_bands_pixels"]),
        },
        "notes": [
            "Face boxes are detector boxes (brow-to-chin). Overlap checks expand them by 28% up (hair/forehead), 16% down (chin/beard) and 8% sideways.",
            "caption_bands_pixels is a pixel heuristic (bright text with black stroke); it can also catch on-screen text in the source footage.",
        ],
    }
    (out / "qa_meta.json").write_text(json.dumps(qa, indent=2, ensure_ascii=False), encoding="utf-8")
    ok_res = info["width"] == 1080 and info["height"] == 1920
    d = qa["diagnostics"]
    print(f"QA folder: {out}")
    print(f"  {qa['resolution']} {qa['duration']}s {qa['fps']}fps | faces visible {d['face_visible_pct']}% "
          f"(speaking face scenes: {d['face_visible_pct_speaking_face_scenes']}) | overlap={d['math_face_subtitle_overlap']} "
          f"| zone violation={d['caption_zone_violation']} | max words/flash={qa['captions']['max_words_per_flash']}")
    if not ok_res:
        print(f"ERROR: resolution {qa['resolution']} != 1080x1920")
        return 3
    return 0


def _speaking_times(meta: dict, layout: dict, ass) -> list:
    if ass:
        return [(e["start"], e["end"]) for e in ass["events"] if e["style"] == "Caption"]
    return []


def _face_expected(layout: dict, t: float) -> bool:
    for sc in (layout or {}).get("scenes") or []:
        if sc.get("out_start", 0) <= t < sc.get("out_end", 1e9):
            return sc.get("mode") != "screen"
    return True


if __name__ == "__main__":
    sys.exit(main(sys.argv))
