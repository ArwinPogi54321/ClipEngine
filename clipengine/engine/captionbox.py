"""Pixel geometry for burned-in ASS text on the 1080x1920 canvas.

Shared by the renderer (caption placement + the zero-overlap math gate) and
scripts/prep_qa.py (QA diagnostics), so both measure captions the same way.

libass sizes fonts by cell height (ascent + descent), not by em, so a Fontsize
of 82 in Arial Black draws ~58 px em glyphs. `text_extent` reproduces that
with Pillow and the real font file, so boxes match the rendered pixels.
"""
from __future__ import annotations

import functools
import os
import re
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

W, H = 1080, 1920

# Platform UI safe zones (TikTok / Reels / Shorts), as fractions of the canvas.
TOP_FORBIDDEN = 0.12      # header / search / "Following | For You"
DEAD_ZONE_Y = 0.78        # caption, @handle, music ticker live below this line
RIGHT_RAIL_X = 0.86       # like / comment / share / remix column
LEFT_MARGIN_X = 0.06

Box = Tuple[float, float, float, float]  # x0, y0, x1, y1 in canvas pixels

_FONT_FILES = {
    "arial black": ["ariblk.ttf", "Arial Black.ttf", "Arial_Black.ttf"],
    "arial": ["arialbd.ttf", "Arial Bold.ttf", "arial.ttf", "Arial.ttf"],
    "impact": ["impact.ttf", "Impact.ttf"],
    "segoe ui black": ["seguibl.ttf"],
    "segoe ui": ["segoeuib.ttf", "segoeui.ttf"],
    "verdana": ["verdanab.ttf", "verdana.ttf"],
    "montserrat": ["Montserrat-Black.ttf", "Montserrat-ExtraBold.ttf", "Montserrat-Bold.ttf"],
    "dejavu sans": ["DejaVuSans-Bold.ttf", "DejaVuSans.ttf"],
}


def _font_dirs() -> List[Path]:
    dirs = []
    win = os.environ.get("WINDIR")
    if win:
        dirs.append(Path(win) / "Fonts")
    local = os.environ.get("LOCALAPPDATA")
    if local:
        dirs.append(Path(local) / "Microsoft" / "Windows" / "Fonts")
    dirs += [Path("/usr/share/fonts"), Path("/usr/local/share/fonts"), Path.home() / ".fonts",
             Path("/Library/Fonts"), Path("/System/Library/Fonts"), Path.home() / "Library" / "Fonts"]
    return [d for d in dirs if d.exists()]


@functools.lru_cache(maxsize=32)
def font_path(name: str) -> Optional[str]:
    key = (name or "").strip().lower()
    wanted = _FONT_FILES.get(key, []) + [key.replace(" ", "") + ".ttf", key.replace(" ", "-") + ".ttf"]
    for d in _font_dirs():
        for fn in wanted:
            p = d / fn
            if p.exists():
                return str(p)
        try:
            for p in d.rglob("*.ttf"):
                if p.stem.lower().replace("-", " ").replace("_", " ") == key:
                    return str(p)
        except OSError:
            continue
    for d in _font_dirs():  # any bold sans fallback keeps measurements sane
        for fn in ("ariblk.ttf", "arialbd.ttf", "DejaVuSans-Bold.ttf"):
            if (d / fn).exists():
                return str(d / fn)
    return None


@functools.lru_cache(maxsize=16)
def _font_metrics(name: str):
    path = font_path(name)
    if not path:
        return None
    try:
        from PIL import ImageFont  # type: ignore
        f = ImageFont.truetype(path, 200)
        asc, desc = f.getmetrics()
        return path, 200.0 / float(asc + desc)  # em px per 1 px of libass font size
    except Exception:
        return None


@functools.lru_cache(maxsize=4096)
def text_extent(text: str, font: str, size: float, scale_x: float = 100.0, scale_y: float = 100.0) -> Tuple[float, float]:
    """(width, height) in canvas px of one line of `text` without border."""
    m = _font_metrics(font)
    if not text:
        return 0.0, float(size)
    if m is None:
        return 0.62 * size * len(text) * scale_x / 100.0, float(size) * scale_y / 100.0
    path, em_ratio = m
    from PIL import ImageFont  # type: ignore
    em = max(4, int(round(size * em_ratio)))
    f = ImageFont.truetype(path, em)
    width = f.getlength(text)
    return float(width) * scale_x / 100.0, float(size) * scale_y / 100.0


def strip_tags(text: str) -> str:
    t = re.sub(r"\{[^}]*\}", "", text or "")
    return t.replace("\\N", "\n").replace("\\n", "\n").replace("\\h", " ")


def wrap_lines(text: str, font: str, size: float, max_w: float, scale_x: float = 100.0) -> List[str]:
    """Approximate libass smart wrapping (WrapStyle 0): balanced lines that fit max_w."""
    out: List[str] = []
    for para in text.split("\n"):
        words = para.split()
        if not words:
            continue
        full = " ".join(words)
        if text_extent(full, font, size, scale_x)[0] <= max_w:
            out.append(full)
            continue
        n = 2
        while n < 6:
            per = max(1, -(-len(words) // n))
            lines = [" ".join(words[i:i + per]) for i in range(0, len(words), per)]
            if all(text_extent(ln, font, size, scale_x)[0] <= max_w for ln in lines):
                break
            n += 1
        per = max(1, -(-len(words) // n))
        out += [" ".join(words[i:i + per]) for i in range(0, len(words), per)]
    return out or [""]


def text_box(text: str, font: str, size: float, x: float, y: float, align: int = 5, outline: float = 0.0,
             shadow: float = 0.0, scale_x: float = 100.0, scale_y: float = 100.0, max_w: Optional[float] = None,
             pad: float = 0.0) -> Box:
    """Bounding box of `text` anchored at (x, y) with ASS numpad alignment.

    Includes outline/box border, shadow and an optional extra pad (e.g. for the
    active-word pop animation)."""
    lines = wrap_lines(strip_tags(text), font, size, max_w or 1e9, scale_x)
    widths = [text_extent(ln, font, size, scale_x, scale_y)[0] for ln in lines]
    tw = max(widths) if widths else 0.0
    th = len(lines) * size * scale_y / 100.0
    col = (align - 1) % 3  # 0 left, 1 centre, 2 right
    row = (align - 1) // 3  # 0 bottom, 1 middle, 2 top
    x0 = x - (0 if col == 0 else tw / 2 if col == 1 else tw)
    y0 = y - (th if row == 0 else th / 2 if row == 1 else 0)
    b = outline + pad
    return (x0 - b, y0 - b, x0 + tw + b + shadow, y0 + th + b + shadow)


# --------------------------------------------------------------------------- ASS parsing

def _ass_seconds(t: str) -> float:
    h, m, s = t.strip().split(":")
    return int(h) * 3600 + int(m) * 60 + float(s)


def parse_ass(text: str) -> Dict:
    """Parse styles + dialogue events and compute every event's pixel box."""
    styles: Dict[str, Dict] = {}
    events: List[Dict] = []
    res_x, res_y = W, H
    section = ""
    sfmt: List[str] = []
    efmt: List[str] = []
    for raw in (text or "").splitlines():
        line = raw.strip()
        if line.startswith("["):
            section = line.lower()
            continue
        if line.lower().startswith("playresx:"):
            res_x = int(line.split(":", 1)[1])
        elif line.lower().startswith("playresy:"):
            res_y = int(line.split(":", 1)[1])
        elif section == "[v4+ styles]" and line.startswith("Format:"):
            sfmt = [x.strip() for x in line[7:].split(",")]
        elif section == "[v4+ styles]" and line.startswith("Style:"):
            vals = [x.strip() for x in line[6:].split(",", len(sfmt) - 1)]
            d = dict(zip(sfmt, vals))
            styles[d.get("Name", "Default")] = d
        elif section == "[events]" and line.startswith("Format:"):
            efmt = [x.strip() for x in line[7:].split(",")]
        elif section == "[events]" and line.startswith("Dialogue:"):
            vals = [x.strip() if i < len(efmt) - 1 else x for i, x in enumerate(line[9:].split(",", len(efmt) - 1))]
            d = dict(zip(efmt, vals))
            events.append({"start": _ass_seconds(d["Start"]), "end": _ass_seconds(d["End"]), "style": d.get("Style", ""),
                           "layer": int(d.get("Layer", 0) or 0), "raw": d.get("Text", ""), "text": strip_tags(d.get("Text", "")).strip()})
    sx, sy = W / max(1, res_x), H / max(1, res_y)
    for ev in events:
        st = styles.get(ev["style"]) or next(iter(styles.values()), {})
        ev["box"] = event_box(ev["raw"], st, res_x, res_y)
        if ev["box"]:
            x0, y0, x1, y1 = ev["box"]
            ev["box"] = (x0 * sx, y0 * sy, x1 * sx, y1 * sy)
    return {"styles": styles, "events": events, "play_res": (res_x, res_y)}


def event_box(raw: str, style: Dict, res_x: int = W, res_y: int = H) -> Optional[Box]:
    font = style.get("Fontname", "Arial")
    size = float(style.get("Fontsize", 60) or 60)
    border_style = int(float(style.get("BorderStyle", 1) or 1))
    outline = float(style.get("Outline", 0) or 0)
    shadow = float(style.get("Shadow", 0) or 0)
    align = int(float(style.get("Alignment", 2) or 2))
    ml, mr, mv = (float(style.get(k, 0) or 0) for k in ("MarginL", "MarginR", "MarginV"))
    scx = float(style.get("ScaleX", 100) or 100)
    scy = float(style.get("ScaleY", 100) or 100)
    m = re.search(r"\\an(\d)", raw)
    if m:
        align = int(m.group(1))
    m = re.search(r"\\fs(\d+(?:\.\d+)?)", raw)
    if m:
        size = float(m.group(1))
    pos = re.search(r"\\pos\(\s*([-\d.]+)\s*,\s*([-\d.]+)\s*\)", raw)
    col, row = (align - 1) % 3, (align - 1) // 3
    if pos:
        x, y = float(pos.group(1)), float(pos.group(2))
    else:
        x = ml if col == 0 else (res_x - mr) if col == 2 else (ml + res_x - mr) / 2
        y = (res_y - mv) if row == 0 else res_y / 2 if row == 1 else mv
    pops = [float(v) for v in re.findall(r"\\fscx(\d+(?:\.\d+)?)", raw)]
    pad = size * (max(pops) / 100.0 - 1.0) * 0.5 if pops and max(pops) > 100 else 0.0
    text = strip_tags(raw).strip()
    if not text:
        return None
    max_w = res_x - ml - mr
    return text_box(text, font, size, x, y, align, outline if border_style in (1, 3) else 0.0, shadow,
                    scx, scy, max_w=max_w, pad=max(0.0, pad))


# --------------------------------------------------------------------------- rect math

def area(b: Box) -> float:
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def intersection(a: Box, b: Box) -> float:
    return area((max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])))


def iou(a: Box, b: Box) -> float:
    i = intersection(a, b)
    u = area(a) + area(b) - i
    return i / u if u > 0 else 0.0


def expand_face(b: Box, top: float = 0.28, bottom: float = 0.16, side: float = 0.08) -> Box:
    """Grow a detector face box to cover hair/forehead, beard/chin and cheeks."""
    w, h = b[2] - b[0], b[3] - b[1]
    return (b[0] - side * w, b[1] - top * h, b[2] + side * w, b[3] + bottom * h)


def drop_flicker_torsos(timeline: Sequence[Tuple[float, Sequence[Box]]], window: float = 0.35) -> List[Tuple[float, List[Box]]]:
    """Drop a jacket read as a face for one sample: a box clearly bigger than the face right above it,
    with nothing like it in the samples just before and after. Both signs are needed: a real person
    leaning in front of someone looks the same in one frame, but stays in view."""
    tl = [(t, [tuple(b) for b in bs]) for t, bs in timeline]
    out: List[Tuple[float, List[Box]]] = []
    for i, (t, bs) in enumerate(tl):
        near = [b for j, (u, cs) in enumerate(tl) if j != i and 1e-3 < abs(u - t) <= window for b in cs]
        keep = []
        for b in bs:
            bw, cx, cy = b[2] - b[0], (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
            under = any(bw >= 1.3 * (f[2] - f[0]) and -0.15 * (f[3] - f[1]) <= b[1] - f[3] <= 0.6 * (f[3] - f[1])
                        and min(b[2], f[2]) > max(b[0], f[0]) for f in bs if f is not b)
            stays = any(abs((c[0] + c[2]) / 2 - cx) < bw and abs((c[1] + c[3]) / 2 - cy) < bw
                        and 0.6 <= (c[2] - c[0]) / max(1.0, bw) <= 1.67 for c in near)
            if not under or stays or not near:
                keep.append(b)
        out.append((t, keep))
    return out


def expand_in_pane(b: Box, seam: Optional[float] = None) -> Box:
    """expand_face, but a face in the lower pane of a split has no hair above the seam: the pane
    cuts it there. (Trim only the padding: the raw box also feeds drop_body_false_positives.)"""
    e = expand_face(b)
    if seam and (b[1] + b[3]) / 2 > seam:
        return (e[0], max(e[1], float(seam)), e[2], e[3])
    return e


def zone_violations(b: Box, w: int = W, h: int = H) -> List[str]:
    out = []
    if b[3] > DEAD_ZONE_Y * h:
        out.append(f"below {int(DEAD_ZONE_Y * 100)}% dead-zone line (bottom at {b[3] / h * 100:.1f}%)")
    if b[2] > RIGHT_RAIL_X * w:
        out.append(f"inside right {int(round((1 - RIGHT_RAIL_X) * 100))}% button rail (right edge at {b[2] / w * 100:.1f}%)")
    if b[1] < TOP_FORBIDDEN * h:
        out.append(f"inside top {int(TOP_FORBIDDEN * 100)}% header (top at {b[1] / h * 100:.1f}%)")
    if b[0] < 0:
        out.append("off the left edge")
    return out


def pct_band(b: Box, h: int = H) -> str:
    return f"{b[1] / h * 100:.1f}%-{b[3] / h * 100:.1f}%"


def any_overlap(boxes_a: Sequence[Box], boxes_b: Sequence[Box]) -> bool:
    return any(intersection(a, b) > 0 for a in boxes_a for b in boxes_b)


def drop_body_false_positives(boxes: Sequence[Box]) -> List[Box]:
    """Drop detections that sit on the torso/shoulders of a much larger face in the same frame
    (armour emblems, logos, hands): a real second person is never that small and that close
    below someone's chin. Faces further down (a PiP's screen content, a two-shot under a
    close-up) start more than one face-height below the chin and are kept."""
    bs = [tuple(b) for b in boxes]
    keep: List[Box] = []
    for b in bs:
        bw, bh = b[2] - b[0], b[3] - b[1]
        body = False
        for big in bs:
            if big is b:
                continue
            gw, gh = big[2] - big[0], big[3] - big[1]
            cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
            # beside the face it may be a smaller second person; wholly below the chin, anything
            # nearly that wide is torso (a large armour emblem in a tight crop)
            ratio = 1.05 if b[1] >= big[3] - 0.15 * gh else 1.3
            if gw < ratio * bw:
                continue
            if big[0] - 0.6 * gw <= cx <= big[2] + 0.6 * gw and (big[1] + big[3]) / 2 <= cy <= big[3] + 1.0 * gh:
                body = True
                break
        for big in bs:
            if big is b or body:
                continue
            gw, gh = big[2] - big[0], big[3] - big[1]
            cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
            # a box of any size that overlaps the bottom of a face and hangs below it, centred under
            # it, is that person's neckline/chest (a close-up): two real faces never overlap like that
            if b[1] < big[3] and cy > (big[1] + big[3]) / 2 + 0.5 * gh and abs(cx - (big[0] + big[2]) / 2) < 0.6 * gw:
                body = True
        if not body:
            keep.append(b)
    return keep
