"""FFmpeg renderer for 1080x1920 H.264/AAC shorts with a verification guard.

Per clip:
  layout.analyze  -> per-scene plan (pip | speaker | multi | screen)
  dead air        -> word-gap cuts + silencedetect on the loudnormed audio
  captions        -> face-aware ASS (zero face overlap by construction)
  ffmpeg graph    -> split/trim per scene -> layout chain -> concat -> fps
                     -> select (dead air) -> ass -> watermark -> encode
  guard           -> sample the rendered clip every 0.5 s: streamer face
                     visible in face scenes, zero caption/face overlap,
                     no silence > 0.45 s inside the speech. On failure the
                     cause is fixed (wider crop / fit, caption re-placement,
                     extra cuts) and the clip is re-rendered.

Side files (ASS, sendcmd scripts, watermark) live in a temp work dir that is
also ffmpeg's cwd, so filter arguments never contain Windows drive colons.
The final .ass, .srt and .layout.json are written next to the .mp4 for QA.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tempfile
import threading
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from .. import ffmpeg_utils as ff
from ..config import get_settings
from . import captionbox as cb
from . import layout as layout_mod
from . import playbook
from .framing import write_sendcmd
from .metadata import build_metadata, metadata_text
from .subtitles import H, W, Placement, build_ass, map_time, normalize_tokens, remap_words, srt_from_report

LAYOUTS = ("auto", "pip-split", "speaker-crop", "multi-split", "blurred-bg-fit",
           "auto-speaker-crop", "split-screen")  # last two: legacy names
ProgressFn = Callable[[float, str], None]


def _noop(_p: float, _m: str) -> None:
    pass


# --------------------------------------------------------------------------- dead air

def keep_segments(words: List[Dict], clip_start: float, clip_end: float, max_silence: float, pad: float,
                  extra_cuts: Sequence[Tuple[float, float]] = (),
                  loud: Sequence[Tuple[float, float]] = (),
                  force_cuts: Sequence[Tuple[float, float]] = ()) -> List[Tuple[float, float]]:
    """Clip-local [(a,b)] ranges to keep after removing dead air.

    Gaps between words longer than `max_silence` are cut (keeping `pad` on each
    side), and so is every range in `extra_cuts` (clip-local, e.g. measured silence).
    `loud` (clip-local) are non-speech sounds as loud as the talking (a scream, a laugh,
    a crowd going off): a word gap is not dead air where it is loud, so those parts stay."""
    dur = clip_end - clip_start
    ws = [w for w in words if w["end"] > clip_start and w["start"] < clip_end]
    if not ws:
        segs = [(0.0, dur)]
    else:
        segs_l: List[List[float]] = []
        first = max(0.0, ws[0]["start"] - clip_start - pad)
        cur = [first if first > max_silence else 0.0, None]
        for i, w in enumerate(ws):
            e = w["end"] - clip_start
            if i + 1 < len(ws):
                ns = ws[i + 1]["start"] - clip_start
                if ns - e > max_silence:
                    cur[1] = min(dur, e + pad)
                    segs_l.append(cur)
                    cur = [max(0.0, ns - pad), None]
        last_end = ws[-1]["end"] - clip_start
        cur[1] = min(dur, last_end + pad) if dur - last_end > max_silence else dur
        segs_l.append(cur)
        segs = [(a, b) for a, b in segs_l]
        if loud:  # put back the loud parts of every cut word gap (the reaction IS the content)
            back = [(max(0.0, la - pad), min(dur, lb + pad)) for la, lb in loud if lb - la >= 0.25]
            allr = sorted(segs + back)
            segs = []
            for a, b in allr:
                if segs and a <= segs[-1][1] + 0.05:
                    segs[-1] = (segs[-1][0], max(segs[-1][1], b))
                else:
                    segs.append((a, b))
    # measured-silence cuts never slice through a normal-length word (Whisper stretches some
    # words over silence; spans over 0.6 s are not protected so real gaps still go)
    def _mistimed(w) -> bool:  # a short ASR word lying wholly inside measured silence was said elsewhere
        a_, b_ = w["start"] - clip_start, w["end"] - clip_start
        if b_ - a_ > 0.3:
            return False
        return any(min(cb2, b_) - max(ca2, a_) >= 0.9 * (b_ - a_) for ca2, cb2 in extra_cuts)
    cores = [(w["start"] - clip_start + 0.02, w["end"] - clip_start - 0.02) for w in ws
             if 0.04 < w["end"] - w["start"] <= 0.6 and not _mistimed(w)]
    safe_cuts: List[Tuple[float, float]] = []
    for ca, cb_ in extra_cuts:
        pieces = [(ca, cb_)]
        for wa, wb in cores:
            nxt_p = []
            for pa, pb in pieces:
                if wb <= pa or wa >= pb:
                    nxt_p.append((pa, pb))
                    continue
                if wa > pa:
                    nxt_p.append((pa, wa))
                if wb < pb:
                    nxt_p.append((wb, pb))
            pieces = nxt_p
        # a silence long enough to read as dead air (QA flags >= 0.45 s) also loses the small
        # silent slivers between the words ASR squeezed into it; shorter ones keep only big pieces
        min_piece = 0.06 if cb_ - ca >= 0.42 else 0.25
        safe_cuts += [(pa, pb) for pa, pb in pieces if pb - pa >= min_piece]
    for ca, cb_ in sorted(safe_cuts):
        nxt = []
        for a, b in segs:
            if cb_ <= a or ca >= b:
                nxt.append((a, b))
                continue
            if ca > a:
                nxt.append((a, ca))
            if cb_ < b:
                nxt.append((cb_, b))
        segs = nxt
    # no micro jump-cuts: a kept sliver under 0.35 s is bridged to its nearer neighbour
    segs = sorted(segs)
    i = 0
    while len(segs) > 1 and i < len(segs):
        a, b = segs[i]
        if b - a < 0.35:
            gl = a - segs[i - 1][1] if i > 0 else 1e9
            gr = segs[i + 1][0] - b if i + 1 < len(segs) else 1e9
            has_core = any(min(b, wb) - max(a, wa) > 0.05 for wa, wb in cores)
            if not has_core:
                segs.pop(i)                  # a sliver with no word in it: drop it (bridging would put the
                continue                     # silence that was just cut straight back)
            if min(gl, gr) <= 1.0:
                if gl <= gr:
                    segs[i - 1] = (segs[i - 1][0], b)
                else:
                    segs[i + 1] = (a, segs[i + 1][1])
                segs.pop(i)
                continue
        i += 1
    for ca, cb_ in sorted(force_cuts):   # digital silence: always out, whatever the words say
        nxt = []
        for a, b in segs:
            if cb_ <= a or ca >= b:
                nxt.append((a, b))
                continue
            if ca > a:
                nxt.append((a, ca))
            if cb_ < b:
                nxt.append((cb_, b))
        segs = nxt
    merged: List[Tuple[float, float]] = []
    for a, b in segs:
        if b - a < 0.12:
            continue
        if merged and a - merged[-1][1] < 0.05:
            merged[-1] = (merged[-1][0], b)
        else:
            merged.append((round(a, 3), round(b, 3)))
    return merged or [(0.0, dur)]


def audio_gaps(source: str, start: float, dur: float, words: Sequence[Dict], hop: float = 0.05,
               below_speech_db: float = 3.0, quiet_db: float = 24.0) -> Dict[str, List[Tuple[float, float]]]:
    """Clip-local ranges *between words*, measured against the clip's own speech level
    (median dB over the words):
      loud  - as loud as the talking (scream, laugh, crowd): never dead air
      quiet - more than `quiet_db` under the talking for >= 0.35 s: dead air, even when room
              noise keeps it above an absolute -35 dB floor
      zeros - exact digital silence (a stream audio dropout) >= 0.05 s: nothing is said there."""
    import numpy as np
    from .audio import load_pcm_range
    out = {"loud": [], "quiet": [], "zeros": []}
    pcm = load_pcm_range(source, start, dur)
    if pcm.size == 0:
        return out
    z = np.abs(pcm) < 1e-6                              # digital zeros at sample resolution
    zi = np.flatnonzero(np.diff(np.concatenate(([0], z.astype(np.int8), [0]))))
    for a, b in zip(zi[::2], zi[1::2]):
        if b - a >= 0.05 * 16000:
            out["zeros"].append((round(a / 16000, 3), round(b / 16000, 3)))
    n = int(len(pcm) / (16000 * hop))
    if n < 4:
        return out
    fr = pcm[: n * int(16000 * hop)].reshape(n, -1)
    db = 20 * np.log10(np.sqrt((fr ** 2).mean(axis=1) + 1e-10) + 1e-9)
    ws = [(w["start"] - start, w["end"] - start) for w in words if w["end"] > start and w["start"] < start + dur]
    if not ws:
        return out
    in_word = np.zeros(n, bool)
    for a, b in ws:
        in_word[max(0, int(a / hop)):min(n, int(np.ceil(b / hop)))] = True
    if in_word.sum() < 5:
        return out
    speech = float(np.median(db[in_word]))

    def runs(mask, min_len):
        res, i = [], 0
        while i < n:
            if not mask[i]:
                i += 1
                continue
            j = i
            while j < n and (mask[j] or (j + 1 < n and mask[j + 1])):  # bridge 1-hop blips
                j += 1
            if (j - i) * hop >= min_len:
                res.append((round(i * hop, 3), round(j * hop, 3)))
            i = j
        return res
    out["loud"] = runs((db >= max(speech - below_speech_db, -32.0)) & ~in_word, 0.3)
    # a word's own sound is never dead air: protect the loudest stretch inside each word's span
    # (ASR spans run long, so the whole span cannot be protected; a soft "...two, one." can)
    core = np.zeros(n, bool)
    for a, b in ws:
        i0, i1 = max(0, int(a / hop)), min(n, int(np.ceil(b / hop)))
        if i1 - i0 < 1:
            continue
        k = max(1, min(i1 - i0, int(round(0.25 / hop))))
        sums = np.convolve(db[i0:i1], np.ones(k), "valid")
        j = i0 + int(np.argmax(sums))
        core[max(0, j - 2):min(n, j + k + 2)] = True
    out["quiet"] = runs((db < speech - quiet_db) & ~core, 0.35)
    return out


def loud_ranges(source: str, start: float, dur: float, words: Sequence[Dict]) -> List[Tuple[float, float]]:
    return audio_gaps(source, start, dur, words)["loud"]


def relative_quiet_gaps(path: str, min_len: float = 0.45, below_db: float = 24.0, hop: float = 0.05
                        ) -> List[Tuple[float, float]]:
    """Pauses in a finished file measured against its own talking level: hops more than
    `below_db` under the median voiced level (a quiet room still reads as dead air)."""
    import numpy as np
    from .audio import load_pcm_range
    info = ff.media_info(path)
    pcm = load_pcm_range(path, 0.0, float(info.get("duration") or 0.0) + 1.0)
    n = int(len(pcm) / (16000 * hop))
    if n < 4:
        return []
    fr = pcm[: n * int(16000 * hop)].reshape(n, -1)
    db = 20 * np.log10(np.sqrt((fr ** 2).mean(axis=1) + 1e-10) + 1e-9)
    voiced = db[db > -45]
    if voiced.size < 5:
        return []
    q = db < float(np.median(voiced)) - below_db
    out, i = [], 0
    while i < n:
        if not q[i]:
            i += 1
            continue
        j = i
        while j < n and (q[j] or (j + 1 < n and q[j + 1])):
            j += 1
        if (j - i) * hop >= min_len:
            out.append((round(i * hop, 2), round(j * hop, 2)))
        i = j
    return out


def measured_silences(source: str, start: float, dur: float, min_len: float = 0.4, noise_db: float = -35.0,
                      loudnorm: bool = True) -> List[Tuple[float, float]]:
    """Silence ranges (clip-local) measured the way QA measures them: on loudnormed audio."""
    af = ("loudnorm=I=-14:TP=-1.5:LRA=11," if loudnorm else "") + f"silencedetect=noise={noise_db}dB:d={min_len}"
    r = subprocess.run([ff.ffmpeg(), "-hide_banner", "-nostats", "-ss", f"{start:.3f}", "-t", f"{dur:.3f}", "-i", source,
                        "-vn", "-af", af, "-f", "null", "-"], capture_output=True, text=True, errors="replace",
                       creationflags=ff.CREATE_NO_WINDOW)
    out, cur = [], None
    for line in r.stderr.splitlines():
        m = re.search(r"silence_start:\s*(-?[\d.]+)", line)
        if m:
            cur = max(0.0, float(m.group(1)))
        m = re.search(r"silence_end:\s*(-?[\d.]+)", line)
        if m and cur is not None:
            out.append((cur, min(dur, float(m.group(1)))))
            cur = None
    if cur is not None and dur - cur >= min_len:
        out.append((cur, dur))
    return out


def _uncaptioned_loud(path: str, dur: float, caps: Sequence[Tuple[float, float]], min_len: float = 1.5) -> List[Tuple[float, float]]:
    """Runs of at least `min_len` s where the finished clip is at speech level but no caption shows."""
    import numpy as np
    from .audio import load_pcm_range
    try:
        x = load_pcm_range(path, 0.0, dur)
    except Exception:
        return []
    hop = 480
    n = len(x) // hop
    if n < 10 or not caps:
        return []
    rms = 20 * np.log10(np.sqrt((x[:n * hop].reshape(n, hop).astype(np.float64) ** 2).mean(1)) + 1e-9)
    t = np.arange(n) * 0.03
    capped = np.zeros(n, bool)
    for a, b in caps:
        capped |= (t >= a - 0.2) & (t <= b + 0.2)
    level = float(np.median(rms[capped])) if capped.any() else float(np.percentile(rms, 75))
    loud = (rms > level - 8) & ~capped
    out, i = [], 0
    while i < n:
        if loud[i]:
            j = i
            while j + 1 < n and (loud[j + 1] or (j + 4 < n and loud[j + 2:j + 5].any())):
                j += 1
            if t[j] - t[i] >= min_len:
                out.append((round(float(t[i]), 2), round(float(t[j]), 2)))
            i = j + 1
        else:
            i += 1
    return out


def _quiet_span(source: str, start: float, dur: float, words: Sequence[Dict], a: float, b: float) -> bool:
    """True when [a, b] (clip-local) holds no voice, only a word's decay: ASR word ends run
    long, so a word can "overlap" a stretch that is in fact quiet."""
    from .audio import load_pcm_range
    import numpy as np
    try:
        x = load_pcm_range(source, start, dur)
    except Exception:  # noqa: BLE001
        return False
    hop = 480
    n = len(x) // hop
    if n < 10:
        return False
    rms = 20 * np.log10(np.sqrt((x[:n * hop].reshape(n, hop).astype(np.float64) ** 2).mean(1)) + 1e-9)
    spoken = [i for w in words for i in range(max(0, int((w["start"] - start) * 33.33)), min(n, int((w["end"] - start) * 33.33)))]
    speech_db = float(np.median(rms[spoken])) if spoken else float(np.median(rms))
    seg = rms[max(0, int(a * 33.33)):min(n, int(np.ceil(b * 33.33)) + 1)]
    return len(seg) > 0 and float(np.percentile(seg, 80)) < speech_db - 12.0


def extend_to_decay(source: str, start: float, dur: float, segs: Sequence[Tuple[float, float]],
                    words: Sequence[Dict], max_ext: float = 0.45, drop_db: float = 18.0) -> List[Tuple[float, float]]:
    """Transcript word ends are often early (a held "seriouuus" runs on after the aligner's end).
    Push each kept segment's end on to where the voice has actually decayed: the first 30 ms
    window `drop_db` under the last word's peak, at most `max_ext` later, never into the next
    word or the next kept segment."""
    import numpy as np
    from .audio import load_pcm_range
    try:
        x = load_pcm_range(source, start, dur)
    except Exception:
        return list(segs)
    sr, hop = 16000, 480
    n = len(x) // hop
    if n < 2:
        return list(segs)
    rms = 20 * np.log10(np.sqrt((x[:n * hop].reshape(n, hop).astype(np.float64) ** 2).mean(1)) + 1e-9)
    starts = sorted(w["start"] - start for w in words)
    spoken = [k for w in words for k in range(max(0, int((w["start"] - start) / 0.03)), min(n, int((w["end"] - start) / 0.03) + 1))]
    speech_db = float(np.median(rms[spoken])) if spoken else float(np.median(rms))
    out = list(segs)
    for i, (a, b) in enumerate(out):
        last = [w for w in words if a - 0.05 <= w["end"] - start <= b + 0.05 and w["end"] - start > a]
        if not last:
            continue
        w = max(last, key=lambda w: w["end"])
        ws_, we_ = max(a, w["start"] - start), w["end"] - start
        i0, i1 = int(ws_ / 0.03), max(int(ws_ / 0.03) + 1, int(we_ / 0.03))
        if i0 >= n:
            continue
        peak = float(rms[i0:min(i1, n)].max())
        cap = min(b + max_ext, dur, out[i + 1][0] if i + 1 < len(out) else dur)
        nxt = [t for t in starts if t > we_ + 0.02]
        if nxt:
            cap = min(cap, nxt[0] - 0.02)
        k, t = int(b / 0.03), b
        floor = max(peak - drop_db, speech_db - 22.0)   # a quiet word: stop at the room's quiet, not under it
        while k < n and t < cap and rms[k] > floor:
            k += 1
            t = k * 0.03
        nb = min(cap, t + 0.06)
        if nb > b:
            out[i] = (a, nb)
    return out


def _spare_words(cuts: List[Tuple[float, float]], words: List[Dict], start: float, pad: float = 0.06,
                 min_len: float = 0.25) -> List[Tuple[float, float]]:
    """Remove transcribed word spans (clip-local, padded) from level-based silence cuts."""
    spans = sorted((w["start"] - start - pad, w["end"] - start + pad) for w in words
                   if float(w.get("probability", w.get("prob", 1.0)) or 0) >= 0.15)
    out: List[Tuple[float, float]] = []
    for a, b in cuts:
        pieces = [(a, b)]
        for wa, wb in spans:
            if wb <= a or wa >= b:
                continue
            nxt = []
            for pa, pb in pieces:
                if wb <= pa or wa >= pb:
                    nxt.append((pa, pb))
                    continue
                if wa > pa:
                    nxt.append((pa, wa))
                if wb < pb:
                    nxt.append((wb, pb))
            pieces = nxt
        out += [(pa, pb) for pa, pb in pieces if pb - pa >= min_len]
    return out


def _cuts_from_silence(sil: Sequence[Tuple[float, float]], pad: float = 0.07) -> List[Tuple[float, float]]:
    return [(a + pad, b - pad) for a, b in sil if b - a - 2 * pad >= 0.25]


# --------------------------------------------------------------------------- graph

def _follow_blur_boxes(g: Dict) -> List[Tuple[float, float, float, float]]:
    """Normalised source boxes to blur in a follow scene: the burned-in chat column and any
    static stream badges (viewer counters, platform logos)."""
    out = []
    ov = g.get("overlay")
    if ov:
        r = g.get("overlay_rows") or (0.0, 1.0)
        # grown by the fade width on its inner sides: the soft edge falls on the wall, and the
        # chat's own first column (platform icons) stays fully blurred
        x0_, x1_ = float(ov[0]), float(ov[1])
        x0_, x1_ = (max(0.0, x0_ - 0.03), x1_) if x1_ >= 0.999 else (x0_, min(1.0, x1_ + 0.03))
        out.append((x0_, float(r[0]), x1_, min(1.0, float(r[1]) + 0.05) if float(r[1]) < 0.999 else 1.0))
    out += [tuple(float(v) for v in b) for b in (g.get("badges") or [])]
    return out


def _blur_regions(src_in: str, k: int, boxes) -> Tuple[str, str]:
    pre = ""
    for i, (x0, y0, x1, y1) in enumerate(boxes):
        t = f"{k}_{i}"
        tall = (y1 - y0) >= 0.2
        # chat text: a heavy blur; a small badge over a wall: a light one (a heavy blur turns
        # it into a flat coloured block that looks like a rendering artifact). The edges fade
        # into the picture (a hard-edged blurred box reads as a render glitch)
        blur = "gblur=sigma=26" if tall else "gblur=sigma=16"
        fe = 40   # feather, source px
        fade = (f"format=yuva420p,geq=lum='lum(X,Y)':cb='cb(X,Y)':cr='cr(X,Y)':"
                f"a='255*min(1,min(min(X,W-1-X),min(Y,H-1-Y))/{fe})'")
        if x1 >= 0.999:   # touching the frame edge: no fade on that side
            fade = fade.replace("min(X,W-1-X)", "X")
        if x0 <= 0.001:
            fade = fade.replace("min(X,W-1-X)", "W-1-X")
        if y0 <= 0.001:
            fade = fade.replace("min(Y,H-1-Y)", "H-1-Y")
        if y1 >= 0.999:
            fade = fade.replace("min(Y,H-1-Y)", "Y")
        pre += (f"[{src_in}]split=2[oa{t}][ob{t}];"
                f"[ob{t}]crop=trunc(iw*{x1 - x0:.4f}/2)*2:trunc(ih*{y1 - y0:.4f}/2)*2:trunc(iw*{x0:.4f}/2)*2:trunc(ih*{y0:.4f}/2)*2,"
                f"{blur},{fade}[oc{t}];"
                f"[oa{t}][oc{t}]overlay=trunc(main_w*{x0:.4f}/2)*2:trunc(main_h*{y0:.4f}/2)*2:format=auto[od{t}];")
        src_in = f"od{t}"
    return pre, src_in


def _overlay_xy(position: str, margin: int = 60) -> Tuple[str, str]:
    top, bottom = int(H * cb.TOP_FORBIDDEN) + 10, int(H * cb.DEAD_ZONE_Y) - 20
    return {
        "top-left": (f"{margin}", f"{top}"),
        "top-right": (f"W-w-{margin + 100}", f"{top}"),
        "bottom-left": (f"{margin}", f"{bottom}-h"),
        "bottom-right": (f"W-w-{margin + 100}", f"{bottom}-h"),
        "center": ("(W-w)/2", "(H-h)/2"),
        "top-center": ("(W-w)/2", f"{top}"),
    }.get(position or "top-right", (f"W-w-{margin + 100}", f"{top}"))


def _blur_bg(inp: str, out: str) -> str:
    return (f"[{inp}]scale={W // 4}:{H // 4}:force_original_aspect_ratio=increase,crop={W // 4}:{H // 4},"
            f"boxblur=12:2,eq=brightness=-0.10:saturation=0.85,scale={W}:{H},setsar=1[{out}]")


def _scene_chain(sc: Dict, k: int, src_in: str, out: str, work: Path) -> str:
    mode = sc["mode"]
    if mode == "speaker":
        g = sc["speaker"]
        write_sendcmd(str(work / f"sc{k}.cmd"), f"crop@c{k}", g["x"], g["y"], g["fps"])
        pad = int(g.get("pad_bottom") or 0)
        if pad > 0:  # mirrored + blurred strip below the source; it ends up under the platform UI
            # boxblur's radius must stay under a quarter of the (chroma-subsampled) strip height
            r = max(0, min(18, pad // 4 - 1))
            blur = f"boxblur={r}:2," if r >= 1 else ""
            # the strip reaches `fade` rows up into the picture and fades in over them, so the
            # sharp image melts into the blur instead of meeting it at a hard line
            fade = min(110, pad)
            fade -= fade % 2
            sh_ = pad + fade
            alpha = f"format=yuva420p,geq=lum='p(X,Y)':cb='p(X,Y)':cr='p(X,Y)':a='255*min(1,Y/{max(1, fade)})'," if fade >= 2 else ""
            pre = (f"[{src_in}]pad=iw:ih+{pad}:0:0,fillborders=bottom={pad}:mode=mirror,split=2[pq{k}][pr{k}];"
                   f"[pr{k}]crop=iw:{sh_}:0:ih-{sh_},{blur}eq=brightness=-0.10,{alpha}null[pb{k}];"
                   f"[pq{k}][pb{k}]overlay=0:main_h-overlay_h[pp{k}];")
            src_in = f"pp{k}"
        else:
            pre = ""
        if g.get("follow"):
            # the follow-cam may have to overlap the burned-in chat (to keep the streamer out of
            # the button rail) and passes stream badges: blur them, no overlay text is readable
            p2, src_in = _blur_regions(src_in, k, _follow_blur_boxes(g))
            pre += p2
        return pre + (f"[{src_in}]sendcmd=f=sc{k}.cmd,crop@c{k}=w={g['crop_w']}:h={g['crop_h']}:x={g['x'][0]}:y={g['y'][0]},"
                f"scale={W}:{H}:flags=lanczos,setsar=1,format=yuv420p[{out}]")
    if mode == "group":
        g = sc["group"]
        write_sendcmd(str(work / f"sc{k}.cmd"), f"crop@c{k}", g["x"], g["y"], g["fps"])
        return (f"[{src_in}]split=2[ga{k}][gb{k}];" + _blur_bg(f"gb{k}", f"gbg{k}") + ";"
                f"[ga{k}]sendcmd=f=sc{k}.cmd,crop@c{k}=w={g['crop_w']}:h={g['crop_h']}:x={g['x'][0]}:y={g['y'][0]},"
                f"scale={W}:{g['pic_h']}:flags=lanczos,setsar=1[gp{k}];"
                f"[gbg{k}][gp{k}]overlay=0:{g['pic_top']},format=yuv420p[{out}]")
    if mode == "pip":
        g = sc["pip"]
        x, y, w, h = g["cam_crop"]
        cx, cy, cw, ch = g["content_crop"]
        content_h = int(round(W * ch / cw / 2) * 2)
        ph = g["pane_h"]
        fit = g.get("cam_fit")
        if fit:  # whole webcam overlay, sharp, centred on a blurred fill of itself
            fx, fy, fw, fh = fit["crop"]
            cam = (f"[pa{k}]crop={fw}:{fh}:{fx}:{fy},split=2[cf{k}][cq{k}];"
                   f"[cq{k}]scale={W // 4}:{ph // 4},boxblur=10:2,eq=brightness=-0.18,scale={W}:{ph},setsar=1[cbb{k}];"
                   f"[cf{k}]scale={fit['w']}:{fit['h']}:flags=lanczos,setsar=1[cfs{k}];"
                   f"[cbb{k}][cfs{k}]overlay={fit['x']}:{fit['y']}[cam{k}];")
        else:
            sharpen = ",unsharp=5:5:0.9:5:5:0.0" if W / max(1, w) >= 2.5 else ""   # soften the 3-5x upscale
            cam = f"[pa{k}]crop={w}:{h}:{x}:{y},scale={W}:{ph}:flags=lanczos{sharpen},setsar=1[cam{k}];"
        cwo = int(g.get("content_w") or W)
        content_h = int(g.get("content_h") or content_h)
        return (f"[{src_in}]split=3[pa{k}][pb{k}][pc{k}];"
                + _blur_bg(f"pc{k}", f"bg{k}") + ";" + cam +
                f"[pb{k}]crop={cw}:{ch}:{cx}:{cy},scale={cwo}:{content_h}:flags=lanczos,setsar=1[ct{k}];"
                f"[bg{k}][ct{k}]overlay={(W - cwo) // 2}:{g['content_top']}[m{k}];"
                f"[m{k}][cam{k}]overlay=0:0,drawbox=x=0:y={ph - 2}:w={W}:h=4:color=black@0.85:t=fill,format=yuv420p[{out}]")
    if mode == "multi":
        g = sc["multi"]
        ph = g["pane_h"]
        (x0, y0, w0, h0), (x1, y1, w1, h1) = g["crops"][:2]
        bottom = f"crop={w1}:{h1}:{x1}:{y1}"
        pre = ""
        if sc.get("follow"):   # same as the full follow-cam: no readable chat or badges in either pane
            pre, src_in = _blur_regions(src_in, k, _follow_blur_boxes(sc.get("speaker") or {}))
        top = f"crop={w0}:{h0}:{x0}:{y0}"
        if g.get("dyn"):   # follow split: one pane follows the streamer
            d = g["dyn"]
            write_sendcmd(str(work / f"sc{k}.cmd"), f"crop@m{k}", d["x"], d["y"], d["fps"])
            if g.get("dyn_pane", 1) == 0:
                top = f"sendcmd=f=sc{k}.cmd,crop@m{k}=w={w0}:h={h0}:x={d['x'][0]}:y={d['y'][0]}"
            else:
                bottom = f"sendcmd=f=sc{k}.cmd,crop@m{k}=w={w1}:h={h1}:x={d['x'][0]}:y={d['y'][0]}"
        return pre + (f"[{src_in}]split=2[ma{k}][mb{k}];"
                f"[ma{k}]{top},scale={W}:{ph}:flags=lanczos,setsar=1[mt{k}];"
                f"[mb{k}]{bottom},scale={W}:{H - ph}:flags=lanczos,setsar=1[mbo{k}];"
                f"[mt{k}][mbo{k}]vstack=inputs=2,drawbox=x=0:y={ph - 3}:w={W}:h=6:color=black@0.9:t=fill,format=yuv420p[{out}]")
    g = sc["screen"]
    cx, cy, cw, ch = g["content_crop"]
    ow = int(g.get("content_w", W))
    content_h = int(round(ow * ch / cw / 2) * 2)
    return (f"[{src_in}]split=2[sa{k}][sb{k}];" + _blur_bg(f"sb{k}", f"sbg{k}") + ";"
            f"[sa{k}]crop={cw}:{ch}:{cx}:{cy},scale={ow}:{content_h}:flags=lanczos,setsar=1[sct{k}];"
            f"[sbg{k}][sct{k}]overlay={int(g.get('content_left', 0))}:{g['content_top']},format=yuv420p[{out}]")


def _same_static(a: Dict, b: Dict) -> bool:
    if a["mode"] != b["mode"] or a["mode"] in ("speaker", "group"):
        return False
    key = a["mode"]
    return json.dumps(a.get(key), sort_keys=True) == json.dumps(b.get(key), sort_keys=True)


def render_groups(plan: Dict) -> List[Dict]:
    """Merge consecutive scenes with identical static geometry (fewer filter branches)."""
    groups: List[Dict] = []
    for sc in plan["scenes"]:
        if groups and _same_static(groups[-1], sc):
            groups[-1] = {**groups[-1], "t1": sc["t1"]}
        else:
            groups.append(dict(sc))
    return groups


def video_graph(plan: Dict, work: Path) -> str:
    groups = render_groups(plan)
    if len(groups) == 1:
        return _scene_chain(groups[0], 0, "0:v", "base", work)
    parts = [f"[0:v]split={len(groups)}" + "".join(f"[in{k}]" for k in range(len(groups)))]
    for k, g in enumerate(groups):
        hold = float(g.get("hold_start") or 0.0)
        if 0.0 < hold < (g["t1"] - g["t0"]) * 0.5:
            # the stream was still animating into this layout: hold its first good frame instead
            # (the audio runs on; only the picture waits)
            parts.append(f"[in{k}]trim=start={g['t0'] + hold:.3f}:end={g['t1']:.3f},setpts=PTS-STARTPTS,"
                         f"tpad=start_duration={hold:.3f}:start_mode=clone[tr{k}]")
        else:
            parts.append(f"[in{k}]trim=start={g['t0']:.3f}:end={g['t1']:.3f},setpts=PTS-STARTPTS[tr{k}]")
        parts.append(_scene_chain(g, k, f"tr{k}", f"v{k}", work))
    parts.append("".join(f"[v{k}]" for k in range(len(groups))) + f"concat=n={len(groups)}:v=1:a=0[base]")
    return ";".join(parts)


# --------------------------------------------------------------------------- text placement

def _out_at_or_after(t: float, keep: List[Tuple[float, float]]) -> float:
    acc = 0.0
    for a, b in keep:
        if t <= a:
            return acc
        if t <= b:
            return acc + (t - a)
        acc += b - a
    return acc


def _out_to_clip(t: float, keep: List[Tuple[float, float]]) -> float:
    acc = 0.0
    for a, b in keep:
        if t <= acc + (b - a):
            return a + (t - acc)
        acc += b - a
    return keep[-1][1] if keep else t


def _absorb_sliver_scenes(plan: Dict, keep: List[Tuple[float, float]], log=print, min_out: float = 0.4) -> None:
    """A scene the cuts leave only a few frames of (a source cut right at an editor cut) would flash
    its own crop for 1-2 frames, under captions placed for its neighbour: its neighbour takes its time."""
    sc = plan.get("scenes") or []
    total = sum(b - a for a, b in keep)

    def out_len(s):
        o0 = _out_at_or_after(s["t0"], keep)
        o1 = _out_at_or_after(s["t1"], keep) if s["t1"] < plan["duration"] - 1e-3 else total
        return max(0.0, o1 - o0)

    i = 0
    while len(sc) > 1 and i < len(sc):
        if out_len(sc[i]) >= min_out:
            i += 1
            continue
        prev_ok, next_ok = i > 0, i + 1 < len(sc)
        use_prev = prev_ok and (not next_ok or out_len(sc[i - 1]) >= out_len(sc[i + 1]))
        if use_prev:
            sc[i - 1]["t1"] = sc[i]["t1"]
            sc[i - 1].setdefault("faces_out", []).extend(sc[i].get("faces_out", []))
        else:
            sc[i + 1]["t0"] = sc[i]["t0"]
            sc[i + 1]["faces_out"] = sc[i].get("faces_out", []) + sc[i + 1].get("faces_out", [])
        log(f"[render] a {out_len(sc[i]):.2f}s sliver scene ({sc[i].get('mode')}) joins the "
            f"{'previous' if use_prev else 'next'} scene: no 1-frame crop flash")
        sc.pop(i)


def text_positions(plan: Dict, keep: List[Tuple[float, float]], style: Dict) -> Tuple[List[Dict], List[Tuple[float, List]]]:
    """Per-scene caption/hook y (output px) and face boxes on the output timeline."""
    lc = playbook.section("layouts")
    pb = playbook.section("captions")
    size = float(style.get("font_size", pb.get("font_size", 80)))
    box_h = size + 2 * (float(pb.get("outline", 6)) + size * 0.06) + float(pb.get("shadow", 3))
    hook_h = float(pb.get("hook_font_size", 56)) + 28
    dead_y, top_y = H * cb.DEAD_ZONE_Y, H * cb.TOP_FORBIDDEN
    pos = style.get("position_pct")
    try:
        user_y = None if pos in (None, "", "auto") else float(pos) * H / 100.0
    except (TypeError, ValueError):
        user_y = None
    scenes_out, faces_out = [], []
    total = sum(b - a for a, b in keep)
    for sc in plan["scenes"]:
        o0 = _out_at_or_after(sc["t0"], keep)
        o1 = _out_at_or_after(sc["t1"], keep) if sc["t1"] < plan["duration"] - 1e-3 else total
        sc["out_start"], sc["out_end"] = round(o0, 3), round(max(o0, o1), 3)
        fo = []
        for t, boxes in sc.get("faces_out", []):
            ot = map_time(t, keep)
            if ot is not None:
                fo.append((round(ot, 3), boxes))
        exp = [cb.expand_face(tuple(b)) for _, bs in fo for b in bs]
        mode = sc["mode"]
        if mode == "pip":
            ph = sc["pip"]["pane_h"]
            cy = max(ph + box_h / 2 + 18, H * lc["pip_split"].get("caption_center_pct", 42.5) / 100.0)
            hy = max(cy + box_h / 2 + hook_h / 2 + 6, H * lc["pip_split"].get("hook_center_pct", 49.5) / 100.0)
            g = sc["pip"]
            ccw, cch = g["content_crop"][2], g["content_crop"][3]
            top = int(max(g["content_top"], cy + box_h / 2 + 20))
            avail = int(dead_y - 8 - top)              # keep the shared screen above the platform UI
            ch_out = W * cch / ccw
            if ch_out > avail:
                g["content_h"] = int(avail // 2 * 2)
                g["content_w"] = int(avail * ccw / cch // 2 * 2)
            g["content_top"] = top
            # a face inside the shared screen cannot have hair above the screen's top edge: clip
            # content faces so their expanded box (expand_face adds 28% on top) stops at content_top
            clipped = []
            for ot, bs in fo:
                nb = []
                for b in bs:
                    b = list(b)
                    if b[1] >= ph:
                        b[1] = max(b[1], (top + 0.28 * b[3]) / 1.28)
                        if b[1] >= b[3]:
                            continue
                    nb.append(b)
                clipped.append((ot, nb))
            fo = clipped
        elif mode == "group":  # captions just under the picture, hook over its top
            g = sc["group"]
            cy = min(g["pic_top"] + g["pic_h"] + box_h / 2 + 16, dead_y - box_h / 2 - 6)
            hy = max(top_y + hook_h / 2 + 4, g["pic_top"] - hook_h / 2 - 10)
        elif mode == "multi":
            # just above the pane seam, over the upper person's chest: text lying across the seam
            # reads as a mistake and hides where one shot ends and the other starts
            seam = float((sc.get("multi") or {}).get("pane_h") or H / 2)
            cy = seam - box_h / 2 - float(lc["multi"].get("caption_gap_above_seam_px", 16))
            hy = seam + hook_h / 2 + 16
        elif mode == "speaker":
            sp = lc["speaker"]
            chin = max((b[3] for b in exp), default=H * 0.55)
            want = chin + H * sp.get("caption_gap_below_chin_pct", 4) / 100.0 + box_h / 2
            lo_pref = H * sp.get("caption_preferred_center_pct", [64, 74])[0] / 100.0
            cy = min(max(want, lo_pref), dead_y - box_h / 2 - 6)
            head = min((b[1] for b in exp), default=H * 0.3)
            if head - top_y >= hook_h + 24:
                hy = top_y + (head - top_y) / 2
            else:
                hy = cy + box_h / 2 + hook_h / 2 + 8
        else:
            cy = H * lc["screen"].get("caption_center_pct", 72) / 100.0
            hy = top_y + hook_h / 2 + 30
        if user_y is not None:  # live caption-Y slider from the Quick-Fix editor (still face-checked in build_ass)
            cy = min(max(user_y, top_y + box_h / 2 + 4), dead_y - box_h / 2 - 6)
        faces_out.extend(fo)
        sc["caption_y"], sc["hook_y"] = round(cy, 1), round(hy, 1)
        scenes_out.append({"out_start": sc["out_start"], "out_end": sc["out_end"], "caption_y": cy, "hook_y": hy, "mode": mode,
                           "seam": seam if mode == "multi" else None})
    return scenes_out, faces_out


# --------------------------------------------------------------------------- guard

def verify_render(path: str, plan: Dict, report: Sequence[Dict], log=print, check_silence: bool = True,
                  allow_silence: Sequence[Tuple[float, float]] = (),
                  segs: Optional[Sequence[Tuple[float, float]]] = None) -> Dict:
    """Sample the rendered clip every 0.5 s and check framing, overlap, dead air."""
    from .framing import get_detector
    det = get_detector()
    info = ff.media_info(path)
    dur = info["duration"]
    captions = [r for r in report if r.get("box") and not r.get("skipped")]
    speech = [(r["start"], r["end"]) for r in report if r.get("kind") == "caption"]
    samples = []
    for t, fr in layout_mod.iter_frames(path, 0.0, dur, 4.0, 720):
        faces = []
        dets_all = det.detect(fr, min_w=0.022)
        if not any(f.w >= 0.05 for f in dets_all):
            # a face filling half the frame (a TV close-up) is past the detector's largest anchor at
            # this size and reads as "no face": look again at half the size
            import cv2
            dets_all = dets_all + [f for f in det.detect(cv2.resize(fr, (fr.shape[1] // 2, fr.shape[0] // 2)), min_w=0.05)
                                   if f.w >= 0.2]
        dets = [f for f in dets_all if f.w >= 0.05]
        strong = [f for f in dets if f.score >= 0.7]
        # one frame's miss of a plainly visible face (mid-blink, headset, motion blur) is not a lost
        # speaker: with nothing strong, accept a confident-enough face of a real size
        for f in strong or [f for f in dets if f.score >= 0.5 and f.w >= 0.08]:
            x0, y0 = (f.cx - f.w / 2) * W, (f.cy - f.h / 2) * H
            faces.append((x0, y0, x0 + f.w * W, y0 + f.h * H))
        faces = cb.drop_body_false_positives(faces)
        sc = next((s for s in plan["scenes"] if s.get("out_start", 0) - 1e-6 <= t < s.get("out_end", 1e9)), plan["scenes"][-1])
        seam = float((sc.get("multi") or {}).get("pane_h") or 0) if sc["mode"] == "multi" else 0.0
        speaking = any(a - 0.1 <= t <= b + 0.1 for a, b in speech) if speech else True
        if speaking and sc.get("follow") and segs:
            # follow-cam: the streamer may turn away or run off (the body tracker keeps the crop on
            # him); a face is only expected where the source itself showed one inside the crop
            ct = _out_to_clip(t, list(segs))
            near = [fb for st, fb in sc.get("faces_out", []) if abs(st - ct) <= 0.3]
            # only faces big enough for this guard's own detector (min_w 0.05) can be expected
            if near and not any(b[2] - b[0] >= 0.06 * W for fb in near for b in fb):
                speaking = False
            trk = (sc.get("speaker") or {}).get("track") or []
            if trk:   # the tracker only had his body here (back to the camera): no face to show
                tt, src_ = min(trk, key=lambda p: abs(p[0] - ct))
                if abs(tt - ct) <= 0.4 and src_ != "face":
                    speaking = False
        if speaking and not sc.get("follow") and segs and sc.get("src_faces"):
            # the source itself had no face here (hands over it, turned away): not the crop's fault
            ct = _out_to_clip(t, list(segs))
            near = [n for st, n in sc["src_faces"] if abs(st - ct) <= 0.3]
            if near and not any(near):
                speaking = False
        active = [r["box"] for r in captions if r["start"] <= t < r["end"]]
        # overlap counts every clear face, also a small one in the back row (QA counts them too)
        small = [((f.cx - f.w / 2) * W, (f.cy - f.h / 2) * H, (f.cx + f.w / 2) * W, (f.cy + f.h / 2) * H)
                 for f in dets_all if f.w < 0.05 and f.score >= 0.8]
        samples.append({"t": round(t, 2), "scene": sc["index"], "mode": sc["mode"], "faces": [tuple(round(v) for v in b) for b in faces],
                        "small_faces": [tuple(round(v) for v in b) for b in small],
                        "speaking": speaking, "active": active, "seam": seam,
                        # a follow-cam keeps the streamer whole; bystanders at the sides of a 9:16 crop
                        # are always cut, so there it only matters that some face is fully inside
                        # (a speaker crop likewise: the person beside the speaker is cut at the side)
                        "edge_cut": (all(b[0] < 2 or b[2] > W - 2 for b in faces) if sc.get("follow") or sc["mode"] == "speaker"
                                     else any(b[0] < 2 or b[2] > W - 2 for b in faces))})
    for s, (_, bs) in zip(samples, cb.drop_flicker_torsos([(s["t"], s["faces"]) for s in samples])):
        s["faces"] = bs
        s["overlap"] = cb.any_overlap(s.pop("active"), [cb.expand_in_pane(b, s["seam"]) for b in bs + s["small_faces"]])
    expected = [s for s in samples if s["mode"] != "screen" and s["speaking"]]
    visible = sum(1 for s in expected if s["faces"] and not s["edge_cut"])
    vis_ratio = visible / len(expected) if expected else 1.0
    miss = [s["t"] for s in expected if not (s["faces"] and not s["edge_cut"])]
    if miss and vis_ratio < 0.9:
        log(f"[guard] no full face while someone speaks at {miss[:14]}")
    per_scene: Dict[int, List[int]] = {}
    for s in expected:
        d = per_scene.setdefault(s["scene"], [0, 0])
        d[0] += 1
        d[1] += 1 if s["faces"] and not s["edge_cut"] else 0
    failing_scenes = sorted(k for k, (n, ok) in per_scene.items() if n >= 3 and ok / n < 0.9 and n - ok >= 2)
    overlaps = [s["t"] for s in samples if s["overlap"]]
    sil = (measured_silences(path, 0.0, dur, 0.45, -35.0, loudnorm=False) + relative_quiet_gaps(path)) if check_silence else []
    s0 = min((a for a, _ in speech), default=0.0)
    s1 = max((b for _, b in speech), default=dur)
    inner = [(round(a, 2), round(b, 2)) for a, b in sil if a > s0 + 0.05 and b < s1 - 0.05
             and not any(ha - 0.3 <= a and b <= hb + 0.3 for ha, hb in allow_silence)]
    zone = [r["text"] for r in captions if r.get("zone")]
    uncaptioned = _uncaptioned_loud(path, dur, [(r["start"], r["end"]) for r in captions if r.get("kind") == "caption"])
    if uncaptioned:   # a scream or laugh is fine uncaptioned; missed speech is not: flag it for review
        log(f"[guard] warning: loud audio with no captions at {uncaptioned} (reaction, or speech the transcript missed?)")
    out = {"samples": len(samples), "face_visible_ratio": round(vis_ratio, 3), "failing_scenes": failing_scenes,
           "overlap_times": overlaps, "inner_silences": inner, "zone_violations": zone, "uncaptioned_loud": uncaptioned,
           "max_words_per_flash": max((r.get("words", 0) for r in captions if r.get("kind") == "caption"), default=0),
           "face_samples": [(s["t"], s["faces"] + s.get("small_faces", [])) for s in samples
                            if s["faces"] or s.get("small_faces")]}
    out["ok"] = vis_ratio >= 0.9 and not failing_scenes and not overlaps and not inner and not zone
    log(f"[guard] face visible {vis_ratio * 100:.0f}% of speaking face-scene samples, overlaps={len(overlaps)}, "
        f"inner silences={len(inner)}, zone={len(zone)} -> {'PASS' if out['ok'] else 'FAIL'}")
    if overlaps or inner:
        log(f"[guard]   overlaps at {overlaps[:8]}  inner silences {inner[:6]}")
    return out


# --------------------------------------------------------------------------- main

def safe_name(s: str, maxlen: int = 48) -> str:
    s = re.sub(r"[^\w\- ]+", "", s or "").strip().replace(" ", "_")
    return (s[:maxlen] or "clip").strip("_") or "clip"


def _encode(cmd: List[str], out_dur: float, encoder: str, rcfg: Dict, work: Path, progress, cancel, log,
            p0: float, p1: float) -> str:
    def on_p(p: float) -> None:
        progress(p0 + (p1 - p0) * p, f"Encoding {int(p * 100)}%")
    try:
        ff.run_with_progress(cmd, out_dur, on_p, cancel, cwd=str(work))
        return encoder
    except RuntimeError:
        if encoder != "h264_nvenc":
            raise
        log("[render] NVENC failed, retrying with libx264")
        i, j = cmd.index("-c:v"), cmd.index("-r")
        cmd[:] = cmd[:i] + ff.encoder_args("libx264", int(rcfg.get("crf", 20))) + cmd[j:]
        ff.run_with_progress(cmd, out_dur, on_p, cancel, cwd=str(work))
        return "libx264"


def _select_expr(segs: List[Tuple[float, float]], fps: float = 0.0) -> str:
    """With fps, segment bounds sit on the frame grid and each keeps exactly (b-a)*fps frames
    (half-open, shifted half a frame), so the rendered timeline matches the planned one; an
    inclusive between() gains/loses a frame per segment and the layout drifts off the captions."""
    if fps:
        h = 0.5 / fps
        return "+".join(f"between(t\\,{a - h:.4f}\\,{b - h:.4f})" for a, b in segs)
    return "+".join(f"between(t\\,{a:.3f}\\,{b:.3f})" for a, b in segs)


def render_clip(spec: Dict, progress: ProgressFn = _noop, cancel: Optional[threading.Event] = None,
                log: Callable[[str], None] = print) -> Dict:
    """Render one clip. Returns {path, meta_path, txt_path, metadata, probe, guard, ...}."""
    settings = get_settings()
    rcfg = {**settings["render"], **(spec.get("render") or {})}
    style = {**settings["subtitles"], **(spec.get("subtitles") or {})}
    preset = spec.get("preset") or {}
    source = spec["source_path"]
    start, end = float(spec["start"]), float(spec["end"])
    if end <= start:
        raise ValueError("end must be after start")
    info = ff.media_info(source)
    end = min(end, info["duration"] or end)
    dur = end - start
    fps = int(spec.get("fps") or rcfg.get("fps") or 30)
    layout = layout_mod.normalize_layout(spec.get("layout") or preset.get("layout") or rcfg.get("layout") or "auto")
    vocab = playbook.section("vocabulary")
    words: List[Dict] = normalize_tokens(spec.get("words") or [], {**(vocab.get("corrections") or {}), **(spec.get("corrections") or {})})
    # never start or end inside a word: a clip that ends on half of "care" reads as a cut-off
    if words:
        tail = [w for w in words if w["start"] < end - 0.02 < w["end"] - 0.05]
        if tail and tail[0]["start"] - 0.03 > start + 1.0:
            log(f"[render] end {end:.2f} cuts '{tail[0]['word']}' -> ending before it at {tail[0]['start'] - 0.03:.2f}")
            end = tail[0]["start"] - 0.03
        head = [w for w in words if w["start"] + 0.05 < start < w["end"]]
        if head:  # mostly inside the clip: take the whole word; mostly before it: start after it
            w0 = head[0]
            if w0["end"] - start >= 0.5 * (w0["end"] - w0["start"]):
                start = max(0.0, w0["start"] - 0.03)
            else:
                start = w0["end"]
        # never end on the first word(s) of a sentence that continues past the end ("...existed. This")
        inside = [w for w in words if start <= w["start"] and w["end"] <= end + 0.05]
        after = [w for w in words if w["start"] >= end - 0.02]
        if inside and after and after[0]["start"] - inside[-1]["end"] < 0.8 \
                and not re.search(r"[.!?…]$", inside[-1]["word"].strip()):
            k = max((i for i, w in enumerate(inside) if re.search(r"[.!?…]$", w["word"].strip())), default=None)
            if k is not None and len(inside) - 1 - k <= 3 and inside[k]["end"] - start > 8.0:
                new_end = min(inside[k]["end"] + 0.25, inside[k + 1]["start"] - 0.03)
                log(f"[render] end {end:.2f} would start a new sentence ('{inside[k + 1]['word']}') -> ending at {new_end:.2f}")
                end = new_end
        dur = end - start

    out_dir = Path(spec.get("out_dir") or ".")
    out_dir.mkdir(parents=True, exist_ok=True)
    base = spec.get("name") or safe_name(spec.get("title") or "clip")
    out_path = out_dir / f"{base}.mp4"

    work = Path(tempfile.mkdtemp(prefix="clipengine_"))
    try:
        progress(0.02, "Analysing scenes & framing")
        if words and info.get("has_audio") and rcfg.get("repair_asr", True) and spec.get("rehear", True) \
                and not spec.get("words_edited"):
            # collapsed / missing words over audible speech: re-hear just those spans
            from .transcriber import repair_words
            hint = ", ".join(x for x in (spec.get("hook_text"), spec.get("title")) if x)
            words = repair_words(source, start, end - start, list(words), hint=hint, log=log)
        # a word mostly outside the window belongs to the neighbouring sentence: no caption for its sliver
        words = [w for w in words if min(w["end"], end) - max(w["start"], start) >= 0.5 * max(0.0, w["end"] - w["start"])
                 and start - 0.02 <= (w["start"] + w["end"]) / 2 <= end + 0.02]
        speech = [(w["start"] - start, w["end"] - start) for w in words if w["end"] > start and w["start"] < end]
        plan = layout_mod.analyze(source, start, end, info["width"], info["height"], facecam_box=spec.get("facecam_box"),
                                  force_mode=layout, overrides=spec.get("scene_overrides"), cancel=cancel, log=log, speech=speech,
                                  hard_cuts=[(float(a) - start, float(b) - start) for a, b in (spec.get("cuts") or [])])
        if cancel is not None and cancel.is_set():
            raise ff.CancelledError("cancelled")
        progress(0.12, "Finding dead air")
        extra_cuts: List[Tuple[float, float]] = []
        if rcfg.get("trim_silence", True) and info["has_audio"]:
            extra_cuts = _cuts_from_silence(measured_silences(source, start, dur, 0.4, -35.0, bool(rcfg.get("loudnorm", True))))
            # a quiet word under the level threshold ("...two, one." said softly) is still speech
            extra_cuts = _spare_words(extra_cuts, words, start)
        max_sil = float(rcfg.get("max_silence_s", 0.3))
        pad = float(rcfg.get("silence_pad_s", 0.08))
        loud: List[Tuple[float, float]] = []
        zeros: List[Tuple[float, float]] = []
        if rcfg.get("trim_silence", True) and info["has_audio"]:
            gaps = audio_gaps(source, start, dur, words)
            if rcfg.get("keep_loud_reactions", True):
                loud = gaps["loud"]
                if loud:
                    log(f"[render] keeping {sum(b - a for a, b in loud):.1f}s of loud non-speech (reactions) inside word gaps")
            extra_cuts = sorted(extra_cuts + _cuts_from_silence(gaps["quiet"], 0.06))
            zeros = gaps["zeros"]
            if zeros:
                log(f"[render] source audio dropout(s) cut: {zeros}")
        if rcfg.get("cut_transitions", True):
            # the stream's own slide/wipe between layouts belongs to neither crop: drop it when
            # nobody is mid-word (a cut there is invisible; the wipe frames are not)
            for a_, b_ in plan.get("transitions") or []:
                if not any(min(b_, w["end"] - start) - max(a_, w["start"] - start) > 0.3 * max(0.05, w["end"] - w["start"])
                           for w in words) or _quiet_span(source, start, dur, words, a_, b_):
                    extra_cuts = sorted(extra_cuts + [(float(a_), float(b_))])
                    log(f"[render] stream transition {a_:.2f}-{b_:.2f}s cut (no speech over it)")
        extra_faces: List[Tuple[float, List]] = []
        guard: Dict = {}
        encoder = ff.pick_encoder(rcfg.get("encoder", "auto"))
        attempts: List[Dict] = []
        gate_replanned = False
        crowd_replanned = False
        user_cuts = sorted((max(0.0, float(a) - start), min(dur, float(b) - start)) for a, b in (spec.get("cuts") or [])
                           if float(b) > float(a) and float(b) > start and float(a) < end)
        holds = sorted((max(0.0, float(a) - start), min(dur, float(b) - start)) for a, b in (spec.get("holds") or [])
                       if float(b) > float(a) and float(b) > start and float(a) < end)
        rehear_cache: Dict[Tuple, Optional[List[Dict]]] = {}
        for attempt in range(1, 4):
            segs = [(0.0, dur)]
            if rcfg.get("trim_silence", True) and (words or extra_cuts):
                segs = keep_segments(words, start, end, max_sil, pad, extra_cuts, loud, zeros)
            for ua, ub in user_cuts:  # editor cuts (e.g. a rambling middle) are applied exactly
                segs = [p for a, b in segs for p in ((a, min(b, ua)), (max(a, ub), b)) if p[1] - p[0] >= 0.12]
            if holds:  # editor holds (a silent visual beat, e.g. the screen-share punchline) are always kept
                merged_ = []
                for a, b in sorted(list(segs) + holds):
                    if merged_ and a <= merged_[-1][1] + 0.12:
                        merged_[-1] = (merged_[-1][0], max(merged_[-1][1], b))
                    else:
                        merged_.append((a, b))
                segs = merged_
            if info["has_audio"] and words and rcfg.get("trim_silence", True):
                segs = extend_to_decay(source, start, dur, segs, words)   # never chop the end of a word
            # frame-exact segment bounds: video frame counts and the caption/scene timeline then agree
            segs = [(round(a * fps) / fps, round(b * fps) / fps) for a, b in segs]
            segs = [(a, b) for a, b in segs if b - a >= 1.0 / fps]
            out_dur = sum(b - a for a, b in segs)
            trimmed = dur - out_dur
            log(f"[render] attempt {attempt}: {dur:.1f}s -> {out_dur:.1f}s ({trimmed:.1f}s dead air removed, {len(segs)} segments)")

            _absorb_sliver_scenes(plan, segs, log)
            scenes_out, faces_out = text_positions(plan, segs, style)
            placement = Placement(scenes_out, faces_out + extra_faces)
            out_words = remap_words(words, start, segs, pin_ranges=list(extra_cuts) + list(zeros),
                                    hard_cuts=user_cuts) if words else []
            if out_words and info["has_audio"] and rcfg.get("rehear_captions", True) and spec.get("rehear", True) \
                    and not spec.get("words_edited"):
                key = tuple(segs)
                if key not in rehear_cache:
                    from .transcriber import rehear_words
                    hint = ", ".join(x for x in (spec.get("hook_text"), spec.get("title")) if x)
                    rehear_cache[key] = rehear_words(source, start, list(segs), hint=hint, log=log)
                heard = rehear_cache[key]
                # trust the re-heard words unless that pass clearly failed (far fewer words)
                if heard and len(heard) >= 0.7 * len(out_words):
                    # ... but where it heard nothing over a stretch the transcript has words for
                    # (shouts over crowd noise), keep the transcript's words there
                    merged = list(heard)
                    hs = sorted(heard, key=lambda w: w["start"])
                    gaps = [(a_["end"], b_["start"]) for a_, b_ in zip(hs, hs[1:]) if b_["start"] - a_["end"] >= 0.5]
                    gaps = ([(0.0, hs[0]["start"])] if hs and hs[0]["start"] >= 0.5 else []) + gaps
                    fill = [w for w in out_words if any(g0 - 0.05 <= w["start"] and w["end"] <= g1 + 0.05 for g0, g1 in gaps)]
                    merged = sorted(merged + fill, key=lambda w: w["start"])
                    log(f"[rehear] captions from the cut audio: {len(heard)} words (transcript had {len(out_words)})"
                        + (f", {len(fill)} kept from the transcript where the re-hear was silent" if fill else ""))
                    # a prompted pass can echo the hook over noise; whisper also splits "y'all" -> "y" "'all"
                    from .transcriber import drop_prompt_echo, drop_unanchored, undo_noise_loops, drop_weak_inserts, restore_reference_gaps, drop_stock_phrases, borrow_punctuation
                    merged = drop_prompt_echo(merged, ", ".join(x for x in (spec.get("hook_text"), spec.get("title")) if x),
                                              out_words, log=log)
                    merged = drop_stock_phrases(merged, out_words, log=log)
                    merged = drop_unanchored(merged, out_words, log=log)
                    merged = undo_noise_loops(merged, out_words, log=log)
                    merged = drop_weak_inserts(merged, out_words, log=log)
                    merged = restore_reference_gaps(merged, out_words, log=log)
                    merged = borrow_punctuation(merged, out_words)
                    from .subtitles import collapse_restarts
                    out_words = collapse_restarts(normalize_tokens(merged, {**(vocab.get("corrections") or {}), **(spec.get("corrections") or {})}))
            hook_text = (spec.get("hook_text") or "") if rcfg.get("hook_banner", True) else ""
            disclosure = preset.get("disclosure") or {}
            disc_text = (disclosure.get("text") or "Paid partnership") if disclosure.get("enabled") and disclosure.get("overlay", True) else ""
            report: List[Dict] = []
            # a letterboxed clip (one picture band over a blurred fill: a two-shot or a screen) has
            # a free band above the picture the whole time: the hook stays there as a title bar,
            # so the setup ("RDJ ended Kai's stream") is still on screen when the payoff lands
            hook_secs = float(spec.get("hook_seconds") or rcfg.get("hook_seconds", 3.0))
            if (not spec.get("hook_seconds") and plan["scenes"]
                    and all(sc["mode"] == "screen" and sc.get("twoshot") for sc in plan["scenes"])):
                hook_secs = out_dur
            ass = build_ass(out_words, out_dur, style, hook_text=hook_text, hook_seconds=hook_secs,
                            disclosure_text=disc_text, placement=placement, report=report)
            (work / "subs.ass").write_text(ass, encoding="utf-8")
            pre_overlap = [r for r in report if r.get("face_overlap")]
            hook_skipped = any(r.get("kind") == "hook" and r.get("skipped") for r in report)
            if hook_skipped:
                log("[render] math gate: hook banner has no face-free band")
            if pre_overlap or hook_skipped:
                if pre_overlap:
                    log(f"[render] math gate: {len(pre_overlap)} caption(s) could not avoid a face")
                if not gate_replanned and any(s["mode"] == "speaker" for s in plan["scenes"]):
                    gate_replanned = True
                    log("[render] math gate -> re-planning speaker scenes with a wider crop (smaller face, more free space)")
                    plan = layout_mod.analyze(source, start, end, info["width"], info["height"], facecam_box=spec.get("facecam_box"),
                                              force_mode=layout, overrides=spec.get("scene_overrides"), zoom_cap=1.0,
                                              cancel=cancel, log=log, speech=speech,
                                  hard_cuts=[(float(a) - start, float(b) - start) for a, b in (spec.get("cuts") or [])])
                    scenes_out, faces_out = text_positions(plan, segs, style)
                    placement = Placement(scenes_out, faces_out + extra_faces)
                    report = []
                    ass = build_ass(out_words, out_dur, style, hook_text=hook_text, hook_seconds=hook_secs,
                                    disclosure_text=disc_text, placement=placement, report=report)
                    (work / "subs.ass").write_text(ass, encoding="utf-8")
                    log(f"[render] math gate after re-plan: {sum(1 for r in report if r.get('face_overlap'))} caption(s) touching a face, "
                        f"hook {'placed' if not any(r.get('kind') == 'hook' and r.get('skipped') for r in report) else 'skipped'}")
                over = [r for r in report if r.get("face_overlap")]
                # a short cutaway split full of faces (a crowd reacting) leaves no face-free band for
                # the caption: show that shot whole in the frame instead, with room above and below
                crowd = sorted({sc["index"] for sc in plan["scenes"] if sc["mode"] == "multi"
                                and sc["t1"] - sc["t0"] <= 3.5
                                and any(sc.get("out_start", 0) - 0.05 <= (r["start"] + r["end"]) / 2 < sc.get("out_end", 0) + 0.05
                                        for r in over)})
                if crowd and not crowd_replanned:
                    crowd_replanned = True
                    ov = dict(spec.get("scene_overrides") or {})
                    for k in crowd:
                        ov.setdefault(str(k), "screen")
                    spec["scene_overrides"] = ov
                    log(f"[render] math gate -> short crowded split(s) {crowd} shown whole (no face-free caption band)")
                    plan = layout_mod.analyze(source, start, end, info["width"], info["height"], facecam_box=spec.get("facecam_box"),
                                              force_mode=layout, overrides=ov, zoom_cap=1.0 if gate_replanned else None,
                                              cancel=cancel, log=log, speech=speech,
                                              hard_cuts=[(float(a) - start, float(b) - start) for a, b in (spec.get("cuts") or [])])
                    scenes_out, faces_out = text_positions(plan, segs, style)
                    placement = Placement(scenes_out, faces_out + extra_faces)
                    report = []
                    ass = build_ass(out_words, out_dur, style, hook_text=hook_text, hook_seconds=hook_secs,
                                    disclosure_text=disc_text, placement=placement, report=report)
                    (work / "subs.ass").write_text(ass, encoding="utf-8")
                    log(f"[render] math gate after crowd re-plan: {sum(1 for r in report if r.get('face_overlap'))} caption(s) touching a face")

            inputs = ["-ss", f"{start:.3f}", "-t", f"{dur:.3f}", "-i", source]
            graph = [video_graph(plan, work)]
            chain = f"[base]fps={fps}"
            if len(segs) > 1 or segs[0] != (0.0, dur):
                chain += f",select='{_select_expr(segs, fps)}',setpts=N/({fps}*TB)"
            chain += ",ass=subs.ass"
            wm = (preset.get("watermark") or {})
            wm_path = wm.get("path")
            has_wm = bool(wm_path and os.path.exists(wm_path))
            if has_wm:
                shutil.copy2(wm_path, work / ("wm" + Path(wm_path).suffix.lower()))
                inputs += ["-loop", "1", "-i", "wm" + Path(wm_path).suffix.lower()]
                chain += "[vsub]"
                graph.append(chain)
                scale_w = int(W * float(wm.get("scale", 0.2)))
                opacity = max(0.0, min(1.0, float(wm.get("opacity", 0.85))))
                x, y = _overlay_xy(wm.get("position", "top-right"))
                graph.append(f"[1:v]format=rgba,scale={scale_w}:-1,colorchannelmixer=aa={opacity:.2f}[wm]")
                graph.append(f"[vsub][wm]overlay={x}:{y}:shortest=1,format=yuv420p[vout]")
            else:
                chain += ",format=yuv420p[vout]"
                graph.append(chain)

            audio_idx = len([i for i in inputs if i == "-i"])
            if info["has_audio"]:
                a = "[0:a]aresample=48000"
                if len(segs) > 1 or segs[0] != (0.0, dur):
                    a += f",aselect='{_select_expr(segs, fps)}',asetpts=N/SR/TB"
            else:
                inputs += ["-f", "lavfi", "-t", f"{out_dur:.3f}", "-i", "anullsrc=r=48000:cl=stereo"]
                a = f"[{audio_idx}:a]anull"
            if rcfg.get("level_speech", True) and info["has_audio"]:
                # lift quiet lines (an off-mic answer) toward the rest before the overall loudness pass
                a += ",dynaudnorm=f=150:g=15:p=0.9:m=8"
            if rcfg.get("loudnorm", True) and info["has_audio"]:
                a += f",loudnorm=I={float(rcfg.get('target_lufs', -14)):.1f}:TP=-1.5:LRA=11,aresample=48000"
            a += ",aformat=channel_layouts=stereo[aout]"
            graph.append(a)

            cmd = [ff.ffmpeg(), "-y", *inputs,
                   "-filter_complex", ";".join(graph),
                   "-map", "[vout]", "-map", "[aout]",
                   *ff.encoder_args(encoder, int(rcfg.get("crf", 20))),
                   "-r", str(fps), "-g", str(fps * 2),
                   "-c:a", "aac", "-b:a", str(rcfg.get("audio_bitrate", "192k")), "-ar", "48000",
                   "-t", f"{out_dur:.3f}",
                   "-movflags", "+faststart", "out.mp4"]
            (work / "cmd.txt").write_text(json.dumps(cmd, indent=1), encoding="utf-8")
            log(f"[render] encoder={encoder} fps={fps} layout={layout} scenes={len(plan['scenes'])} -> {out_path.name}")
            p0 = 0.15 + 0.25 * (attempt - 1)
            encoder = _encode(cmd, out_dur, encoder, rcfg, work, progress, cancel, log, p0, min(0.9, p0 + 0.2))

            if not rcfg.get("verify", True):
                guard = {"ok": None, "skipped": True}
                break
            progress(min(0.92, p0 + 0.22), "Verifying framing & captions")
            hold_out = [(map_time(a + 0.01, segs), map_time(b - 0.01, segs)) for a, b in holds]
            guard = verify_render(str(work / "out.mp4"), plan, report, log,
                                  check_silence=bool(rcfg.get("trim_silence", True)) and info["has_audio"],
                                  allow_silence=[(a, b) for a, b in hold_out if a is not None and b is not None],
                                  segs=segs)
            attempts.append({k: guard[k] for k in ("ok", "face_visible_ratio", "failing_scenes", "overlap_times", "inner_silences")})
            if guard["ok"] or attempt == 3:
                break
            # ---- fix the root cause and re-render
            changed = False
            if guard["overlap_times"]:
                # what the finished video shows around the failing moments; the rest passed and keeps
                # its placement (stricter boxes everywhere used to drop a banner that was fine)
                extra_faces = extra_faces + [(t, faces) for t, faces in guard["face_samples"]
                                             if any(abs(t - o) <= 1.0 for o in guard["overlap_times"])]
                changed = True
            if guard["inner_silences"]:
                for a, b in guard["inner_silences"]:
                    ca, cb_ = _out_to_clip(a, segs), _out_to_clip(b, segs)
                    if cb_ - ca > 0.3:
                        extra_cuts.append((ca + 0.06, cb_ - 0.06))
                        changed = True
            if guard["failing_scenes"] or guard["face_visible_ratio"] < 0.9:
                fail = set(guard["failing_scenes"]) or {s["index"] for s in plan["scenes"] if s["mode"] != "screen"}
                ov = dict(spec.get("scene_overrides") or {})
                for s in plan["scenes"]:
                    if s.get("follow"):      # a follow-cam stays full-screen 9:16; never letterbox it
                        continue
                    if s["index"] in fail and not (s["mode"] == "speaker" and attempt == 1):
                        ov[s["index"]] = "screen"
                zoom_cap = 1.25 if attempt == 1 else None
                log(f"[guard] face lost in scene(s) {sorted(fail)} -> " + ("wider crop" if attempt == 1 else "fit layout"))
                plan = layout_mod.analyze(source, start, end, info["width"], info["height"], facecam_box=spec.get("facecam_box"),
                                          force_mode=layout, overrides=ov, zoom_cap=zoom_cap, cancel=cancel, log=log, speech=speech,
                                  hard_cuts=[(float(a) - start, float(b) - start) for a, b in (spec.get("cuts") or [])])
                extra_faces = []
                changed = True
            if not changed:
                break

        end_beat = str(spec.get("end_beat") or "").lower()
        if end_beat in ("black", "cut_to_black"):
            # "the stream died" made visible: hold the last frame a beat, then a hard cut to black
            # with the sound gone (only for clips whose source really ends there; set per clip)
            hold, black = 0.25, 0.4
            tail_cmd = [ff.ffmpeg(), "-y", "-i", "out.mp4",
                        "-vf", f"tpad=stop_mode=clone:stop_duration={hold},tpad=stop_mode=add:stop_duration={black}:color=black",
                        "-af", f"apad=pad_dur={hold + black}",
                        *ff.encoder_args(encoder, int(rcfg.get("crf", 20))), "-r", str(fps),
                        "-c:a", "aac", "-b:a", str(rcfg.get("audio_bitrate", "192k")), "-ar", "48000",
                        "-t", f"{out_dur + hold + black:.3f}", "-movflags", "+faststart", "out_end.mp4"]
            r_ = subprocess.run(tail_cmd, cwd=str(work), capture_output=True, text=True)
            if r_.returncode == 0 and (work / "out_end.mp4").exists():
                shutil.move(str(work / "out_end.mp4"), str(work / "out.mp4"))
                log(f"[render] end beat: {hold}s freeze + {black}s cut to black")
            else:
                log(f"[render] end beat skipped: {(r_.stderr or '')[-200:]}")
        shutil.move(str(work / "out.mp4"), out_path)
        shutil.copy2(work / "subs.ass", out_dir / f"{base}.ass")
        (out_dir / f"{base}.srt").write_text(srt_from_report(report), encoding="utf-8")
        probe = ff.media_info(str(out_path))
        layout_doc = {
            "source": source, "source_start": start, "source_end": end, "layout": layout,
            "detector": plan.get("detector"), "cam_box_norm": plan.get("cam_box_norm"),
            "keep_segments": segs, "scenes": layout_mod.plan_summary(plan),
            "captions": report,
            # the caption words as shown (output timeline) with the ASR's confidence: lets a
            # reviewer (or the UI) see which words were guesses
            "words": [{"word": w.get("word"), "start": round(float(w["start"]), 3), "end": round(float(w["end"]), 3),
                       "p": (round(float(w.get("probability", w.get("prob"))), 3)
                             if w.get("probability", w.get("prob")) is not None else None)} for w in out_words],
            "guard": {k: v for k, v in guard.items() if k != "face_samples"}, "attempts": attempts,
        }
        (out_dir / f"{base}.layout.json").write_text(json.dumps(layout_doc, indent=1, default=float), encoding="utf-8")

        clip_meta = {
            "title": spec.get("title", ""), "hook_text": spec.get("hook_text", ""), "score": spec.get("score"),
            "virality_reason": spec.get("reason", ""), "transcript": " ".join(w["word"] for w in out_words),
            "creator": spec.get("creator") or "",
        }
        metadata = build_metadata(clip_meta, preset)
        vis_score = None
        if guard.get("ok") is not None:
            vis_score = 10 if guard.get("ok") else (4 if guard.get("face_visible_ratio", 0) >= 0.75 and not guard.get("overlap_times") else 0)
        metadata.update({
            "file": out_path.name, "source": source, "source_start": start, "source_end": end,
            "duration": round(probe["duration"], 2), "resolution": f"{probe['width']}x{probe['height']}",
            "fps": fps, "encoder": encoder, "layout": layout,
            "layout_info": {"scenes": [{"mode": s["mode"], "t0": s["t0"], "t1": s["t1"]} for s in plan["scenes"]],
                            "detector": plan.get("detector"), "cam_box_norm": plan.get("cam_box_norm")},
            "dead_air_removed_s": round(trimmed, 2), "watermark": has_wm,
            "virality": spec.get("virality"), "guard_ok": guard.get("ok"), "visual_framing_measured": vis_score,
            "face_visible_ratio": guard.get("face_visible_ratio"),
        })
        meta_path = out_dir / f"{base}.json"
        txt_path = out_dir / f"{base}.txt"
        meta_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
        txt_path.write_text(metadata_text(metadata), encoding="utf-8")
        progress(1.0, "Done" if guard.get("ok") is not False else "Done (guard warnings)")
        return {"path": str(out_path), "meta_path": str(meta_path), "txt_path": str(txt_path),
                "metadata": metadata, "probe": probe, "guard": layout_doc["guard"], "cam_box_norm": plan.get("cam_box_norm")}
    finally:
        if not os.getenv("CLIPENGINE_KEEP_WORK"):
            shutil.rmtree(work, ignore_errors=True)
