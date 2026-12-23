"""Scene-aware streamer layout engine.

    plan = analyze(source, start, end, info, facecam_box=None)

1. Sample the clip window (~5 fps), detect faces with YuNet and keep an HSV
   histogram per sample.
2. Split into shots with a content detector: the HSV histogram distance,
   which is the same idea as PySceneDetect's ContentDetector. Framing resets
   at every hard cut.
3. Track faces per shot and tell live people (moving face pixels) from static
   faces in screen content (thumbnails, figurines, posters).
4. Classify every shot:
     pip      small live face in a fixed webcam box over screen or gameplay
              -> 38% facecam pane on top, 62% content (4:3 fit over blur)
     speaker  one dominant live face (talking head / IRL / podcast), or 3+
              people -> 9:16 crop tracking the active speaker, zoomed so the
              eye line sits at 28-38% of the frame
     multi    exactly two live people in a wide shot -> stacked 50/50
     screen   no live face -> 4:3 content fit over blur
5. Produce per-scene crop geometry, plus face boxes mapped into output
   (1080x1920) coordinates for every sample. Captions use those boxes to stay
   off faces, and the render guard uses them to verify framing.
"""
from __future__ import annotations

import math
import threading
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from . import captionbox as cb
from . import playbook
from .framing import Face, _smooth_segment, even, get_detector

W, H = cb.W, cb.H
MODES = ("pip", "speaker", "multi", "screen")
LEGACY_LAYOUTS = {
    "auto-speaker-crop": "auto", "auto": "auto", "scene-aware": "auto",
    "split-screen": "multi", "multi-split": "multi", "multi": "multi",
    "pip-split": "pip", "pip": "pip",
    "speaker-crop": "speaker", "speaker": "speaker",
    "blurred-bg-fit": "screen", "screen": "screen", "fit": "screen",
    "group": "group", "group-crop": "group",
    "twoshot": "twoshot", "two-shot": "twoshot",
}
DET_W = 960  # detection resolution (16:9 source -> 960x540)


def normalize_layout(name: Optional[str]) -> str:
    return LEGACY_LAYOUTS.get((name or "auto").strip().lower(), "auto")


# --------------------------------------------------------------------------- sampling

@dataclass
class Sample:
    t: float                      # clip-local seconds
    faces: List[Face]
    hist: np.ndarray
    patches: List[np.ndarray] = field(default_factory=list)  # 16x16 grey face patches (liveness)
    thumb: Optional[np.ndarray] = None                        # 32x18 grey thumbnail (cut detection)


def _hist(bgr: np.ndarray) -> np.ndarray:
    import cv2  # type: ignore
    small = cv2.resize(bgr, (160, 90), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    h = cv2.calcHist([hsv], [0, 1, 2], None, [16, 6, 6], [0, 180, 0, 256, 0, 256])
    cv2.normalize(h, h, 1.0, 0.0, cv2.NORM_L1)
    return h.flatten().astype(np.float32)


def _patch(gray: np.ndarray, f: Face) -> np.ndarray:
    import cv2  # type: ignore
    h, w = gray.shape[:2]
    x0, x1 = int((f.cx - f.w / 2) * w), int((f.cx + f.w / 2) * w)
    y0, y1 = int((f.cy - f.h / 2) * h), int((f.cy + f.h / 2) * h)
    x0, y0 = max(0, x0), max(0, y0)
    roi = gray[y0:max(y0 + 2, y1), x0:max(x0 + 2, x1)]
    if roi.size == 0:
        return np.zeros((16, 16), np.float32)
    return cv2.resize(roi, (16, 16), interpolation=cv2.INTER_AREA).astype(np.float32)


def _probe_wh_fps(source: str) -> Tuple[int, int, float]:
    import cv2  # type: ignore
    cap = cv2.VideoCapture(source)
    sw = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    sh = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    cap.release()
    return sw, sh, fps


def iter_frames(source: str, start: float, dur: float, fps: float, width: int = DET_W, cancel=None):
    """Yield (t, bgr) at `fps` from ffmpeg (fast seek + decode-side scaling)."""
    import subprocess
    from ..ffmpeg_utils import CREATE_NO_WINDOW, ffmpeg
    sw, sh, src_fps = _probe_wh_fps(source)
    if not sw:
        return
    h = int(round(width * sh / sw / 2) * 2)
    # the fps filter fills each 1/fps bin from anywhere in it (a sample labelled 6.0 s may show
    # 6.2 s); select the first real frame at/after each sample time so the label is exact
    eps = 0.25 / float(src_fps or 30.0)
    # an absolute grid (the k-th pick is the first frame at/after k/fps): spacing picks relative to the
    # previous pick drift when 1/fps is not a whole number of frames (4 fps on 30 fps video gains
    # 1/30 s on every sample: 1.8 s late after 27 s)
    sel = f"select='gte(t\\,selected_n*{1.0 / fps:.6f}-{eps:.5f})'"
    cmd = [ffmpeg(), "-v", "error", "-ss", f"{max(0.0, start):.3f}", "-t", f"{dur:.3f}", "-i", source, "-an", "-sn",
           "-vf", f"{sel},scale={width}:{h}:flags=area", "-fps_mode", "passthrough",
           "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, creationflags=CREATE_NO_WINDOW)
    size = width * h * 3
    k = 0
    try:
        while True:
            if cancel is not None and cancel.is_set():
                break
            buf = proc.stdout.read(size)
            if len(buf) < size:
                break
            yield k / fps, np.frombuffer(buf, np.uint8).reshape(h, width, 3)
            k += 1
    finally:
        proc.stdout.close()
        proc.kill()
        proc.wait()


def sample_clip(source: str, start: float, end: float, fps: float = 5.0,
                cancel: Optional[threading.Event] = None) -> Tuple[List[Sample], int, int, float]:
    import cv2  # type: ignore
    det = get_detector()
    sw, sh, src_fps = _probe_wh_fps(source)
    out: List[Sample] = []
    for t, small in iter_frames(source, start, end - start, fps, DET_W, cancel):
        faces = [f for f in det.detect(small, min_w=0.008) if f.score >= 0.6]
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        out.append(Sample(t, faces, _hist(small), [_patch(gray, f) for f in faces],
                          cv2.resize(gray, (32, 18), interpolation=cv2.INTER_AREA).astype(np.float32)))
    return out, sw, sh, src_fps


# --------------------------------------------------------------------------- shots

def detect_scenes(samples: Sequence[Sample], duration: float, threshold: float = 0.42,
                  min_scene_s: float = 1.2) -> List[Tuple[float, float]]:
    """Hard cuts from the HSV histogram Bhattacharyya distance (content detector)."""
    import cv2  # type: ignore
    if len(samples) < 2:
        return [(0.0, duration)]
    d = np.array([cv2.compareHist(samples[i - 1].hist, samples[i].hist, cv2.HISTCMP_BHATTACHARYYA)
                  for i in range(1, len(samples))], dtype=np.float32)
    med = float(np.median(d)) if d.size else 0.0
    # a cut between two shots of the same set (same colours: close-up -> wide two-shot) barely
    # moves the histogram; the picture's layout still changes at once (grey thumbnail difference)
    th = [samples[i].thumb is not None and samples[i - 1].thumb is not None for i in range(1, len(samples))]
    td = np.array([float(np.mean(np.abs(samples[i].thumb - samples[i - 1].thumb))) if th[i - 1] else 0.0
                   for i in range(1, len(samples))], dtype=np.float32)
    tmed = float(np.median(td)) if td.size else 0.0
    cuts = []
    for i, v in enumerate(d, start=1):
        if v > threshold and v > 2.5 * med + 0.05:
            # the whole picture changing at once is an unmistakable cut even when the colours match
            # (two camera angles of one kitchen): rank it as clear so a short shot keeps its own crop
            whole = td[i - 1] > max(30.0, 8 * tmed + 6)
            cuts.append(((samples[i - 1].t + samples[i].t) / 2, float(max(v, 0.6) if whole else v)))
        elif v > 0.2 and td[i - 1] > max(22.0, 8 * tmed + 6):
            cuts.append(((samples[i - 1].t + samples[i].t) / 2, float(max(v, threshold))))
    bounds = [0.0] + [c for c, _ in cuts] + [duration]
    strength = [9.9] + [s for _, s in cuts] + [9.9]
    # merge short shots into the neighbour across the weaker cut
    changed = True
    while changed and len(bounds) > 2:
        changed = False
        for k in range(len(bounds) - 1):
            # an edited show cuts every second: a shot between two unmistakable cuts is real even
            # when short (merging it would frame it with the next shot's layout)
            clear = min(strength[k], strength[k + 1]) >= 0.5
            if bounds[k + 1] - bounds[k] < (min(min_scene_s, 0.7) if clear else min_scene_s):
                left, right = strength[k], strength[k + 1]
                drop = k if (left <= right and k > 0) or k + 1 == len(bounds) - 1 else k + 1
                if drop in (0, len(bounds) - 1):
                    drop = k + 1 if drop == 0 else k
                del bounds[drop]
                del strength[drop]
                changed = True
                break
    return [(round(a, 3), round(b, 3)) for a, b in zip(bounds[:-1], bounds[1:])]


# --------------------------------------------------------------------------- tracking

@dataclass
class FaceTrack:
    id: int
    hits: Dict[int, Face] = field(default_factory=dict)          # sample idx -> face
    patches: Dict[int, np.ndarray] = field(default_factory=dict)

    def stat(self, attr: str, fn=np.median) -> float:
        return float(fn([getattr(f, attr) for f in self.hits.values()]))

    def motion(self) -> float:
        ks = sorted(self.patches)
        diffs = [float(np.mean(np.abs(self.patches[b] - self.patches[a]))) / 255.0
                 for a, b in zip(ks[:-1], ks[1:]) if b - a <= 3]
        return float(np.mean(diffs)) if diffs else 0.0

    def activity(self) -> Dict[int, float]:
        ks = sorted(self.patches)
        out = {}
        for a, b in zip(ks[:-1], ks[1:]):
            lo_a, lo_b = self.patches[a][9:15, 4:12], self.patches[b][9:15, 4:12]  # mouth band
            out[b] = float(np.mean(np.abs(lo_b - lo_a))) / 255.0
        return out


def track_faces(samples: Sequence[Sample], idx: Sequence[int]) -> List[FaceTrack]:
    tracks: List[FaceTrack] = []
    nid = 0
    for i in idx:
        s = samples[i]
        used = set()
        for f, p in sorted(zip(s.faces, s.patches), key=lambda fp: -fp[0].w):
            best, best_d = None, None
            for tr in tracks:
                if tr.id in used or not tr.hits:
                    continue
                last_i = max(tr.hits)
                if i - last_i > 15:
                    continue
                lf = tr.hits[last_i]
                d = math.hypot(lf.cx - f.cx, lf.cy - f.cy)
                lim = max(0.035, 0.9 * max(lf.w, f.w))
                if d < lim and abs(math.log(max(f.w, 1e-3) / max(lf.w, 1e-3))) < 0.7 and (best_d is None or d < best_d):
                    best, best_d = tr, d
            if best is None:
                best = FaceTrack(nid)
                nid += 1
                tracks.append(best)
            used.add(best.id)
            best.hits[i] = f
            best.patches[i] = p
    return tracks


# --------------------------------------------------------------------------- webcam box

def find_cam_box(frames: Sequence[np.ndarray], face: Tuple[float, float, float, float], sw: int, sh: int,
                 mult: float = 5.0, aspect: float = 16 / 9) -> Tuple[List[int], str]:
    """Find the rectangular webcam overlay around a facecam face.

    Looks for persistent straight edges (mean |Sobel| over sampled frames) left,
    right, above and below the face. Falls back to a 16:9 box ~5 face-widths
    wide centred on the face. Returns ([x0, y0, x1, y1] source px, method)."""
    import cv2  # type: ignore
    cx, cy, fw, fh = face[0] * sw, face[1] * sh, face[2] * sw, face[3] * sh
    fb_w = min(sw, fw * mult)
    fb_h = min(sh, fb_w / aspect)
    fallback = [cx - fb_w / 2, cy - fb_h * 0.45, cx + fb_w / 2, cy + fb_h * 0.55]
    if frames:
        acc_x = np.zeros(frames[0].shape[:2], np.float32)
        acc_y = np.zeros(frames[0].shape[:2], np.float32)
        for fr in frames:
            g = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY).astype(np.float32)
            acc_x += np.abs(cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3))
            acc_y += np.abs(cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3))
        acc_x /= len(frames)
        acc_y /= len(frames)
        fh_, fw_ = acc_x.shape
        sx, sy = fw_ / sw, fh_ / sh
        fcx, fcy, ffw, ffh = cx * sx, cy * sy, fw * sx, fh * sy

        def best_line(acc, axis_len, lo, hi, band_lo, band_hi, vertical):
            lo, hi = int(max(0, lo)), int(min(axis_len - 1, hi))
            b0, b1 = int(max(0, band_lo)), int(min((acc.shape[0] if vertical else acc.shape[1]), band_hi))
            if hi - lo < 3 or b1 - b0 < 4:
                return None, 0.0
            prof = acc[b0:b1, lo:hi].mean(axis=0) if vertical else acc[lo:hi, b0:b1].mean(axis=1)
            base = float(np.median(prof)) + 1e-3
            k = int(np.argmax(prof))
            return lo + k, float(prof[k]) / base

        res = {}
        vb0, vb1 = fcy - 2.5 * ffh, fcy + 2.5 * ffh
        hb0, hb1 = fcx - 3 * ffw, fcx + 3 * ffw
        res["l"] = best_line(acc_x, fw_, fcx - 7 * ffw, fcx - 1.3 * ffw, vb0, vb1, True)
        res["r"] = best_line(acc_x, fw_, fcx + 1.3 * ffw, fcx + 7 * ffw, vb0, vb1, True)
        res["t"] = best_line(acc_y, fh_, fcy - 5 * ffh, fcy - 1.1 * ffh, hb0, hb1, False)
        res["b"] = best_line(acc_y, fh_, fcy + 1.1 * ffh, fcy + 5 * ffh, hb0, hb1, False)
        box = list(fallback)
        found = 0
        for key, (pos, strength) in res.items():
            if pos is None:
                continue
            if strength >= 3.0:
                found += 1
                if key == "l":
                    box[0] = pos / sx
                elif key == "r":
                    box[2] = pos / sx
                elif key == "t":
                    box[1] = pos / sy
                else:
                    box[3] = pos / sy
        # a webcam glued to a frame edge has no visible border on that side
        if fallback[0] <= 0.02 * sw or cx - 1.3 * fw < 0.06 * sw and res["l"][1] < 3.0:
            box[0] = 0
        if box[2] >= 0.98 * sw:
            box[2] = sw
        bw, bh = box[2] - box[0], box[3] - box[1]
        if found >= 2 and bw > 2.2 * fw and bh > 1.6 * fh and 0.8 <= bw / max(1, bh) <= 2.6:
            return [int(max(0, box[0])), int(max(0, box[1])), int(min(sw, box[2])), int(min(sh, box[3]))], f"edges({found})"
    fb = [int(max(0, fallback[0])), int(max(0, fallback[1])), int(min(sw, fallback[2])), int(min(sh, fallback[3]))]
    return fb, "face-geometry"


def _read_frames(source: str, start: float, times: Sequence[float]) -> List[np.ndarray]:
    out = []
    for t in times:
        for _, fr in iter_frames(source, start + t, 0.25, 4.0, DET_W):
            out.append(fr.copy())
            break
    return out


# --------------------------------------------------------------------------- planning

LIVE_MOTION = 0.010  # mean |dI|/255 of a 16x16 face patch between samples; static images ~0.002


def _scene_tracks(samples, idx):
    tracks = track_faces(samples, idx)
    n = max(1, len(idx))
    info = []
    for tr in tracks:
        pres = len(tr.hits) / n
        if len(tr.hits) < 2:
            continue
        info.append({
            "track": tr, "presence": pres, "cx": tr.stat("cx"), "cy": tr.stat("cy"), "w": tr.stat("w"), "h": tr.stat("h"),
            "sx": tr.stat("cx", np.std), "sy": tr.stat("cy", np.std), "score": tr.stat("score"), "motion": tr.motion(),
        })
    return info


def find_global_cam(samples: Sequence[Sample]) -> Optional[Dict]:
    """A webcam overlay = one small live face that sits still at a frame edge
    across the whole clip (often across several shots). Content faces (thumbnails,
    figurines, posters) are static or move with scrolling, so they fail the
    motion or position test."""
    pd = playbook.section("layouts").get("pip_detection", {})
    if not samples:
        return None
    tracks = track_faces(samples, list(range(len(samples))))
    clusters: List[Dict] = []
    for tr in tracks:
        if len(tr.hits) < 3:
            continue
        cx, cy, w = tr.stat("cx"), tr.stat("cy"), tr.stat("w")
        for c in clusters:
            if abs(c["cx"] - cx) < 0.025 and abs(c["cy"] - cy) < 0.03 and 0.6 < w / c["w"] < 1.6:
                c["tracks"].append(tr)
                break
        else:
            clusters.append({"cx": cx, "cy": cy, "w": w, "tracks": [tr]})
    best = None
    for c in clusters:
        hits = {i: f for tr in c["tracks"] for i, f in tr.hits.items()}
        n = len(hits)
        if n < max(6, 0.12 * len(samples)):
            continue
        fs = list(hits.values())
        cx, cy = float(np.median([f.cx for f in fs])), float(np.median([f.cy for f in fs]))
        w, h = float(np.median([f.w for f in fs])), float(np.median([f.h for f in fs]))
        sx, sy = float(np.std([f.cx for f in fs])), float(np.std([f.cy for f in fs]))
        motion = float(np.mean([tr.motion() for tr in c["tracks"]]))
        edge = min(cx, 1 - cx, cy, 1 - cy)
        if w > pd.get("max_face_width_frac", 0.07) or max(sx, sy) > pd.get("max_position_std", 0.025) * 1.6:
            continue
        if motion < LIVE_MOTION or edge > 0.32:
            continue
        # a seated person in a wide room shot is also still + live: reject when other
        # people persist alongside it (a webcam overlay sits over screen content)
        span = set(hits)
        peers = 0
        for tr in tracks:
            if tr in c["tracks"] or len(tr.hits) < 3:
                continue
            overlap = len(span & set(tr.hits)) / max(1, len(span))
            if overlap >= 0.5 and tr.motion() >= LIVE_MOTION and tr.stat("w") >= 0.6 * w:
                peers += 1
        if peers >= 2:
            continue
        score = n * (1 + 20 * motion)
        if best is None or score > best["score"]:
            best = {"cx": cx, "cy": cy, "w": w, "h": h, "presence": n / len(samples), "motion": motion,
                    "score": score, "hits": set(hits), "sx": sx, "sy": sy}
    return best


def classify_scene(tinfo: List[Dict], facecam_box_norm: Optional[Sequence[float]] = None,
                   cam: Optional[Dict] = None, idx: Sequence[int] = ()) -> Tuple[str, Dict]:
    pd = playbook.section("layouts").get("pip_detection", {})
    if cam is not None and idx:
        here = sum(1 for i in idx if i in cam["hits"]) / max(1, len(idx))
        # a "cam" face well inside the frame is a person in the same wide shot (a zoom split):
        # only worth it while that person stays put; people walking around need tracking
        edge = min(cam["cx"], 1 - cam["cx"], cam["cy"], 1 - cam["cy"])
        need = float(pd.get("interior_cam_min_presence", 0.75)) if edge > 0.2 else 0.25
        if here >= need:
            face = {k: cam[k] for k in ("cx", "cy", "w", "h", "presence", "motion")}
            return "pip", {"face": face}
    live = [t for t in tinfo if t["presence"] >= 0.25 and t["motion"] >= LIVE_MOTION and t["score"] >= 0.65]
    big = [t for t in live if t["w"] >= 0.045 and t["presence"] >= 0.35]
    if facecam_box_norm:
        x0, y0, x1, y1 = facecam_box_norm
        in_cam = [t for t in tinfo if x0 <= t["cx"] <= x1 and y0 <= t["cy"] <= y1 and t["presence"] >= 0.15]
        outside_big = [t for t in big if not (x0 <= t["cx"] <= x1 and y0 <= t["cy"] <= y1)]
        if in_cam and not outside_big:
            return "pip", {"face": max(in_cam, key=lambda t: t["presence"]), "box_norm": list(facecam_box_norm), "box_method": "user"}
    if _is_group(live):
        return "group", {"faces": live}
    if len(big) >= 2:
        two = sorted(big, key=lambda t: -t["presence"] * t["w"])[:3]
        if len(big) == 2 and abs(two[0]["cx"] - two[1]["cx"]) > 0.15:
            return "multi", {"faces": sorted(two[:2], key=lambda t: t["cx"])}
        return "speaker", {"faces": big}
    if len(big) == 1:
        return "speaker", {"faces": big}
    small = [t for t in live if t["presence"] >= pd.get("min_presence", 0.55) * 0.8
             and t["w"] <= pd.get("max_face_width_frac", 0.07)
             and max(t["sx"], t["sy"]) <= pd.get("max_position_std", 0.025) * 1.6]
    if small:
        cam = max(small, key=lambda t: t["presence"] * (0.5 + t["motion"] * 20))
        edge = min(cam["cx"], 1 - cam["cx"], cam["cy"], 1 - cam["cy"])
        others = [t for t in live if t is not cam and t["w"] >= 0.02]
        if edge <= 0.32 and len(others) <= 1:
            return "pip", {"face": cam}
    if len(live) >= 2:
        return "speaker", {"faces": live}
    if len(live) == 1 and live[0]["w"] >= 0.025:
        return "speaker", {"faces": live}
    return "screen", {}


def _is_group(live: List[Dict]) -> bool:
    """Several people in one wide shot who move around (an IRL meet-up): a single-face
    speaker crop chases one person and loses the others, a static split cannot follow."""
    people = [t for t in live if t["w"] >= 0.018 and t["presence"] >= 0.2]
    if len(people) < 2:
        return False
    span = max(t["cx"] for t in people) - min(t["cx"] for t in people)
    moving = sum(1 for t in people if t["sx"] > 0.04)
    return (len(people) >= 3 and span > 0.18) or (moving >= 1 and span > 0.15 and len(people) >= 2 and
                                                   max(t["w"] for t in people) < 0.09)


def _sitdown_pair(face, faces_live, box, sw, sh, lcfg) -> Optional[List[Dict]]:
    """The "facecam" box sits inside the shared shot (a close-up cut from the same wide shot) and
    two people stay put for the whole scene, far enough apart to crop separately."""
    if lcfg.get("pip_split", {}).get("sitdown_to_multi", True) is False:
        return None
    aspect_c = float(lcfg.get("pip_split", {}).get("content_aspect", 16 / 9))
    cx0, _, cw0, _ = _content_crop(sw, sh, box, aspect_c)
    if not (cx0 <= box[0] and box[2] <= cx0 + cw0):
        return None
    strong = [t for t in faces_live if t["presence"] >= 0.6 and t["w"] >= 0.03 and t["sx"] <= 0.03]
    if len(strong) != 2:
        return None
    a, b = sorted(strong, key=lambda t: t["cx"])
    if b["cx"] - a["cx"] < 0.2:
        return None
    return [a, b]


def _main_talker(samples, face, faces_live, speech, box, sw, sh, lcfg) -> Optional[Dict]:
    """Zoom split only (the "facecam" is a close-up cut from the same shot): the track whose mouth
    band moves most during speech, if that is clearly not the current close-up subject."""
    aspect_c = float(lcfg.get("pip_split", {}).get("content_aspect", 16 / 9))
    cx0, _, cw0, _ = _content_crop(sw, sh, box, aspect_c)
    if not (cx0 <= box[0] and box[2] <= cx0 + cw0):
        return None
    cands = [t for t in faces_live if "track" in t and t["presence"] >= 0.5 and t["w"] >= 0.03]
    if len(cands) < 2:
        return None

    def talking(t: float) -> bool:
        return any(a - 0.1 <= t <= b + 0.1 for a, b in speech)
    score = {}
    for t in cands:
        act = t["track"].activity()
        vals = [v for i, v in act.items() if talking(samples[i].t)]
        if len(vals) < 10:
            return None
        score[id(t)] = float(np.mean(vals))
    best = max(cands, key=lambda t: score[id(t)])
    cur = min(cands, key=lambda t: abs(t["cx"] - face["cx"]) + abs(t["cy"] - face["cy"]))
    if best is cur or score[id(best)] < 1.12 * score[id(cur)]:
        return None
    return best


def _torso_hist(img, f) -> Optional[np.ndarray]:
    """HS colour histogram of the clothes under a face (identity cue that survives a turned head)."""
    import cv2  # type: ignore
    h_, w_ = img.shape[:2]
    x0, x1 = int((f.cx - 1.1 * f.w) * w_), int((f.cx + 1.1 * f.w) * w_)
    y0, y1 = int((f.cy + 0.7 * f.h) * h_), int((f.cy + 2.6 * f.h) * h_)
    x0, x1, y0, y1 = max(0, x0), min(w_, x1), max(0, y0), min(h_, y1)
    if x1 - x0 < 6 or y1 - y0 < 6:
        return None
    hsv = cv2.cvtColor(img[y0:y1, x0:x1], cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [18, 8], [0, 180, 0, 256])
    return cv2.normalize(hist, hist).flatten()


def _frame_target(scx: float, sw_: float, others: Sequence[Tuple[float, float]], cwn: float) -> float:
    """Crop centre (normalised) for one sample of a follow-cam of crop width `cwn`."""
    s0, s1 = scx - 1.1 * sw_, scx + 1.1 * sw_            # streamer face + shoulders: always in
    c = scx
    near = sorted((o for o in others if o[1] >= 0.4 * sw_ and abs(o[0] - scx) > 0.5 * sw_),
                  key=lambda o: abs(o[0] - scx))
    if near:                                            # two-shot with the nearest person if it fits
        ox, ow = near[0]
        u0, u1 = min(s0, ox - 0.9 * ow), max(s1, ox + 0.9 * ow)
        if u1 - u0 <= 0.95 * cwn:
            c = (u0 + u1) / 2
    for ox, ow in sorted(others, key=lambda o: -o[1]):  # no half faces at the edges
        f0, f1 = ox - 0.6 * ow, ox + 0.6 * ow
        l, r = c - cwn / 2, c + cwn / 2
        if f1 <= l or f0 >= r or (f0 >= l and f1 <= r):
            continue
        if max(f1, s1) - min(f0, s0) <= cwn:            # bring it fully in
            c = min(max(c, f1 - cwn / 2, s1 - cwn / 2), f0 + cwn / 2, s0 + cwn / 2)
        elif f0 < l:                                    # or push it fully out, streamer stays in
            c = min(f1 + cwn / 2, s0 + cwn / 2)
        else:
            c = max(f0 - cwn / 2, s1 - cwn / 2)
    return c


def _follow_split(times, xi, fy, sws, ofull, px, cw, ch, ft, sw: int, sh: int, src_fps: float,
                  fc: Dict, sp: Dict, log, ov=None, badges=None) -> Optional[Dict]:
    """The streamer is with people the 9:16 follow crop cannot hold (a celebrity two metres away):
    stack them instead. Top pane: a steady shot of the company; bottom pane: the follow-cam on
    the streamer. Both panes fill the frame (no letterbox). None when the crop already shows them."""
    ts = np.asarray(times, dtype=float)
    if len(ts) < 6:
        return None
    out_n, comp = 0, []
    for j, t in enumerate(ts):
        k = min(len(px) - 1, int(round(t * src_fps)))
        l, r = px[k] / sw, (px[k] + cw) / sw
        big = [f for f in ofull[j] if f.w >= 0.55 * sws[j] and f.w >= 0.015]
        missed = [f for f in big if f.cx + 0.5 * f.w > r or f.cx - 0.5 * f.w < l]
        if missed:
            out_n += 1
            comp.append(big)
    if out_n < float(fc.get("split_min_share", 0.4)) * len(ts) or len(comp) < 4:
        return None
    # the company: where those people stand (median of their group box)
    x0 = float(np.median([min(f.cx - 0.9 * f.w for f in c) for c in comp]))
    x1 = float(np.median([max(f.cx + 0.9 * f.w for f in c) for c in comp]))
    gy = float(np.median([min(f.cy for f in c) for c in comp]))     # the highest face (standing guest)
    fh = float(np.median([max(f.h for f in c) for c in comp]))
    mc = playbook.section("layouts")["multi"]
    ph = even(H * mc.get("split_pct", 50) / 100.0)
    asp = W / ph
    tch = max((x1 - x0) * sw / asp, fh * sh / 0.24)
    tch = min(float(sh), tch)
    tcw = min(float(sw), tch * asp)
    tch = tcw / asp
    tx = min(max((x0 + x1) / 2 * sw - tcw / 2, 0), sw - tcw)
    if ov is not None and ov[0] > 0.5 and tx + tcw > ov[0] * sw:       # the chat stays out of the top pane
        tx = max(0.0, ov[0] * sw - tcw)
    elif ov is not None and ov[0] <= 0.5 and tx < ov[1] * sw:
        tx = min(sw - tcw, ov[1] * sw)
    # the streamer is in the lower pane already: in the top pane he is either whole or not there,
    # never a half face sliced by the pane edge
    xs_s = np.interp(ts, np.asarray(ft, dtype=float), np.asarray(xi, dtype=float)) if len(ft) else []
    sws_s = np.asarray(sws, dtype=float)
    if len(xs_s) and len(sws_s) == len(xs_s):
        # his head (hair, ears) plus a little room, not just the detector's face box
        sl = float(np.nanpercentile(xs_s - 0.95 * sws_s, 10)) * sw
        sr = float(np.nanpercentile(xs_s + 0.95 * sws_s, 90)) * sw
        l_, r_ = tx, tx + tcw
        if not (sr <= l_ or sl >= r_ or (sl >= l_ and sr <= r_)):
            opts = []
            if sl > (x0 + x1) / 2 * sw:            # he is right of the company
                opts += [sl - tcw - 2, sr - tcw + 2]   # push him out / bring him in
            else:
                opts += [sr + 2, sl - 2]
            # the company may lose a little at its edge (an elbow, a shoulder) for that
            give = max(0.02 * sw, 0.15 * (x1 - x0) * sw)
            wide_co = (x1 - x0) * sw > tcw      # the pane cannot hold the whole company anyway
            chat_r = ov[0] * sw + 4 if ov is not None and ov[0] > 0.5 else sw
            chat_l = ov[1] * sw - 4 if ov is not None and ov[0] <= 0.5 else 0
            ok_ = [o for o in opts if max(0, chat_l) <= o <= min(sw, chat_r) - tcw
                   and (wide_co or (o <= x0 * sw + give and o + tcw >= x1 * sw - give))]
            log(f"[layout] follow-cam split: streamer at the top pane's edge -> "
                + (f"pane moved {int(min(ok_, key=lambda o: abs(o - tx)) - tx)} px" if ok_ else f"no clean position (him {sl:.0f}-{sr:.0f}, pane {l_:.0f}-{r_:.0f}, company {x0 * sw:.0f}-{x1 * sw:.0f}, opts {[round(o) for o in opts]})"))
            if ok_:
                tx = min(ok_, key=lambda o: abs(o - tx))
    ty = min(max(gy * sh - tch * 0.36, 0), sh - tch)   # high in the pane: the seam stays clear for captions
    # bottom: the streamer, followed (same path, pane aspect)
    # one zoom for the scene, sized for his closest moments (face <= ~22% of the pane), so walking
    # up to the camera never pushes his head out of the top of the pane
    sfh = float(np.percentile(sws, 85)) * sw * 1.25          # face height (faces ~1.25x taller than wide)
    # (capped: a wider pane only shows the people of the top pane a second time)
    bch = min(float(sh) * 0.66, max(sh * 0.5, sfh / 0.24))
    okf = fy[~np.isnan(fy)]
    if len(okf):
        # headroom: his face centre can sit no higher than ~30% of the pane, so the seam (or the
        # top of the frame) never cuts his head; zoom in when his face is high in the source,
        # but never past a face that fills ~45% of the pane
        hi_face = float(np.percentile(okf, 15)) * sh
        bch = max(sfh / 0.45, min(bch, max(sh * 0.3, hi_face / 0.30)))
        # a face low in the source: the pane hits the frame bottom before his face is a third of
        # the way down, pushing his chin into the UI dead zone; zoom in that little bit instead
        lo_face = float(np.percentile(okf, 80)) * sh
        bch = max(sfh / 0.45, sh * 0.3, min(bch, (sh - lo_face) / 0.66))
    bcw = min(float(sw), bch * asp)
    bch = bcw / asp
    # a steady camera: smooth his track with a dead zone (raw tracking pans like a shaky phone)
    xs_ = _smooth_segment(np.asarray(xi, dtype=float), sigma=src_fps * 0.5,
                          dead_zone=0.07 * bcw / sw * 2, max_step=0.6 / src_fps)
    bx = xs_ * sw - bcw / 2
    # the people of the top pane: lean the lower pane away from them (they are already on screen
    # once; a half-cut copy at the pane edge looks like a mistake), as far as his framing allows
    cmid = (x0 + x1) / 2 * sw
    away_r = xs_ * sw > cmid
    bx = np.where(away_r, np.maximum(bx, np.minimum(x1 * sw, xi * sw - 0.28 * bcw)),
                  np.minimum(bx, np.maximum(x0 * sw - bcw, xi * sw - 0.72 * bcw)))
    # the chat beats that: a blurred block in the pane is worse than a repeated face
    if ov is not None:   # keep the (blurred) chat out of the lower pane where his face allows
        bx = np.minimum(bx, ov[0] * sw - bcw) if ov[0] > 0.5 else np.maximum(bx, ov[1] * sw)
    # his face centre stays between 22% and 66% of the pane width: with half a face beside it (and
    # the smoothed track lagging a lean) that keeps him out of the 86% button rail; this beats the
    # chat rule, the chat column is blurred anyway
    bx = np.minimum(np.maximum(bx, xi * sw - 0.66 * bcw), xi * sw - 0.22 * bcw)
    bx = np.clip(bx, 0, sw - bcw)
    # vertical: his face (face samples only; body/hold samples carry body positions), smoothed,
    # placed at 32% of the pane
    ok = ~np.isnan(fy)
    fyi = np.interp(ft, ts[ok], fy[ok]) if ok.sum() >= 2 else np.full(len(ft), 0.35)
    k = np.exp(-0.5 * (np.arange(-int(src_fps), int(src_fps) + 1) / max(1.0, 0.4 * src_fps)) ** 2)
    k /= k.sum()
    fyi = np.convolve(np.pad(fyi, len(k) // 2, mode="edge"), k, mode="valid")[:len(ft)]
    # his face sits a third of the way down the pane: lower, his chin reaches the 78% UI dead zone
    by = np.clip(fyi * sh - bch * 0.32, 0, sh - bch)
    for bb in badges or []:   # start the pane below a corner badge when his headroom allows
        hit = (bx < bb[2] * sw) & (bx + bcw > bb[0] * sw)
        low = np.minimum(bb[3] * sh, fyi * sh - 0.26 * bch)
        by = np.where(hit, np.maximum(by, np.clip(low, 0, sh - bch)), by)
    # headroom beats everything: the pane top stays ~0.35 face heights above his hairline, also
    # when he leans into the camera (his face grows, its centre barely moves)
    sw_arr = np.asarray(sws, dtype=float)
    okw = ~np.isnan(sw_arr) & ok if len(sw_arr) == len(fy) else None
    if okw is not None and okw.sum() >= 2:
        fhi = np.interp(ft, ts[okw], sw_arr[okw]) * sw * 1.25
        fhi = np.convolve(np.pad(fhi, len(k) // 2, mode="edge"), k, mode="valid")[:len(ft)]
        by = np.minimum(by, np.clip(fyi * sh - 0.85 * fhi - 0.03 * bch, 0, sh - bch))
    log(f"[layout] follow-cam: the people with the streamer are out of the 9:16 crop in {out_n}/{len(ts)} samples "
        f"-> split: company on top, streamer followed below")
    return {"pane_h": ph, "crops": [[int(tx), int(ty), int(even(tcw)), int(even(tch))],
                                    [int(bx[0]), int(by[0]), int(even(bcw)), int(even(bch))]],
            "dyn": {"x": bx.round().astype(int).tolist(), "y": by.round().astype(int).tolist(), "fps": src_fps}}


def _edge_fix(c: float, scx: float, sw_: float, others: Sequence[Tuple[float, float]], cwn: float,
              cmin: float, cmax: float) -> float:
    """Move crop centre `c` the least so no face is half in / half out, keeping the streamer's face
    in and the centre within [cmin, cmax]; a face that cannot be settled either way is left."""
    for ox, ow in sorted(others, key=lambda o: -o[1]):
        f0, f1 = ox - 0.6 * ow, ox + 0.6 * ow
        l, r = c - cwn / 2, c + cwn / 2
        if f1 <= l or f0 >= r or (f0 >= l and f1 <= r):
            continue
        cands = []
        if f1 - f0 <= cwn:
            cands.append(min(max(c, f1 - cwn / 2), f0 + cwn / 2))       # bring it fully in
        cands.append(f1 + cwn / 2 + 1e-4 if ox < c else f0 - cwn / 2 - 1e-4)   # or push it out
        ok = [x for x in cands if cmin - 1e-9 <= x <= cmax + 1e-9
              and x - cwn / 2 <= scx - 0.6 * sw_ and x + cwn / 2 >= scx + 0.6 * sw_]
        if ok:
            c = min(ok, key=lambda x: abs(x - c))
    return c


def _pip_face_arrives(source: str, start: float, t0: float, t1: float, cam_crop, sw: int, sh: int,
                      src_fps: float, look: float = 0.6) -> Optional[float]:
    """A PiP scene can begin while the stream is still animating its own layout change (the cam
    shrinking into its box): the cam pane then shows a wall or half a head. Time of the first
    frame whose cam box holds a whole face, when that is later than t0; None if it is there at
    once (or never, which is someone else's problem)."""
    x, y, w, h = [int(v) for v in cam_crop]
    det = get_detector()
    span = min(look, max(0.0, t1 - t0 - 0.2))
    if span <= 0.05 or w < 16 or h < 16:
        return None
    for k, (tt, img) in enumerate(iter_frames(source, start + t0, span, float(src_fps or 30.0), sw)):
        crop = img[max(0, y):y + h, max(0, x):x + w]
        if crop.size == 0:
            return None
        big = cv2_resize_up(crop, 320)
        ok = [f for f in det.detect(big) if f.score >= 0.6 and 0.12 <= f.cx <= 0.88 and f.cy - f.h / 2 >= 0.0]
        if ok:
            return None if k == 0 else t0 + tt
    return None


def cv2_resize_up(img: np.ndarray, min_w: int) -> np.ndarray:
    import cv2  # type: ignore
    if img.shape[1] >= min_w:
        return img
    f = min_w / img.shape[1]
    return cv2.resize(img, (min_w, int(round(img.shape[0] * f))), interpolation=cv2.INTER_CUBIC)


def find_corner_badges(frames: Sequence[np.ndarray], min_frames: int = 6) -> List[Tuple[float, float, float, float]]:
    """Static stream badges (viewer counter, platform logos) in the top corners of a MOVING shot:
    pixels that are edges in nearly every frame while the picture under them changes. Only
    meaningful for a handheld/follow shot (a still room shot is static everywhere)."""
    import cv2  # type: ignore
    if len(frames) < min_frames:
        return []
    h, w = frames[0].shape[:2]
    out = []
    for x0f, x1f in ((0.0, 0.26), (0.74, 1.0)):
        y1 = int(0.14 * h)
        xa, xb = int(x0f * w), int(x1f * w)
        grays = [cv2.cvtColor(f[:y1, xa:xb], cv2.COLOR_BGR2GRAY) for f in frames]
        edges = np.mean([cv2.Canny(g, 80, 160) > 0 for g in grays], axis=0)
        std = np.std(np.stack(grays).astype(np.float32), axis=0)
        # the scene must actually move here (else a still wall is "static" too)
        if float(np.median(std)) < 10.0:
            continue
        mask = (edges >= 0.85) & (std < 12.0)
        if mask.sum() < 0.004 * mask.size:
            continue
        ys, xs = np.nonzero(mask)
        bx0, bx1 = (xa + np.percentile(xs, 1)) / w, (xa + np.percentile(xs, 99)) / w
        by0, by1 = np.percentile(ys, 1) / h, np.percentile(ys, 99) / h
        pad = 0.012
        out.append((round(max(0.0, bx0 - pad), 4), round(max(0.0, by0 - pad), 4),
                    round(min(1.0, bx1 + pad), 4), round(min(1.0, by1 + pad * 1.8), 4)))
    return out


def find_side_overlay(frames: Sequence[np.ndarray], rows: bool = False) -> Optional[Tuple[float, ...]]:
    """A burned-in chat / alert column near a side edge: text-dense in (almost) every frame AND
    its text keeps changing (messages scroll), unlike still scenery, whose edges stay put, or
    moving scenery, which is not dense in the same place every frame. Returns normalised (x0, x1)."""
    import cv2  # type: ignore
    if len(frames) < 8:
        return None
    gx, gy = 32, 12
    step = max(1, len(frames) // 40)
    dens, change, prev = [], [], None
    for img in frames[::step]:
        e = cv2.Canny(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), 80, 160) > 0
        h_, w_ = e.shape
        ec = e[: h_ // gy * gy, : w_ // gx * gx]
        cells = ec.reshape(gy, h_ // gy, gx, w_ // gx).mean(axis=(1, 3))
        dens.append(cells >= max(float(np.percentile(cells, 85)), 0.01))
        if prev is not None:
            change.append((ec ^ prev).reshape(gy, h_ // gy, gx, w_ // gx).mean(axis=(1, 3)) / np.maximum(cells, 1e-3))
        prev = ec
    dense = np.mean(dens, axis=0) >= 0.85
    live = np.percentile(change, 75, axis=0) >= 0.15 if change else np.zeros_like(dense)
    hot = dense & live
    cols = hot.sum(axis=0) >= 1
    for side in ("right", "left"):
        rng = list(range(gx - 1, int(gx * 0.65), -1) if side == "right" else range(0, int(gx * 0.35)))
        span, gap = [], 0
        for c in rng:                       # near-contiguous from the frame edge
            if cols[c]:
                span.append(c)
                gap = 0
            else:
                gap += 1
                if (span and gap > 2) or (not span and c not in rng[:3]):   # short text lines leave the edge empty
                    break
        strong = [c for c in span if hot[:, c].sum() >= 2]                    # the text block itself
        if len(strong) >= 2 and hot[:, span].sum() >= 4:
            inner = min(strong) if side == "right" else max(strong)
            xs_ = (inner / gx, 1.0) if side == "right" else (0.0, (inner + 1) / gx)
            if not rows:
                return xs_
            # its rows (chat usually fills only the top third; the wall below it is clean)
            hr = np.nonzero((hot[:, strong] | dense[:, strong]).any(axis=1))[0]
            # + the static viewer/sub counters that usually sit just under the chat
            y0_, y1_ = (hr.min() / gy, min(1.0, (hr.max() + 1) / gy + 0.10)) if len(hr) else (0.0, 1.0)
            return xs_ + (max(0.0, y0_ - 0.02), y1_)
    return None


def refine_cuts(source: str, start: float, scenes_t: List[Tuple[float, float]], src_fps: float,
                half: float = 0.35, transitions: Optional[List[Tuple[float, float]]] = None) -> List[Tuple[float, float]]:
    """Scene cuts come from 5 fps samples, so each is only known to ~0.2 s. Re-read every frame
    around each cut and move it to where the change *begins*: a stream's slide/wipe transition
    belongs to the next layout, never to the crop of the shot before it (a speaker crop running
    through the wipe shows half a face, then a wall)."""
    import cv2  # type: ignore
    if len(scenes_t) < 2:
        return scenes_t
    bounds = [scenes_t[0][0]] + [b for _, b in scenes_t]
    fps = float(src_fps or 30.0)
    for k in range(1, len(bounds) - 1):
        b = bounds[k]
        a0 = max(bounds[k - 1] + 0.3, b - half)
        frames = list(iter_frames(source, start + a0, min(2 * half, bounds[k + 1] - 0.3 - a0) if bounds[k + 1] - 0.3 > a0 else 0.0,
                                  fps, 160))
        if len(frames) < 3:
            continue
        hs = [_hist(img) for _, img in frames]
        d = np.array([cv2.compareHist(hs[i - 1], hs[i], cv2.HISTCMP_BHATTACHARYYA) for i in range(1, len(hs))])
        m = float(d.max())
        if m < 0.2:
            continue
        i = int(np.argmax(d >= 0.35 * m)) + 1          # first frame of the change
        bounds[k] = round(a0 + frames[i][0] - 0.5 / fps, 3)
        j = int(np.nonzero(d >= 0.35 * m)[0][-1]) + 1   # the frame the change settles on
        if transitions is not None and 2 <= j - i <= int(0.6 * fps):   # a wipe/slide, not a hard cut
            transitions.append((bounds[k], round(a0 + frames[j][0] - 0.5 / fps, 3)))
    return [(bounds[i], bounds[i + 1]) for i in range(len(bounds) - 1)]


def _standup_break(samples: Sequence[Sample], t0: float, t1: float, min_part: float = 1.5, min_seated: float = 8.0) -> Optional[float]:
    """In a seated two-shot (2+ still faces at the start of the scene), the time someone gets up:
    a seat stays empty for 0.8 s while a face shows up away from every seat. None otherwise."""
    ss = [s for s in samples if t0 <= s.t < t1]
    if len(ss) < 10 or t1 - t0 < 2 * min_part:
        return None
    head = [s for s in ss if s.t < t0 + 2.0]
    ref = max(head, key=lambda s: len([f for f in s.faces if f.w >= 0.035]), default=None)
    seats = [f for f in (ref.faces if ref else []) if f.w >= 0.035]
    if len(seats) < 2:
        return None

    def near(f, seat, k=0.8):
        return abs(f.cx - seat.cx) <= max(0.03, k * seat.w) and abs(f.cy - seat.cy) <= max(0.04, k * seat.h)

    for seat in seats:   # a seat is a still face: present at that spot in most of the first 2 s
        if sum(1 for s in head if any(near(f, seat) for f in s.faces)) < 0.6 * len(head):
            return None
    run: List[float] = []
    moved_in_run = False
    for s in ss:
        if s.t < t0 + min_seated:      # a seated conversation lasts; people standing together do not sit still
            continue
        empty = any(not any(near(f, seat) for f in s.faces) for seat in seats)
        moved = any(f.w >= 0.035 and not any(near(f, seat, 1.2) for seat in seats) for f in s.faces)
        if empty:
            run.append(s.t)              # the seat empties as he rises, before his face is found elsewhere
            moved_in_run = moved_in_run or moved
            if moved_in_run and run[-1] - run[0] >= 0.8:
                tb = run[0] - 0.3
                before = [x for x in ss if x.t < tb]
                held = sum(1 for x in before if all(any(near(f, seat) for f in x.faces) for seat in seats))
                if held < 0.85 * len(before):      # they were never really sat still
                    return None
                # getting up starts before the seat is empty (leaning forward): go back, at most 2 s,
                # to the last moment every seated face was still right on its seat
                def snug(f, seat):
                    return abs(f.cx - seat.cx) <= 0.35 * seat.w and abs(f.cy - seat.cy) <= 0.25 * seat.h
                calm = [x.t for x in ss if run[0] - 2.0 <= x.t < run[0]
                        and all(any(snug(f, seat) for f in x.faces) for seat in seats)]
                if calm:
                    tb = min(tb, calm[-1] + 0.1)
                else:
                    tb = run[0] - 2.0
                tb = max(tb, t0 + min_part)
                return tb if t1 - tb >= min_part else None
        else:
            run, moved_in_run = [], False
    return None


def _follow_path(source: str, start: float, samples, idx, t0: float, t1: float, sw: int, sh: int,
                 src_fps: float, sample_fps: float, log=print) -> Dict:
    """Full-screen 9:16 follow-cam on the streamer for IRL / walk-around shots.

    The streamer is the biggest face in the shot; his clothes colour under the face is his
    signature, so he is re-identified among other people. While his face is not detected
    (back turned, bending over, running off) a CSRT body tracker, re-seeded on every confident
    face sighting, keeps the crop on him. The result is speaker-mode geometry (one tracked crop
    filling the 1080x1920 canvas), so captions, face mapping and the guard all apply unchanged."""
    import cv2  # type: ignore
    sp = playbook.section("layouts")["speaker"]
    fc = playbook.section("layouts").get("follow", {})
    frames = list(iter_frames(source, start + t0, max(0.2, t1 - t0), sample_fps, DET_W))
    by_t = [(samples[i].t - t0, samples[i].faces) for i in idx]
    all_faces = [f for _, fs in by_t for f in fs if f.score >= 0.7]
    if not frames or not all_faces:
        return {}
    big_w = float(np.percentile([f.w for f in all_faces], 90))
    seed = None
    for k, (tk, img) in enumerate(frames):
        fs = min(by_t, key=lambda p: abs(p[0] - tk))[1] if by_t else []
        cand = [f for f in fs if f.score >= 0.7 and f.w >= 0.8 * big_w]
        if cand:
            # the biggest face across the whole scene, not just this frame: a guest sitting beside
            # the streamer can be a hair bigger in the first frame (RDJ at Kai's desk)
            def scene_w(c):
                ws = []
                for _, fs2 in by_t:
                    near = [g for g in fs2 if g.score >= 0.6 and abs(g.cx - c.cx) < max(0.08, 2.5 * c.w)
                            and abs(g.cy - c.cy) < 0.2]
                    if near:
                        ws.append(max(g.w for g in near))
                return float(np.median(ws)) * min(1.0, len(ws) / max(1, 0.6 * len(by_t))) if ws else 0.0
            first = max(cand, key=lambda f: f.w)
            alt = max(cand, key=scene_w)
            # only a clearly bigger face over the whole scene beats the first frame's biggest
            seed = (k, alt if alt is not first and scene_w(alt) > 1.12 * scene_w(first) else first)
            break
    if seed is None:
        return {}
    ref = _torso_hist(frames[seed[0]][1], seed[1])
    last = seed[1]
    tracker, fh_last = None, seed[1].h

    def seed_tracker(img, f):
        ih, iw = img.shape[:2]
        x, y = max(0.0, (f.cx - 1.3 * f.w) * iw), max(0.0, (f.cy - 0.6 * f.h) * ih)
        w, h = min(2.6 * f.w * iw, iw - x - 1), min(3.2 * f.h * ih, ih - y - 1)
        if w <= 8 or h <= 8:
            return None
        tr = cv2.TrackerCSRT_create()
        tr.init(img, (int(x), int(y), int(w), int(h)))
        return tr
    times, xs, ys, srcs, others, sws, ofull = [], [], [], [], [], [], []
    for k, (tk, img) in enumerate(frames):
        ih, iw = img.shape[:2]
        # where the body tracker thinks the streamer is now (runs every frame, so a face that only
        # *looks* like him - e.g. someone wearing his arm in a hug - is rejected by position)
        pred = None
        if tracker is not None:
            ok, bb = tracker.update(img)
            if ok and bb[2] > 4:
                pred = ((bb[0] + bb[2] / 2) / iw, bb[1] / ih)
        fs = [f for f in (min(by_t, key=lambda p: abs(p[0] - tk))[1] if by_t else []) if f.score >= 0.7]
        best, best_sc = None, -9.0
        for f in fs:
            hst = _torso_hist(img, f)
            sim = float(cv2.compareHist(hst, ref, cv2.HISTCMP_CORREL)) if hst is not None and ref is not None else 0.0
            anchor = pred[0] if pred is not None else last.cx
            jump = abs(f.cx - anchor)
            if jump > max(0.06, 1.5 * last.w) and pred is not None:
                continue                      # not where the streamer's body is
            if jump > 0.4:
                continue
            size = min(f.w / max(last.w, 1e-3), 1.5)
            sc = sim + 0.4 * size - 2.0 * jump
            if (sim >= 0.35 or f.w >= 0.8 * big_w or pred is not None) and sc > best_sc:
                best, best_sc = f, sc
        if best is not None:
            last, fh_last = best, best.h
            tracker = seed_tracker(img, best) or tracker
            hst = _torso_hist(img, best)
            if hst is not None and ref is not None:
                ref = 0.9 * ref + 0.1 * hst
            times.append(tk); xs.append(best.cx); ys.append(best.cy); srcs.append("face")
            others.append([(f.cx, f.w) for f in fs if f is not best]); sws.append(best.w)
            ofull.append([f for f in fs if f is not best])
        elif pred is not None:
            times.append(tk); xs.append(pred[0]); ys.append(min(0.95, pred[1] + 0.6 * fh_last)); srcs.append("body")
            others.append([(f.cx, f.w) for f in fs]); sws.append(last.w)
            ofull.append([f for f in fs if abs(f.cx - xs[-1]) > 0.6 * last.w])
        else:
            times.append(tk); xs.append(xs[-1] if xs else last.cx); ys.append(ys[-1] if ys else last.cy); srcs.append("hold")
            others.append([(f.cx, f.w) for f in fs]); sws.append(last.w)
            ofull.append([f for f in fs if abs(f.cx - xs[-1]) > 0.6 * last.w])
    n_body = srcs.count("body")
    log(f"[layout] follow-cam: streamer tracked by face {srcs.count('face')}, body {n_body}, held {srcs.count('hold')} of {len(srcs)} samples")
    # crop: full height (no letterbox); zoom in a little only when everyone is tiny
    face_h = float(np.median([f.h for f in all_faces if f.w >= 0.6 * big_w] or [last.h])) * sh
    want_face = float(fc.get("min_face_height_pct", 12)) / 100.0
    # face height on the canvas = face_h / ch: zoom in (smaller ch) until it reaches want_face, capped
    ch = min(float(sh), max(sh / float(fc.get("max_zoom", 1.0)), face_h / want_face))
    cw = ch * 9 / 16
    if cw > sw:
        cw, ch = float(sw), sw * 16 / 9
    cw, ch = even(cw), even(ch)
    n = max(1, int(math.ceil((t1 - t0) * src_fps)))
    ft = np.arange(n) / src_fps
    # framing target per sample: the streamer, opened to a two-shot when the nearest other person
    # fits beside him, and never leaving anyone half-cut at an edge
    cwn = cw / sw
    tx = [_frame_target(x, w_, oth, cwn) for x, w_, oth in zip(xs, sws, others)]
    xi = np.interp(ft, times, xs)                      # the streamer (for the overlay rule)
    ti = np.interp(ft, times, tx)
    yi = np.interp(ft, times, ys)
    sx_ = _smooth_segment(ti, sigma=src_fps * 0.3, dead_zone=sp.get("deadzone_x", 0.05) * cw / sw * 2, max_step=1.2 / src_fps)
    sy_ = _smooth_segment(yi, sigma=src_fps * 0.5, dead_zone=sp.get("deadzone_y", 0.06) * ch / sh * 2, max_step=0.5 / src_fps)
    pxf = np.clip(sx_ * sw - cw / 2, 0, max(0, sw - cw))
    ov4 = find_side_overlay([img for _, img in frames], rows=True)
    if not ov4 and len(frames) >= 8:
        # a busy costume or crowd next to the chat breaks the full-height column test; a stream
        # chat lives in the top band: look there alone
        t4 = find_side_overlay([img[: int(img.shape[0] * 0.4)] for _, img in frames])
        if t4:
            ov4 = (t4[0], t4[1], 0.0, 0.4)
            log(f"[layout] follow-cam: overlay found in the top band at x={t4[0]:.2f}-{t4[1]:.2f}")
    if ov4 and xs:
        # a busy costume or a waving arm next to the chat reads as "text" too: the chat column
        # never holds the streamer's own face, so it starts right of where his face mostly is
        fr = float(np.percentile([x + 0.5 * w_ for x, w_ in zip(xs, sws)], 75))
        fl = float(np.percentile([x - 0.5 * w_ for x, w_ in zip(xs, sws)], 25))
        if ov4[0] > 0.5 and ov4[0] < fr:
            nx0 = fr + 0.01
            if ov4[1] - nx0 >= 0.08:
                ov4 = (nx0, ov4[1], 0.0, 0.4)
                log(f"[layout] follow-cam: overlay column trimmed to x={nx0:.2f} (the streamer's face was inside it)")
            else:
                # his costume fills the column below; a stream chat lives in the top band: look there
                tops = [img[: int(img.shape[0] * 0.4)] for _, img in frames]
                t4 = find_side_overlay(tops) if len(tops) >= 8 else None
                ov4 = (t4[0], t4[1], 0.0, 0.4) if t4 and t4[0] > 0.5 else None
                if ov4 is not None:
                    log(f"[layout] follow-cam: overlay found in the top band at x={ov4[0]:.2f}-{ov4[1]:.2f}")
        elif ov4[0] <= 0.5 and ov4[1] > fl:
            nx1 = fl - 0.01
            ov4 = (ov4[0], nx1, 0.0, 0.4) if nx1 - ov4[0] >= 0.08 else None
    ov = ov4[:2] if ov4 else None
    ov_rows = ov4[2:] if ov4 else None
    badges = [b for b in find_corner_badges([img for _, img in frames])
              # one that touches the chat column is the chat itself (plus the wall beside it): the
              # chat blur already covers it
              if ov is None or not (b[2] > ov[0] and b[0] < ov[1])]
    if badges:
        log(f"[layout] follow-cam: stream badge(s) blurred at {badges}")
    if ov is not None:   # keep the burned-in chat out of shot, unless the streamer's face needs that room
        fw = float(np.median([f.w for f in all_faces if f.w >= 0.6 * big_w] or [last.w])) * sw
        if ov[0] > 0.5:
            need = xi * sw + 0.8 * fw - cw                         # crop x that still holds his face
            pxf = np.maximum(np.minimum(pxf, ov[0] * sw - cw), need)
        else:
            need = xi * sw - 0.8 * fw
            pxf = np.minimum(np.maximum(pxf, ov[1] * sw), need)
        pxf = np.clip(pxf, 0, max(0, sw - cw))
        log(f"[layout] follow-cam: burned-in overlay at x={ov[0]:.2f}-{ov[1]:.2f} kept out of shot")
    # final pass on the finished path: smoothing and the overlay clamp can slide a face half out
    # of the frame again, so each frame is nudged until every face is fully in or fully out
    # (whichever is the smaller move that keeps the streamer and stays clear of the chat)
    fw_px = float(np.median([f.w for f in all_faces if f.w >= 0.6 * big_w] or [last.w])) * sw
    ts_ = np.asarray(times, dtype=float)
    fixed = pxf.copy()
    for k in range(n):
        j = int(np.argmin(np.abs(ts_ - ft[k])))
        lo, hi = 0.0, float(max(0, sw - cw))
        if ov is not None and ov[0] > 0.5:
            hi = min(hi, max(ov[0] * sw - cw, xi[k] * sw + 0.8 * fw_px - cw))
        elif ov is not None:
            lo = max(lo, min(ov[1] * sw, xi[k] * sw - 0.8 * fw_px))
        # the streamer's face centre stays between 22% and 75% of the frame width: never under
        # the like/comment button rail, never squeezed against the left edge
        lo = max(lo, min(hi, xi[k] * sw - 0.75 * cw))
        hi = min(hi, max(lo, xi[k] * sw - 0.22 * cw))
        c = _edge_fix((pxf[k] + cw / 2) / sw, xi[k], sws[j], others[j], cwn,
                      (lo + cw / 2) / sw, (hi + cw / 2) / sw)
        fixed[k] = c * sw - cw / 2
    if not np.allclose(fixed, pxf):
        kern = np.exp(-0.5 * (np.arange(-int(src_fps * 0.3), int(src_fps * 0.3) + 1) / max(1.0, src_fps * 0.1)) ** 2)
        kern /= kern.sum()
        pad = len(kern) // 2
        fixed = np.convolve(np.pad(fixed, pad, mode="edge"), kern, mode="valid")[:n]
        pxf = np.clip(fixed, 0, max(0, sw - cw))
    rail_lo, rail_hi = xi * sw - 0.75 * cw, xi * sw - 0.22 * cw   # hard: smoothing cannot undo it
    pxf = np.clip(np.minimum(np.maximum(pxf, rail_lo), rail_hi), 0, max(0, sw - cw))
    px = pxf.round().astype(int)
    target_c = sp.get("target_face_center_pct", 36) / 100.0
    py = np.clip(sy_ * sh - ch * target_c, 0, max(0, sh - ch)).round().astype(int)
    split = None
    if fc.get("follow_split", True):
        fy = np.array([y if src == "face" else np.nan for y, src in zip(ys, srcs)], dtype=float)
        split = _follow_split(times, xi, fy, sws, ofull, px, cw, ch, ft, sw, sh, src_fps, fc, sp, log, ov=ov, badges=badges)
    return {"crop_w": cw, "crop_h": ch, "x": px.tolist(), "y": py.tolist(), "zoom": round(sh / ch, 3),
            "split": split,
            "badges": badges,
            "pad_bottom": 0, "speaker_switches": 0, "fps": src_fps, "follow": True, "overlay": ov, "overlay_rows": ov_rows,
            "track_sources": {"face": srcs.count("face"), "body": n_body, "hold": srcs.count("hold")},
            # per sample, clip-local: was the streamer's face found, or only his body (back turned)?
            "track": [[round(t0 + tk, 2), sr] for tk, sr in zip(times, srcs)]}


def _group_in_samples(samples, idx) -> bool:
    """Per-frame view of a group: people walking around fragment face tracks, so count
    faces per sample. Most samples show 2+ people, spread across the frame, all small
    (a wide shot): a one-face crop would lose everyone else."""
    counts, spans, widths = 0, [], []
    for i in idx:
        fs = [f for f in samples[i].faces if f.score >= 0.7 and f.w >= 0.02]
        if len(fs) >= 2:
            counts += 1
            spans.append(max(f.cx for f in fs) - min(f.cx for f in fs))
            widths.append(max(f.w for f in fs))
    if not idx or counts / len(idx) < 0.4:
        return False
    return float(np.median(spans)) > 0.15 and float(np.median(widths)) < 0.09


def _group_path(samples, idx, faces_info, t0, t1, sw, sh, src_fps) -> Dict:
    """One tall (4:5) crop that holds the whole group and pans smoothly with it.
    The crop size is fixed per scene (wide enough for the usual spread of the people),
    so it only pans; when the group is wider than 4:5 allows, the crop is letterboxed."""
    gc = playbook.section("layouts").get("group", {})
    out_h = even(H * gc.get("picture_pct", 54) / 100.0)        # 4:5-ish picture, room for hook + captions
    ga = W / out_h
    tracks = [fi["track"] for fi in faces_info]
    times, cxs, spans, cys, fhs, stars = [], [], [], [], [], []
    last_star = None
    for i in idx:
        fs = [tr.hits[i] for tr in tracks if i in tr.hits]
        if not fs:
            continue
        st = max(fs, key=lambda f: f.w)              # the biggest face (nearest the camera: the streamer)
        t_now = samples[i].t - t0
        # the streamer bending over / turning away loses his face for a moment: keep framing where he
        # was (up to 2 s) instead of jumping to the smaller faces that are left
        if last_star is not None and st.w < 0.8 * last_star[0].w and t_now - last_star[1] <= 2.0:
            st = last_star[0]
        else:
            last_star = (st, t_now)
        stars.append(((st.cx - 1.4 * st.w) * sw, (st.cx + 1.4 * st.w) * sw))   # face + shoulders
        x0 = min(f.cx - f.w / 2 for f in fs) * sw
        x1 = max(f.cx + f.w / 2 for f in fs) * sw
        times.append(samples[i].t - t0)
        cxs.append((x0 + x1) / 2 / sw)
        spans.append(x1 - x0)
        cys.append(float(np.median([f.cy for f in fs])))
        fhs.append(float(np.median([f.h for f in fs])) * sh)
    if not times:
        times, cxs, spans, cys, fhs = [0.0], [0.5], [0.3 * sw], [0.4], [0.08 * sh]
    face_h = float(np.median(fhs))
    want_w = float(np.percentile(spans, 75)) + 5.0 * face_h          # people + room for shoulders / arms
    # never letterbox below min_picture_pct of the frame: a wider group is panned, not shrunk
    min_pic = float(gc.get("min_picture_pct", 50)) / 100.0
    max_cw = sh * W / (min_pic * H)
    cw = min(float(sw), max_cw, max(want_w, sh * ga * 0.75))
    ch = min(float(sh), cw / ga)
    cw, ch = even(cw), even(ch)
    pic_h = even(min(out_h, W * ch / cw))
    n = max(1, int(math.ceil((t1 - t0) * src_fps)))
    ft = np.arange(n) / src_fps
    # the group centre, slid just enough that the biggest face and its shoulders stay in shot
    cxs = [min(max(c * sw, b - cw / 2), a + cw / 2) / sw if b - a < cw else (a + b) / 2 / sw
           for c, (a, b) in zip(cxs, stars)] if stars else cxs
    xi = np.interp(ft, times, cxs)
    sx_ = _smooth_segment(xi, sigma=src_fps * 0.6, dead_zone=0.04 * cw / sw * 2, max_step=0.6 / src_fps)
    px = np.clip(sx_ * sw - cw / 2, 0, max(0, sw - cw)).round().astype(int)
    cy = float(np.median(cys)) * sh
    y = int(min(max(0, cy - ch * float(gc.get("face_center_pct", 34)) / 100.0), max(0, sh - ch)))
    return {"crop_w": cw, "crop_h": ch, "x": px.tolist(), "y": [y] * n, "fps": src_fps, "pic_h": pic_h,
            "pic_top": even(H * gc.get("top_pct", 16) / 100.0)}  # hook sits in the blur above, past the 12% UI band


def _twoshot_crop(source: str, start: float, tinfo: List[Dict], t0: float, t1: float, sw: int, sh: int,
                  prefer_cx: Optional[float] = None) -> Optional[Dict]:
    """One frame holding the two main people (a guest beside the streamer) when they sit too far
    apart for a 9:16 crop: a crop a bit wider than 9:16, shown full width over a blurred fill, so
    nobody is split into a pane twice and both faces stay whole. None when it would need to be too wide."""
    try:   # the stream's burned-in chat column: faces in it are not people in the room
        span = max(0.2, t1 - t0)   # the overlay check needs >= 8 frames: sample densely enough
        frames = [f for _, f in iter_frames(source, start + t0, span, max(0.5, min(4.0, 12.0 / span)), DET_W)][:24]
        ov = find_side_overlay(frames) if frames else None
    except Exception:  # noqa: BLE001
        ov = None
    # one person can be split over several tracks when they move: pool tracks at the same spot
    people: List[Dict] = []
    for t in sorted(tinfo, key=lambda t: -t["presence"]):
        # (a big, steady face is a person in the room even if the text detector took his side of
        # the frame for chat: a busy costume reads as "text" too)
        if t["presence"] < 0.15 or (ov and ov[0] - 0.01 <= t["cx"] <= ov[1] and t["w"] < 0.04):
            continue
        p_ = next((p for p in people if abs(p["cx"] - t["cx"]) < max(0.04, 0.8 * p["w"]) and abs(p["cy"] - t["cy"]) < 0.1), None)
        if p_ is None:
            people.append({"cx": t["cx"], "cy": t["cy"], "w": t["w"], "wmax": t["w"], "presence": t["presence"],
                           "lo": t["cx"] - 1.5 * t.get("sx", 0.0), "hi": t["cx"] + 1.5 * t.get("sx", 0.0)})
        else:
            # typical face size (presence-weighted): a few close-up seconds must not widen the
            # margins of the whole scene
            p_["w"] = (p_["w"] * p_["presence"] + t["w"] * t["presence"]) / (p_["presence"] + t["presence"])
            p_["wmax"] = max(p_.get("wmax", 0.0), t["w"])
            p_["presence"] += t["presence"]
            p_["lo"] = min(p_["lo"], t["cx"] - 1.5 * t.get("sx", 0.0))
            p_["hi"] = max(p_["hi"], t["cx"] + 1.5 * t.get("sx", 0.0))
    # the two closest-to-camera people who are there most of the time
    # prominence: how close to the camera they come (the streamer walks right up to it)
    ranked = sorted([p for p in people if p["presence"] >= 0.3], key=lambda p: -(min(1.0, p["presence"]) * p["wmax"] ** 2))[:4]
    if len(ranked) < 2:
        return None

    def span(pair):
        r = max(p["hi"] + 1.1 * p["w"] for p in pair)
        if ov and ov[0] > 0.5 and max(p["cx"] + 0.65 * p["w"] for p in pair) < ov[0] - 0.01:
            r = min(r, ov[0] - 0.008)      # the crop ends at the chat column anyway
        return (r - min(p["lo"] - 1.1 * p["w"] for p in pair)) * sw
    # the strongest pair that fits one frame (the streamer plus the guest beside him, not a
    # bystander across the room); pairs are taken in order of their weaker member's weight
    pairs = [(a, b) for i, a in enumerate(ranked) for b in ranked[i + 1:]]
    fits = [pr for pr in pairs if span(pr) <= 0.85 * sh and ranked.index(pr[0]) <= 1]
    if prefer_cx is not None:
        # the scene before was a two-shot: the same two people carry on (a seated pair with bigger
        # faces elsewhere in the room is not who the story is about)
        near = [pr for pr in [(a, b) for a, b in pairs if span((a, b)) <= 0.85 * sh]
                if abs((pr[0]["cx"] + pr[1]["cx"]) / 2 - prefer_cx) < 0.12]
        if not near:
            return None    # the caller keeps the previous frame: heads down, not gone
        fits = near
    if not fits:
        return None
    two = list(max(fits, key=lambda pr: (min(1.0, pr[0]["presence"]) * pr[0]["wmax"] ** 2)
                   + (min(1.0, pr[1]["presence"]) * pr[1]["wmax"] ** 2)))
    x0 = min(p["lo"] - 1.1 * p["w"] for p in two) * sw
    x1 = max(p["hi"] + 1.1 * p["w"] for p in two) * sw
    # the chat's usernames and platform icons: the crop ends before them when the faces (their
    # usual box, not every lean) allow it
    chat_lim = None
    if ov and ov[0] > 0.5:
        ov = (max(ov[0], max(p["cx"] + 0.65 * p["w"] for p in two) + 0.012), ov[1])
    if ov and ov[0] > 0.5 and ov[0] * sw < x1:
        face_box_r = max(p["cx"] + 0.65 * p["w"] for p in two)
        if face_box_r < ov[0] - 0.01:
            chat_lim = (ov[0] - 0.008) * sw
            x1 = min(x1, chat_lim)
    cw = x1 - x0
    if cw > 0.85 * sh:          # too wide: the faces would get small; let the split handle it
        return None
    cw = max(cw, sh * 9 / 16)
    cx = (x0 + x1) / 2
    x = int(min(max(0, cx - cw / 2), sw - cw))
    if chat_lim is not None and x + cw > chat_lim:
        x = int(max(0, chat_lim - cw))
    # vertical: the full height. The faces' size on screen is set by the crop's width alone;
    # trimming the wall above only shrinks the panel and leaves more blurred fill around it
    y = 0
    cw, ch = even(cw), even(sh - y)
    # the platform's buttons sit over the right 14%: shrink the (centred) picture until both faces
    # clear it; the picture stays centred, a lopsided band looks like a mistake
    rail = 0.82 * W   # a little short of the 86% rail: a lean or a turn of the head still clears it
    face_r = max((p["hi"] + 0.6 * p.get("wmax", p["w"])) * sw for p in two)
    rel = (face_r - x) / cw
    ow = W
    if W / 2 + W * (rel - 0.5) > rail and rel > 0.5:
        ow = int(min(W, (rail - W / 2) / (rel - 0.5)) // 2 * 2)
        ow = max(ow, int(0.78 * W) // 2 * 2)
    content_h = int(round(ow * ch / cw / 2) * 2)
    g = {"content_crop": [x, y, int(cw), int(ch)], "content_top": max(0, (H - content_h) // 2)}
    if ow < W:
        g["content_w"], g["content_left"] = ow, (W - ow) // 4 * 2
    return g


def _content_crop(sw: int, sh: int, exclude: Optional[Sequence[int]] = None, aspect: float = 4 / 3) -> List[int]:
    lo, hi = 0, sw
    if exclude:
        x0, _, x1, _ = exclude
        if (x0 + x1) / 2 < sw / 2 and sw - x1 >= 0.55 * sw:
            lo = x1
        elif (x0 + x1) / 2 >= sw / 2 and x0 >= 0.55 * sw:
            hi = x0
    avail = hi - lo
    cw = min(avail, even(sh * aspect))
    ch = min(sh, even(cw / aspect))
    x = lo + (avail - cw) // 2
    y = (sh - ch) // 2
    return [int(x), int(y), int(cw), int(ch)]


def _speaker_crop_size(face_h: float, cy_low: float, sw: int, sh: int, max_zoom: float, sp: Dict) -> Tuple[int, int]:
    """The 9:16 speaker crop (width, height) in source px: the face near target_face_height_pct,
    never zoomed past max_zoom or max_face_height_pct, and never bigger than the source. A close-up
    whose face is already over max_face_height_pct of the frame gets the whole source height (the
    face stays big; a crop taller than the video is impossible and ffmpeg refuses it)."""
    target_c = sp.get("target_face_center_pct", 36) / 100.0
    target_h = sp.get("target_face_height_pct", 20) / 100.0
    max_face_h = float(sp.get("max_face_height_pct", 30)) / 100.0
    overflow_frac = float(sp.get("max_bottom_extension_pct", 21)) / 100.0
    # a close-up whose face is past max_face_height_pct may frame wider than the source (up to
    # close_up_extend x its height): the extra lands at the bottom as the blurred mirror strip,
    # so the face shrinks to the cap and the captions get a band below the chin
    ext = float(sp.get("close_up_extend", 1.26))
    if face_h / max_face_h > sh:
        # a close-up: the detector's box runs eyes-to-mouth, the head with its chin is ~1.2x that,
        # and the face cannot be lifted (the crop already starts at the top of the shot): aim a
        # little smaller so the caption band under the chin stays clear
        max_face_h *= float(sp.get("close_up_face_factor", 0.85))
    lo_h = min(sh * ext, max(sh / max_zoom, face_h / max_face_h))    # most zoom we accept
    hi_h = min(max(float(sh), lo_h), max(lo_h, face_h / target_h))   # ideal face size
    ch = hi_h
    # a face sitting low in the source is lifted by (a) letting the crop run past
    # the bottom edge into a blurred mirror strip (it lands under the platform UI)
    # and (b) zooming in a little, but never past max_face_height_pct.
    while ch > lo_h + 1:
        y_max = sh - ch + overflow_frac * ch
        if (cy_low - y_max) / ch <= target_c + 0.04:
            break
        ch -= 0.02 * sh
    crop_h = max(lo_h, min(float(sh), ch))
    crop_w = crop_h * 9 / 16
    if crop_w > sw:
        crop_w, crop_h = sw, sw * 16 / 9
    cw = min(even(crop_w), sw - sw % 2)
    ch = min(even(crop_h), even(sh * ext))
    return cw, ch


def _speaker_path(samples, idx, faces_info, t0, t1, sw, sh, src_fps, zoom_cap: Optional[float] = None) -> Dict:
    sp = playbook.section("layouts")["speaker"]
    target_c = sp.get("target_face_center_pct", 36) / 100.0
    target_h = sp.get("target_face_height_pct", 20) / 100.0
    max_zoom = float(zoom_cap or sp.get("max_zoom", 2.0))
    tracks = [fi["track"] for fi in faces_info]
    by_id = {tr.id: tr for tr in tracks}
    # active speaker with hysteresis (mouth-band activity EMA)
    acts = {tr.id: tr.activity() for tr in tracks}
    ema = {tr.id: 0.0 for tr in tracks}
    cur, held, seq = None, 0, []
    for i in idx:
        present = [tr.id for tr in tracks if i in tr.hits]
        for tid in ema:
            a = acts[tid].get(i, 0.0) if tid in present else 0.0
            ema[tid] = 0.65 * ema[tid] + 0.35 * (a + (by_id[tid].hits[i].w * 0.05 if tid in present else 0))
        if present:
            best = max(present, key=lambda k: ema[k])
            if cur is None or cur not in present and held > 3:
                cur, held = best, 0
            elif best != cur and held >= 6 and ema[best] > 1.6 * max(ema[cur], 1e-4):
                cur, held = best, 0
            else:
                held += 1
        else:
            held += 1
        seq.append(cur)
    # subject geometry
    subj = [by_id[tid].hits[i] for tid, i in zip(seq, idx) if tid is not None and i in by_id[tid].hits]
    if not subj:
        subj = [f for tr in tracks for f in tr.hits.values()]
    face_h = float(np.median([f.h for f in subj])) * sh
    cy_low = float(np.percentile([f.cy for f in subj], 80)) * sh
    overflow_frac = float(sp.get("max_bottom_extension_pct", 21)) / 100.0
    cw, ch = _speaker_crop_size(face_h, cy_low, sw, sh, max_zoom, sp)
    # per-sample targets
    times, xs, ys, ids = [], [], [], []
    last = None
    for tid, i in zip(seq, idx):
        f = by_id[tid].hits.get(i) if tid is not None else None
        if f is None and tid is not None and by_id[tid].hits:
            j = min(by_id[tid].hits, key=lambda k: abs(k - i))
            if abs(j - i) <= 10:
                f = by_id[tid].hits[j]
        last = f or last
        times.append(samples[i].t - t0)
        xs.append(last.cx if last else 0.5)
        ys.append(last.cy if last else 0.42)
        ids.append(tid)
    n = max(1, int(math.ceil((t1 - t0) * src_fps)))
    ft = np.arange(n) / src_fps
    if not times:
        times, xs, ys, ids = [0.0], [0.5], [0.42], [None]
    xi = np.interp(ft, times, xs)
    yi = np.interp(ft, times, ys)
    cuts = [int(round(times[k] * src_fps)) for k in range(1, len(ids)) if ids[k] != ids[k - 1] and None not in (ids[k], ids[k - 1])]
    for c in cuts:
        if 0 < c < n:
            k = next((q for q in range(len(times)) if times[q] * src_fps >= c), len(times) - 1)
            span = int(min(n, c + src_fps))
            xi[c:span], yi[c:span] = xs[k], ys[k]
    bounds = [0] + sorted(set(c for c in cuts if 0 < c < n)) + [n]
    sx_, sy_ = np.empty(n), np.empty(n)
    for a, b in zip(bounds[:-1], bounds[1:]):
        if b > a:
            sx_[a:b] = _smooth_segment(xi[a:b], sigma=src_fps * 0.35, dead_zone=sp.get("deadzone_x", 0.05) * cw / sw * 2, max_step=0.9 / src_fps)
            sy_[a:b] = _smooth_segment(yi[a:b], sigma=src_fps * 0.5, dead_zone=sp.get("deadzone_y", 0.06) * ch / sh * 2, max_step=0.5 / src_fps)
    px = np.clip(sx_ * sw - cw / 2, 0, max(0, sw - cw)).round().astype(int)
    # the crop may run past the bottom by overflow_frac of its height, no more: that strip then sits
    # wholly under the platform UI. A close-up framed taller than the source has nearly used that up;
    # it gets a sliver more (close_up_strip_pct) so caption and hook banner both fit under the chin.
    of_ = max(overflow_frac, float(sp.get("close_up_strip_pct", 24)) / 100.0) if ch > sh else overflow_frac
    y_hi = max(0, sh - ch + int(of_ * ch))
    py = np.clip(sy_ * sh - ch * target_c, 0, y_hi).round().astype(int)
    # rows the crop needs below the source (a low face lifted, or a close-up framed taller than
    # the source): rendered as a mirrored, blurred strip
    pad = int(max(0, int(py.max()) + ch - sh))
    pad += pad % 2
    return {"crop_w": cw, "crop_h": ch, "x": px.tolist(), "y": py.tolist(), "zoom": round(sh / ch, 3),
            "pad_bottom": pad, "speaker_switches": len(cuts), "fps": src_fps}


def _pip_geometry(face: Dict, box: List[int], sw: int, sh: int, loose_box: bool = False,
                  people: Optional[List[Dict]] = None) -> Dict:
    """Facecam pane crop. `loose_box`: the box was guessed from face geometry (no drawn webcam
    border), so the crop may leave it to give the head real headroom instead of clipping hair."""
    pc = playbook.section("layouts")["pip_split"]
    ph = even(H * pc.get("facecam_pane_pct", 38) / 100.0)
    aspect = W / ph
    bx0, by0, bx1, by1 = box
    bw, bh = bx1 - bx0, by1 - by0
    fcx, fcy, fh = face["cx"] * sw, face["cy"] * sh, face["h"] * sh
    crop_h = max(fh / (pc.get("face_height_in_pane_pct", 34) / 100.0), ph / float(pc.get("max_facecam_upscale", 5.0)))
    crop_h = min(crop_h, bh)
    crop_w = crop_h * aspect
    if crop_w > bw:
        crop_w = bw
        crop_h = crop_w / aspect
    crop_w, crop_h = even(crop_w), even(crop_h)
    x = min(max(fcx - crop_w / 2, bx0), bx1 - crop_w)
    aspect_c = float(pc.get("content_aspect", 16 / 9))
    content = _content_crop(sw, sh, box, aspect_c)
    cx0, _, cw0, _ = content
    if cx0 <= bx0 and bx1 <= cx0 + cw0 and people:  # zoom split: same shot in both panes
        loose_box = True
        xs = [p["cx"] * sw for p in people]
        cw = even(min(sw, max(0.62 * sw, (max(xs) - min(xs)) + 4 * max(p["w"] * sw for p in people))))
        ch = even(min(sh, cw / aspect_c))
        cw = even(ch * aspect_c)
        mx = (max(xs) + min(xs)) / 2
        ys = [p["cy"] * sh for p in people]
        my = sum(ys) / len(ys)
        content = [int(min(max(mx - cw / 2, 0), sw - cw)), int(min(max(my - ch * 0.42, 0), sh - ch)), int(cw), int(ch)]
    y_top = max(0.0, by0 - 0.6 * fh) if loose_box else by0
    y_bot = min(float(sh), by1 + 0.6 * fh) if loose_box else by1
    want_y = fcy - crop_h * pc.get("face_center_in_pane_pct", 46) / 100.0
    if loose_box:  # hair (~0.45 face heights above the face centre... plus margin) must stay in the pane
        want_y = min(want_y, fcy - 0.5 * fh - 0.45 * fh - 0.06 * crop_h)
    y = min(max(want_y, y_top), y_bot - crop_h)
    g = {"pane_h": ph, "cam_box": box, "cam_crop": [int(x), int(y), int(crop_w), int(crop_h)], "content_crop": content}
    max_up = float(pc.get("max_facecam_upscale", 3.0))
    if ph / max(1.0, crop_h) > max_up * 1.05 and bw > 8 and bh > 8 and not loose_box:
        # a tiny webcam: show the whole overlay at <= max_up instead of a blurry 5x face crop
        s = min(ph / bh, W / bw, max_up * 1.15)
        fw, fh = even(bw * s), even(bh * s)
        g["cam_fit"] = {"crop": [int(bx0), int(by0), int(even(bw)), int(even(bh))], "w": fw, "h": fh,
                        "x": int((W - fw) // 2), "y": int((ph - fh) // 2)}
    return g


def _multi_geometry(faces: List[Dict], sw: int, sh: int) -> Dict:
    mc = playbook.section("layouts")["multi"]
    pane_h = even(H * mc.get("split_pct", 50) / 100.0)
    aspect = W / pane_h
    crops = []
    for k, f in enumerate(faces[:2]):
        fh = f["h"] * sh
        # the lower pane frames a little wider: the platform UI (and often the hook banner) sits
        # below its face, so the chin needs clearance
        frac = 0.30 if k == 0 else float(mc.get("bottom_face_height_in_pane", 0.22))
        ch = max(sh / 2.2, min(sh, fh / frac))
        # the lower pane's face sits higher in its pane so the chin stays above the 78% platform UI
        c_pct = mc.get("face_center_in_pane_pct", 44) if k == 0 else mc.get("bottom_face_center_in_pane_pct", 25)
        # a face low in the source cannot be lifted by moving the crop (it already ends at the
        # bottom of the shot): zoom in until it reaches its height, within the face-size cap.
        # A bigger face needs more headroom: lower it until the hair (0.28 of the face above its
        # box) clears the pane's top edge
        ch0 = ch
        while True:
            reach = (sh - f["cy"] * sh) / max(0.05, 1 - c_pct / 100.0)
            ch = max(reach, fh / 0.45, sh / 2.6, 2.0) if reach < ch0 else ch0
            if k == 0 or c_pct >= 40 or c_pct / 100.0 - 0.78 * fh / ch >= 0.035:
                break
            c_pct += 1
        cw = ch * aspect
        if cw > sw:
            cw, ch = sw, sw / aspect
        cw, ch = even(cw), even(ch)
        x = min(max(f["cx"] * sw - cw / 2, 0), sw - cw)
        y = min(max(f["cy"] * sh - ch * c_pct / 100.0, 0), sh - ch)
        crops.append([int(x), int(y), int(cw), int(ch)])
    return {"pane_h": pane_h, "crops": crops}


def _separate_panes(geo: Dict, faces: List[Dict], sw: int, sh: int, max_face_frac: float = 0.45) -> Optional[Dict]:
    """A split pane shows one person. Shift (or, within max_face_frac, tighten) each pane so the
    other person's face stays out of it; None when the two sit too close for that (the same
    person would show in both panes: a two-shot or a speaker crop fits that shot instead)."""
    pane_h = geo["pane_h"]
    aspect = W / pane_h
    out = []
    crops = list(geo["crops"][:2])
    for k, (x, y, cw, ch) in enumerate(crops):
        # hair and shoulder reach well past the face: slide the pane until they are out too, as long
        # as its own person stays in the middle part of it (a sliced shoulder at the edge reads as a
        # framing mistake)
        f, g = faces[k], faces[1 - k]
        fx, gx = f["cx"] * sw, g["cx"] * sw
        if gx < fx:
            nx = min(max(x, gx + 1.4 * g["w"] * sw), sw - cw, fx - 0.33 * cw)
            nx = max(x, nx)
        else:
            nx = max(min(x, gx - 1.4 * g["w"] * sw - cw), 0, fx - 0.67 * cw)
            nx = min(x, nx)
        crops[k] = [int(nx), y, cw, ch]
    for k, crop in enumerate(crops):
        f, g = faces[k], faces[1 - k]
        x, y, cw, ch = crop
        fl, fr = (f["cx"] - f["w"] * 0.75) * sw, (f["cx"] + f["w"] * 0.75) * sw     # own face + margin
        gl, gr = (g["cx"] - g["w"] * 0.6) * sw, (g["cx"] + g["w"] * 0.6) * sw       # other face + margin
        if x + cw <= gl or x >= gr:
            out.append(crop)
            continue
        room = gl if g["cx"] > f["cx"] else sw - gr          # free width on f's side of g
        if room < fr - fl:
            return None
        ncw = min(cw, room)
        nch = ncw / aspect
        if f["h"] * sh / nch > max_face_frac or nch < 2:
            return None
        ncw, nch = even(ncw), even(nch)
        if g["cx"] > f["cx"]:
            nx = min(gl - ncw, max(0.0, f["cx"] * sw - ncw / 2))
        else:
            nx = max(gr, min(sw - ncw, f["cx"] * sw - ncw / 2))
        if nx > fl or nx + ncw < fr:          # own face would be cut
            return None
        rel = (f["cy"] * sh - y) / max(1.0, ch)          # keep the face at the same height in its pane
        ny = min(max(f["cy"] * sh - nch * rel, 0), sh - nch)
        out.append([int(nx), int(ny), int(ncw), int(nch)])
    return {**geo, "crops": out}


def map_face_to_output(scene: Dict, f: Face, sw: int, sh: int, frame_idx: int = 0) -> Optional[cb.Box]:
    """Source-normalised face box -> output canvas box for this scene's layout."""
    fx0, fy0 = (f.cx - f.w / 2) * sw, (f.cy - f.h / 2) * sh
    fx1, fy1 = (f.cx + f.w / 2) * sw, (f.cy + f.h / 2) * sh
    mode = scene["mode"]

    def through(crop, ox, oy, ow, oh):
        x, y, w, h = crop
        if fx1 < x or fx0 > x + w or fy1 < y or fy0 > y + h:
            return None
        sx, sy = ow / w, oh / h
        return (ox + (fx0 - x) * sx, oy + (fy0 - y) * sy, ox + (fx1 - x) * sx, oy + (fy1 - y) * sy)

    if mode == "speaker":
        g = scene["speaker"]
        k = min(max(0, frame_idx), len(g["x"]) - 1)
        return through((g["x"][k], g["y"][k], g["crop_w"], g["crop_h"]), 0, 0, W, H)
    if mode == "pip":
        g = scene["pip"]
        fit = g.get("cam_fit")
        b = (through(fit["crop"], fit["x"], fit["y"], fit["w"], fit["h"]) if fit
             else through(g["cam_crop"], 0, 0, W, g["pane_h"]))
        if b is not None:
            return b
        cx, cy, cw, ch = g["content_crop"]
        oh = W * ch / cw
        return through(g["content_crop"], 0, g["content_top"], W, oh)
    if mode == "group":
        g = scene["group"]
        k = min(max(0, frame_idx), len(g["x"]) - 1)
        return through((g["x"][k], g["y"][k], g["crop_w"], g["crop_h"]), 0, g["pic_top"], W, g["pic_h"])
    if mode == "multi":
        b = map_face_to_outputs(scene, f, sw, sh, frame_idx)
        return b[0] if b else None
    g = scene["screen"]
    cx, cy, cw, ch = g["content_crop"]
    ow = g.get("content_w", W)
    return through(g["content_crop"], g.get("content_left", 0), g["content_top"], ow, ow * ch / cw)


def map_face_to_outputs(scene: Dict, f: Face, sw: int, sh: int, frame_idx: int = 0) -> List[cb.Box]:
    """Every place this source face shows up on the canvas. In a split the two crops can overlap
    in the source (the streamer walks into the shot of the people on top): the same face is
    then on screen twice, and captions must avoid both."""
    if scene["mode"] != "multi":
        b = map_face_to_output(scene, f, sw, sh, frame_idx)
        return [b] if b is not None else []
    fx0, fy0 = (f.cx - f.w / 2) * sw, (f.cy - f.h / 2) * sh
    fx1, fy1 = (f.cx + f.w / 2) * sw, (f.cy + f.h / 2) * sh
    out: List[cb.Box] = []
    g = scene["multi"]
    for k, crop in enumerate(g["crops"]):
        if k == g.get("dyn_pane", 1) and g.get("dyn"):
            d = g["dyn"]
            i = min(max(0, frame_idx), len(d["x"]) - 1)
            crop = (d["x"][i], d["y"][i], crop[2], crop[3])
        x, y, w, h = crop
        if fx1 < x or fx0 > x + w or fy1 < y or fy0 > y + h:
            continue
        oy, oh = k * g["pane_h"], (g["pane_h"] if k == 0 else H - g["pane_h"])
        sx, sy = W / w, oh / h
        out.append((max(0.0, (fx0 - x) * sx), max(oy, oy + (fy0 - y) * sy), min(float(W), (fx1 - x) * sx),
                    min(oy + oh, oy + (fy1 - y) * sy)))
    return out


def analyze(source: str, start: float, end: float, src_w: int = 0, src_h: int = 0, facecam_box: Optional[Sequence[float]] = None,
            force_mode: str = "auto", overrides: Optional[Dict] = None, zoom_cap: Optional[float] = None,
            cancel: Optional[threading.Event] = None, log=print,
            speech: Optional[Sequence[Tuple[float, float]]] = None,
            hard_cuts: Optional[Sequence[Tuple[float, float]]] = None) -> Dict:
    """Full layout plan for the clip window [start, end] (source seconds).

    facecam_box: optional user-drawn webcam rectangle, normalised [x0, y0, x1, y1].
    force_mode:  "auto" or one of MODES applied to every scene.
    overrides:   {scene_index: mode}; the UI's per-scene framing override.
    speech:      clip-local (a, b) ranges where someone talks (from the transcript); in a zoom split
                 the close-up goes to the person whose mouth moves most while someone is talking.
    hard_cuts:   clip-local (a, b) editor cuts. What plays after a cut is another moment, so it
                 starts its own scene and gets framed on its own.
    """
    lcfg = playbook.section("layouts")
    sd = lcfg.get("scene_detection", {})
    dur = end - start
    wipes: List[Tuple[float, float]] = []
    samples, sw, sh, src_fps = sample_clip(source, start, end, float(sd.get("sample_fps", 5)), cancel)
    sw, sh = sw or src_w, sh or src_h
    scenes_t = detect_scenes(samples, dur, float(sd.get("threshold", 0.42)), float(sd.get("min_scene_s", 1.2)))
    if sd.get("frame_accurate_cuts", True):
        scenes_t = refine_cuts(source, start, scenes_t, src_fps, transitions=wipes)
    for ca, cb_ in (hard_cuts or []):
        for tc in (ca, cb_):
            out_: List[Tuple[float, float]] = []
            for t0, t1 in scenes_t:
                if t0 + 0.4 < tc < t1 - 0.4:
                    out_ += [(t0, tc), (tc, t1)]
                else:
                    out_.append((t0, t1))
            scenes_t = out_
    split: List[Tuple[float, float]] = []
    stood: List[float] = []
    for t0, t1 in scenes_t:          # a seated two-shot where someone gets up: seated part, then the rest
        tb = _standup_break(samples, t0, t1)
        if tb is not None:
            log(f"[layout] someone stands up at {tb:.1f}s -> new scene (seated split, then follow-cam)")
            split += [(t0, tb), (tb, t1)]
            stood.append(tb)
        else:
            split.append((t0, t1))
    merged_t: List[Tuple[float, float]] = []
    for t0, t1 in split:            # a sliver of a scene (two cut points a frame apart) joins its neighbour
        if merged_t and t1 - t0 < 0.25:
            merged_t[-1] = (merged_t[-1][0], t1)
        elif merged_t and merged_t[-1][1] - merged_t[-1][0] < 0.25:
            merged_t[-1] = (merged_t[-1][0], t1)
        else:
            merged_t.append((t0, t1))
    stood = [tb for tb in stood if any(abs(tb - a) < 1e-6 for a, _ in merged_t)]
    scenes_t = merged_t
    force_mode = normalize_layout(force_mode)
    overrides = {int(k): normalize_layout(v) for k, v in (overrides or {}).items() if normalize_layout(v) != "auto"}
    pd = lcfg.get("pip_detection", {})
    cam = None if facecam_box else find_global_cam(samples)
    if cam:
        log(f"[layout] webcam overlay at x={cam['cx']:.2f} y={cam['cy']:.2f} (face {cam['w']:.3f} wide, in {cam['presence'] * 100:.0f}% of samples)")
    scenes: List[Dict] = []
    cam_cache: Dict[str, List[int]] = {}
    for si, (t0, t1) in enumerate(scenes_t):
        idx = [i for i, s in enumerate(samples) if t0 <= s.t < t1] or [min(range(len(samples)), key=lambda i: abs(samples[i].t - t0))] if samples else []
        tinfo = _scene_tracks(samples, idx) if idx else []
        mode, extra = classify_scene(tinfo, facecam_box, cam, idx)
        if mode in ("speaker", "multi") and _group_in_samples(samples, idx):
            mode, extra = "group", {"faces": [t for t in tinfo if t["presence"] >= 0.1] or tinfo}
        if any(abs(t0 - tb) < 1e-6 for tb in stood):   # he got up: follow him around the room
            mode, extra = "group", {"faces": [t for t in tinfo if t["presence"] >= 0.1] or tinfo}
        auto_mode = mode
        want = overrides.get(si) or (force_mode if force_mode != "auto" else None)
        if want and want != mode:
            mode = want
        scene: Dict = {"index": si, "t0": t0, "t1": t1, "mode": mode, "auto_mode": auto_mode,
                       "samples": idx, "tracks": len(tinfo), "live_faces": sum(1 for t in tinfo if t["motion"] >= LIVE_MOTION)}
        faces_live = sorted([t for t in tinfo if t["presence"] >= 0.2], key=lambda t: -(t["presence"] * t["w"] * (1 + 30 * t["motion"])))
        if mode == "pip":
            face = extra.get("face") or (faces_live[-1] if faces_live else None)
            if face is None:
                mode = scene["mode"] = "screen"
            else:
                if facecam_box:
                    box = [int(facecam_box[0] * sw), int(facecam_box[1] * sh), int(facecam_box[2] * sw), int(facecam_box[3] * sh)]
                    method = "user"
                else:
                    key = f"{round(face['cx'], 2)}:{round(face['cy'], 2)}"
                    if key in cam_cache:
                        box, method = cam_cache[key]
                    else:
                        frames = _read_frames(source, start, np.linspace(t0, max(t0, t1 - 0.05), 8).tolist())
                        box, method = find_cam_box(frames, (face["cx"], face["cy"], face["w"], face["h"]), sw, sh,
                                                   float(pd.get("box_face_width_mult", 5.0)), float(pd.get("box_aspect", 16 / 9)))
                        cam_cache[key] = (box, method)
                # a "facecam" whose box sits inside the shared shot is a zoom of that same shot (a close-up
                # cut from a wide two-shot), not an overlay: the crop may leave the box for headroom and the
                # lower pane should frame the people, not the whole frame with its chat overlay
                others = [t for t in faces_live if t is not face]
                two = None if want else _sitdown_pair(face, faces_live, box, sw, sh, lcfg)
                if two is not None:  # a seated two-shot, not a webcam: each person gets their own pane
                    log(f"[layout] scene {si}: seated two-shot (close-up cut from the same shot) -> multi split")
                    mode = scene["mode"] = scene["auto_mode"] = "multi"
                    extra = {"faces": two}
            if mode == "pip":
                talker = _main_talker(samples, face, faces_live, speech, box, sw, sh, lcfg) if speech else None
                if talker is not None:
                    log(f"[layout] zoom split: close-up on the main talker at x={talker['cx']:.2f} (was x={face['cx']:.2f})")
                    face = {k: talker[k] for k in ("cx", "cy", "w", "h", "presence", "motion")}
                    box, method = find_cam_box(_read_frames(source, start, np.linspace(t0, max(t0, t1 - 0.05), 8).tolist()),
                                               (face["cx"], face["cy"], face["w"], face["h"]), sw, sh,
                                               float(pd.get("box_face_width_mult", 5.0)), float(pd.get("box_aspect", 16 / 9)))
                    others = [t for t in faces_live if abs(t["cx"] - face["cx"]) > 0.02]
                g = _pip_geometry(face, box, sw, sh, loose_box=(method == "face-geometry"), people=[face] + others)
                cx, cy, cw, ch = g["content_crop"]
                content_h = int(round(W * ch / cw))
                g["content_top"] = min(H - content_h, g["pane_h"] + int(0.07 * H))
                g["box_method"] = method
                scene["pip"] = g
                late = (_pip_face_arrives(source, start, t0, t1, g["cam_crop"], sw, sh, src_fps)
                        if si > 0 and (not scenes or scenes[-1].get("mode") != "pip") else None)   # only on a layout change into PiP
                if late is not None:
                    wipes.append((round(t0, 3), round(late, 3)))   # cut when silent ...
                    scene["hold_start"] = round(late - t0, 3)       # ... else freeze the first good frame
                    log(f"[layout] pip scene at {t0:.2f}s: the stream's cam box is empty until {late:.2f}s (its own transition)")
        if mode == "twoshot":
            prev = scenes[-1] if scenes else None
            pcx = None
            if prev is not None and prev.get("twoshot"):
                c0 = prev["screen"]["content_crop"]
                pcx = (c0[0] + c0[2] / 2) / sw
            g2 = _twoshot_crop(source, start, tinfo, t0, t1, sw, sh, prefer_cx=pcx)
            if g2 is not None and prev is not None and prev.get("twoshot"):
                c0, c1 = prev["screen"]["content_crop"], g2["content_crop"]
                inside = max(0, min(c0[0] + c0[2], c1[0] + c1[2]) - max(c0[0], c1[0])) / max(1, c1[2])
                if (abs((c0[0] + c0[2] / 2) - (c1[0] + c1[2] / 2)) < 0.12 * c0[2] and abs(c0[2] - c1[2]) < 0.15 * c0[2]) \
                        or inside >= 0.9:
                    # same two people, same spot (or the new frame sits inside the old one, e.g. a
                    # lean or a reach): no reframe jolt at the cut
                    g2 = dict(prev["screen"])
            if g2 is None and prev is not None and prev.get("twoshot"):
                # the guest turned away (no face found) but nobody moved: keep the same frame
                # (also when the pair's faces are not found: looking down at something, not gone)
                g2 = dict(prev["screen"])
            if g2 is None:
                mode = scene["mode"] = "group"
            else:
                log(f"[layout] scene {si}: two-shot, both people in one frame (crop x={g2['content_crop'][0]} w={g2['content_crop'][2]})")
                mode = scene["mode"] = "screen"
                scene["screen"] = g2
                scene["twoshot"] = True
        if mode == "multi":
            fs = extra.get("faces") or sorted(faces_live[:2], key=lambda t: t["cx"])
            if len(fs) < 2:
                mode = scene["mode"] = "speaker" if fs else "screen"
            else:
                geo = _multi_geometry(fs, sw, sh)
                sep = geo if want == "multi" else _separate_panes(geo, fs, sw, sh)
                if sep is not None:
                    scene["multi"] = sep
                else:
                    # the two sit too close for a pane each (a tight two-shot, or a face cut by
                    # the show's own frame edge): both in one frame, else follow whoever talks
                    g2 = _twoshot_crop(source, start, tinfo, t0, t1, sw, sh)
                    if g2 is not None:
                        log(f"[layout] scene {si}: the two are too close for a pane each -> two-shot")
                        mode = scene["mode"] = "screen"
                        scene["screen"] = g2
                        scene["twoshot"] = True
                    else:
                        log(f"[layout] scene {si}: the two are too close for a pane each -> speaker crop")
                        mode = scene["mode"] = "speaker"
                        extra = {"faces": fs}
        if mode == "group":   # IRL / walk-around: full-screen follow-cam on the streamer
            g = _follow_path(source, start, samples, idx, t0, t1, sw, sh, src_fps,
                             float(sd.get("sample_fps", 5)), log) if idx else {}
            # only a real camera shot (or cutaway): a piece the editor's own cut sliced off one long
            # shot keeps that shot's layout, or the framing would flash and come back
            sliced = any(min(abs(t0 - tc), abs(t1 - tc)) < 0.05 for r_ in (hard_cuts or []) for tc in r_)
            if g and g.get("split") and not want and not sliced and t1 - t0 <= float(lcfg["multi"].get("min_follow_split_s", 2.0)):
                # two panes need a moment to read, and split, a quick crowd shot often shows the same
                # people twice: frame the followed person full-screen with the speaker framing
                fx = (g["x"][len(g["x"]) // 2] + g["crop_w"] / 2) / sw
                cand = [t for t in tinfo if t["presence"] >= 0.3 and t["score"] >= 0.7] or tinfo
                if cand:
                    mode = scene["mode"] = "speaker"
                    extra = {"faces": [min(cand, key=lambda t: abs(t["cx"] - fx) - 0.5 * t["w"])]}
                    log(f"[layout] scene {si}: crowd shot of {t1 - t0:.1f}s -> one person full-frame, no split")
            if mode != "group":
                pass
            elif g and g.get("split") and not want:
                mode = scene["mode"] = "multi"
                scene["follow"] = True
                scene["speaker"] = g
                sp_ = g["split"]
                prev = scenes[-1] if scenes else None
                if prev and prev.get("mode") == "multi" and not prev["multi"].get("dyn"):
                    # keep everyone's pane slot across the cut: if the streamer was on top in the
                    # seated split, he stays on top (a mid-payoff pane swap is disorienting)
                    sx = sp_["dyn"]["x"][0] + sp_["crops"][1][2] / 2
                    c0, c1 = prev["multi"]["crops"][:2]
                    if abs(sx - (c0[0] + c0[2] / 2)) < abs(sx - (c1[0] + c1[2] / 2)):
                        sp_ = {**sp_, "crops": [sp_["crops"][1], sp_["crops"][0]], "dyn_pane": 0}
                        log("[layout] follow split: streamer kept in the top pane (as in the previous split)")
                scene["multi"] = sp_
            elif g:
                mode = scene["mode"] = "speaker"
                scene["follow"] = True
                scene["speaker"] = g
            else:
                fs = extra.get("faces") or faces_live
                if len(fs) < 1:
                    mode = scene["mode"] = "screen"
                else:
                    scene["group"] = _group_path(samples, idx, fs, t0, t1, sw, sh, src_fps)
        if mode == "speaker" and not scene.get("follow"):
            fs = extra.get("faces") or faces_live[:3]
            # a face the show's own frame cuts in half is a neighbour, never the one to frame
            whole = [f for f in fs if f["cx"] - f["w"] / 2 > 0.03 and f["cx"] + f["w"] / 2 < 0.97]
            fs = whole or fs
            if not fs:
                mode = scene["mode"] = "screen"
            else:
                scene["speaker"] = _speaker_path(samples, idx, fs, t0, t1, sw, sh, src_fps, zoom_cap)
        if mode == "screen" and not scene.get("twoshot"):
            sc = lcfg.get("screen", {})
            crop = _content_crop(sw, sh, None, float(sc.get("content_aspect", 4 / 3)))
            scene["screen"] = {"content_crop": crop, "content_top": int(H * sc.get("content_top_pct", 20) / 100.0)}
        scenes.append(scene)
    # faces in output coordinates per sample (for caption placement + guard)
    for sc in scenes:
        fo = []
        for i in sc["samples"]:
            s = samples[i]
            fidx = int(round((s.t - sc["t0"]) * src_fps))
            boxes = []
            for f in s.faces:
                if f.score < 0.7 or f.h * sh < 0.85 * f.w * sw:   # a wide box is a hat or a logo, not a face
                    continue
                for b in map_face_to_outputs(sc, f, sw, sh, fidx):
                    if (b[2] - b[0]) >= 0.04 * W and (b[3] - b[1]) >= 0.85 * (b[2] - b[0]):
                        boxes.append(tuple(round(v, 1) for v in b))
            fo.append((round(s.t, 3), boxes))
        sc["faces_out"] = fo
        # how many usable faces the SOURCE showed (crop or not): no face there = covered or turned
        # away, which no reframing can fix (the guard does not count it as a lost speaker)
        sc["src_faces"] = [(round(samples[i].t, 3), sum(1 for f in samples[i].faces
                                                       if f.score >= 0.7 and f.h * sh >= 0.85 * f.w * sw))
                           for i in sc["samples"]]
    cam_box = next((sc["pip"]["cam_box"] for sc in scenes if "pip" in sc and sc["pip"].get("box_method", "").startswith("edges")), None)
    plan = {"source_size": [sw, sh], "src_fps": src_fps, "duration": dur, "samples": len(samples),
            "cam_box_norm": [round(cam_box[0] / sw, 4), round(cam_box[1] / sh, 4), round(cam_box[2] / sw, 4), round(cam_box[3] / sh, 4)] if cam_box and sw and sh else None,
            "detector": get_detector().kind, "scenes": scenes, "transitions": [list(w) for w in wipes]}
    log(f"[layout] {len(scenes)} scene(s): " + ", ".join(f"{s['mode']}@{s['t0']:.1f}s" for s in scenes))
    return plan


def plan_summary(plan: Dict) -> List[Dict]:
    """JSON-safe per-scene summary (no per-frame arrays)."""
    out = []
    for s in plan.get("scenes", []):
        d = {k: s.get(k) for k in ("index", "t0", "t1", "mode", "auto_mode", "tracks", "live_faces", "caption_y", "hook_y",
                                   "out_start", "out_end")}
        if "pip" in s:
            d["pip"] = {k: s["pip"][k] for k in ("cam_box", "cam_crop", "content_crop", "pane_h", "content_top", "box_method")}
        if "speaker" in s:
            d["speaker"] = {k: s["speaker"].get(k) for k in ("crop_w", "crop_h", "zoom", "pad_bottom", "speaker_switches", "follow", "track_sources")}
        if "multi" in s:
            d["multi"] = s["multi"]
        if "group" in s:
            d["group"] = {k: s["group"].get(k) for k in ("crop_w", "crop_h", "pic_h", "pic_top")}
        if "screen" in s:
            d["screen"] = s["screen"]
        out.append(d)
    return out
