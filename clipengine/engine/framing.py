"""Speaker-aware 9:16 framing.

1. Sample frames (~6 fps) inside the clip window and detect faces with
   MediaPipe's BlazeFace (Tasks API, models/blaze_face_short_range.tflite),
   falling back to OpenCV's Haar cascade.
2. Associate detections into tracks and estimate who is talking from
   mouth-region motion energy.
3. Pick an active-speaker target per sample with hysteresis (no ping-pong),
   hard-cut on speaker switches, and smooth camera motion within a shot with a
   dead-zone + Gaussian smoothing + velocity clamp so framing never jitters.
4. Emit one crop-x (and y) per output frame, consumed by ffmpeg via sendcmd.
"""
from __future__ import annotations

import atexit
import math
import os
import threading
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from ..paths import models_dir

FACE_MODEL_URL = "https://storage.googleapis.com/mediapipe-models/face_detector/blaze_face_short_range/float16/latest/blaze_face_short_range.tflite"
YUNET_MODEL = "face_detection_yunet_2023mar.onnx"
YUNET_URL = "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/" + YUNET_MODEL
_DET_LOCK = threading.Lock()


@dataclass
class Face:
    cx: float  # normalised 0..1 (box centre)
    cy: float
    w: float
    h: float
    score: float = 1.0
    activity: float = 0.0
    eye_y: Optional[float] = None  # normalised eye-line height, when the detector gives landmarks

    @property
    def top(self) -> float:
        return self.cy - self.h / 2

    @property
    def bottom(self) -> float:
        return self.cy + self.h / 2


@dataclass
class Track:
    id: int
    samples: Dict[int, Face] = field(default_factory=dict)  # sample index -> face

    def last(self) -> Optional[Face]:
        if not self.samples:
            return None
        return self.samples[max(self.samples)]


def _fetch_model(name: str, url: str) -> bool:
    p = models_dir() / name
    if p.exists() and p.stat().st_size > 10_000:
        return True
    try:
        import requests
        r = requests.get(url, timeout=30)
        r.raise_for_status()
        p.write_bytes(r.content)
        return True
    except Exception:
        return False


class FaceDetector:
    """OpenCV YuNet (good on small facecam / wide-shot faces), else MediaPipe
    BlazeFace, else a Haar cascade."""

    def __init__(self, prefer: str = "auto") -> None:
        import cv2  # type: ignore

        self.kind = "none"
        self._mp = None
        self._haar = None
        self._yunet = None
        if prefer in ("auto", "yunet") and hasattr(cv2, "FaceDetectorYN") and _fetch_model(YUNET_MODEL, YUNET_URL):
            try:
                self._yunet = cv2.FaceDetectorYN.create(str(models_dir() / YUNET_MODEL), "", (320, 320), 0.62, 0.3, 5000)
                self.kind = "yunet"
            except Exception:
                self._yunet = None
        if self._yunet is None and prefer in ("auto", "mediapipe") and _fetch_model("blaze_face_short_range.tflite", FACE_MODEL_URL):
            try:
                import mediapipe as mp  # type: ignore
                from mediapipe.tasks import python as mp_python  # type: ignore
                from mediapipe.tasks.python import vision  # type: ignore

                opts = vision.FaceDetectorOptions(
                    base_options=mp_python.BaseOptions(model_asset_path=str(models_dir() / "blaze_face_short_range.tflite")),
                    running_mode=vision.RunningMode.IMAGE,
                    min_detection_confidence=0.45,
                )
                self._mp = (mp, vision.FaceDetector.create_from_options(opts))
                self.kind = "mediapipe"
            except Exception:
                self._mp = None
        if self._yunet is None and self._mp is None:
            self._haar = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
            self.kind = "haar"

    def detect(self, bgr: np.ndarray, min_w: float = 0.008) -> List[Face]:
        import cv2  # type: ignore
        h, w = bgr.shape[:2]
        faces: List[Face] = []
        if self._yunet is not None:
            with _DET_LOCK:
                self._yunet.setInputSize((w, h))
                _, res = self._yunet.detect(bgr)
            for f in (res if res is not None else []):
                x, y, fw, fh = (float(v) for v in f[:4])
                if fh < 0.85 * fw:   # a face box is taller than wide; a wide one is a hat, a logo, a chest plate
                    continue
                eye_y = (float(f[5]) + float(f[7])) / 2 / h
                faces.append(Face((x + fw / 2) / w, (y + fh / 2) / h, fw / w, fh / h, float(f[14]), eye_y=eye_y))
        elif self._mp is not None:
            mp, det = self._mp
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            img = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
            with _DET_LOCK:
                res = det.detect(img)
            for d in res.detections or []:
                bb = d.bounding_box
                score = float(d.categories[0].score) if d.categories else 1.0
                faces.append(Face((bb.origin_x + bb.width / 2) / w, (bb.origin_y + bb.height / 2) / h,
                                  bb.width / w, bb.height / h, score))
        elif self._haar is not None:
            gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
            for (x, y, fw, fh) in self._haar.detectMultiScale(gray, 1.1, 5, minSize=(max(24, w // 30), max(24, w // 30))):
                faces.append(Face((x + fw / 2) / w, (y + fh / 2) / h, fw / w, fh / h, 0.8))
        return [f for f in faces if f.w > min_w]


_DETECTOR: Optional[FaceDetector] = None


def get_detector() -> FaceDetector:
    global _DETECTOR
    if _DETECTOR is None:
        _DETECTOR = FaceDetector()
        atexit.register(_close_detector)
    return _DETECTOR


def _close_detector() -> None:
    """Close MediaPipe explicitly; its __del__ fails during interpreter teardown."""
    if _DETECTOR is not None and _DETECTOR._mp is not None:
        try:
            _DETECTOR._mp[1].close()
        except Exception:
            pass
        _DETECTOR._mp = None


def _mouth_roi(gray: np.ndarray, f: Face) -> np.ndarray:
    h, w = gray.shape[:2]
    x0 = int((f.cx - f.w * 0.3) * w)
    x1 = int((f.cx + f.w * 0.3) * w)
    y0 = int((f.cy + f.h * 0.1) * h)
    y1 = int((f.cy + f.h * 0.55) * h)
    x0, x1 = max(0, x0), min(w, max(x0 + 2, x1))
    y0, y1 = max(0, y0), min(h, max(y0 + 2, y1))
    import cv2  # type: ignore
    roi = gray[y0:y1, x0:x1]
    if roi.size == 0:
        return np.zeros((16, 24), np.float32)
    return cv2.resize(roi, (24, 16)).astype(np.float32)


def analyze_faces(video_path: str, start: float, end: float, sample_fps: float = 6.0,
                  cancel: Optional[threading.Event] = None) -> Dict:
    """Detect + track faces between start and end (seconds)."""
    import cv2  # type: ignore

    det = get_detector()
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return {"times": [], "tracks": [], "detector": det.kind}
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, start) * 1000.0)
    step = max(1, int(round(fps / sample_fps)))
    times: List[float] = []
    tracks: List[Track] = []
    prev_rois: Dict[int, np.ndarray] = {}
    frame_i, sample_i = 0, 0
    next_id = 0
    while True:
        if cancel is not None and cancel.is_set():
            break
        ok = cap.grab()
        if not ok:
            break
        t = start + frame_i / fps
        if t > end:
            break
        if frame_i % step == 0:
            ok, frame = cap.retrieve()
            if not ok:
                break
            h, w = frame.shape[:2]
            scale = 640.0 / w if w > 640 else 1.0
            small = cv2.resize(frame, (int(w * scale), int(h * scale))) if scale != 1.0 else frame
            faces = det.detect(small)
            gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
            used = set()
            for f in sorted(faces, key=lambda x: -x.w):
                best, best_d = None, 0.18
                for tr in tracks:
                    if tr.id in used:
                        continue
                    lf = tr.last()
                    last_idx = max(tr.samples) if tr.samples else -99
                    if lf is None or sample_i - last_idx > sample_fps * 3:
                        continue
                    d = math.hypot(lf.cx - f.cx, lf.cy - f.cy)
                    if d < best_d:
                        best, best_d = tr, d
                if best is None:
                    best = Track(next_id)
                    next_id += 1
                    tracks.append(best)
                used.add(best.id)
                roi = _mouth_roi(gray, f)
                if best.id in prev_rois:
                    f.activity = float(np.mean(np.abs(roi - prev_rois[best.id]))) / 255.0
                prev_rois[best.id] = roi
                best.samples[sample_i] = f
            times.append(t - start)
            sample_i += 1
        frame_i += 1
    cap.release()
    # drop flickery tracks (seen < 15% of samples and < 1s)
    keep = [tr for tr in tracks if len(tr.samples) >= max(int(sample_fps), int(0.15 * max(1, len(times))))]
    if not keep and tracks:
        keep = [max(tracks, key=lambda tr: len(tr.samples))]
    return {"times": times, "tracks": keep, "detector": det.kind, "sample_fps": sample_fps}


def _active_speaker_sequence(analysis: Dict, switch_ratio: float = 1.6, min_hold_s: float = 1.2) -> List[Optional[int]]:
    """Per-sample track id of the active speaker, with hysteresis."""
    times = analysis["times"]
    tracks: List[Track] = analysis["tracks"]
    sfps = analysis.get("sample_fps", 6.0)
    if not tracks:
        return [None] * len(times)
    ema = {tr.id: 0.0 for tr in tracks}
    seq: List[Optional[int]] = []
    current: Optional[int] = None
    held = 0
    alpha = 0.35
    for i in range(len(times)):
        present = {tr.id: tr.samples[i] for tr in tracks if i in tr.samples}
        for tid in ema:
            act = present[tid].activity if tid in present else 0.0
            size_bonus = present[tid].w * 0.02 if tid in present else 0.0
            ema[tid] = (1 - alpha) * ema[tid] + alpha * (act + size_bonus)
        if not present:
            seq.append(current)
            held += 1
            continue
        best = max(present, key=lambda k: ema[k])
        if current is None or current not in present:
            current, held = best, 0
        elif best != current and held >= min_hold_s * sfps and ema[best] > switch_ratio * max(ema[current], 1e-4):
            current, held = best, 0
        else:
            held += 1
        seq.append(current)
    return seq


def sample_rate(analysis: Dict) -> float:
    return float(analysis.get("sample_fps") or 6.0)


def _smooth_segment(xs: np.ndarray, sigma: float, dead_zone: float, max_step: float) -> np.ndarray:
    # dead-zone: hold position until the subject leaves a band around it
    held = np.empty_like(xs)
    cur = xs[0]
    for i, x in enumerate(xs):
        if abs(x - cur) > dead_zone:
            cur = x - math.copysign(dead_zone * 0.5, x - cur)
        held[i] = cur
    # gaussian smoothing
    if sigma > 0 and len(held) > 3:
        radius = int(3 * sigma)
        k = np.exp(-0.5 * (np.arange(-radius, radius + 1) / sigma) ** 2)
        k /= k.sum()
        padded = np.pad(held, radius, mode="edge")
        held = np.convolve(padded, k, mode="valid")
    # velocity clamp
    out = held.copy()
    for i in range(1, len(out)):
        d = out[i] - out[i - 1]
        if abs(d) > max_step:
            out[i] = out[i - 1] + math.copysign(max_step, d)
    return out


def crop_path(analysis: Dict, duration: float, out_fps: float, src_w: int, src_h: int,
              crop_w: int, crop_h: int, target: str = "speaker", track_rank: int = 0) -> Dict:
    """Per-frame crop x/y (pixels) for a crop window of crop_w x crop_h.

    target="speaker": follow the active speaker (with hard cuts on switches).
    target="track":   follow the `track_rank`-th track ordered by x (split-screen).
    """
    n = max(1, int(math.ceil(duration * out_fps)))
    times = analysis.get("times") or []
    tracks: List[Track] = analysis.get("tracks") or []
    default_cx, default_cy = 0.5, 0.42
    if not times or not tracks:
        xs = np.full(n, default_cx)
        ys = np.full(n, default_cy)
        cuts: List[int] = []
    else:
        if target == "track":
            ordered = sorted(tracks, key=lambda tr: np.mean([f.cx for f in tr.samples.values()]))
            if track_rank >= len(ordered):
                # no second face: frame the opposite side of the first one
                only = ordered[0]
                mean_x = float(np.mean([f.cx for f in only.samples.values()]))
                xs_s = [1 - mean_x] * len(times)
                ys_s = [default_cy] * len(times)
                ids = [None] * len(times)
            else:
                tr = ordered[track_rank]
                ids = [tr.id] * len(times)
                xs_s, ys_s, last = [], [], None
                for i in range(len(times)):
                    f = tr.samples.get(i) or last
                    last = f or last
                    xs_s.append(f.cx if f else default_cx)
                    ys_s.append(f.cy if f else default_cy)
        else:
            ids = _active_speaker_sequence(analysis)
            by_id = {tr.id: tr for tr in tracks}
            xs_s, ys_s, last = [], [], None
            for i, tid in enumerate(ids):
                f = by_id[tid].samples.get(i) if tid is not None else None
                if f is None and tid is not None:
                    # nearest known sample of this track
                    ks = list(by_id[tid].samples)
                    j = min(ks, key=lambda k: abs(k - i))
                    f = by_id[tid].samples[j]
                last = f or last
                xs_s.append(last.cx if last else default_cx)
                ys_s.append(last.cy if last else default_cy)
        st = np.array(times)
        ft = np.arange(n) / out_fps
        xs = np.interp(ft, st, np.array(xs_s))
        ys = np.interp(ft, st, np.array(ys_s))
        # hard cut indices where the speaker id changes
        cuts = []
        for i in range(1, len(ids)):
            if ids[i] != ids[i - 1] and ids[i] is not None and ids[i - 1] is not None:
                cuts.append(int(round(times[i] * out_fps)))
        # hard cut: jump straight to the new speaker instead of panning across
        for c in cuts:
            if 0 < c < n:
                j = next((k for k in range(len(times)) if times[k] * out_fps >= c), len(times) - 1)
                span = int(min(n, c + out_fps / sample_rate(analysis)))
                xs[c:span] = xs_s[j]
                ys[c:span] = ys_s[j]
    # smooth each shot separately (smoothing never crosses a cut)
    bounds = [0] + [c for c in sorted(set(cuts)) if 0 < c < n] + [n]
    sx, sy = np.empty(n), np.empty(n)
    for a, b in zip(bounds[:-1], bounds[1:]):
        if b <= a:
            continue
        sx[a:b] = _smooth_segment(xs[a:b], sigma=out_fps * 0.35, dead_zone=0.06, max_step=0.9 / out_fps)
        sy[a:b] = _smooth_segment(ys[a:b], sigma=out_fps * 0.5, dead_zone=0.08, max_step=0.5 / out_fps)
    px = np.clip(sx * src_w - crop_w / 2, 0, max(0, src_w - crop_w)).round().astype(int)
    # place the face at ~40% height of the crop window
    py = np.clip(sy * src_h - crop_h * 0.4, 0, max(0, src_h - crop_h)).round().astype(int)
    return {"x": px.tolist(), "y": py.tolist(), "cuts": bounds[1:-1]}


def write_sendcmd(path: str, filter_name: str, xs: List[int], ys: List[int], fps: float) -> None:
    lines = []
    lx, ly = None, None
    for i, (x, y) in enumerate(zip(xs, ys)):
        if x == lx and y == ly:
            continue
        t = i / fps
        lines.append(f"{t:.4f} {filter_name} x {x}, {filter_name} y {y};")
        lx, ly = x, y
    if not lines:
        lines.append(f"0.0 {filter_name} x 0, {filter_name} y 0;")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def even(v: float) -> int:
    v = int(v)
    return v - (v % 2)


def nine_sixteen_crop(src_w: int, src_h: int, ratio: float = 9 / 16) -> Tuple[int, int]:
    if src_w / max(1, src_h) > ratio:
        return even(src_h * ratio), even(src_h)
    return even(src_w), even(src_w / ratio)


def ensure_face_model() -> bool:
    return get_detector().kind in ("yunet", "mediapipe")


if __name__ == "__main__":  # pragma: no cover
    import sys
    print(os.path.basename(sys.argv[1]), analyze_faces(sys.argv[1], 0, 10)["detector"])
