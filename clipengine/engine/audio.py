"""Audio signal analysis: RMS energy envelope used by the heuristic scorer."""
from __future__ import annotations

import subprocess
from typing import Dict, List

import numpy as np

from ..ffmpeg_utils import CREATE_NO_WINDOW, ffmpeg

SR = 16000
HOP_S = 0.1


def load_pcm_range(path: str, start: float, dur: float, sr: int = SR) -> np.ndarray:
    """Mono PCM of [start, start+dur] only (fast input seek)."""
    cmd = [ffmpeg(), "-v", "error", "-ss", f"{max(0.0, start):.3f}", "-t", f"{dur:.3f}", "-i", path,
           "-vn", "-ac", "1", "-ar", str(sr), "-f", "s16le", "-"]
    r = subprocess.run(cmd, capture_output=True, creationflags=CREATE_NO_WINDOW)
    if r.returncode != 0 or not r.stdout:
        return np.zeros(0, dtype=np.float32)
    return np.frombuffer(r.stdout, dtype=np.int16).astype(np.float32) / 32768.0


def load_pcm(path: str, sr: int = SR) -> np.ndarray:
    cmd = [ffmpeg(), "-v", "error", "-i", path, "-vn", "-ac", "1", "-ar", str(sr), "-f", "s16le", "-"]
    r = subprocess.run(cmd, capture_output=True, creationflags=CREATE_NO_WINDOW)
    if r.returncode != 0 or not r.stdout:
        return np.zeros(0, dtype=np.float32)
    return np.frombuffer(r.stdout, dtype=np.int16).astype(np.float32) / 32768.0


def energy_envelope(path: str) -> Dict:
    """RMS (dBFS) per 100 ms hop plus normalised z-scores."""
    pcm = load_pcm(path)
    hop = int(SR * HOP_S)
    if pcm.size < hop:
        return {"hop_s": HOP_S, "db": [], "z": []}
    n = pcm.size // hop
    frames = pcm[: n * hop].reshape(n, hop)
    rms = np.sqrt(np.mean(frames ** 2, axis=1) + 1e-10)
    db = 20 * np.log10(rms + 1e-9)
    voiced = db[db > -50]
    mu = float(np.median(voiced)) if voiced.size else float(np.median(db))
    sd = float(np.std(voiced)) if voiced.size > 1 else 1.0
    z = (db - mu) / (sd or 1.0)
    return {"hop_s": HOP_S, "db": db.round(2).tolist(), "z": z.round(3).tolist()}


def window_stats(env: Dict, start: float, end: float) -> Dict[str, float]:
    z: List[float] = env.get("z") or []
    if not z:
        return {"mean_z": 0.0, "peak_z": 0.0, "peaks": 0, "silence_ratio": 0.0}
    hop = env["hop_s"]
    a, b = int(start / hop), max(int(start / hop) + 1, int(end / hop))
    seg = np.array(z[a:b] or [0.0])
    db = np.array((env.get("db") or [])[a:b] or [-90.0])
    return {
        "mean_z": float(seg.mean()),
        "peak_z": float(seg.max()),
        "peaks": int(((seg[1:-1] > 1.5) & (seg[1:-1] >= seg[:-2]) & (seg[1:-1] >= seg[2:])).sum()) if seg.size > 2 else 0,
        "silence_ratio": float((db < -45).mean()),
    }
