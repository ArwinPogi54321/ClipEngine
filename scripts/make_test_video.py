"""Generate a ~20 s 1920x1080 test video with real synthetic speech.

Speech comes from the OS text-to-speech engine (Windows SAPI via PowerShell,
macOS `say`, Linux `espeak`/`espeak-ng`); if none exists, a tone track is used
instead (transcription then yields no words and the heuristic falls back to
audio energy).

Usage: python scripts/make_test_video.py [out.mp4] [--seconds 20]
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from clipengine.ffmpeg_utils import CREATE_NO_WINDOW, ffmpeg  # noqa: E402

SCRIPT = (
    "Here is the secret nobody tells you about making money online. "
    "Most people quit after one week, and that is the biggest mistake you can make. "
    "I tested this for ninety days and my views went up ten times. "
    "Why does it work? Because consistency beats talent every single time. "
    "So stop waiting, and post your first clip today."
)


def tts_to_wav(text: str, wav: Path) -> bool:
    try:
        if os.name == "nt":
            ps = (
                "Add-Type -AssemblyName System.Speech; "
                "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
                "$s.Rate = 1; "
                f"$s.SetOutputToWaveFile('{wav}'); "
                f"$s.Speak('{text}'); $s.Dispose()"
            )
            subprocess.run(["powershell", "-NoProfile", "-Command", ps], check=True, capture_output=True,
                           timeout=120, creationflags=CREATE_NO_WINDOW)
        elif sys.platform == "darwin" and shutil.which("say"):
            aiff = wav.with_suffix(".aiff")
            subprocess.run(["say", "-o", str(aiff), text], check=True, timeout=120)
            subprocess.run([ffmpeg(), "-y", "-v", "error", "-i", str(aiff), str(wav)], check=True)
        else:
            exe = shutil.which("espeak-ng") or shutil.which("espeak")
            if not exe:
                return False
            subprocess.run([exe, "-w", str(wav), text], check=True, timeout=120)
        return wav.exists() and wav.stat().st_size > 1000
    except Exception as e:  # pragma: no cover
        print(f"TTS unavailable: {e}", file=sys.stderr)
        return False


def make(out: Path, seconds: float = 20.0) -> Path:
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as td:
        wav = Path(td) / "speech.wav"
        has_speech = tts_to_wav(SCRIPT, wav)
        # moving "subject" box so the framer has something to follow
        video = (f"testsrc2=size=1920x1080:rate=30:duration={seconds},"
                 f"drawbox=x='700+400*sin(t/3)':y=300:w=320:h=420:color=0xF2C9A0@1:t=fill")
        cmd = [ffmpeg(), "-y", "-v", "error", "-f", "lavfi", "-i", video]
        if has_speech:
            cmd += ["-i", str(wav), "-filter_complex", f"[1:a]apad,atrim=0:{seconds},volume=1.5[a]", "-map", "0:v", "-map", "[a]"]
        else:
            cmd += ["-f", "lavfi", "-i", f"sine=frequency=440:duration={seconds}", "-map", "0:v", "-map", "1:a"]
        cmd += ["-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "128k",
                "-t", str(seconds), str(out)]
        subprocess.run(cmd, check=True, creationflags=CREATE_NO_WINDOW)
    print(f"wrote {out} (speech={'yes' if has_speech else 'no'})")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out", nargs="?", default=str(ROOT / "tests" / "fixtures" / "test_speech_20s.mp4"))
    ap.add_argument("--seconds", type=float, default=20.0)
    a = ap.parse_args()
    make(Path(a.out), a.seconds)
