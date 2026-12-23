"""Idempotent setup run by start.bat / start.sh inside the virtualenv.

- installs Python requirements (only when requirements*.txt changed)
- adds CUDA libraries for faster-whisper when an NVIDIA GPU is present
- installs Playwright's Chromium (used only for JS-rendered radar pages)
- fetches the MediaPipe face-detector model
- builds the React frontend when sources changed and Node is available
- checks ffmpeg / ffprobe and explains how to install them if missing
"""
from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
VENV_MARK = Path(sys.prefix) / ".clipengine_state"
YUNET_MODEL = "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx"
FACE_MODEL = "https://storage.googleapis.com/mediapipe-models/face_detector/blaze_face_short_range/float16/latest/blaze_face_short_range.tflite"


def say(msg: str) -> None:
    print(f"[setup] {msg}".encode("ascii", "replace").decode(), flush=True)


def state() -> dict:
    d = {}
    if VENV_MARK.exists():
        for line in VENV_MARK.read_text().splitlines():
            if "=" in line:
                k, v = line.split("=", 1)
                d[k] = v
    return d


def save_state(d: dict) -> None:
    VENV_MARK.write_text("\n".join(f"{k}={v}" for k, v in d.items()))


def digest(*paths: Path) -> str:
    h = hashlib.sha1()
    for p in paths:
        if p.is_file():
            h.update(p.read_bytes())
        elif p.is_dir():
            for f in sorted(p.rglob("*")):
                if f.is_file():
                    h.update(str(f.relative_to(p)).encode())
                    h.update(f.read_bytes())
    return h.hexdigest()


def pip(*args: str) -> None:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "--disable-pip-version-check", *args])


def has_nvidia() -> bool:
    exe = shutil.which("nvidia-smi")
    if not exe:
        return False
    try:
        return subprocess.run([exe, "-L"], capture_output=True, timeout=15).returncode == 0
    except Exception:
        return False


def main() -> int:
    st = state()
    req_hash = digest(ROOT / "requirements.txt")
    if st.get("requirements") != req_hash:
        say("installing Python packages (first run can take a few minutes)...")
        pip("--upgrade", "pip")
        pip("-r", str(ROOT / "requirements.txt"))
        st["requirements"] = req_hash
        save_state(st)

    if has_nvidia() and sys.platform != "darwin":
        gpu_hash = digest(ROOT / "requirements-gpu.txt")
        if st.get("gpu") != gpu_hash:
            say("NVIDIA GPU detected -> installing cuBLAS/cuDNN for GPU transcription...")
            try:
                pip("-r", str(ROOT / "requirements-gpu.txt"))
                st["gpu"] = gpu_hash
                save_state(st)
            except subprocess.CalledProcessError:
                say("GPU libraries failed to install; Whisper will use the CPU.")

    if st.get("playwright") != "1":
        say("installing headless Chromium for JS-rendered campaign pages...")
        r = subprocess.run([sys.executable, "-m", "playwright", "install", "chromium"])
        if r.returncode == 0:
            st["playwright"] = "1"
            save_state(st)
        else:
            say("Playwright Chromium install failed - radar still works over HTTP.")

    model = ROOT / "models" / "blaze_face_short_range.tflite"
    if not model.exists():
        model.parent.mkdir(exist_ok=True)
        try:
            say("downloading MediaPipe face detector model...")
            urllib.request.urlretrieve(FACE_MODEL, model)
        except Exception as e:  # noqa: BLE001
            say(f"face model download failed ({e}); OpenCV fallback will be used")

    yunet = ROOT / "models" / "face_detection_yunet_2023mar.onnx"
    if not yunet.exists():
        try:
            say("downloading OpenCV YuNet face detector model...")
            urllib.request.urlretrieve(YUNET_MODEL, yunet)
        except Exception as e:  # noqa: BLE001
            say(f"YuNet model download failed ({e}); MediaPipe will be used")

    env = ROOT / ".env"
    if not env.exists() and (ROOT / ".env.example").exists():
        shutil.copy(ROOT / ".env.example", env)
        say("created .env from .env.example")

    sys.path.insert(0, str(ROOT))
    from clipengine.ffmpeg_utils import find_binary

    if not find_binary("ffmpeg") or not find_binary("ffprobe"):
        say("!! ffmpeg/ffprobe not found. Install one of:")
        say("   Windows: winget install Gyan.FFmpeg   (then reopen the terminal)")
        say("   macOS:   brew install ffmpeg")
        say("   Linux:   sudo apt install ffmpeg")
        say("   ...or put ffmpeg and ffprobe binaries into ./bin/")
    else:
        say(f"ffmpeg: {find_binary('ffmpeg')}")

    fe = ROOT / "frontend"
    npm = shutil.which("npm")
    dist_ok = (fe / "dist" / "index.html").exists()
    fe_hash = digest(fe / "src", fe / "package.json", fe / "index.html", fe / "vite.config.ts")
    if npm and (not dist_ok or st.get("frontend") != fe_hash or not (fe / "node_modules").exists()):
        say("building the web UI...")
        shell = os.name == "nt"
        if not (fe / "node_modules").exists():
            subprocess.check_call([npm, "install", "--no-audit", "--no-fund"], cwd=fe, shell=shell)
        subprocess.check_call([npm, "run", "build"], cwd=fe, shell=shell)
        st["frontend"] = fe_hash
        save_state(st)
    elif not npm and not dist_ok:
        say("!! Node.js/npm not found and the UI is not built. Install Node 18+ from https://nodejs.org and rerun.")
    say("ready.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
