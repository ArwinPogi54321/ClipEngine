"""Filesystem layout. Everything lives under the project folder by default.

Override the data root with CLIPENGINE_HOME (useful for tests).
"""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def home() -> Path:
    return Path(os.getenv("CLIPENGINE_HOME", str(ROOT))).resolve()


def data_dir() -> Path:
    p = home() / "data"
    p.mkdir(parents=True, exist_ok=True)
    return p


def output_dir() -> Path:
    p = home() / "output"
    p.mkdir(parents=True, exist_ok=True)
    return p


def downloads_dir() -> Path:
    p = data_dir() / "downloads"
    p.mkdir(parents=True, exist_ok=True)
    return p


def uploads_dir() -> Path:
    p = data_dir() / "uploads"
    p.mkdir(parents=True, exist_ok=True)
    return p


def projects_dir() -> Path:
    p = data_dir() / "projects"
    p.mkdir(parents=True, exist_ok=True)
    return p


def assets_dir() -> Path:
    p = data_dir() / "assets"
    p.mkdir(parents=True, exist_ok=True)
    return p


def models_dir() -> Path:
    p = ROOT / "models"
    p.mkdir(parents=True, exist_ok=True)
    return p


def frontend_dist() -> Path:
    return ROOT / "frontend" / "dist"
