import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
FIXTURES = ROOT / "tests" / "fixtures"


@pytest.fixture(autouse=True)
def isolated_home(tmp_path, monkeypatch):
    """Every test gets its own data/ + output/ (never touches the real app data)."""
    monkeypatch.setenv("CLIPENGINE_HOME", str(tmp_path))
    monkeypatch.setenv("CLIPENGINE_NO_RADAR", "1")
    monkeypatch.setenv("NOTIFY_DESKTOP", "false")
    from clipengine import config
    config.reset_cache()
    yield tmp_path
    config.reset_cache()


def next_page(payload) -> str:
    """Wrap objects the way Next.js App Router embeds RSC flight data."""
    flight = "1:" + json.dumps(payload)
    chunk = json.dumps(flight)
    return f"<html><body><script>self.__next_f.push([1,{chunk}])</script></body></html>"


@pytest.fixture
def make_next_page():
    return next_page
