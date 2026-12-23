"""Adapter base class."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

from ..models import Campaign


@dataclass
class AdapterResult:
    source: str
    campaigns: List[Campaign] = field(default_factory=list)
    state: str = "ok"  # ok | blocked | error | degraded
    method: str = "http"  # http | json-api | browser | none
    message: str = ""


class Adapter:
    name = "base"
    label = "Base"
    homepage = ""

    def __init__(self, use_browser: bool = True, enrich: bool = True) -> None:
        self.use_browser = use_browser
        self.enrich = enrich

    def fetch(self) -> AdapterResult:  # pragma: no cover - interface
        raise NotImplementedError

    def fetch_single(self, url: str) -> Optional[Campaign]:
        """Optional: import one campaign from its URL (manual import)."""
        return None

    def handles(self, url: str) -> bool:
        host = self.homepage.split("//")[-1].split("/")[0].replace("www.", "")
        return bool(host) and host in url
