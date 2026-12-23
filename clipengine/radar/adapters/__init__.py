"""Adapter registry. Add a new platform by subclassing `Adapter` and listing it
here (or add a no-code source via the UI's Generic watcher)."""
from __future__ import annotations

from typing import Dict, List

from .base import Adapter, AdapterResult
from .clippingnet import ClippingNetAdapter
from .clipster import ClipsterAdapter
from .contentrewards import ContentRewardsAdapter
from .generic import GenericAdapter
from .promotefun import PromoteFunAdapter
from .vyro import VyroAdapter

BUILTIN: Dict[str, type] = {
    "contentrewards": ContentRewardsAdapter,
    "vyro": VyroAdapter,
    "clipster": ClipsterAdapter,
    "clippingnet": ClippingNetAdapter,
    "promotefun": PromoteFunAdapter,
}


def build_adapters(radar_cfg: Dict) -> List[Adapter]:
    enabled = radar_cfg.get("adapters") or {}
    out: List[Adapter] = []
    for name, cls in BUILTIN.items():
        if enabled.get(name, True):
            out.append(cls(use_browser=radar_cfg.get("use_browser_fallback", True),
                           enrich=radar_cfg.get("enrich_details", True)))
    for src in radar_cfg.get("custom_sources") or []:
        if src.get("enabled", True) and src.get("url"):
            out.append(GenericAdapter(src, use_browser=radar_cfg.get("use_browser_fallback", True)))
    return out


def adapter_catalog(radar_cfg: Dict) -> List[Dict]:
    enabled = radar_cfg.get("adapters") or {}
    cat = [{"name": n, "label": c.label, "homepage": c.homepage, "builtin": True, "enabled": enabled.get(n, True)}
           for n, c in BUILTIN.items()]
    for s in radar_cfg.get("custom_sources") or []:
        cat.append({"name": GenericAdapter.source_name(s), "label": s.get("label") or s.get("url"), "homepage": s.get("url"),
                    "builtin": False, "enabled": s.get("enabled", True), "kind": s.get("kind", "auto"), "id": s.get("id")})
    return cat


__all__ = ["Adapter", "AdapterResult", "BUILTIN", "build_adapters", "adapter_catalog"]
