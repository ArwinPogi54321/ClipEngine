"""Normalised campaign record shared by all adapters."""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional

UGC_PAT = re.compile(
    r"\b(ugc|user[- ]generated|film (yourself|your ?self|a video of yourself)|on[- ]camera|face(-| )?cam|talking head|"
    r"show your face|record yourself|unboxing|testimonial|original (content|video)s? (only|required)|"
    r"create (your own|original) (video|content)|skit|selfie video|voice ?over (yourself|your own))\b", re.I)
CLIP_PAT = re.compile(r"\b(clip|clips|clipping|clipper|clippers|repost|highlights?|edit(s|ing)?|stream(er)? clips|podcast clips?)\b", re.I)
MUSIC_PAT = re.compile(r"\b(official sound|use (the|our) (sound|song|audio)|sound campaign|song promo|music promo|audio campaign)\b", re.I)
FOLLOWERS_PAT = re.compile(r"(\d[\d,.]*\s*[kKmM]?)\+?\s*(followers|subs|subscribers)", re.I)
HASHTAG_PAT = re.compile(r"(?<![\w#])#([A-Za-z0-9_]{2,40})")
MENTION_PAT = re.compile(r"(?<![\w@])@([A-Za-z0-9_.]{2,30})")
CPM_PAT = re.compile(r"\$\s*(\d+(?:\.\d+)?)\s*(?:/|per)\s*(?:1[,.]?000|1k|k|thousand)\s*(?:views)?|"
                     r"\$\s*(\d+(?:\.\d+)?)\s*cpm|cpm[:\s]*\$?\s*(\d+(?:\.\d+)?)", re.I)


@dataclass
class Campaign:
    source: str
    external_id: str
    title: str
    url: str = ""
    brand: str = ""
    description: str = ""
    campaign_type: str = "unknown"  # clipping | ugc | music | other | unknown
    payout_type: str = "cpm"  # cpm | pool | flat | unknown
    cpm: Optional[float] = None  # USD per 1,000 views
    budget_total: Optional[float] = None
    budget_remaining: Optional[float] = None
    min_followers: Optional[int] = None
    application_required: Optional[bool] = None
    status: str = "unknown"  # active | paused | ended | upcoming | unknown
    platforms: List[str] = field(default_factory=list)
    hashtags: List[str] = field(default_factory=list)
    required_mentions: List[str] = field(default_factory=list)
    disclosure_required: Optional[bool] = None
    thumbnail: str = ""
    category: str = ""
    max_payout: Optional[float] = None
    extra: Dict[str, Any] = field(default_factory=dict)

    @property
    def key(self) -> str:
        return f"{self.source}:{self.external_id}"

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["key"] = self.key
        return d

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "Campaign":
        fields = {f for f in cls.__dataclass_fields__}  # type: ignore[attr-defined]
        return cls(**{k: v for k, v in d.items() if k in fields})


def norm_platforms(items) -> List[str]:
    out = []
    for p in items or []:
        s = str(p).lower()
        if "tiktok" in s:
            s = "tiktok"
        elif "insta" in s or "reel" in s or s == "ig":
            s = "instagram"
        elif "youtube" in s or "short" in s or s == "yt":
            s = "youtube"
        elif s in ("x", "twitter"):
            s = "x"
        if s and s not in out:
            out.append(s)
    return out


def classify_type(title: str, description: str = "", hint: str = "") -> str:
    """clipping | ugc | music | other | unknown from explicit hints + text."""
    h = (hint or "").lower()
    if h:
        if "clip" in h:
            return "clipping"
        if "ugc" in h or "original" in h or "faceless" in h:
            return "ugc"
        if "music" in h or "sound" in h or "audio" in h:
            return "music"
    text = f"{title}\n{description}"
    ugc = bool(UGC_PAT.search(text))
    clip = bool(CLIP_PAT.search(text))
    music = bool(MUSIC_PAT.search(text))
    if clip and not ugc:
        return "clipping"
    if ugc and not clip:
        return "ugc"
    if music and not clip:
        return "music"
    if clip and ugc:
        # explicitly UGC wording wins only if it appears in the title
        return "ugc" if UGC_PAT.search(title or "") else "clipping"
    return "unknown"


def parse_followers(text: str) -> Optional[int]:
    m = FOLLOWERS_PAT.search(text or "")
    if not m:
        return None
    raw = m.group(1).replace(",", "").strip().lower()
    mult = 1
    if raw.endswith("k"):
        mult, raw = 1000, raw[:-1]
    elif raw.endswith("m"):
        mult, raw = 1_000_000, raw[:-1]
    try:
        return int(float(raw) * mult)
    except ValueError:
        return None


def parse_cpm(text: str) -> Optional[float]:
    m = CPM_PAT.search(text or "")
    if not m:
        return None
    for g in m.groups():
        if g:
            return float(g)
    return None


def parse_money(s: Any) -> Optional[float]:
    if s is None:
        return None
    if isinstance(s, (int, float)):
        return float(s)
    t = str(s).replace(",", "").replace("$", "").strip().lower()
    m = re.match(r"^(\d+(?:\.\d+)?)\s*([km])?", t)
    if not m:
        return None
    v = float(m.group(1))
    return v * (1000 if m.group(2) == "k" else 1_000_000 if m.group(2) == "m" else 1)


def extract_tags(text: str):
    return (["#" + t for t in dict.fromkeys(HASHTAG_PAT.findall(text or ""))],
            ["@" + t for t in dict.fromkeys(MENTION_PAT.findall(text or ""))])
