"""Metadata card + platform captions/hashtags for each rendered clip."""
from __future__ import annotations

import re
from collections import Counter
from typing import Dict, List

STOP = set("""a an the and or but if then so to of in on at by for with from up about into over after is are was were be been
being have has had do does did i you he she it we they me him her us them my your his its our their this that these those
what which who whom whose when where why how not no yes just very really can will would should could gonna wanna like
know think going get got go say said thing things there here than too also all any some more most one two out now""".split())


def _tag(word: str) -> str:
    w = re.sub(r"[^A-Za-z0-9]", "", word)
    return "#" + w.lower() if len(w) >= 3 else ""


def norm_hashtags(tags: List[str]) -> List[str]:
    out: List[str] = []
    for t in tags or []:
        t = t.strip()
        if not t:
            continue
        if not t.startswith("#"):
            t = "#" + t
        t = "#" + re.sub(r"[^\w]", "", t[1:])
        if len(t) > 1 and t.lower() not in [x.lower() for x in out]:
            out.append(t)
    return out


FILLER = set("""earned notice noticed yeah yep nope okay alright bro bruh dude guys yo man gonna gotta kinda sorta actually literally
basically honestly possible possibility something anything everything nothing someone people thing stuff really right well
maybe because little much many even still back make made take want need look come came give gave tell told mean
said says saying talk talking good great nice cool crazy wait didn doesn isn wasn aren dont cant wont thats theres
whats lets youre were they're else ever never also god gosh lord damn love loves wow huh last first best biggest feel guess sure""".split())


def _hook_tags(hook: str, text: str) -> List[str]:
    """Topic words of the (hand-written or generated) hook that the clip actually says: the
    hook names what the clip is about. Two hook words said together make one tag (#funkopop)."""
    said = " " + " ".join(re.findall(r"[a-z]+", (text or "").lower())) + " "
    hw = re.findall(r"[A-Za-z][A-Za-z']*", hook or "")
    out: List[str] = []
    i = 0
    while i < len(hw):
        w = hw[i].lower()
        ok = len(w) >= 3 and "'" not in w and w not in STOP and w not in FILLER
        nxt = hw[i + 1].lower() if i + 1 < len(hw) else ""
        if ok and nxt and len(nxt) >= 3 and nxt not in STOP and nxt not in FILLER and f" {w} {nxt} " in said:
            out.append(w + nxt)
            i += 2
            continue
        if ok and (f" {w} " in said or f" {w}s " in said):
            out.append(w)
        i += 1
    return out


def _title_names(*texts: str) -> List[str]:
    """Names the editor wrote into the hook/title: acronyms (RDJ, MCU) and words capitalised
    mid-sentence in a sentence-case title ("RDJ starts clicking on Kai's stream setup" -> kai).
    These are what the clip is about, even when nobody says them out loud."""
    out: List[str] = []
    for txt in texts:
        toks = re.findall(r"[A-Za-z][A-Za-z']*", txt or "")
        title_case = len(toks) >= 3 and all(t[0].isupper() for t in toks if len(t) > 3)
        for i, t in enumerate(toks):
            base = re.sub(r"'s$", "", t)
            low = base.lower()
            if len(base) < 3 or low in STOP or low in FILLER or "'" in base:
                continue
            if (base.isupper() and len(base) <= 5) or (not title_case and i > 0 and base[0].isupper()):
                if low not in out:
                    out.append(low)
    return out


def topic_hashtags(text: str, n: int = 3, hook: str = "", title: str = "") -> List[str]:
    """The hook's own topic words first (when the clip says them), then names (a word capitalised
    mid-sentence: Wakanda, Shuri, Marvel), then the most frequent content words; fillers
    ("yeah", "possibility", "oh my god") never make a hashtag."""
    toks = re.findall(r"[A-Za-z][A-Za-z']*|[.!?]", text or "")
    names: Counter = Counter()
    for i, t in enumerate(toks):
        title_run = (i + 1 < len(toks) and toks[i + 1][:1].isupper() and toks[i - 1][:1].isupper())
        if t[0].isupper() and t not in ("I",) and i > 0 and toks[i - 1] not in ".!?" and not title_run \
                and t.lower() not in STOP and t.lower() not in FILLER and len(t) >= 3 and "'" not in t:
            names[t.lower()] += 1
    words = [w.lower() for w in re.findall(r"[A-Za-z][A-Za-z']{3,}", text or "")]
    counts = Counter(w for w in words if w not in STOP and w not in FILLER and "'" not in w)
    hooked = _title_names(hook, title) + _hook_tags(hook, text)
    # a plain word said once ("almost", "half") is no topic: it has to come up at least twice
    ranked = hooked + [w for w, _ in names.most_common()] + [w for w, c in counts.most_common(n * 3) if w not in names and c >= 2]
    seen, out = set(), []
    for t in (_tag(w) for w in ranked):
        if t and t not in seen and not any(t[1:] in h and t != h for h in seen) \
                and t.rstrip("s") not in {h.rstrip("s") for h in seen}:   # #funko after #funkopop, #movies after #movie
            seen.add(t)
            out.append(t)
    return out[:n]


def build_metadata(clip: Dict, preset: Dict) -> Dict:
    hook = (clip.get("hook_text") or clip.get("title") or "").strip()
    required = norm_hashtags(preset.get("required_hashtags") or [])
    mentions = [m if m.startswith("@") else "@" + m for m in (preset.get("required_mentions") or []) if m.strip()]
    disclosure = preset.get("disclosure") or {}
    disc_tag = []
    if disclosure.get("enabled"):
        disc_tag = norm_hashtags([disclosure.get("hashtag") or "#ad"])
    extra = norm_hashtags(preset.get("extra_hashtags") or [])
    topical = topic_hashtags(clip.get("transcript", ""), hook=hook,
                             title=clip.get("title", "") if clip.get("title", "") != hook else "")
    creator = re.sub(r"[^a-z0-9]", "", (clip.get("creator") or "").lower())
    if 3 <= len(creator) <= 30:   # the creator's name is the first thing viewers search for
        topical = ["#" + creator] + [t for t in topical if t != "#" + creator][:2]
    base = disc_tag + required + extra
    platform_tags = {
        "tiktok": norm_hashtags(base + topical + ["#fyp"]),
        "instagram": norm_hashtags(base + topical + ["#reels"]),
        "youtube": norm_hashtags(base + topical[:2] + ["#shorts"]),
    }
    cta = preset.get("cta") or "Follow for more"
    template = preset.get("caption_template") or "{hook}\n\n{cta} {mentions}\n\n{hashtags}"

    def render(tags: List[str]) -> str:
        return template.format(hook=hook, cta=cta, mentions=" ".join(mentions), hashtags=" ".join(tags),
                               title=clip.get("title", "")).strip()

    yt_title = (hook[:80] + " #shorts").strip() if hook else "#shorts"
    return {
        "hook_title": hook,
        "title": clip.get("title", ""),
        "viral_score": clip.get("score"),
        "reason": clip.get("virality_reason") or clip.get("reason") or "",
        "caption": render(platform_tags["tiktok"]),
        "hashtags": platform_tags["tiktok"],
        "mentions": mentions,
        "platform_captions": {
            "tiktok": render(platform_tags["tiktok"]),
            "instagram": render(platform_tags["instagram"]),
            "youtube": {"title": yt_title[:100], "description": render(platform_tags["youtube"])},
        },
        "disclosure": bool(disclosure.get("enabled")),
        "campaign": {k: preset.get(k) for k in ("name", "campaign_id", "campaign_url", "cpm") if preset.get(k)},
    }


def metadata_text(meta: Dict) -> str:
    lines = [
        f"HOOK: {meta['hook_title']}",
        f"VIRAL SCORE: {meta.get('viral_score')}",
        f"WHY: {meta.get('reason')}",
        "",
        "=== TikTok ===", meta["platform_captions"]["tiktok"], "",
        "=== Instagram Reels ===", meta["platform_captions"]["instagram"], "",
        "=== YouTube Shorts ===",
        "Title: " + meta["platform_captions"]["youtube"]["title"],
        meta["platform_captions"]["youtube"]["description"],
    ]
    if meta.get("disclosure"):
        lines += ["", "NOTE: Paid partnership — also toggle the platform's branded-content / paid-partnership label when posting."]
    return "\n".join(lines) + "\n"
