"""ASS subtitle builder: face-aware, seam-aware, phone-readable word captions.

* Tokens from faster-whisper are normalised first. Split contractions and
  slang are re-joined ("y" + "'all" -> "y'all", "don" + "'t"), numeric
  fragments are joined ("17" + ".2" -> "17.2"), and names / slang are fixed
  from the playbook vocabulary.
* 2-4 words per caption flash, word-synced, with an active-word colour pop.
* Every flash is sized with the real font metrics (captionbox.text_extent) and
  shrunk or split so it never reaches into the right 14% button rail.
* Vertical placement comes from the layout plan. In PiP split-screen it sits on
  the seam under the facecam. For a talking head it sits below the chin (4%
  clearance) and above the 78% dead-zone line. Each flash is then checked
  against the face boxes visible while it is on screen. If any overlap
  remains, the flash moves to the nearest free band, so face overlap is
  zero by construction.
"""
from __future__ import annotations

import math
import re
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from . import captionbox as cb
from . import playbook

W, H = cb.W, cb.H
SAFE_LEFT = int(W * cb.LEFT_MARGIN_X)                 # 64
SAFE_RIGHT = int(W * (1 - cb.RIGHT_RAIL_X)) + 8       # 159 (right rail + margin)
SAFE_TOP = int(H * cb.TOP_FORBIDDEN)                  # 230
SAFE_BOTTOM = int(H * (1 - cb.DEAD_ZONE_Y))           # 422
CAP_CX = (SAFE_LEFT + (W - SAFE_RIGHT)) // 2          # caption centre x
MAX_TEXT_W = (W - SAFE_RIGHT) - SAFE_LEFT - 24        # widest allowed text run


def ass_color(hex_color: str, alpha: int = 0) -> str:
    h = (hex_color or "#FFFFFF").lstrip("#")
    if len(h) == 3:
        h = "".join(c * 2 for c in h)
    r, g, b = h[0:2], h[2:4], h[4:6]
    return f"&H{alpha:02X}{b}{g}{r}".upper()


def ass_time(t: float) -> str:
    t = max(0.0, t)
    cs = int(round(t * 100))
    h, cs = divmod(cs, 360000)
    m, cs = divmod(cs, 6000)
    s, cs = divmod(cs, 100)
    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"


def escape_text(s: str) -> str:
    return s.replace("\\", "\\\\").replace("{", "(").replace("}", ")").replace("\n", " ")


# --------------------------------------------------------------------------- tokens

_CONTRACTION = re.compile(r"^['’](s|re|ll|ve|d|m|t|all|em|cause|bout|til)\b", re.I)


_EMPH_REPEAT = {"very", "so", "really", "go", "come", "bye", "hey", "yay", "ha", "haha", "please", "stop", "wait",
                "chat", "lock", "okay", "ok", "no", "yes", "yeah", "oh", "yo", "bro", "nah", "man", "dude"}


_LONE_NOISE = {"you", "i", "the", "a", "uh", "um", "it", "and", "oh", "huh", "hmm", "mm"}
_STAMMER = {"like", "the", "a", "an", "i", "and", "so", "to", "um", "uh", "you", "it's", "that"}


def collapse_restarts(words: List[Dict], max_gap: float = 0.35) -> List[Dict]:
    """A speaker restarting a phrase ("let's not, let's not get carried away") or an ASR double
    ("not not") reads as a caption error. Keep the last full take: drop the first copy of a
    repeated 2-3 word phrase, and a doubled word that is not an emphatic repeat ("no no no")."""
    ws = list(words)
    bare = lambda w: _bare(w["word"])
    changed = True
    while changed:
        changed = False
        for k in (3, 2):
            for i in range(len(ws) - 2 * k + 1):
                a, b = [bare(w) for w in ws[i:i + k]], [bare(w) for w in ws[i + k:i + 2 * k]]
                if a == b and all(a) and not all(x in _EMPH_REPEAT for x in a) \
                        and ws[i + k]["start"] - ws[i + k - 1]["end"] <= max_gap \
                        and not re.search(r"[.!?]$", ws[i + k - 1]["word"].strip()):
                    # the first take is still in the audio: the kept take's caption comes up when
                    # the first one starts (no uncaptioned speech), timed across both takes
                    t0, t1 = ws[i]["start"], ws[i + 2 * k - 1]["end"]
                    span = (t1 - t0) / k
                    keep2 = [{**w, "start": round(t0 + j * span, 3), "end": round(t0 + (j + 1) * span, 3)}
                             for j, w in enumerate(ws[i + k:i + 2 * k])]
                    ws = ws[:i] + keep2 + ws[i + 2 * k:]
                    changed = True
                    break
            if changed:
                break
        if changed:
            continue
        for i in range(len(ws) - 1):
            x = bare(ws[i])
            # a doubled filler ("like like", "the the") is a stammer even across a short breath
            gap_ok = max_gap * (2.3 if x in _STAMMER else 1.0)
            if x and x == bare(ws[i + 1]) and x not in _EMPH_REPEAT and not x.isdigit() \
                    and ws[i + 1]["start"] - ws[i]["end"] <= gap_ok:
                ws = ws[:i] + [{**ws[i + 1], "start": ws[i]["start"]}] + ws[i + 2:]
                changed = True
                break
    # a lone, unsure function word in a pause ("ONE | YOU | I GUESS"): the ASR filling crowd noise
    keep = []
    for i, w in enumerate(ws):
        p_ = w.get("probability", w.get("prob"))
        before = w["start"] - ws[i - 1]["end"] if i else 9.0
        after = ws[i + 1]["start"] - w["end"] if i + 1 < len(ws) else 9.0
        # "I" opens a sentence: a short breath before the verb ("I ... guess") is not a pause
        lone_after = 0.5 if bare(w) == "i" else 0.2
        if p_ is not None and float(p_) < 0.5 and bare(w) in _LONE_NOISE and before >= 0.2 and after >= lone_after:
            continue
        if p_ is not None and float(p_) < 0.1:
            continue   # the ASR's own "no idea" ("SERIOUSLY" at 0.03 over a scream)
        keep.append(w)
    return keep


def normalize_tokens(words: Sequence[Dict], corrections: Optional[Dict[str, str]] = None) -> List[Dict]:
    """Re-join whisper sub-word splits and apply the name/slang correction map."""
    out: List[Dict] = []
    for w in words:
        tok = str(w.get("word", "")).strip()
        if not tok:
            continue
        cur = {**w, "word": tok}
        if not re.search(r"\w", tok) and not re.fullmatch(r"[-–]", tok):
            continue  # a lone "?" / "..." is no caption word
        rep = re.fullmatch(r"([a-z']{1,4}?)\1{3,}", re.sub(r"[^a-z']", "", tok.lower()))
        if rep and len(tok) >= 8:   # "No-no-no-no...", "NONONO": one short word glued into a token
            tail = re.search(r"[.!?,]+$", tok)
            tok = " ".join([rep.group(1)] * 3) + (tail.group(0) if tail else "")
            cur = {**w, "word": tok}
        if re.fullmatch(r"-[A-Za-z']+", tok) and (not out or not re.search(r"\d$", out[-1]["word"])):
            continue  # "-I -I -I": whisper's mark for a clipped repeat, not a word on its own
        if re.search(r"([a-z])\1{3,}", re.sub(r"[^a-z]", "", tok.lower())):
            continue  # "WAAAAY", "AAAAH": a held scream the ASR spelled out, not a word anyone said
        if out:
            prev = out[-1]
            gap = cur["start"] - prev["end"]
            join = False
            if _CONTRACTION.match(tok) or tok.lower() in ("n't", "n’t"):
                join = True
            elif re.match(r"^[.,]\d", tok) and re.search(r"\d$", prev["word"]):
                join = True  # 17 + .2 -> 17.2 ; 1 + ,000 -> 1,000
            elif tok in ("%", "k", "K", "M") and re.search(r"\d$", prev["word"]) and gap < 0.15:
                join = True
            elif re.fullmatch(r"[-–]", tok):
                join = True
            if join and gap < 0.6:
                prev["word"] = prev["word"] + tok
                prev["end"] = max(prev["end"], cur["end"])
                continue
        if re.fullmatch(r"[-–]", tok):
            continue  # a dash with nothing to hang on
        out.append(cur)
    if corrections:
        out = apply_corrections(out, corrections)
    # a correction like "be in me" -> "be on me" yields one token with spaces: split it back
    split: List[Dict] = []
    for w in out:
        parts = w["word"].split()
        if len(parts) <= 1:
            split.append(w)
            continue
        step = max(0.01, (w["end"] - w["start"]) / len(parts))
        for i, ptxt in enumerate(parts):
            split.append({**w, "word": ptxt, "start": round(w["start"] + i * step, 3),
                          "end": round(w["start"] + (i + 1) * step, 3)})
    # a scream spelled out in pieces ("A-A-A-A...") and joined above is no word either
    split = [w for w in split if not re.search(r"([a-z])\1{3,}", re.sub(r"[^a-z]", "", w["word"].lower()))]
    return _give_zero_words_time(split)


def _give_zero_words_time(words: List[Dict], each: float = 0.16) -> List[Dict]:
    """Whisper sometimes stamps a run of words with start == end (e.g. a repeated "I think").
    They are still spoken: spread each run over the gap before the next word (or after the
    previous one), so silence trimming protects them and the captions keep them."""
    out = [dict(w) for w in words]
    i = 0
    while i < len(out):
        if out[i]["end"] - out[i]["start"] >= 0.04:
            i += 1
            continue
        j = i
        while j < len(out) and out[j]["end"] - out[j]["start"] < 0.04:
            j += 1
        n = j - i
        lo = out[i - 1]["end"] if i > 0 else out[i]["start"] - n * each
        hi = out[j]["start"] if j < len(out) else out[j - 1]["end"] + n * each
        anchor = out[i]["start"]
        span = min(n * each, max(0.0, hi - lo))
        if span >= 0.04 * n:
            st = min(max(anchor - span / 2, lo), hi - span)
        else:  # no room: borrow from the following word
            st, span = anchor, n * 0.08
            if j < len(out):
                out[j]["start"] = max(out[j]["start"], round(st + span, 3))
                out[j]["end"] = max(out[j]["end"], out[j]["start"] + 0.04)
        step = span / n
        for k in range(n):
            out[i + k]["start"] = round(st + k * step, 3)
            out[i + k]["end"] = round(st + (k + 1) * step, 3)
        i = j
    return out


def apply_corrections(words: List[Dict], corrections: Dict[str, str]) -> List[Dict]:
    """Case-insensitive 1-3 token phrase replacement, keeping trailing punctuation."""
    if not corrections:
        return words
    norm = {re.sub(r"\s+", " ", k.strip().lower()): v for k, v in corrections.items() if k.strip()}
    maxn = max((len(k.split()) for k in norm), default=1)
    out: List[Dict] = []
    i = 0
    while i < len(words):
        hit = None
        for n in range(min(maxn, len(words) - i), 0, -1):
            seg = words[i:i + n]
            key = " ".join(re.sub(r"[^\w'’]+", "", x["word"].lower()) for x in seg).strip()
            if key in norm:
                tail = re.search(r"[.,!?…]+$", seg[-1]["word"])
                hit = (n, norm[key] + (tail.group(0) if tail else ""), seg)
                break
        if hit:
            n, text, seg = hit
            out.append({**seg[0], "word": text, "end": seg[-1]["end"]})
            i += n
        else:
            out.append(words[i])
            i += 1
    return out


def _bare(w: str) -> str:
    return re.sub(r"[^\w']", "", w.lower())


def _term_pairs() -> set:
    """Adjacent word pairs inside multi-word vocabulary terms; a flash never splits them."""
    out = set()
    for t in playbook.section("vocabulary").get("terms", []) or []:
        parts = [_bare(x) for x in str(t).split()]
        out.update(zip(parts, parts[1:]))
    return out


def _gap(a: Dict, b: Dict) -> float:
    """Pause between two words: in output time, or in the source when dead-air trimming closed it."""
    g = b["start"] - a["end"]
    if "src_start" in b and "src_end" in a:
        g = max(g, b["src_start"] - a["src_end"])
    return g


_ANSWERS = ("yes", "yeah", "yep", "no", "nope", "okay", "ok")
_ANSWER_PAIRS = ("no", "yes", "yeah", "sir", "way", "problem", "doubt", "cap", "bro", "man", "ma'am", "please",
                 "thanks", "thank", "more", "one", "matter", "worries", "longer", "and", "of", "i", "it", "that")


def _lone_turn(prev: List[Dict], nxt: Dict) -> bool:
    """A flash that is just an answer ("YES") or a count ("1") stays alone: the next words are the
    other speaker / the next sentence, so it is never absorbed forward."""
    if len(prev) != 1:
        return False
    x, y = _bare(prev[0]["word"]), _bare(nxt["word"])
    return (x in _ANSWERS and y not in _ANSWER_PAIRS) or (x.isdigit() and not y.isdigit())


def _closes_turn(a: Dict, b: Dict) -> bool:
    """A one-word answer ("Yes.") or the last count of a countdown, then a breath: what follows is
    the next speaker or the next sentence, never the same flash."""
    x, y = _bare(a["word"]), _bare(b["word"])
    if b["start"] - a["end"] < 0.12:
        return False
    return (x in _ANSWERS and y not in ("no", "yes", "yeah", "sir", "way", "problem", "doubt", "cap", "bro", "man")) \
        or (x.isdigit() and not y.isdigit())


def chunk_words(words: List[Dict], max_words: int = 3, max_chars: int = 16, max_gap: float = 0.6,
                min_words: int = 2) -> List[List[Dict]]:
    """2-4 word flashes: break on punctuation, pauses, width; then absorb orphans."""
    max_words = max(1, min(4, int(max_words)))
    pairs = _term_pairs()
    # 1) hard breaks: sentence/clause punctuation and pauses (trimmed dead air counts as a pause)
    runs: List[List[Dict]] = []
    cur: List[Dict] = []
    for w in words:
        if not w["word"].strip():
            continue
        if cur:
            gap = w["start"] - cur[-1]["end"]
            if "src_start" in w and "src_end" in cur[-1]:
                gap = max(gap, w["src_start"] - cur[-1]["src_end"])
            lead_in = len(cur) == 1 and _bare(cur[0]["word"]) in _INTERJ and cur[0]["word"].rstrip().endswith(",")
            prev_w = cur[-2]["word"] if len(cur) >= 2 else (runs[-1][-1]["word"] if runs else "")
            # a one-word answer opening a phrase ("Yes" after "WHAT?!") is its own turn; the last
            # count of a "3... 2..." countdown ends it (ASR word timings touch: no gap to go by)
            answer = len(cur) == 1 and _bare(cur[0]["word"]) in _ANSWERS and _bare(w["word"]) not in _ANSWER_PAIRS
            count_end = _bare(cur[-1]["word"]).isdigit() and not _bare(w["word"]).isdigit() \
                and prev_w.rstrip().endswith(("...", "…"))
            if gap > max_gap or (re.search(r"[.!?,;:…]$", cur[-1]["word"]) and not lead_in) or answer or count_end \
                    or (_bare(cur[-1]["word"]).isdigit() and _closes_turn(cur[-1], w)):
                runs.append(cur)
                cur = []
        cur.append(w)
    if cur:
        runs.append(cur)
    # 2) each run is split where phrases naturally break (not "WE LOVE | YOU", "RIGHT | NOW")
    chunks: List[List[Dict]] = []
    for run in runs:
        chunks.extend(_split_run(run, max_words, max_chars, pairs))
    if min_words <= 1:
        return chunks
    # absorb single-word flashes into a neighbour when it stays within limits
    merged: List[List[Dict]] = []
    for ch in chunks:
        if merged and len(ch) < min_words and len(merged[-1]) >= 3 \
                and re.search(r"[.!?…]$", ch[-1]["word"]) and _gap(merged[-1][-1], ch[0]) <= max_gap \
                and not re.search(r"[.!?…]$", merged[-1][-1]["word"]) \
                and (_bare(merged[-1][-2]["word"]), _bare(merged[-1][-1]["word"])) not in pairs:
            ch = [merged[-1].pop()] + ch          # "YO I AIN'T GONNA" + "LIE." -> "YO I AIN'T" + "GONNA LIE."
            merged.append(ch)
            continue
        if merged and len(ch) < min_words and re.search(r"[.!?…]$", merged[-1][-1]["word"]) is None \
                and len(merged[-1]) + len(ch) > 4 and re.search(r"[.!?…]$", ch[-1]["word"]):
            merged.append(list(ch))
            continue
        if merged and len(ch) < min_words and not re.search(r"[.!?…]$", merged[-1][-1]["word"]) \
                and not (_bare(merged[-1][-1]["word"]) in ("bro", "man", "dude", "fam")
                         and ch[0]["word"].strip()[:1].isupper()):
            prev = merged[-1]
            gap = _gap(prev[-1], ch[0])
            if len(prev) + len(ch) <= 4 and gap <= max_gap and sum(len(x["word"]) + 1 for x in prev + ch) <= max_chars + 6 \
                    and not _closes_turn(prev[-1], ch[0]) and not _lone_turn(prev, ch[0]):
                prev.extend(ch)
                continue
        if merged and len(merged[-1]) < min_words and not re.search(r"[.!?…]$", merged[-1][-1]["word"]) \
                and not (_bare(merged[-1][-1]["word"]) in ("bro", "man", "dude", "fam")
                         and ch[0]["word"].strip()[:1].isupper()):   # "...YOU | BRO" + "Wakanda loves": a new sentence
            prev = merged[-1]
            gap = _gap(prev[-1], ch[0])
            if len(prev) + len(ch) <= 4 and gap <= max_gap and sum(len(x["word"]) + 1 for x in prev + ch) <= max_chars + 6 \
                    and not _closes_turn(prev[-1], ch[0]) and not _lone_turn(prev, ch[0]):
                merged[-1] = prev + ch
                continue
        merged.append(list(ch))
    return _polish_chunks(merged, max_gap, max_chars, pairs)


_BAD_END = {"to", "the", "a", "an", "my", "your", "his", "her", "our", "their", "its", "of", "going", "gonna",
            "wanna", "gotta", "i", "i'm", "we're", "he's", "she's", "they're", "it's", "you're", "that's", "is",
            "are", "was", "were", "be", "very", "really", "love", "and", "but", "so", "like", "with", "for", "in",
            "on", "at", "about", "this", "that", "biggest", "best", "most", "oh", "yo"}
_BAD_START = {"you", "me", "it", "him", "them", "us", "now", "there", "here", "too", "thing", "things", "out",
              "up", "down", "off", "brother", "back", "yet", "anymore", "though", "man"}
_INTERJ = {"yo", "oh", "bro", "okay", "ok", "yeah", "man", "dude", "like", "nah", "yes", "no", "wait", "bruh"}
_GOOD_START = {"i", "i'm", "we", "he", "she", "they", "so", "and", "but", "yo", "oh", "what", "why", "how",
               "bro", "because", "cuz", "then", "when", "if", "who", "where", "you're", "we're", "that's", "it's"}


def _split_run(run: List[Dict], max_words: int, max_chars: int, pairs: set) -> List[List[Dict]]:
    """Best split of one punctuation/pause-free run into 1-4 word flashes (dynamic programming).
    Costs favour 2-3 word flashes, readable durations, and breaks at phrase boundaries."""
    n = len(run)
    if n <= 1:
        return [run] if run else []
    bare = [_bare(w["word"]) for w in run]

    def chunk_cost(i: int, j: int) -> float:          # run[i:j]
        k = j - i
        if k > max_words:
            return math.inf
        chars = sum(len(w["word"]) + 1 for w in run[i:j]) - 1
        if k > 1 and chars > max_chars + 6:
            return math.inf
        c = 1.0
        if k == 1:
            c += 2.5
        if chars > max_chars:
            c += 0.35 * (chars - max_chars)
        if run[j - 1]["end"] - run[i]["start"] < 0.35:
            c += 1.2
        for q in range(i + 1, j):   # "YOU BRO WAIT": a vocative then a capital is a sentence boundary
            if bare[q - 1] in ("bro", "man", "dude", "fam") and run[q]["word"].strip()[:1].isupper() \
                    and bare[q] not in ("i", "i'm", "i'll", "i've", "i'd"):
                c += 3.0
        return c

    def break_cost(j: int) -> float:                  # break between run[j-1] and run[j]
        x, y = bare[j - 1], bare[j]
        if (x, y) in pairs:
            return 50.0
        if re.search(r"[,;:]$", run[j - 1]["word"].strip()):
            return -2.0                                # "YO, | OH MY GOSH": the comma is the break
        c = 0.0
        if x in _BAD_END:
            c += 2.0
        if y in _BAD_START:
            c += 1.5
        if y in _GOOD_START and x not in _BAD_END:
            c -= 0.8
        if run[j]["word"].strip()[:1].isupper() and x not in _BAD_END and y not in ("i", "i'm", "i'll", "i've", "i'd"):
            c -= 1.5                                   # an unpunctuated sentence start ("we love you You love me")
        if y in ("bro", "man", "dude", "fam", "bruh") and x in ("you", "it", "that", "this", "me", "us", "them"):
            c += 3.0                                   # "LOVE YOU | BRO": a vocative belongs to its sentence
        if x in ("bro", "man", "dude", "fam", "chat", "bruh"):
            c -= 1.2                                   # a vocative closes the phrase: "LOVE YOU BRO | WAKANDA"
        gap = run[j]["start"] - run[j - 1]["end"]
        if gap > 0.2:
            c -= min(1.5, 3.0 * gap)                   # a breath is a phrase boundary
        if gap >= 0.12 and x in _ANSWERS \
                and y not in ("no", "yes", "yeah", "sir", "way", "problem", "doubt", "cap", "bro", "man"):
            c -= 3.0                                   # "YES | WELL, THAT'S A CROWD": an answer, then the other speaker
        if x.isdigit() and not y.isdigit() and y not in ("more", "times", "people", "minutes", "seconds",
                                                             "hours", "days", "years", "of", "percent", "k", "million"):
            c -= 3.0                                   # "...2... 1 | I GUESS": the countdown ends there
        return c

    best = [math.inf] * (n + 1)
    back = [0] * (n + 1)
    best[0] = 0.0
    for j in range(1, n + 1):
        for i in range(max(0, j - 4), j):
            c = best[i] + chunk_cost(i, j) + (break_cost(i) if i > 0 else 0.0)
            if c < best[j]:
                best[j], back[j] = c, i
    out, j = [], n
    while j > 0:
        out.append(run[back[j]:j])
        j = back[j]
    return out[::-1]


_DANGLING = {"like", "and", "so", "but", "cuz", "cause", "because", "the", "a", "an", "to", "of", "or",
             "with", "if", "for", "in", "on", "at"}
_SENT_END = re.compile(r"[.!?…]$")


def _polish_chunks(chunks: List[List[Dict]], max_gap: float, max_chars: int, pairs: set) -> List[List[Dict]]:
    """Readability pass: a flash never ends on a dangling filler/conjunction that belongs to the
    next phrase ("WHY BRO LIKE" -> "WHY BRO" + "LIKE WHY WOULD"), and a flash too short to read
    (< 0.3 s) is merged into its neighbour when that stays within 4 words and one sentence."""
    def chars(ws):
        return sum(len(x["word"]) + 1 for x in ws)

    ch = [list(c) for c in chunks if c]
    for k in range(len(ch) - 1):
        a, b = ch[k], ch[k + 1]
        while a and (len(a) >= 2 or not k or not re.search(r"[.!?…]$", ch[k - 1][-1]["word"] if ch[k - 1] else ".")):
            last = a[-1]
            if not (_bare(last["word"]) in _DANGLING and not re.search(r"[.!?,;:…]$", last["word"])
                    and len(b) < 4 and _gap(last, b[0]) <= max_gap and chars(b) + len(last["word"]) + 1 <= max_chars + 6
                    and (len(a) < 2 or (_bare(a[-2]["word"]), _bare(last["word"])) not in pairs)):
                break
            b.insert(0, a.pop())
    out: List[List[Dict]] = []
    for c in ch:
        if not c:
            continue
        if out:
            prev = out[-1]
            short_prev = prev[-1]["end"] - prev[0]["start"] < 0.3
            short_cur = c[-1]["end"] - c[0]["start"] < 0.3 or (len(c) == 1 and not _SENT_END.search(c[0]["word"]))
            new_sent = (_bare(prev[-1]["word"]) in ("bro", "man", "dude", "fam")
                        and c[0]["word"].strip()[:1].isupper())   # "...YOU BRO" | "Wait," starts a sentence
            if (short_prev or short_cur) and len(prev) + len(c) <= 4 and not _SENT_END.search(prev[-1]["word"]) \
                    and not new_sent and _gap(prev[-1], c[0]) <= max_gap and chars(prev + c) <= max_chars + 6 \
                    and not _closes_turn(prev[-1], c[0]) and not _lone_turn(prev, c[0]):
                prev.extend(c)
                continue
        out.append(c)
    return out


def min_flash_times(chunks: List[List[Dict]], min_dur: float, duration: float) -> List[List[Dict]]:
    """Every flash stays up at least `min_dur` (a 0.27 s flash cannot be read): a short flash starts
    earlier, taking time from the previous flash, then pushes the next flash's start later, as long
    as each neighbour keeps `min_dur` itself. Word timings are copied, not changed in place."""
    ch = [[dict(w) for w in c] for c in chunks if c]
    n = len(ch)
    for k in range(n):
        st = ch[k][0]["start"]
        nxt = ch[k + 1][0]["start"] if k + 1 < n else min(duration, ch[k][-1]["end"] + 0.5)
        need = min_dur - (nxt - st)
        if need <= 0.01:
            continue
        # first stay up longer (pushing the next flash a little later), then, at most 0.15 s, appear
        # earlier: a caption ahead of the voice reads as broken sync, one that lingers does not
        if k + 1 < n:
            after = ch[k + 2][0]["start"] if k + 2 < n else min(duration, ch[k + 1][-1]["end"] + 0.5)
            room = (after - nxt) - min_dur
            give = max(0.0, min(need, room))
            if give > 0:
                nn = round(nxt + give, 3)
                ch[k + 1][0]["start"] = nn
                for w in ch[k + 1]:
                    w["start"] = max(w["start"], nn)
                    w["end"] = max(w["end"], w["start"] + 0.04)
                ch[k][-1]["end"] = max(ch[k][-1]["end"], nn - 0.01)
                need -= give
        if need > 0.01 and k > 0:
            room = (st - ch[k - 1][0]["start"]) - min_dur
            take = max(0.0, min(need, room, 0.15))
            if take > 0:
                ns = round(st - take, 3)
                ch[k][0]["start"] = ns
                for w in ch[k - 1]:
                    w["end"] = min(w["end"], ns)
                    w["start"] = min(w["start"], ns)
    return ch


def join_blinks(chunks: List[List[Dict]], min_dur: float = 0.25) -> List[List[Dict]]:
    """Fast back-and-forth ("No way." "No, you didn't.") can leave a flash up for a few frames with
    no time to borrow. Nobody can read that: show it together with the next one (max 4 words)."""
    out: List[List[Dict]] = []
    for c in chunks:
        if out and c[0]["start"] - out[-1][0]["start"] < min_dur and len(out[-1]) + len(c) <= 4:
            out[-1] = out[-1] + c
        else:
            out.append(list(c))
    return out


def _clean_word(w: str, uppercase: bool) -> str:
    w = w.strip()
    w = re.sub(r"^[\"“”‘]+|[\"“”’]+$", "", w)
    w = re.sub(r"^'(?!all|em|cause|bout|til)", "", w)
    w = re.sub(r"(?<![.])[.,;:]+$", "", w) if not w.endswith("...") else w
    return w.upper() if uppercase else w


# --------------------------------------------------------------------------- placement

class Placement:
    """Where captions / hook go over time, and which faces they must avoid.

    scenes: [{"out_start", "out_end", "caption_y", "hook_y"}]
    faces:  [(out_time, [box, ...])] face boxes in output canvas px
    """

    def __init__(self, scenes: Sequence[Dict], faces: Sequence[Tuple[float, Sequence[cb.Box]]],
                 default_y: float = H * 0.70, hook_y: Optional[float] = None):
        self.scenes = list(scenes)
        self.faces = cb.drop_flicker_torsos(sorted(((t, cb.drop_body_false_positives(bs)) for t, bs in faces), key=lambda x: x[0]))
        self.default_y = default_y
        self.default_hook_y = hook_y

    def scene_at(self, t: float) -> Optional[Dict]:
        for s in self.scenes:
            if s["out_start"] - 1e-6 <= t < s["out_end"]:
                return s
        return self.scenes[-1] if self.scenes else None

    def caption_y(self, t: float) -> float:
        s = self.scene_at(t)
        return float(s["caption_y"]) if s and s.get("caption_y") else self.default_y

    def hook_y(self) -> Optional[float]:
        s = self.scene_at(0.0)
        if s and s.get("hook_y") is not None:
            return float(s["hook_y"])
        return self.default_hook_y

    def faces_between(self, a: float, b: float, same_scene: bool = True) -> List[cb.Box]:
        """Expanded face boxes visible around [a, b]. With same_scene the +-0.25 s margin
        never reaches into a neighbouring scene (a different layout, different faces)."""
        lo, hi = a - 0.25, b + 0.25
        if same_scene and self.scenes:
            sc = self.scene_at((a + b) / 2)
            if sc:
                # the window may reach into neighbouring scenes only while they share this layout
                # (a 0.08 s PiP sliver between two cuts has no samples of its own, but its PiP
                # neighbours do; a speaker-crop neighbour's faces sit somewhere else entirely)
                ss = sorted(self.scenes, key=lambda x: x["out_start"])
                i = next(k for k, x in enumerate(ss) if x is sc)
                j0 = j1 = i
                while j0 > 0 and sc.get("mode") and ss[j0 - 1].get("mode") == sc.get("mode"):
                    j0 -= 1
                while j1 < len(ss) - 1 and sc.get("mode") and ss[j1 + 1].get("mode") == sc.get("mode"):
                    j1 += 1
                lo, hi = max(lo, ss[j0]["out_start"] - 1e-3), min(hi, ss[j1]["out_end"] - 1e-3)
        out: List[cb.Box] = []
        for t, boxes in self.faces:
            if lo <= t <= hi:
                seam = (self.scene_at(t) or {}).get("seam")
                out.extend(cb.expand_in_pane(tuple(bx), seam) for bx in boxes)
        return out

    def cuts_within(self, a: float, b: float, min_gap: float = 0.03) -> List[float]:  # noqa: D401
        cuts = sorted(s["out_start"] for s in self.scenes if a + min_gap < s["out_start"] < b - min_gap)
        out: List[float] = []
        for c in cuts:   # a sliver scene (two cuts a frame apart) is one cut: no 1-frame caption blink
            if out and c - out[-1] < 0.1:
                out[-1] = c
            else:
                out.append(c)
        return out


def _fit_size(text: str, font: str, size: float, min_size: float) -> Tuple[float, bool]:
    s = size
    while s > min_size and cb.text_extent(text, font, s)[0] > MAX_TEXT_W:
        s -= 2
    return s, cb.text_extent(text, font, s)[0] <= MAX_TEXT_W


SAFETY_PX = 14  # extra clearance between any text box and an (already expanded) face box


def _band_free(box_h: float, faces: Sequence[cb.Box], y: float, width: float = MAX_TEXT_W) -> bool:
    m = SAFETY_PX
    band = (CAP_CX - width / 2 - m, y - box_h / 2 - m, CAP_CX + width / 2 + m, y + box_h / 2 + m)
    return not any(cb.intersection(band, f) > 0 for f in faces)


def _free_y(box_h: float, faces: Sequence[cb.Box], preferred: float, lo: float, hi: float,
            avoid: Sequence[cb.Box] = (), width: float = MAX_TEXT_W, seam: Optional[float] = None) -> Optional[float]:
    """Centre y closest to `preferred` whose band [y-h/2, y+h/2] (+ safety margin)
    avoids every face box and every box in `avoid` (e.g. captions under a hook). Lying across the
    line between two split panes (`seam`) counts as 160 px further away."""
    m = SAFETY_PX
    cands = sorted(range(int(lo + box_h / 2), int(hi - box_h / 2) + 1, 6),
                   key=lambda y: abs(y - preferred) + (160 if seam and abs(y - seam) < box_h / 2 + 4 else 0))
    for y in cands:
        band = (CAP_CX - width / 2 - m, y - box_h / 2 - m, CAP_CX + width / 2 + m, y + box_h / 2 + m)
        if not any(cb.intersection(band, f) > 0 for f in faces) and not any(cb.intersection(band, a) > 0 for a in avoid):
            return float(y)
    return None


def _least_bad_y(box: cb.Box, faces: Sequence[cb.Box], preferred: float, lo: float, hi: float) -> float:
    """No band is free (faces everywhere): the centre y covering the least face, nearest first."""
    h = box[3] - box[1]

    def cost(y: float) -> Tuple[float, float]:
        b = (box[0], y - h / 2, box[2], y + h / 2)
        return round(sum(cb.intersection(b, f) for f in faces) / 200.0), abs(y - preferred)
    return float(min(range(int(lo + h / 2), int(hi - h / 2) + 1, 2), key=cost, default=preferred))


def _hook_lines(txt: str, font: str, hook_size: float) -> Tuple[List[str], float]:
    """Hook banner lines and font size. A long hook squeezed onto one line is tiny: two balanced
    lines read better."""
    hs, _ = _fit_size(txt, font, hook_size, 40)
    ws = txt.split()
    if hs >= 48 or len(ws) < 4:
        return [txt], hs
    k = min(range(1, len(ws)), key=lambda i: abs(cb.text_extent(" ".join(ws[:i]), font, 56)[0]
                                                 - cb.text_extent(" ".join(ws[i:]), font, 56)[0]))
    lines = [" ".join(ws[:k]), " ".join(ws[k:])]
    return lines, min(_fit_size(ln, font, hook_size, 40)[0] for ln in lines)


def _hook_box(lines: List[str], font: str, hs: float) -> Tuple[float, float, float]:
    """(font size, box width, box height) of the banner; shrinks it until the box clears the rail."""
    ext = max(cb.text_extent(ln, font, hs)[0] for ln in lines)
    # the rendered box is ~12 px wider than the glyph run on each side (side bearings + border)
    if ext + 2 * (14 + 12) > MAX_TEXT_W:
        hs = max(40.0, hs * (MAX_TEXT_W - 2 * (14 + 12)) / ext)
        ext = max(cb.text_extent(ln, font, hs)[0] for ln in lines)
    return hs, min(MAX_TEXT_W, ext + 2 * (14 + 12)), hs * len(lines) * 1.05 + 2 * 14


def build_ass(words: List[Dict], duration: float, style: Dict, hook_text: str = "", hook_seconds: float = 3.0,
              disclosure_text: str = "", font_override: Optional[str] = None, placement: Optional[Placement] = None,
              report: Optional[List[Dict]] = None) -> str:
    """ASS subtitles: word captions + hook banner (see _build_ass).

    Captions are placed first and the banner fits around them. When that leaves the banner jumping
    from place to place over quick cuts (or without room), the order is turned round: the banner
    takes one band that is face-free in every scene it spans, and the captions fit around it. That
    version is used only when no caption is worse off."""
    def run(fixed=None):
        rep: List[Dict] = []
        return _build_ass(words, duration, style, hook_text, hook_seconds, disclosure_text, font_override,
                          placement, rep, fixed), rep

    def bad(rep):
        return sum(1 for r in rep if r.get("kind") == "caption" and (r.get("face_overlap") or r.get("gate")))

    out, rep = run()
    hooks = [r for r in rep if r.get("kind") == "hook"]
    if placement is not None and hooks and (len(hooks) > 1 or hooks[0].get("skipped")):
        pb = playbook.section("captions")
        font = font_override or style.get("font") or pb.get("font", "Arial Black")
        txt = escape_text(hook_text.strip())
        txt = txt.upper() if bool(style.get("uppercase", True)) else txt
        lines, hs0 = _hook_lines(txt, font, float(style.get("hook_font_size", pb.get("hook_font_size", 56))))
        end = min(duration, hook_seconds)
        faces = placement.faces_between(0.0, end, same_scene=False)
        top_y, dead_y = H * cb.TOP_FORBIDDEN, H * cb.DEAD_ZONE_Y
        done = False
        for scale in (1.0, 0.9, 0.82):
            hs, hw, hh = _hook_box(lines, font, max(40.0, hs0 * scale))
            tried: List[float] = []
            for y in range(int(top_y + 4 + hh / 2), int(dead_y - 4 - hh / 2) + 1, 6):    # top of the frame first
                if any(abs(y - q) < 48 for q in tried) or not _band_free(hh, faces, y, hw):
                    continue
                tried.append(y)
                run_ = [q for q in range(y, min(y + 48, int(dead_y - 4 - hh / 2) + 1), 6) if _band_free(hh, faces, q, hw)]
                y = run_[len(run_) // 2]          # the middle of that free band: even clearance both ways
                o2, r2 = run((hs, end, float(y)))
                if bad(r2) <= bad(rep):
                    out, rep, done = o2, r2, True
                    break
            if done:
                break
    if report is not None:
        report.extend(rep)
    return out


def _build_ass(words: List[Dict], duration: float, style: Dict, hook_text: str = "", hook_seconds: float = 3.0,
               disclosure_text: str = "", font_override: Optional[str] = None, placement: Optional[Placement] = None,
               report: Optional[List[Dict]] = None, hook_fixed: Optional[Tuple[float, float, float]] = None) -> str:
    """`words` must already be in output-timeline seconds.

    When `report` is a list, one entry per flash/hook is appended with its
    pixel box, chosen y and whether it collided with a face (for the math gate).

    `hook_fixed` = (font size, end, centre y): the banner's place is settled, captions avoid it."""
    pb = playbook.section("captions")
    font = font_override or style.get("font") or pb.get("font", "Arial Black")
    size = float(style.get("font_size", pb.get("font_size", 80)))
    min_size = float(pb.get("min_font_size", 58))
    primary = ass_color(style.get("primary_color", "#FFFFFF"))
    hi = ass_color(style.get("highlight_color", "#FFE135"))
    outline_c = ass_color(style.get("outline_color", "#000000"))
    outline = float(style.get("outline", pb.get("outline", 6)))
    shadow = float(style.get("shadow", pb.get("shadow", 3)))
    upper = bool(style.get("uppercase", True))
    pop = bool(style.get("pop", True))
    pos_pct = style.get("position_pct")
    user_y = None if pos_pct in (None, "", "auto") else float(pos_pct) * H / 100.0
    if placement is None:
        placement = Placement([], [], default_y=user_y if user_y is not None else H * 0.68)
    hook_size = float(style.get("hook_font_size", pb.get("hook_font_size", 56)))
    dead_y = H * cb.DEAD_ZONE_Y
    top_y = H * cb.TOP_FORBIDDEN

    header = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {W}
PlayResY: {H}
WrapStyle: 2
ScaledBorderAndShadow: yes
YCbCr Matrix: TV.709

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Caption,{font},{int(size)},{primary},{hi},{outline_c},&H96000000,-1,0,0,0,100,100,0,0,1,{outline},{shadow},5,{SAFE_LEFT},{SAFE_RIGHT},0,1
Style: Hook,{font},{int(hook_size)},&H00101010,&H00101010,&H00FFFFFF,&H64000000,-1,0,0,0,100,100,0,0,3,14,0,5,{SAFE_LEFT},{SAFE_RIGHT},0,1
Style: Disclosure,Arial,34,&H00FFFFFF,&H00FFFFFF,&H90000000,&H00000000,-1,0,0,0,100,100,0,0,3,8,0,7,{SAFE_LEFT},0,{SAFE_TOP + 4},1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    events: List[str] = []
    rep = report if report is not None else []

    if disclosure_text:
        events.append(f"Dialogue: 3,{ass_time(0)},{ass_time(duration)},Disclosure,,0,0,0,,{escape_text(disclosure_text)}")

    hook_block: List[cb.Box] = []     # the settled banner, an obstacle for captions while it is up
    if hook_fixed and hook_text:
        t_ = escape_text(hook_text.strip())
        _, w_, h_ = _hook_box(_hook_lines(t_.upper() if upper else t_, font, hook_size)[0], font, hook_fixed[0])
        hook_block = [(CAP_CX - w_ / 2, hook_fixed[2] - h_ / 2, CAP_CX + w_ / 2, hook_fixed[2] + h_ / 2)]

    def blockers(a: float, b: float, same_scene: bool = True) -> List[cb.Box]:
        up = hook_block if hook_block and a < hook_fixed[1] else []
        return placement.faces_between(a, b, same_scene) + list(up)

    # ---- word captions
    if style.get("enabled", True) and words:
        chunks = chunk_words(words, int(style.get("max_words", pb.get("default_words", 3))),
                             int(style.get("max_chars", pb.get("max_chars", 16))), float(pb.get("max_gap_s", 0.6)),
                             int(pb.get("min_words", 2)))
        chunks = min_flash_times(chunks, float(pb.get("min_flash_s", 0.45)), duration)
        chunks = join_blinks(chunks)
        # a flash comes up a beat before its first word (the eye reads slower than the ear hears;
        # a short word like "WHAT?" otherwise shows after it was said), never over the flash before
        lead = float(pb.get("lead_s", 0.1))
        for ci, ch in enumerate(chunks):
            prev_end = chunks[ci - 1][-1]["end"] if ci else 0.0
            ch[0] = {**ch[0], "start": round(max(0.0, prev_end, ch[0]["start"] - lead), 3)}
        last_cap = None   # (y, end) of the last placed flash
        for ci, ch in enumerate(chunks):
            next_start = chunks[ci + 1][0]["start"] if ci + 1 < len(chunks) else duration
            chunk_end = min(next_start, ch[-1]["end"] + 0.5) if next_start - ch[-1]["end"] < 0.6 else ch[-1]["end"] + 0.25
            chunk_end = min(chunk_end, duration)
            tokens = [escape_text(_clean_word(w["word"], upper)) for w in ch]
            tokens = [t for t in tokens if t] or ["…"]
            line_txt = " ".join(tokens)
            fs, fits = _fit_size(line_txt, font, size, min_size)
            groups = [list(range(len(tokens)))]
            if not fits and len(tokens) > 1:  # split a too-wide flash in two
                half = (len(tokens) + 1) // 2
                groups = [list(range(half)), list(range(half, len(tokens)))]
            for gi, g in enumerate(groups):
                gtoks = [tokens[k] for k in g if k < len(tokens)]
                gwords = [ch[k] for k in g if k < len(ch)]
                if not gtoks or not gwords:
                    continue
                gtxt = " ".join(gtoks)
                gfs, _ = _fit_size(gtxt, font, size, min_size)
                g_start = gwords[0]["start"]
                g_end = (ch[g[-1] + 1]["start"] if gi + 1 < len(groups) and g[-1] + 1 < len(ch) else chunk_end)
                pad = gfs * 0.06 if pop else 0.0
                box_h = gfs + 2 * (outline + pad) + shadow
                size_tag = f"\\fs{int(gfs)}" if int(gfs) != int(size) else ""
                cuts_in = placement.cuts_within(g_start, g_end)
                # the band only needs to be as wide as this flash's text (a face beside a short
                # flash does not block it)
                text_w = min(MAX_TEXT_W, cb.text_extent(gtxt, font, gfs)[0] * 1.04 + 2 * (outline + pad + shadow))
                # a flash that crosses a cut jumps mid-phrase: keep it still when one band near its
                # usual place is free on both sides
                held_y = None
                if user_y is None and len(cuts_in) == 1:
                    longer = (g_start + cuts_in[0]) / 2 if cuts_in[0] - g_start >= g_end - cuts_in[0] else (cuts_in[0] + g_end) / 2
                    # (30 px spare each side: it crosses two framings, so be sure of the room)
                    held_y = _free_y(box_h + 60, blockers(g_start, g_end, False), placement.caption_y(longer), top_y + 4, dead_y - 4, width=text_w)
                    if held_y is not None and abs(held_y - placement.caption_y(longer)) > 120:
                        held_y = None      # too far from where captions sit in the longer part
                    after = placement.scene_at(cuts_in[0] + 0.02)
                    if held_y is not None and after and not _band_free(
                            box_h, blockers(cuts_in[0], after["out_end"]), held_y, text_w):
                        held_y = None      # the next shot needs another height later: move on the cut, not mid-shot
                bounds = [g_start] + ([] if held_y is not None else cuts_in) + [g_end]
                if held_y is None and len(bounds) > 2:
                    # cannot stay still: do not show it for a blink on the short side, start (or end)
                    # it on the cut itself
                    if bounds[1] - bounds[0] < 0.2:
                        bounds.pop(0)
                    if len(bounds) > 2 and bounds[-1] - bounds[-2] < 0.2:
                        bounds.pop()
                spans = []
                for sa, sb in zip(bounds, bounds[1:]):
                    if held_y is not None:
                        spans.append((sa, sb))
                        continue
                    # a long flash over a moving camera: the faces it must avoid over its whole
                    # time can cover every band, while each half has room. Split it in time.
                    todo = [(sa, sb)]
                    while todo:
                        a_, b_ = todo.pop(0)
                        pref_ = user_y if user_y is not None else placement.caption_y((a_ + b_) / 2)
                        if (b_ - a_ >= 0.5 and _free_y(box_h, blockers(a_, b_), pref_, top_y + 4, dead_y - 4, width=text_w) is None):
                            m_ = (a_ + b_) / 2
                            todo[:0] = [(a_, m_), (m_, b_)]
                        else:
                            spans.append((a_, b_))
                for sa, sb in spans:
                    faces = placement.faces_between(sa, sb, held_y is None)
                    block = blockers(sa, sb, held_y is None)
                    pref = user_y if user_y is not None else placement.caption_y((sa + sb) / 2)
                    y = held_y
                    seam = (placement.scene_at((sa + sb) / 2) or {}).get("seam")
                    # steady captions: stay where the last flash was (same scene) while that band
                    # is still free; jumping 47% -> 75% -> 28% reads as broken
                    if (y is None and user_y is None and last_cap is not None and sa - last_cap[1] < 0.6
                            and placement.scene_at(sa) is placement.scene_at(last_cap[1] - 1e-3)
                            and _band_free(box_h, block, last_cap[0], text_w)):
                        y = last_cap[0]
                    if y is None:
                        y = _free_y(box_h, block, pref, top_y + 4, dead_y - 4, width=text_w, seam=seam)
                    sfs, sbh, s_tag = gfs, box_h, size_tag
                    if y is None and gfs * 0.78 >= 44:
                        # crowded frame (faces above and below every band): a smaller flash fits
                        # where a full-size one cannot; smaller text beats text on a face
                        sfs = gfs * 0.78
                        sbh = sfs + 2 * (outline + sfs * 0.06 if pop else outline) + shadow
                        sw_ = min(MAX_TEXT_W, cb.text_extent(gtxt, font, sfs)[0] * 1.04 + 2 * (outline + sfs * 0.06 + shadow))
                        y = _free_y(sbh, block, pref, top_y + 4, dead_y - 4, width=sw_, seam=seam)
                        if y is not None:
                            s_tag = f"\\fs{int(sfs)}"
                        else:
                            sfs, sbh = gfs, box_h
                    collided = y is None
                    if collided and user_y is not None:
                        y = pref
                    elif collided:
                        # no band with its full safety margin: the smaller text, where it covers least
                        # (often a gap just too tight for the margin, touching nobody)
                        if gfs * 0.78 >= 44:
                            sfs, s_tag = gfs * 0.78, f"\\fs{int(gfs * 0.78)}"
                            sbh = sfs + 2 * (outline + sfs * 0.06 if pop else outline) + shadow
                        half = min(MAX_TEXT_W, text_w * sfs / gfs) / 2
                        lb = (CAP_CX - half, 0.0, CAP_CX + half, sbh)
                        y = _least_bad_y(lb, block, pref, top_y + 4, dead_y - 4)
                        collided = cb.any_overlap([(lb[0], y - sbh / 2, lb[2], y + sbh / 2)], block)
                    y = max(top_y + sbh / 2 + 4, min(dead_y - sbh / 2 - 4, y))
                    box = cb.text_box(gtxt, font, sfs, CAP_CX, y, 5, outline, shadow, pad=sfs * 0.06 if pop else 0.0)
                    if not collided:
                        last_cap = (y, sb)
                    rep.append({"kind": "caption", "start": round(sa, 3), "end": round(sb, 3), "text": gtxt, "y": round(y, 1),
                                "box": tuple(round(v, 1) for v in box), "words": len(gtoks),
                                "face_overlap": collided or cb.any_overlap([box], faces), "zone": cb.zone_violations(box)})
                    if collided:
                        rep[-1]["gate"] = "no face-free band"
                    if abs(y - pref) > 60:  # moved off its scene's anchor: record which faces forced it (QA aid)
                        band = (CAP_CX - MAX_TEXT_W / 2 - SAFETY_PX, pref - box_h / 2 - SAFETY_PX,
                                CAP_CX + MAX_TEXT_W / 2 + SAFETY_PX, pref + box_h / 2 + SAFETY_PX)
                        rep[-1]["moved_from"] = round(pref, 1)
                        rep[-1]["blocked_by"] = [[round(v) for v in f] for f in faces if cb.intersection(band, f) > 0][:6]
                    for k, w in enumerate(gwords):
                        st = w["start"] if k > 0 else g_start
                        en = gwords[k + 1]["start"] if k + 1 < len(gwords) else g_end
                        st, en = max(st, sa), min(en, sb)
                        if en - st < 0.02:
                            continue
                        parts = []
                        for j, tok in enumerate(gtoks):
                            if j == k:
                                anim = "\\fscx112\\fscy112\\t(0,90,\\fscx100\\fscy100)" if pop and st == max(w["start"], sa) and sa <= w["start"] else ""
                                parts.append(f"{{\\1c{hi}{anim}}}{tok}{{\\r}}")
                            else:
                                parts.append(tok)
                        events.append(f"Dialogue: 1,{ass_time(st)},{ass_time(en)},Caption,,0,0,0,,"
                                      f"{{\\pos({CAP_CX},{int(round(y))})\\q2{s_tag}}}{' '.join(parts)}")
    # ---- hook banner (first seconds only), face-aware
    if hook_text:
        txt = escape_text(hook_text.strip())
        txt = txt.upper() if upper else txt
        lines_, hs0 = _hook_lines(txt, font, hook_size)
        wide_ = max(lines_, key=lambda ln: cb.text_extent(ln, font, 56)[0])
        hook_body = "\\N".join(lines_)
        placed = None
        hook_fail = None
        # The hook may span a scene cut (e.g. room shot -> PiP): place it per scene, each piece
        # against that scene's faces and captions. Try full size, then smaller, then shorter.
        if hook_fixed:
            hs, end, y = hook_fixed
            hbox_h = _hook_box(lines_, font, hs)[2]
            placed = (hs, [(0.0, end, y, placement.faces_between(0.0, end, same_scene=False))])
        for hs, secs in () if hook_fixed else ((hs0, hook_seconds), (max(40.0, hs0 * 0.82), hook_seconds), (max(40.0, hs0 * 0.82), min(hook_seconds, 2.2))):
            end = min(duration, secs)
            hs, hw, hbox_h = _hook_box(lines_, font, hs)
            cuts_ = placement.cuts_within(0.0, end, min_gap=0.0)
            # a banner that jumps at a layout switch looks broken: hold ONE position for the whole hook
            # if one band is free in every scene it spans; else end the hook at the first switch when
            # that still leaves it up long enough to read; only then place it per scene
            single = None
            if cuts_:
                sc0 = placement.scene_at(0.05)
                pref0 = float(sc0["hook_y"]) if sc0 and sc0.get("hook_y") is not None else placement.hook_y()
                pref0 = pref0 if pref0 is not None else top_y + hbox_h / 2 + 20
                caps_all = [r["box"] for r in rep if r.get("kind") == "caption" and r.get("box") and r["start"] < end]
                y1 = _free_y(hbox_h, placement.faces_between(0.0, end, same_scene=False), pref0, top_y + 4, dead_y - 4, avoid=caps_all, width=hw)
                if y1 is not None:
                    single = (0.0, end, y1, placement.faces_between(0.0, end, same_scene=False))
                elif cuts_[0] >= max(1.8, 0.3 * len(txt.split())):   # still long enough to read
                    caps0 = [r["box"] for r in rep if r.get("kind") == "caption" and r.get("box") and r["start"] < cuts_[0]]
                    y0 = _free_y(hbox_h, placement.faces_between(0.0, cuts_[0] - 0.26), pref0, top_y + 4, dead_y - 4, avoid=caps0, width=hw)
                    if y0 is not None:
                        single = (0.0, cuts_[0], y0, placement.faces_between(0.0, cuts_[0] - 0.26))
            if single:
                placed = (hs, [single])
                break
            bounds = [0.0] + cuts_ + [end]
            pieces = []
            for pa, pb in zip(bounds, bounds[1:]):
                if pb - pa <= 1e-3:
                    continue
                faces = placement.faces_between(pa, pb)
                sc = placement.scene_at((pa + pb) / 2)
                pref = float(sc["hook_y"]) if sc and sc.get("hook_y") is not None else placement.hook_y()
                pref = pref if pref is not None else top_y + hbox_h / 2 + 20
                cap_boxes = [r["box"] for r in rep if r.get("kind") == "caption" and r.get("box")
                             and r["start"] < pb and r["end"] > pa]
                y = _free_y(hbox_h, faces, pref, top_y + 4, dead_y - 4, avoid=cap_boxes, width=hw)
                if y is None:
                    hook_fail = {"t": [round(pa, 3), round(pb, 3)], "faces": [[round(v) for v in f] for f in faces][:12],
                                 "captions": [[round(v) for v in c] for c in cap_boxes]}
                    pieces = None
                    break
                if pieces and abs(pieces[-1][2] - y) < 1:
                    pieces[-1] = (pieces[-1][0], pb, y, pieces[-1][3] + faces)
                else:
                    pieces.append((pa, pb, y, faces))
            if pieces:
                placed = (hs, pieces)
                break
        if placed:
            hs, pieces = placed
            size_tag = f"\\fs{int(hs)}" if int(hs) != int(hook_size) else ""
            for i, (pa, pb, y, faces) in enumerate(pieces):
                # a title bar up to the very end holds there (a fade would show half gone on the
                # last frame / end-beat freeze)
                to_end = pb >= duration - 0.05
                fad = f"\\fad({150 if i == 0 else 0},{250 if i == len(pieces) - 1 and not to_end else 0})"
                events.append(f"Dialogue: 2,{ass_time(pa)},{ass_time(pb)},Hook,,0,0,0,,{{\\pos({CAP_CX},{int(y)}){fad}\\q2{size_tag}}}{hook_body}")
                box = cb.text_box(wide_, font, hs, CAP_CX, y, 5, 14, 0)
                if len(lines_) > 1:   # two lines: the box is twice as tall
                    box = (box[0], y - hbox_h / 2, box[2], y + hbox_h / 2)
                rep.append({"kind": "hook", "start": round(pa, 3), "end": round(pb, 3), "text": txt, "y": y, "box": box,
                            "face_overlap": cb.any_overlap([box], faces), "zone": cb.zone_violations(box)})
        else:
            rep.append({"kind": "hook", "start": 0.0, "end": min(duration, hook_seconds), "text": txt,
                        "skipped": "no face-free band", "blocked_piece": hook_fail})
    return header + "\n".join(events) + "\n"


def remap_words(words: List[Dict], clip_start: float, keep: List[Tuple[float, float]],
                pin_ranges: Sequence[Tuple[float, float]] = (),
                hard_cuts: Sequence[Tuple[float, float]] = ()) -> List[Dict]:
    """Map source-timeline words into the trimmed output timeline.

    A word goes to the kept interval it overlaps most and is clamped to it; it is only
    dropped when none of it is kept (a dead-air cut that clips the tail of "you" must
    not delete "you" from the captions while it is still audible)."""
    out = []
    offsets = []
    acc = 0.0
    for a, b in keep:
        offsets.append((a, b, acc))
        acc += b - a
    for w in words:
        s, e = w["start"] - clip_start, w["end"] - clip_start
        # an editor cut is exact: a word mostly inside it was edited out, even if its edge is kept
        if any(min(cb, e) - max(ca, s) > 0.5 * max(e - s, 1e-3) for ca, cb in hard_cuts):
            continue
        best, best_ov = None, 0.0
        for a, b, off in offsets:
            ov = min(b, e) - max(a, s)
            if ov > best_ov + 1e-9:
                best, best_ov = (a, b, off), ov
        if best is None:  # zero-length / boundary word: accept a word that touches an interval
            for a, b, off in offsets:
                if a - 0.05 <= (s + e) / 2 <= b + 0.05:
                    best = (a, b, off)
                    break
        if best is None:  # wholly inside a cut: dropped (it was edited or trimmed out of the audio) unless
            # it is a short ASR token stamped into *measured silence*: then it was really said just
            # before, so pin it to the end of the previous kept piece
            mistimed = e - s <= 0.3 and any(min(pb, e) - max(pa, s) >= 0.9 * max(e - s, 1e-3) for pa, pb in pin_ranges)
            prev = [(a, b, off) for a, b, off in offsets if b <= s + 1e-6 and s - b <= 1.0]
            if not prev or not mistimed:
                continue
            a, b, off = prev[-1]
            t = round(off + b - a, 3)
            out.append({**w, "start": t, "end": t, "src_start": w["start"], "src_end": w["end"], "pinned": True})
            continue
        a, b, off = best
        ns = off + min(max(s, a), b) - a
        ne = off + min(max(e, a), b) - a
        if ne - ns < 0.06:
            ne = min(off + (b - a), ns + 0.06)
        out.append({**w, "start": round(ns, 3), "end": round(ne, 3), "src_start": w["start"], "src_end": w["end"]})
    # pinned runs were spoken right before the cut: share the previous word's time with them
    i = 0
    while i < len(out):
        if not out[i].get("pinned"):
            i += 1
            continue
        j = i
        while j < len(out) and out[j].get("pinned"):
            j += 1
        if i == 0:
            i = j
            continue
        p0 = out[i - 1]
        a0, b0 = p0["start"], max(p0["end"], p0["start"] + 0.06 * (j - i + 1))
        step = (b0 - a0) / (j - i + 1)
        p0["end"] = round(a0 + step, 3)
        for k in range(i, j):
            q = k - i + 1
            out[k] = {**out[k], "start": round(a0 + q * step, 3), "end": round(a0 + (q + 1) * step, 3)}
            out[k].pop("pinned", None)
        i = j
    for w in out:
        w.pop("pinned", None)
    return out


def map_time(t: float, keep: List[Tuple[float, float]]) -> Optional[float]:
    """Clip-local source time -> output time (None if that moment was cut)."""
    acc = 0.0
    for a, b in keep:
        if a - 1e-6 <= t <= b + 1e-6:
            return acc + (t - a)
        acc += b - a
    return None


def srt_from_report(report: Sequence[Dict]) -> str:
    def ts(t: float) -> str:
        ms = int(round(t * 1000))
        h, ms = divmod(ms, 3600000)
        m, ms = divmod(ms, 60000)
        s, ms = divmod(ms, 1000)
        return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"
    caps: List[List] = []
    for r in report:  # merge per-scene pieces of the same flash; drop sub-0.2 s slivers
        if r.get("kind") != "caption":
            continue
        if caps and caps[-1][2] == r["text"] and r["start"] - caps[-1][1] < 0.05:
            caps[-1][1] = r["end"]
        else:
            caps.append([r["start"], r["end"], r["text"]])
    caps = [c for c in caps if c[1] - c[0] >= 0.2]
    lines = []
    for n, (a, b, t) in enumerate(caps, 1):
        lines += [str(n), f"{ts(a)} --> {ts(b)}", t, ""]
    return "\n".join(lines)


TokenFn = Callable[[List[Dict]], List[Dict]]
