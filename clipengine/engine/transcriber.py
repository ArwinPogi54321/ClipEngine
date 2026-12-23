"""faster-whisper transcription with word-level timestamps.

Device selection (`device=auto`): CUDA if CTranslate2 sees a GPU *and* a model
actually loads there (catches missing cuBLAS/cuDNN), else CPU.
Compute type (`auto`): int8_float16 on CUDA, int8 on CPU.
Model (`auto`): small on CUDA, base on CPU.
"""
from __future__ import annotations

import glob
import hashlib
import json
import re
import os
import sys
import threading
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

from ..config import get_settings
from ..paths import data_dir

_MODEL_LOCK = threading.Lock()
_MODEL_CACHE: Dict[Tuple[str, str, str], object] = {}
_DLL_DIRS_ADDED = False


def _add_cuda_dll_dirs() -> None:
    """On Windows, make pip-installed nvidia-cublas/cudnn DLLs discoverable."""
    global _DLL_DIRS_ADDED
    if _DLL_DIRS_ADDED or os.name != "nt":
        return
    _DLL_DIRS_ADDED = True
    for sp in sys.path:
        base = Path(sp) / "nvidia"
        if not base.is_dir():
            continue
        for bin_dir in glob.glob(str(base / "*" / "bin")):
            try:
                os.add_dll_directory(bin_dir)
            except (OSError, AttributeError):
                pass
            os.environ["PATH"] = bin_dir + os.pathsep + os.environ.get("PATH", "")


def cuda_device_count() -> int:
    _add_cuda_dll_dirs()
    try:
        import ctranslate2  # type: ignore
        return int(ctranslate2.get_cuda_device_count())
    except Exception:
        return 0


def resolve_runtime(device: str = "auto", compute_type: str = "auto", model: str = "auto") -> Tuple[str, str, str]:
    if device == "auto":
        device = "cuda" if cuda_device_count() > 0 else "cpu"
    if compute_type == "auto":
        compute_type = "int8_float16" if device == "cuda" else "int8"
    if model == "auto":
        model = "small" if device == "cuda" else "base"
    return device, compute_type, model


def load_model(device: str = "auto", compute_type: str = "auto", model: str = "auto", log=print):
    from faster_whisper import WhisperModel  # type: ignore

    device, compute_type, model = resolve_runtime(device, compute_type, model)
    key = (model, device, compute_type)
    with _MODEL_LOCK:
        if key in _MODEL_CACHE:
            return _MODEL_CACHE[key], key
        try:
            m = WhisperModel(model, device=device, compute_type=compute_type)
            if device == "cuda":
                # Force a tiny inference to surface missing cuDNN/cuBLAS early.
                import numpy as np
                list(m.transcribe(np.zeros(16000, dtype=np.float32), beam_size=1)[0])
        except Exception as e:
            if device != "cuda":
                raise
            log(f"[whisper] CUDA init failed ({str(e)[:160]}); falling back to CPU int8")
            device, compute_type = "cpu", "int8"
            if model == "small":
                model = "base"
            key = (model, device, compute_type)
            m = WhisperModel(model, device=device, compute_type=compute_type)
        _MODEL_CACHE[key] = m
        return m, key


def _cache_path(media_path: str, model: str, language: str) -> Path:
    st = os.stat(media_path)
    h = hashlib.sha1(f"{os.path.abspath(media_path)}|{st.st_size}|{int(st.st_mtime)}|{model}|{language}".encode()).hexdigest()[:20]
    d = data_dir() / "transcripts"
    d.mkdir(parents=True, exist_ok=True)
    return d / f"{h}.json"


def transcribe(
    media_path: str,
    language: Optional[str] = None,
    progress: Optional[Callable[[float, str], None]] = None,
    log: Callable[[str], None] = print,
    use_cache: bool = True,
) -> Dict:
    """Return {duration, language, segments:[{start,end,text,words:[{start,end,word,prob}]}], words:[...] }"""
    cfg = get_settings()["whisper"]
    language = language or cfg.get("language") or None
    device, compute_type, model_name = resolve_runtime(cfg["device"], cfg["compute_type"], cfg["model"])
    cache = _cache_path(media_path, model_name, language or "")
    if use_cache and cache.exists():
        try:
            data = json.loads(cache.read_text(encoding="utf-8"))
            log(f"[whisper] using cached transcript ({len(data.get('words', []))} words)")
            if progress:
                progress(1.0, "Transcript (cached)")
            return data
        except (OSError, json.JSONDecodeError):
            pass

    model, (model_name, device, compute_type) = load_model(cfg["device"], cfg["compute_type"], cfg["model"], log=log)
    log(f"[whisper] model={model_name} device={device} compute={compute_type}")
    kwargs = dict(
        language=language,
        beam_size=5,
        word_timestamps=True,
        condition_on_previous_text=False,
        vad_filter=bool(cfg.get("vad_filter", True)),
    )
    if kwargs["vad_filter"]:
        kwargs["vad_parameters"] = {"min_silence_duration_ms": 500}
    segments_iter, info = model.transcribe(media_path, **kwargs)
    duration = float(getattr(info, "duration", 0.0) or 0.0)
    segments, words = [], []
    for s in segments_iter:
        seg_words = []
        for w in (s.words or []):
            wd = {"start": round(float(w.start), 3), "end": round(float(w.end), 3),
                  "word": (w.word or "").strip(), "prob": round(float(w.probability or 0), 3)}
            if wd["word"]:
                seg_words.append(wd)
                words.append(wd)
        segments.append({"start": round(float(s.start), 3), "end": round(float(s.end), 3),
                         "text": (s.text or "").strip(), "words": seg_words})
        if progress and duration > 0:
            progress(min(0.99, float(s.end) / duration), f"Transcribing {s.end:.0f}s / {duration:.0f}s")
    result = {
        "duration": duration,
        "language": getattr(info, "language", None),
        "model": model_name,
        "device": device,
        "segments": segments,
        "words": words,
    }
    try:
        cache.write_text(json.dumps(result), encoding="utf-8")
    except OSError:
        pass
    log(f"[whisper] {len(segments)} segments, {len(words)} words, lang={result['language']}")
    if progress:
        progress(1.0, "Transcribed")
    return result


def suspicious_spans(words: List[Dict], rms_db, hop: float, t0: float, dur: float,
                     max_word: float = 1.0, max_gap: float = 0.8) -> List[Tuple[float, float]]:
    """Clip-local spans where the transcript cannot be right: one word stretched over a whole
    phrase (the aligner collapsed it), or a long gap between words while someone is clearly
    talking. `rms_db` is the clip audio level per `hop` seconds; word times are source seconds."""
    import numpy as np
    n = len(rms_db)
    if n == 0:
        return []
    ws = sorted((w for w in words if w["end"] > t0 and w["start"] < t0 + dur), key=lambda w: w["start"])
    idx = [k for w in ws for k in range(max(0, int((w["start"] - t0) / hop)), min(n, int((w["end"] - t0) / hop) + 1))]
    speech = float(np.median(rms_db[idx])) if idx else float(np.percentile(rms_db, 75))

    def voiced(a: float, b: float) -> float:
        seg = rms_db[max(0, int(a / hop)):min(n, int(b / hop) + 1)]
        return float((seg > speech - 10).mean()) if len(seg) else 0.0

    spans = []
    for w in ws:
        a, b = w["start"] - t0, w["end"] - t0
        if b - a > max_word and voiced(a, b) >= 0.4:
            spans.append((a, b))
    edges = [0.0] + [x for w in ws for x in (w["start"] - t0, w["end"] - t0)] + [dur]
    for a, b in zip(edges[0::2], edges[1::2]):
        if b - a > max_gap and voiced(a, b) >= 0.5:
            spans.append((a, b))
    spans.sort()
    out: List[Tuple[float, float]] = []
    for a, b in spans:
        a, b = max(0.0, a - 0.3), min(dur, b + 0.3)
        if out and a <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], b))
        else:
            out.append((a, b))
    return out


def _norm_tok(t: str) -> str:
    import re as _re
    return _re.sub(r"[^a-z0-9']", "", (t or "").lower().replace("’", "'"))


_STOCK_PHRASES = ("we'll be back", "we will be back", "thanks for watching", "thank you for watching",
                  "please subscribe", "subscribe to my channel", "see you next time", "see you in the next video",
                  "like and subscribe")


def drop_stock_phrases(words: List[Dict], reference: List[Dict], log=print) -> List[Dict]:
    """Whisper's stock lines from its training captions ("We'll be back.", "Thanks for watching!")
    come out of noise and silence; keep one only where the clip's transcript has it too."""
    def norm(t):
        return re.sub(r"[^\w' ]+", "", t.lower()).replace("’", "'").strip()

    ref_txt = " ".join(norm(str(r.get("word", ""))) for r in (reference or []))
    out, i = list(words), 0
    while i < len(out):
        hit = None
        for ph in _STOCK_PHRASES:
            n = len(ph.split())
            seg = " ".join(norm(str(w.get("word", ""))) for w in out[i:i + n])
            if seg == ph and ph not in ref_txt:
                hit = n
                break
        if hit:
            log(f"[rehear] dropped Whisper's stock line {' '.join(w['word'] for w in out[i:i + hit])!r}")
            del out[i:i + hit]
            continue
        i += 1
    return out


def undo_noise_loops(words: List[Dict], reference: List[Dict], log=print, min_rep: int = 3) -> List[Dict]:
    """A word the re-hear repeats >= min_rep times in a row ("wait, wait, wait") over a stretch
    where the clip's transcript heard something else ("OK") is the classic decoder loop on crowd
    noise: the transcript's own words win there."""
    if not reference:
        return words

    def norm(w):
        return re.sub(r"[^\w']+", "", str(w.get("word", "")).lower())

    out, i = [], 0
    while i < len(words):
        j = i
        while j + 1 < len(words) and norm(words[j + 1]) == norm(words[i]) and norm(words[i]):
            j += 1
        if j - i + 1 >= min_rep:
            a, b = float(words[i]["start"]), float(words[j]["end"])
            ref = [r for r in reference if float(r["start"]) < b and float(r["end"]) > a]
            if ref and all(norm(r) != norm(words[i]) for r in ref):
                log(f"[rehear] {' '.join(w['word'] for w in words[i:j + 1])!r} looped over noise; "
                    f"kept the transcript's {' '.join(r['word'] for r in ref)!r}")
                nxt = words[j + 1] if j + 1 < len(words) else None
                for r in ref:   # the re-hear's own next word is kept: no "oh oh"
                    if nxt is not None and norm(r) == norm(nxt) and abs(float(r["start"]) - float(nxt["start"])) < 0.5:
                        continue
                    out.append(dict(r))
                i = j + 1
                continue
        out.extend(words[i:j + 1])
        i = j + 1
    return out


def drop_weak_inserts(words: List[Dict], reference: List[Dict], log=print, max_p: float = 0.6,
                      near: float = 1.0) -> List[Dict]:
    """A low-confidence word the re-hear alone heard (the transcript has no such word near it) is
    a guess over noise ("THERE" between two lines): dropped. Confident corrections stay."""
    if not reference:
        return words

    def norm(w):
        return re.sub(r"[^\w']+", "", str(w.get("word", "")).lower())

    out = []
    used = set()   # a transcript word stands in for one weak guess only ("RIGHT ... RIGHT NOW")
    for i, w in enumerate(words):
        p = float(w.get("probability", w.get("prob", 1.0)) or 0)
        if p < max_p and norm(w) and not any(norm(r) == norm(w) and abs(float(r["start"]) - float(w["start"])) < near
                                             for r in reference):
            # the transcript's own word(s) at that spot, when the re-hear has nothing for them
            a, b = float(w["start"]), float(w["end"])
            sub = [dict(r) for r in reference if float(r["start"]) < b and float(r["end"]) > a
                   and (round(float(r["start"]), 3), norm(r)) not in used
                   and not any(norm(x) == norm(r) and abs(float(x["start"]) - float(r["start"])) < near
                               for x in words[max(0, i - 3):i + 4])]
            used.update((round(float(r["start"]), 3), norm(r)) for r in sub)
            log(f"[rehear] weak {w['word']!r} (p={p:.2f}) the transcript never heard"
                + (f": kept the transcript's {' '.join(r['word'] for r in sub)!r}" if sub else ": dropped"))
            out.extend(sub)
            continue
        out.append(w)
    return out


def borrow_punctuation(words: List[Dict], reference: List[Dict], near: float = 0.35) -> List[Dict]:
    """The re-hear often drops a sentence's full stop ("either What?"): the transcript's own
    punctuation on the same word marks where a line (and often a speaker's turn) ends."""
    if not reference:
        return words

    def norm(w):
        return re.sub(r"[^\w']+", "", str(w.get("word", "")).lower())

    out = []
    for w in words:
        t = str(w.get("word", ""))
        if norm(w) and not re.search(r"[.!?,;:…]$", t.strip()):
            for r in reference:
                rt = str(r.get("word", "")).strip()
                if norm(r) == norm(w) and abs(float(r["start"]) - float(w["start"])) < near:
                    m = re.search(r"[.!?]+$", rt)
                    if m:
                        w = {**w, "word": t.rstrip() + m.group(0)}
                    break
        out.append(w)
    return out


def restore_reference_gaps(words: List[Dict], reference: List[Dict], log=print, near: float = 1.0) -> List[Dict]:
    """A transcript word the re-hear skipped, in a line the re-hear otherwise caught ("[I] guess we
    see"), goes back in: a line on screen missing its first word reads as a typo."""
    if not reference or not words:
        return words

    def norm(w):
        return re.sub(r"[^\w']+", "", str(w.get("word", "")).lower())

    def present(r):
        return any(norm(x) == norm(r) and abs(float(x["start"]) - float(r["start"])) < near for x in words)

    add = []
    for i, r in enumerate(reference):
        a, b = float(r["start"]), float(r["end"])
        cover = sum(max(0.0, min(b, float(x["end"])) - max(a, float(x["start"]))) for x in words)
        if not norm(r) or present(r) or cover > 0.5 * max(0.05, b - a):
            continue
        nb = [reference[k] for k in (i - 1, i + 1) if 0 <= k < len(reference)
              and abs(float(reference[k]["start"]) - float(r["start"])) < near]
        if nb and any(present(n) for n in nb):
            add.append(dict(r))
    if add:
        log(f"[rehear] put back the transcript's {' '.join(r['word'] for r in add)!r} inside lines the re-hear caught")
    return sorted(list(words) + add, key=lambda w: float(w["start"]))


def drop_unanchored(words: List[Dict], reference: List[Dict], log=print, near: float = 0.12,
                    min_run: int = 3, min_prob: float = 0.9) -> List[Dict]:
    """Words the re-hear adds where the clip's transcript heard nothing at all (no reference word
    within `near` s) are mostly crowd noise read as speech ("WHAT'S UP? WHAT'S UP?" over a
    scream). Keep such a run only when it is a confident line (>= min_run words, mean prob >=
    min_prob); words that line up with the transcript (corrections) are never touched."""
    if not reference:
        return words
    ref = sorted((float(r["start"]), float(r["end"])) for r in reference)

    def anchored(w):
        a, b = float(w["start"]) - near, float(w["end"]) + near
        return any(rs < b and re_ > a for rs, re_ in ref)

    out, run = [], []

    def flush():
        if not run:
            return
        probs = [float(w.get("probability", w.get("prob", 1.0)) or 0) for w in run]
        if len(run) >= min_run and sum(probs) / len(probs) >= min_prob:
            out.extend(run)
        else:
            log(f"[rehear] dropped {' '.join(w['word'] for w in run)!r}: nothing in the transcript there (noise read as words)")
        run.clear()

    for w in words:
        if anchored(w):
            flush()
            out.append(w)
        else:
            run.append(w)
    flush()
    return out


def drop_prompt_echo(words: List[Dict], hint: str, reference: Optional[List[Dict]] = None,
                     log: Callable[[str], None] = print) -> List[Dict]:
    """Whisper primed with the clip's hook/title sometimes "hears" that prompt over crowd noise
    and silence ("Kai in a Doom suit meets" during a scream). Drop runs of 4+ words that copy the
    hint, unless the source transcript (`reference`) has the same run, i.e. someone really said it."""
    hw = [_norm_tok(t) for t in (hint or "").replace(",", " ").split()]
    hw = [t for t in hw if t]
    if len(hw) < 4 or not words:
        return words
    hset = set(hw)
    ref = " ".join(_norm_tok(w.get("word", "")) for w in (reference or []))
    toks = [_norm_tok(w.get("word", "")) for w in words]
    drop = set()
    i = 0
    while i < len(toks):
        best = 0
        for j in range(len(hw)):
            L = 0
            while i + L < len(toks) and j + L < len(hw) and toks[i + L] == hw[j + L]:
                L += 1
            best = max(best, L)
        if best >= 4 and (" ".join(toks[i:i + best]) not in ref):
            a, b = i, i + best
            # hint words glued onto the run ("Doom" + "Kai in a Doom suit meets") go with it
            while a > 0 and toks[a - 1] in hset and words[a]["start"] - words[a - 1]["end"] < 0.6:
                a -= 1
            while b < len(toks) and toks[b] in hset and words[b]["start"] - words[b - 1]["end"] < 0.6:
                b += 1
            drop.update(range(a, b))
            i = b
        else:
            i += 1
    if drop:
        log(f"[asr] dropped prompt echo: {' '.join(words[k]['word'] for k in sorted(drop))!r}")
    return [w for k, w in enumerate(words) if k not in drop]


def repair_words(source: str, start: float, dur: float, words: List[Dict], hint: str = "",
                 log: Callable[[str], None] = print) -> List[Dict]:
    """Re-transcribe only the spans of a clip where the source transcript is clearly wrong
    (collapsed or missing words over audible speech) and splice the new words in. `hint`
    (the clip's title/hook) primes names the model would otherwise mishear ("Siri" -> "Shuri")."""
    import numpy as np
    from .audio import load_pcm_range
    try:
        x = load_pcm_range(source, start, dur)
    except Exception as e:  # noqa: BLE001
        log(f"[asr-repair] audio read failed: {str(e)[:120]}")
        return words
    hop, sr = 0.03, 16000
    k = int(hop * sr)
    n = len(x) // k
    if n < 4:
        return words
    rms = 20 * np.log10(np.sqrt((x[:n * k].reshape(n, k).astype(np.float64) ** 2).mean(1)) + 1e-9)
    spans = suspicious_spans(words, rms, hop, start, dur)
    if not spans:
        return words
    cfg = get_settings()["whisper"]
    model_name = cfg.get("model", "auto")
    if model_name in ("auto", "base", "tiny", "base.en", "tiny.en"):
        model_name = "small"                       # short spans: the better model costs little
    try:
        model, _ = load_model(cfg["device"], cfg["compute_type"], model_name, log=log)
    except Exception as e:  # noqa: BLE001
        log(f"[asr-repair] model unavailable: {str(e)[:120]}")
        return words
    out = list(words)
    for a, b in spans:
        seg = x[int(a * sr):int(b * sr)].astype(np.float32)
        try:
            res, _ = model.transcribe(seg, language=cfg.get("language") or "en", beam_size=5, temperature=0.0, word_timestamps=True,
                                      condition_on_previous_text=False, vad_filter=False,
                                      initial_prompt=(hint or None))
            new = [{"start": round(start + a + float(w.start), 3), "end": round(start + a + float(w.end), 3),
                    "word": (w.word or "").strip(), "prob": round(float(w.probability or 0), 3), "repaired": True}
                   for s in res for w in (s.words or []) if (w.word or "").strip()]
        except Exception as e:  # noqa: BLE001
            log(f"[asr-repair] span {a:.1f}-{b:.1f}s failed: {str(e)[:120]}")
            continue
        inside = [w for w in out if start + a <= (w["start"] + w["end"]) / 2 <= start + b]
        if len(new) <= len(inside):              # only take a fuller reading of the span
            continue
        keep = [w for w in out if w not in inside]
        # new words must not overlap kept neighbours
        lo = max([w["end"] for w in keep if w["end"] <= start + a + 0.15] or [start + a])
        hi = min([w["start"] for w in keep if w["start"] >= start + b - 0.15] or [start + b])
        new = [w for w in new if w["start"] >= lo - 0.05 and w["end"] <= hi + 0.05]
        if len(new) <= len(inside):
            continue
        new = drop_prompt_echo(new, hint, words, log=log)
        # a held scream spelled out ("Aaaaaa...") is no reading of the span at all
        new = [w for w in new if not re.search(r"([a-z])\1{3,}", re.sub(r"[^a-z]", "", str(w["word"]).lower()))]
        if len(new) <= len(inside):
            continue
        log(f"[asr-repair] {a:.1f}-{b:.1f}s: '{' '.join(w['word'] for w in inside)}' -> '{' '.join(w['word'] for w in new)}'")
        out = sorted(keep + new, key=lambda w: w["start"])
    return out


def rehear_words(source: str, start: float, segs: List[Tuple[float, float]], hint: str = "",
                 log: Callable[[str], None] = print) -> Optional[List[Dict]]:
    """Transcribe exactly the audio the finished clip will play (the kept segments, spliced) and
    return words on the *output* timeline. After dead-air cuts, shifting source word times leaves
    words early or late, and the source ASR's wording ("it's possible" for "it's a possibility",
    a dropped "okay") is fixed only by hearing the cut audio itself. None when it cannot run."""
    import numpy as np
    from .audio import load_pcm_range
    sr = 16000
    try:
        parts = [load_pcm_range(source, start + a, b - a) for a, b in segs]
    except Exception as e:  # noqa: BLE001
        log(f"[rehear] audio read failed: {str(e)[:120]}")
        return None
    if not parts:
        return None
    audio = np.concatenate(parts).astype(np.float32)
    cfg = get_settings()["whisper"]
    model_name = cfg.get("model", "auto")
    # a clip is seconds of audio, so the bigger model costs little here; shouted lines over crowd
    # noise are exactly where small mishears ("You're lying!" -> "you love me")
    if model_name in ("auto", "base", "tiny", "base.en", "tiny.en", "small", "small.en"):
        model_name = "medium"
    try:
        try:
            model, _ = load_model(cfg["device"], cfg["compute_type"], model_name, log=log)
        except Exception:  # noqa: BLE001  (not downloaded / no memory): fall back
            model, _ = load_model(cfg["device"], cfg["compute_type"], "small", log=log)
        def _pass(prompt):
            res, _ = model.transcribe(audio, language=cfg.get("language") or "en", beam_size=5, temperature=0.0, word_timestamps=True,
                                      condition_on_previous_text=False, vad_filter=False, initial_prompt=prompt)
            ws = [{"start": round(float(w.start), 3), "end": round(float(w.end), 3), "word": (w.word or "").strip(),
                   "prob": round(float(w.probability or 0), 3)}
                  for s in res for w in (s.words or []) if (w.word or "").strip()]
            # whisper's own low-confidence words over crowd noise are mostly inventions ("me and you")
            return [w for w in ws if w["prob"] >= 0.25 or w["end"] - w["start"] >= 0.25]
        # the hook primes names ("Shuri"), but over crosstalk it also bends what was said toward the
        # prompt: hear the clip both ways and keep the more confident reading
        words = _pass(hint or None)
        if hint:
            alt = _pass(None)
            conf = lambda ws: sum(w["prob"] for w in ws)
            if conf(alt) > conf(words) * 1.05:
                log(f"[rehear] unprompted pass is more confident ({conf(alt):.1f} vs {conf(words):.1f}): using it")
                words = alt
        # a long pass skips shouted lines over crowd noise; where there is voice but no words,
        # hear that stretch on its own (no prompt) and keep what it finds
        hop_s, k_ = 0.03, int(0.03 * sr)
        n_ = len(audio) // k_
        if n_ > 10:
            rms = 20 * np.log10(np.sqrt((audio[:n_ * k_].reshape(n_, k_).astype(np.float64) ** 2).mean(1)) + 1e-9)
            for a0, a1 in suspicious_spans(words, rms, hop_s, 0.0, len(audio) / sr, max_gap=0.5):
                seg = audio[int(a0 * sr):int(a1 * sr)]
                if len(seg) < int(0.4 * sr):
                    continue
                r2, _ = model.transcribe(seg, language=cfg.get("language") or "en", beam_size=5, temperature=0.0, word_timestamps=True,
                                         condition_on_previous_text=False, vad_filter=False)
                new = [{"start": round(a0 + float(w.start), 3), "end": round(a0 + float(w.end), 3),
                        "word": (w.word or "").strip(), "prob": round(float(w.probability or 0), 3)}
                       for sg in r2 for w in (sg.words or []) if (w.word or "").strip()]
                new = [w for w in new if w["prob"] >= 0.25
                       and not any(min(w["end"], o["end"]) - max(w["start"], o["start"]) > 0.05 for o in words)]
                if len(new) == 1 and len(re.sub(r"\W", "", new[0]["word"])) <= 4:
                    # one short word out of a burst of crowd noise ("you.", "for") is a guess: a
                    # real shouted line gives more than one word
                    log(f"[rehear] {a0:.1f}-{a1:.1f}s: a lone {new[0]['word']!r} over noise, dropped")
                    new = []
                if a1 - a0 > 5.0 and len(new) < 0.6 * (a1 - a0):
                    # a few words over a long scream are noise read as speech ("who's seed is gonna out")
                    log(f"[rehear] {a0:.1f}-{a1:.1f}s: {len(new)} words over a long loud stretch, read as crowd noise")
                    new = []
                if new:
                    log(f"[rehear] {a0:.1f}-{a1:.1f}s heard on its own: {' '.join(w['word'] for w in new)!r}")
                    words = sorted(words + new, key=lambda w: w["start"])
    except Exception as e:  # noqa: BLE001
        log(f"[rehear] failed: {str(e)[:160]}")
        return None
    # one spelling per word in a clip: whisper writes the same spoken "bro" as "bruh" or "bro"
    import re as _re
    for w in words:
        w["word"] = _re.sub(r"^(\W*)[Bb]ruh(\W*)$", lambda m_: m_.group(1) + ("Bro" if w["word"].lstrip(" \"'([")[:1] == "B" else "bro") + m_.group(2), w["word"])
    # source time of each word (QA, metadata): walk the output timeline back through the segments
    acc, table = 0.0, []
    for a, b in segs:
        table.append((acc, acc + b - a, a))
        acc += b - a
    for w in words:
        for o0, o1, a in table:
            if o0 - 1e-6 <= w["start"] < o1 + 1e-6:
                w["src_start"] = round(start + a + w["start"] - o0, 3)
                w["src_end"] = round(start + a + min(w["end"], o1) - o0, 3)
                break
    return words
