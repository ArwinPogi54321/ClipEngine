"""Pluggable LLM providers: Ollama (free, local), OpenAI, Google Gemini.

`resolve_provider()` maps "auto" to the first usable provider:
Ollama if its server answers, else OpenAI/Gemini if a key is set, else
"heuristic" (no LLM; the highlight module falls back to signal scoring).
"""
from __future__ import annotations

from typing import Dict, Optional

import requests

from ..config import get_settings


class LLMUnavailable(RuntimeError):
    pass


def ollama_status(url: Optional[str] = None, timeout: float = 2.0) -> Dict:
    url = (url or get_settings()["llm"]["ollama_url"]).rstrip("/")
    try:
        r = requests.get(f"{url}/api/tags", timeout=timeout)
        r.raise_for_status()
        models = [m.get("name") for m in r.json().get("models", [])]
        return {"ok": True, "models": models}
    except Exception as e:
        return {"ok": False, "models": [], "error": str(e)[:200]}


def resolve_provider(cfg: Optional[Dict] = None) -> str:
    cfg = cfg or get_settings()["llm"]
    p = (cfg.get("provider") or "auto").lower()
    if p != "auto":
        return p
    st = ollama_status(cfg.get("ollama_url"), timeout=1.0)
    if st["ok"] and st["models"]:
        return "ollama"
    if cfg.get("openai_api_key"):
        return "openai"
    if cfg.get("gemini_api_key"):
        return "gemini"
    return "heuristic"


def _ollama(prompt: str, cfg: Dict) -> str:
    url = cfg["ollama_url"].rstrip("/")
    model = cfg["ollama_model"]
    st = ollama_status(url)
    if not st["ok"]:
        raise LLMUnavailable(f"Ollama not reachable at {url}. Install from https://ollama.com and run `ollama pull {model}`.")
    if st["models"] and model not in st["models"] and f"{model}:latest" not in st["models"]:
        raise LLMUnavailable(f"Ollama model '{model}' not pulled. Run: ollama pull {model}  (available: {', '.join(st['models'][:6])})")
    r = requests.post(
        f"{url}/api/chat",
        json={"model": model, "messages": [{"role": "user", "content": prompt}], "stream": False,
              "format": "json", "options": {"temperature": 0.3, "num_ctx": 8192}},
        timeout=cfg.get("timeout_s", 300),
    )
    r.raise_for_status()
    return (r.json().get("message") or {}).get("content", "")


def _openai(prompt: str, cfg: Dict) -> str:
    if not cfg.get("openai_api_key"):
        raise LLMUnavailable("OPENAI_API_KEY not set")
    from openai import OpenAI  # type: ignore

    kwargs = {"api_key": cfg["openai_api_key"], "timeout": cfg.get("timeout_s", 300)}
    if cfg.get("openai_base_url"):
        kwargs["base_url"] = cfg["openai_base_url"]
    client = OpenAI(**kwargs)
    resp = client.chat.completions.create(
        model=cfg["openai_model"],
        temperature=0.4,
        response_format={"type": "json_object"},
        messages=[{"role": "user", "content": prompt}],
    )
    return resp.choices[0].message.content or ""


def _gemini(prompt: str, cfg: Dict) -> str:
    if not cfg.get("gemini_api_key"):
        raise LLMUnavailable("GEMINI_API_KEY not set")
    from google import genai  # type: ignore

    client = genai.Client(api_key=cfg["gemini_api_key"])
    resp = client.models.generate_content(
        model=cfg["gemini_model"], contents=prompt,
        config={"temperature": 0.3, "response_mime_type": "application/json", "max_output_tokens": 8192},
    )
    return resp.text or ""


def complete(prompt: str, provider: Optional[str] = None) -> str:
    cfg = get_settings()["llm"]
    provider = provider or resolve_provider(cfg)
    if provider == "ollama":
        return _ollama(prompt, cfg)
    if provider == "openai":
        return _openai(prompt, cfg)
    if provider == "gemini":
        return _gemini(prompt, cfg)
    raise LLMUnavailable(f"provider '{provider}' has no LLM")
