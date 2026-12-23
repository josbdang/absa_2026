"""Design points that exist because of this project's rules, not convenience:
"""
from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any

BASE_URL = "http://localhost:11434"

DEFAULT_NUM_CTX = 32768


_CHARS_PER_TOKEN_FLOOR = 3.0
_MAX_PROMPT_FILL = 0.90


def _estimate_tokens(chars: int) -> int:
    """Conservative UPPER bound on the tokens `chars` characters will become."""
    return int(chars / _CHARS_PER_TOKEN_FLOOR)


@dataclass
class Reply:
    text: str
    model: str
    digest: str
    seconds: float
    eval_count: int = 0
    tokens_per_second: float = 0.0
    error: str | None = None
    raw: dict[str, Any] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return self.error is None


def _post(path: str, payload: dict, timeout: int = 900) -> dict:
    req = urllib.request.Request(
        f"{BASE_URL}{path}",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def list_models() -> list[dict]:
    with urllib.request.urlopen(f"{BASE_URL}/api/tags", timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8")).get("models", [])


def model_digest(model: str) -> str:
    """The immutable identifier for these weights. Goes into every result file."""
    for m in list_models():
        if m.get("name") == model:
            return str(m.get("digest", ""))[:16]
    return ""


def model_info(model: str) -> dict[str, Any]:
    try:
        info = _post("/api/show", {"model": model}, timeout=60)
        mi = info.get("model_info", {})
        ctx = next((v for k, v in mi.items() if "context_length" in k), None)
        par = next((v for k, v in mi.items() if "parameter_count" in k), None)
        return {
            "family": info.get("details", {}).get("family"),
            "quantization": info.get("details", {}).get("quantization_level"),
            "context_length": ctx,
            "parameter_count": par,
            "digest": model_digest(model),
        }
    except Exception as exc:
        return {"error": str(exc)}


def generate(model: str, prompt: str, *, system: str | None = None,
             temperature: float = 0.0, seed: int = 42, num_predict: int = 512,
             keep_alive: str | int = 0, timeout: int = 900,
             stop: list[str] | None = None, think: bool = False,
             num_ctx: int = DEFAULT_NUM_CTX) -> Reply:
    """
    One deterministic completion. `keep_alive=0` frees the VRAM immediately.

        default:      response=''            thinking='Okay, the user wants the'
        think=False:  response='Positive'
    """
    options: dict[str, Any] = {"temperature": temperature, "seed": seed,
                               "num_predict": num_predict, "num_ctx": num_ctx}
    if stop:
        options["stop"] = stop
    payload: dict[str, Any] = {
        "model": model, "prompt": prompt, "stream": False,
        "options": options, "keep_alive": keep_alive, "think": think,
    }
    if system:
        payload["system"] = system

    sent_chars = len(prompt) + (len(system) if system else 0)
    est_tokens = _estimate_tokens(sent_chars)
    budget = int(num_ctx * _MAX_PROMPT_FILL)
    if est_tokens > budget:
        return Reply(
            "", model, "", 0.0,
            error=(f"PROMPT TOO LARGE, NOT SENT: {sent_chars:,} chars is at least "
                   f"{est_tokens:,} tokens, over the {budget:,}-token budget for "
                   f"num_ctx={num_ctx:,}. Ollama would SILENTLY truncate this from the "
                   f"HEAD and return a plausible answer to a prompt whose start it "
                   f"never saw. Chunk the input, drop context files, or raise num_ctx."),
        )

    t0 = time.time()
    try:
        r = _post("/api/generate", payload, timeout=timeout)
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        return Reply("", model, model_digest(model), time.time() - t0, error=str(exc))

    secs = time.time() - t0
    ec = int(r.get("eval_count", 0) or 0)
    ed = int(r.get("eval_duration", 0) or 0)
    pec = int(r.get("prompt_eval_count", 0) or 0)
    done_reason = r.get("done_reason")
    text = (r.get("response") or "").strip()
    thinking = (r.get("thinking") or "").strip()
    err = None
    if not text and thinking:
        err = ("empty `response` -- the model routed output to `thinking`. "
               "Pass think=False, or raise num_predict above the reasoning budget.")

    if err is None and pec > 0 and pec < _estimate_tokens(sent_chars) * 0.5:
        err = (f"PROMPT TRUNCATED BY THE SERVER: sent {sent_chars:,} chars "
               f"(>= {_estimate_tokens(sent_chars):,} tokens) but the model processed "
               f"only {pec:,} against num_ctx={num_ctx:,}. Ollama drops the HEAD and "
               f"keeps the tail, so the START of this prompt was never seen. "
               f"Chunk the input -- do not use this reply.")
    if err is None and done_reason == "length":
        err = (f"GENERATION HIT THE TOKEN CAP (done_reason='length', "
               f"num_predict={num_predict}). The reply is cut off mid-output and is "
               f"incomplete -- raise num_predict rather than using a partial result.")

    return Reply(
        text=text,
        model=model, digest=model_digest(model), seconds=round(secs, 2),
        eval_count=ec,
        tokens_per_second=round(ec / (ed / 1e9), 1) if ed else 0.0,
        error=err,
        raw={k: r.get(k) for k in ("total_duration", "load_duration", "prompt_eval_count")}
            | {"done_reason": done_reason, "num_ctx": num_ctx, "sent_chars": sent_chars}
            | ({"thinking_excerpt": thinking[:200]} if thinking else {}),
    )


def server_version() -> str:
    try:
        with urllib.request.urlopen(f"{BASE_URL}/api/version", timeout=15) as resp:
            return str(json.loads(resp.read().decode("utf-8")).get("version", ""))
    except Exception:
        return "unknown"


def resident() -> list[dict[str, Any]]:
    """What is loaded right now, and on WHICH PROCESSOR -- from the server, not a guess.
    """
    try:
        with urllib.request.urlopen(f"{BASE_URL}/api/ps", timeout=15) as resp:
            return json.loads(resp.read().decode("utf-8")).get("models", [])
    except Exception:
        return []


def processor_of(model: str | None = None) -> str:
    """'GPU' / 'CPU' / 'GPU+CPU' / 'no model resident' / 'ollama unreachable'."""
    try:
        with urllib.request.urlopen(f"{BASE_URL}/api/ps", timeout=15) as resp:
            models = json.loads(resp.read().decode("utf-8")).get("models", [])
    except Exception:
        return "ollama unreachable"
    if model:
        models = [m for m in models if m.get("name") == model]
    if not models:
        return "no model resident"
    out = []
    for m in models:
        total = m.get("size", 0)
        vram = m.get("size_vram", 0)
        if total and vram >= total * 0.99:
            out.append(f"{m.get('name')}: GPU")
        elif vram == 0:
            out.append(f"{m.get('name')}: CPU")
        else:
            out.append(f"{m.get('name')}: GPU+CPU ({100 * vram / total:.0f}% VRAM)")
    return "; ".join(out)


def unload(model: str) -> None:
    """Drop the model from VRAM now rather than waiting for keep-alive."""
    try:
        _post("/api/generate", {"model": model, "prompt": "", "keep_alive": 0}, timeout=60)
    except Exception:
        pass
