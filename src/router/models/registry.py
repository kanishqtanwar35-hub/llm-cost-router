"""Model tiers, their costs, and the adapters that call them.

The registry is the thing that makes routing decidable. You cannot choose the
cheapest model that will do the job without knowing what each one costs, and
"cheap" has three components that trade against each other:

  - **price** per million tokens
  - **latency** to first and last token
  - **quality** on your task, which is the one nobody measures

Prices here are per-million-token figures for the free tier's paid equivalents.
They are *illustrative and will be out of date* — the point of the ledger is
that you can change one number and immediately see what it does to the routed
cost, not that these particular numbers are authoritative.
"""

import os
import time
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional

import requests

from src.router.logger import logger

ENDPOINT = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"


@dataclass(frozen=True)
class ModelSpec:
    name: str
    tier: str                      # small | medium | large
    api_name: str
    input_per_mtok: float          # USD
    output_per_mtok: float
    typical_latency_ms: int
    description: str

    def cost(self, input_tokens: int, output_tokens: int) -> float:
        return (
            input_tokens / 1_000_000 * self.input_per_mtok
            + output_tokens / 1_000_000 * self.output_per_mtok
        )


# Tiers, cheapest first. `api_name` values were verified callable against the
# live API — note that ListModels advertises models that generateContent then
# rejects with a 404, so a name being listed is not evidence it works.
REGISTRY: Dict[str, ModelSpec] = {
    "small": ModelSpec(
        name="small", tier="small",
        api_name=os.getenv("MODEL_SMALL", "gemini-flash-lite-latest"),
        input_per_mtok=0.075, output_per_mtok=0.30,
        typical_latency_ms=600,
        description="Fast and cheap. Fine for extraction, classification, "
                    "short factual answers and rewriting.",
    ),
    "medium": ModelSpec(
        name="medium", tier="medium",
        api_name=os.getenv("MODEL_MEDIUM", "gemini-flash-latest"),
        input_per_mtok=0.30, output_per_mtok=1.20,
        typical_latency_ms=1200,
        description="The default. Handles most reasoning and multi-step "
                    "instructions.",
    ),
    "large": ModelSpec(
        name="large", tier="large",
        api_name=os.getenv("MODEL_LARGE", "gemini-3.5-flash"),
        input_per_mtok=1.25, output_per_mtok=5.00,
        typical_latency_ms=2600,
        description="Hard reasoning, long context, code, maths, ambiguity.",
    ),
}

TIER_ORDER: List[str] = ["small", "medium", "large"]


def estimate_tokens(text: str) -> int:
    """Rough token count without a tokenizer dependency.

    ~4 characters per token holds well enough for English to make cost
    accounting useful. It is an estimate and the ledger says so — a real
    deployment reads the usage figures the provider returns, which this does
    too when they are present.
    """
    return max(1, len(text) // 4)


def _read_api_key() -> str:
    return os.environ.get("GEMINI_API_KEY", "").strip().lstrip("﻿").strip()


@dataclass
class Completion:
    text: str
    model: str
    tier: str
    input_tokens: int
    output_tokens: int
    cost_usd: float
    latency_ms: int
    cached: bool = False
    error: str = ""


class GeminiBackend:
    """Real calls. Costs come from the registry; token counts prefer the
    provider's own numbers over the estimate when they are returned."""

    name = "gemini"

    def __call__(self, spec: ModelSpec, prompt: str,
                 max_tokens: int = 512, retries: int = 3) -> Completion:
        api_key = _read_api_key()
        if not api_key:
            raise RuntimeError("GEMINI_API_KEY is not set")

        # Key in a header, never the query string: a `?key=...` URL ends up in
        # exception messages and from there into logs.
        headers = {"x-goog-api-key": api_key, "Content-Type": "application/json"}
        payload = {
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": {"temperature": 0.0, "maxOutputTokens": max_tokens},
        }
        url = ENDPOINT.format(model=spec.api_name)

        start = time.perf_counter()
        last_error = None

        for attempt in range(retries):
            try:
                r = requests.post(url, headers=headers, json=payload, timeout=60)
                if r.status_code in (429, 500, 502, 503):
                    last_error = RuntimeError(f"{r.status_code} from the API")
                    time.sleep(2 ** (attempt + 2))
                    continue
                r.raise_for_status()
                body = r.json()

                candidates = body.get("candidates") or []
                text = (
                    candidates[0]["content"]["parts"][0]["text"]
                    if candidates else ""
                )

                usage = body.get("usageMetadata") or {}
                in_tok = int(usage.get("promptTokenCount") or estimate_tokens(prompt))
                out_tok = int(usage.get("candidatesTokenCount") or estimate_tokens(text))

                return Completion(
                    text=text, model=spec.api_name, tier=spec.tier,
                    input_tokens=in_tok, output_tokens=out_tok,
                    cost_usd=spec.cost(in_tok, out_tok),
                    latency_ms=int((time.perf_counter() - start) * 1000),
                )
            except Exception as e:
                last_error = e
                time.sleep(2 ** attempt)

        return Completion(
            text="", model=spec.api_name, tier=spec.tier,
            input_tokens=estimate_tokens(prompt), output_tokens=0,
            cost_usd=0.0, latency_ms=int((time.perf_counter() - start) * 1000),
            error=f"failed after {retries} attempts: {last_error}",
        )


class SimulatedBackend:
    """Deterministic stand-in so the router, cache, ledger and evaluation are
    fully runnable with no API key and no spend.

    It is not pretending to be a language model. It answers from a fixture and
    models the one property the router actually depends on: **larger tiers
    answer harder questions correctly, smaller tiers do not.** That is enough
    to exercise every routing decision and to make the cost arithmetic real,
    and the report states plainly when it was used.
    """

    name = "simulated"

    def __init__(self, answers: Dict[str, Dict[str, str]], jitter: bool = False):
        # answers: {question: {tier: answer}}
        self.answers = answers
        self.jitter = jitter
        self.calls: List[str] = []

    def __call__(self, spec: ModelSpec, prompt: str,
                 max_tokens: int = 512, retries: int = 3) -> Completion:
        self.calls.append(spec.tier)
        start = time.perf_counter()

        by_tier = self.answers.get(prompt.strip(), {})
        text = by_tier.get(spec.tier, by_tier.get("default", ""))

        in_tok = estimate_tokens(prompt)
        out_tok = estimate_tokens(text)

        # Simulated latency so the report's latency column is not all zeros.
        time.sleep(spec.typical_latency_ms / 100_000)

        return Completion(
            text=text, model=f"simulated-{spec.tier}", tier=spec.tier,
            input_tokens=in_tok, output_tokens=out_tok,
            cost_usd=spec.cost(in_tok, out_tok),
            latency_ms=max(1, int((time.perf_counter() - start) * 1000)),
        )


def get_backend(answers: Optional[Dict] = None) -> Callable:
    """Real backend when a key is present, simulated otherwise."""
    if _read_api_key():
        logger.info("backend: gemini (live calls, real spend on a paid tier)")
        return GeminiBackend()
    logger.info("backend: simulated (no GEMINI_API_KEY)")
    return SimulatedBackend(answers or {})
