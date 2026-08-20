"""The router: classify → cache → call → maybe escalate → record.

    ask ─► classify ─► cache lookup ─┬─hit───────────────────────► return
                                     │
                                     └─miss─► call tier ─► confident?
                                                              │
                                              ┌──yes──────────┴──no──┐
                                              │                      │
                                          store + return      escalate one tier
                                                                     │
                                                              (once) ─┘

Escalation is what makes a cheap classifier viable. The classifier is allowed
to be wrong in the *cheap* direction because a low-confidence answer gets
retried on a stronger model; being wrong in the expensive direction only wastes
money. That asymmetry is why the thresholds lean toward routing down.

The ledger records every call — tier, tokens, cost, latency, cache hit — so the
saving is a measured number rather than a claim.
"""

import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from src.router.logger import logger
from src.router.models.registry import REGISTRY, Completion, ModelSpec
from src.router.routing.classifier import DifficultyClassifier, escalate

# Phrases that indicate the model did not actually answer. Cheap to check and
# it is the only confidence signal available without a second model call.
LOW_CONFIDENCE = (
    "i don't know", "i do not know", "i'm not sure", "i am not sure",
    "cannot determine", "unable to determine", "insufficient information",
    "it depends", "as an ai", "i cannot answer",
)


@dataclass
class Step:
    stage: str
    detail: str
    data: Dict = field(default_factory=dict)


@dataclass
class RouteResult:
    question: str
    answer: str = ""
    tier: str = ""
    initial_tier: str = ""
    escalated: bool = False
    cached: bool = False
    cache_similarity: float = 0.0
    cost_usd: float = 0.0
    baseline_cost_usd: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    latency_ms: int = 0
    difficulty_score: float = 0.0
    signals: List[str] = field(default_factory=list)
    trace: List[Step] = field(default_factory=list)
    error: str = ""

    @property
    def saved_usd(self) -> float:
        return max(0.0, self.baseline_cost_usd - self.cost_usd)

    def as_dict(self) -> Dict:
        return {
            "question": self.question, "answer": self.answer,
            "tier": self.tier, "initial_tier": self.initial_tier,
            "escalated": self.escalated, "cached": self.cached,
            "cache_similarity": round(self.cache_similarity, 4),
            "cost_usd": round(self.cost_usd, 8),
            "baseline_cost_usd": round(self.baseline_cost_usd, 8),
            "saved_usd": round(self.saved_usd, 8),
            "input_tokens": self.input_tokens, "output_tokens": self.output_tokens,
            "latency_ms": self.latency_ms,
            "difficulty_score": self.difficulty_score, "signals": self.signals,
            "trace": [{"stage": s.stage, "detail": s.detail, "data": s.data}
                      for s in self.trace],
            "error": self.error,
        }


def looks_low_confidence(text: str) -> bool:
    lowered = (text or "").lower()
    if not lowered.strip():
        return True
    return any(phrase in lowered for phrase in LOW_CONFIDENCE)


@dataclass
class Ledger:
    """Running cost accounting. The whole point of the project is this object
    containing a real number at the end of a run."""

    calls: int = 0
    cache_hits: int = 0
    escalations: int = 0
    cost_usd: float = 0.0
    baseline_cost_usd: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    latency_ms: int = 0
    by_tier: Dict[str, int] = field(default_factory=dict)

    def record(self, result: RouteResult) -> None:
        self.calls += 1
        self.cost_usd += result.cost_usd
        self.baseline_cost_usd += result.baseline_cost_usd
        self.input_tokens += result.input_tokens
        self.output_tokens += result.output_tokens
        self.latency_ms += result.latency_ms
        if result.cached:
            self.cache_hits += 1
        if result.escalated:
            self.escalations += 1
        if result.tier:
            self.by_tier[result.tier] = self.by_tier.get(result.tier, 0) + 1

    @property
    def saved_usd(self) -> float:
        return max(0.0, self.baseline_cost_usd - self.cost_usd)

    @property
    def saved_pct(self) -> float:
        if self.baseline_cost_usd <= 0:
            return 0.0
        return self.saved_usd / self.baseline_cost_usd

    def as_dict(self) -> Dict:
        return {
            "calls": self.calls, "cache_hits": self.cache_hits,
            "escalations": self.escalations,
            "cost_usd": round(self.cost_usd, 6),
            "baseline_cost_usd": round(self.baseline_cost_usd, 6),
            "saved_usd": round(self.saved_usd, 6),
            "saved_pct": round(self.saved_pct, 4),
            "input_tokens": self.input_tokens, "output_tokens": self.output_tokens,
            "mean_latency_ms": int(self.latency_ms / self.calls) if self.calls else 0,
            "by_tier": self.by_tier,
        }


class CostRouter:
    def __init__(self, backend, cache, classifier: Optional[DifficultyClassifier] = None,
                 baseline_tier: str = "large", allow_escalation: bool = True,
                 force_tier: Optional[str] = None):
        self.backend = backend
        self.cache = cache
        self.classifier = classifier or DifficultyClassifier()
        # Every request is priced against what it *would* have cost on the
        # baseline tier. Without that counterfactual there is no saving to
        # report, only a bill.
        self.baseline_tier = baseline_tier
        self.allow_escalation = allow_escalation
        self.force_tier = force_tier
        self.ledger = Ledger()

    def _baseline_cost(self, prompt: str, completion: Completion) -> float:
        spec = REGISTRY[self.baseline_tier]
        return spec.cost(completion.input_tokens, completion.output_tokens)

    def ask(self, question: str, tenant: Optional[str] = None) -> RouteResult:
        start = time.perf_counter()
        out = RouteResult(question=question)

        # -- classify
        if self.force_tier:
            tier = self.force_tier
            out.trace.append(Step("classify", f"forced to {tier}"))
        else:
            difficulty = self.classifier.classify(question)
            tier = difficulty.tier
            out.difficulty_score = difficulty.score
            out.signals = difficulty.signals
            out.trace.append(Step("classify", difficulty.explain(),
                                  {"score": difficulty.score}))

        out.initial_tier = tier

        # -- cache
        hit = self.cache.lookup(question, tier, tenant)
        if hit:
            entry, similarity = hit
            out.answer = entry.answer
            out.tier = tier
            out.cached = True
            out.cache_similarity = similarity
            out.cost_usd = 0.0
            # A cache hit's saving is the full baseline cost, estimated from the
            # stored answer since no call was made.
            spec = REGISTRY[self.baseline_tier]
            from src.router.models.registry import estimate_tokens
            out.input_tokens = estimate_tokens(question)
            out.output_tokens = estimate_tokens(entry.answer)
            out.baseline_cost_usd = spec.cost(out.input_tokens, out.output_tokens)
            out.latency_ms = int((time.perf_counter() - start) * 1000)
            out.trace.append(Step("cache", f"HIT at similarity {similarity:.3f}"))
            self.ledger.record(out)
            return out

        out.trace.append(Step("cache", "miss"))

        # -- call
        completion = self.backend(REGISTRY[tier], question)
        out.trace.append(Step(
            "call", f"{tier} -> {completion.output_tokens} tok, "
                    f"${completion.cost_usd:.6f}, {completion.latency_ms}ms",
        ))

        # -- escalate once if the answer looks like a non-answer
        if (self.allow_escalation and not completion.error
                and looks_low_confidence(completion.text)):
            higher = escalate(tier)
            if higher != tier:
                out.escalated = True
                out.trace.append(Step(
                    "escalate", f"{tier} answer looked low-confidence -> {higher}",
                ))
                retry = self.backend(REGISTRY[higher], question)
                # The escalated request pays for BOTH calls. Hiding the first
                # one would make the router look better than it is.
                completion = Completion(
                    text=retry.text, model=retry.model, tier=higher,
                    input_tokens=completion.input_tokens + retry.input_tokens,
                    output_tokens=completion.output_tokens + retry.output_tokens,
                    cost_usd=completion.cost_usd + retry.cost_usd,
                    latency_ms=completion.latency_ms + retry.latency_ms,
                )
                tier = higher

        out.answer = completion.text
        out.tier = tier
        out.cost_usd = completion.cost_usd
        out.input_tokens = completion.input_tokens
        out.output_tokens = completion.output_tokens
        out.error = completion.error
        out.baseline_cost_usd = self._baseline_cost(question, completion)
        out.latency_ms = int((time.perf_counter() - start) * 1000)

        if completion.text and not completion.error:
            # Stored under the tier the NEXT request will look up — the
            # classifier is deterministic, so an identical question classifies
            # to `initial_tier` again. Storing under the escalated tier instead
            # meant escalated answers were never found, so every escalated
            # question re-escalated forever and paid double every time. The
            # cache failed exactly the queries that cost the most, and it did so
            # silently: the hit rate simply looked lower than it should.
            #
            # This does not weaken the tier namespace. The invariant that
            # matters is "never serve an answer from a WEAKER tier than the one
            # requested", and an escalated answer is stronger, not weaker. The
            # tier that actually produced it is kept in metadata so the ledger
            # and any audit can still tell.
            self.cache.store(
                question, completion.text, out.initial_tier, tenant,
                metadata={"served_by": tier, "escalated": out.escalated},
            )

        self.ledger.record(out)
        return out
