"""Difficulty classification — decide which tier a prompt needs.

The whole system rests on this being cheap. A router that calls a model to
decide which model to call has spent the money it was trying to save, so the
classifier here is **pure feature extraction over the prompt text**: no
inference, microseconds, no cost.

That is a real constraint, not laziness. Any classifier expensive enough to be
accurate is expensive enough to defeat the purpose — and the escalation path
below is what recovers the accuracy that a cheap classifier gives up.

The features are deliberately legible. When a query is routed to `large` you
can see exactly which signals fired, which matters because the first question
anyone asks about a router is "why did it choose that?"
"""

import re
from dataclasses import dataclass, field
from typing import Dict, List

from src.router.logger import logger
from src.router.models.registry import TIER_ORDER, estimate_tokens

# Signals that a prompt needs real reasoning rather than lookup or rewriting.
HARD_SIGNALS: List[tuple] = [
    (r"\b(why|explain why|reason(ing)?|justify|prove)\b", 2, "explanation"),
    (r"\b(compare|contrast|trade[- ]?offs?|versus|vs\.?)\b", 2, "comparison"),
    (r"\b(design|architect|plan|strategy|approach)\b", 2, "design"),
    (r"\b(debug|diagnose|root cause|troubleshoot)\b", 3, "diagnosis"),
    (r"\b(step[- ]by[- ]step|walk me through|derive)\b", 2, "multi-step"),
    (r"\b(implement|refactor|optimi[sz]e|algorithm)\b", 2, "code"),
    (r"\b(calculate|compute|solve|equation|integral|probability)\b", 2, "maths"),
    (r"\b(implications?|consequences?|risks?|edge cases?)\b", 2, "analysis"),
    (r"\b(ambiguous|unclear|it depends|nuance)\b", 1, "ambiguity"),
    (r"\?.*\?", 1, "multiple questions"),
]

# Signals that a prompt is mechanical.
EASY_SIGNALS: List[tuple] = [
    (r"^\s*(what|who|when|where) (is|are|was|were)\b", -2, "simple lookup"),
    (r"\b(list|name|translate|summari[sz]e|rephrase|rewrite)\b", -2, "mechanical"),
    (r"\b(classify|categori[sz]e|label|tag|extract)\b", -2, "classification"),
    (r"\b(yes or no|true or false)\b", -3, "closed"),
    (r"\b(define|definition of|meaning of)\b", -2, "definition"),
]

COMPILED_HARD = [(re.compile(p, re.IGNORECASE), w, label) for p, w, label in HARD_SIGNALS]
COMPILED_EASY = [(re.compile(p, re.IGNORECASE), w, label) for p, w, label in EASY_SIGNALS]

CODE_BLOCK = re.compile(r"```|\bdef \w+\(|\bclass \w+|SELECT .* FROM ", re.IGNORECASE)


@dataclass
class Difficulty:
    score: float
    tier: str
    signals: List[str] = field(default_factory=list)
    features: Dict[str, float] = field(default_factory=dict)

    def explain(self) -> str:
        return (
            f"score {self.score:.1f} -> {self.tier}"
            + (f" ({', '.join(self.signals)})" if self.signals else " (no signals)")
        )


class DifficultyClassifier:
    def __init__(self, small_max: float = 0.0, medium_max: float = 4.0,
                 long_prompt_tokens: int = 600):
        # Thresholds, not magic numbers: score <= small_max routes to small,
        # <= medium_max to medium, above that to large. Tune them against your
        # own eval set — see evaluate.py --sweep.
        self.small_max = small_max
        self.medium_max = medium_max
        self.long_prompt_tokens = long_prompt_tokens

    def classify(self, prompt: str) -> Difficulty:
        score = 0.0
        signals: List[str] = []

        for pattern, weight, label in COMPILED_HARD:
            if pattern.search(prompt):
                score += weight
                signals.append(f"+{weight} {label}")

        for pattern, weight, label in COMPILED_EASY:
            if pattern.search(prompt):
                score += weight
                signals.append(f"{weight} {label}")

        tokens = estimate_tokens(prompt)
        if tokens > self.long_prompt_tokens:
            # Long prompts are not necessarily hard, but they are expensive to
            # get wrong: a retry costs the whole input again.
            score += 2
            signals.append(f"+2 long prompt ({tokens} tok)")

        if CODE_BLOCK.search(prompt):
            score += 2
            signals.append("+2 contains code")

        # Very short prompts are almost always lookups.
        if tokens < 12 and score <= 0:
            score -= 1
            signals.append("-1 very short")

        tier = (
            "small" if score <= self.small_max
            else "medium" if score <= self.medium_max
            else "large"
        )

        return Difficulty(
            score=score, tier=tier, signals=signals,
            features={"tokens": tokens, "hard_hits": sum(1 for s in signals if s.startswith("+"))},
        )


def escalate(tier: str, steps: int = 1) -> str:
    """Move up the tier ladder, stopping at the top.

    Escalation is how a cheap classifier stays viable: it is allowed to be
    wrong in the cheap direction, because a low-confidence answer is retried on
    a stronger model. Being wrong in the expensive direction just costs money,
    which is why the thresholds lean toward routing down.
    """
    index = TIER_ORDER.index(tier)
    return TIER_ORDER[min(index + steps, len(TIER_ORDER) - 1)]
