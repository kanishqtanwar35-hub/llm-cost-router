"""Router tests. No models, no network, no embedding downloads.

The classifier is pure text features, the ledger is arithmetic, and the cache
takes an injected embedder — so all three are testable in milliseconds. That is
a design property, not a happy accident: a router you cannot test cheaply is a
router nobody tunes.
"""

import numpy as np
import pytest

from src.router.models.registry import REGISTRY, Completion, ModelSpec, estimate_tokens
from src.router.routing.cache import NoCache, SemanticCache
from src.router.routing.classifier import DifficultyClassifier, escalate
from src.router.routing.pipeline import CostRouter, Ledger, RouteResult, looks_low_confidence


# ---------------------------------------------------------------- classifier

@pytest.fixture
def clf():
    return DifficultyClassifier()


EASY = [
    "What is the capital of France?",
    "Define latency",
    "List the days of the week",
    "Translate 'hello' to Spanish",
    "Is the sky blue? Yes or no",
    "Classify this ticket: billing",
]

HARD = [
    "Explain why our p99 latency degrades under sustained load and how to diagnose it",
    "Compare the trade-offs between event sourcing and CRUD for an audit-heavy system",
    "Design a multi-region failover strategy and walk me through the failure modes",
    "Debug this: the retry loop makes duplicate charges. What is the root cause?",
    "Derive the probability step by step and justify each assumption",
]


@pytest.mark.parametrize("prompt", EASY)
def test_easy_prompts_route_cheap(clf, prompt):
    assert clf.classify(prompt).tier == "small"


@pytest.mark.parametrize("prompt", HARD)
def test_hard_prompts_route_expensive(clf, prompt):
    assert clf.classify(prompt).tier in ("medium", "large")


def test_classification_is_explainable(clf):
    """The first question anyone asks a router is 'why did it pick that?'"""
    d = clf.classify("Explain why the trade-offs matter")
    assert d.signals
    assert "->" in d.explain()


def test_long_prompts_score_higher(clf):
    short = clf.classify("Summarise this")
    long = clf.classify("Summarise this. " + "context " * 700)
    assert long.score > short.score


def test_code_raises_the_score(clf):
    plain = clf.classify("What does this do")
    with_code = clf.classify("What does this do:\n```\ndef f(x): return x\n```")
    assert with_code.score > plain.score


def test_thresholds_are_configurable():
    """Nothing about 0.0 and 4.0 is magic — they are tuned against an eval set."""
    strict = DifficultyClassifier(small_max=-99, medium_max=-98)
    assert strict.classify("What is 2+2?").tier == "large"


def test_escalation_walks_up_and_stops():
    assert escalate("small") == "medium"
    assert escalate("medium") == "large"
    assert escalate("large") == "large"      # no tier above the top


# ---------------------------------------------------------------- confidence

@pytest.mark.parametrize("text", [
    "I don't know.", "I'm not sure about that.", "It depends.",
    "Unable to determine from the information given.", "",
])
def test_non_answers_detected(text):
    assert looks_low_confidence(text)


@pytest.mark.parametrize("text", [
    "The capital of France is Paris.",
    "Backups are retained for 35 days.",
])
def test_real_answers_not_flagged(text):
    assert not looks_low_confidence(text)


# ---------------------------------------------------------------- cost model

def test_cost_scales_with_tokens():
    spec = REGISTRY["small"]
    assert spec.cost(2_000_000, 0) == pytest.approx(spec.input_per_mtok * 2)


def test_tiers_are_ordered_by_price():
    assert (REGISTRY["small"].output_per_mtok
            < REGISTRY["medium"].output_per_mtok
            < REGISTRY["large"].output_per_mtok)


def test_token_estimate_is_roughly_four_chars():
    assert estimate_tokens("x" * 400) == 100
    assert estimate_tokens("") == 1      # never zero, so cost is never free


# ---------------------------------------------------------------- cache

class FakeEmbedder:
    """Deterministic 8-dim embeddings from word overlap — enough to test the
    cache's logic without downloading a model."""

    VOCAB = ["password", "reset", "refund", "order", "delete", "account",
             "backup", "policy"]

    def encode_one(self, text: str) -> np.ndarray:
        lowered = text.lower()
        vec = np.array([1.0 if w in lowered else 0.0 for w in self.VOCAB],
                       dtype=np.float32)
        norm = np.linalg.norm(vec)
        return vec / norm if norm else vec


@pytest.fixture
def cache():
    return SemanticCache(FakeEmbedder(), threshold=0.9)


def test_exact_repeat_hits(cache):
    cache.store("how do I reset my password", "Use the reset link.", "small")
    hit = cache.lookup("how do I reset my password", "small")
    assert hit and hit[0].answer == "Use the reset link."


def test_paraphrase_hits(cache):
    """The reason a semantic cache exists at all — these share no exact key."""
    cache.store("how do I reset my password", "Use the reset link.", "small")
    assert cache.lookup("password reset steps", "small")


def test_unrelated_question_misses(cache):
    cache.store("how do I reset my password", "Use the reset link.", "small")
    assert cache.lookup("what is the refund policy", "small") is None


def test_tiers_are_namespaced(cache):
    """Serving a cheap-tier answer to an expensive-tier request silently undoes
    the routing decision and corrupts the quality measurement."""
    cache.store("how do I reset my password", "cheap answer", "small")
    assert cache.lookup("how do I reset my password", "large") is None


def test_tenants_are_isolated(cache):
    cache.store("how do I reset my password", "acme answer", "small", tenant="acme")
    assert cache.lookup("how do I reset my password", "small", tenant="other") is None


def test_empty_answers_are_never_cached(cache):
    cache.store("how do I reset my password", "", "small")
    assert cache.size() == 0


def test_stats_track_hits_and_misses(cache):
    cache.store("how do I reset my password", "a", "small")
    cache.lookup("how do I reset my password", "small")
    cache.lookup("what is the refund policy", "small")
    assert cache.stats.hits == 1
    assert cache.stats.misses == 1
    assert cache.stats.hit_rate == pytest.approx(0.5)


def test_high_threshold_is_the_default_for_a_reason():
    """A false hit is a wrong answer delivered fast; a miss is one model call.
    Those costs are not symmetric."""
    assert SemanticCache(FakeEmbedder()).threshold >= 0.9


# ---------------------------------------------------------------- pipeline

class ScriptedBackend:
    def __init__(self, by_tier=None, default="An answer."):
        self.by_tier = by_tier or {}
        self.default = default
        self.calls = []

    def __call__(self, spec: ModelSpec, prompt: str, **kwargs) -> Completion:
        self.calls.append(spec.tier)
        text = self.by_tier.get(spec.tier, self.default)
        in_tok, out_tok = estimate_tokens(prompt), estimate_tokens(text)
        return Completion(
            text=text, model=spec.api_name, tier=spec.tier,
            input_tokens=in_tok, output_tokens=out_tok,
            cost_usd=spec.cost(in_tok, out_tok), latency_ms=10,
        )


def test_easy_question_uses_the_cheap_tier():
    backend = ScriptedBackend()
    router = CostRouter(backend, NoCache())
    result = router.ask("What is the capital of France?")
    assert result.tier == "small"
    assert backend.calls == ["small"]


def test_hard_question_uses_an_expensive_tier():
    backend = ScriptedBackend()
    router = CostRouter(backend, NoCache())
    result = router.ask("Explain why the trade-offs matter and diagnose the root cause")
    assert result.tier == "large"


def test_saving_is_measured_against_the_baseline():
    """Without the counterfactual there is no saving to report, only a bill."""
    router = CostRouter(ScriptedBackend(), NoCache(), baseline_tier="large")
    result = router.ask("What is the capital of France?")
    assert result.baseline_cost_usd > result.cost_usd
    assert result.saved_usd > 0


def test_low_confidence_answer_escalates_once():
    backend = ScriptedBackend(by_tier={"small": "I don't know.", "medium": "Paris."})
    router = CostRouter(backend, NoCache())
    result = router.ask("What is the capital of France?")

    assert result.escalated
    assert backend.calls == ["small", "medium"]
    assert result.answer == "Paris."


def test_escalation_pays_for_both_calls():
    """Hiding the first call would make the router look better than it is."""
    backend = ScriptedBackend(by_tier={"small": "I don't know.", "medium": "Paris."})
    router = CostRouter(backend, NoCache())
    escalated = router.ask("What is the capital of France?")

    direct = CostRouter(ScriptedBackend(), NoCache(), force_tier="medium").ask(
        "What is the capital of France?"
    )
    assert escalated.cost_usd > direct.cost_usd


def test_escalation_can_be_disabled():
    backend = ScriptedBackend(by_tier={"small": "I don't know."})
    router = CostRouter(backend, NoCache(), allow_escalation=False)
    result = router.ask("What is the capital of France?")
    assert not result.escalated
    assert backend.calls == ["small"]


def test_cache_hit_costs_nothing_and_skips_the_backend():
    backend = ScriptedBackend()
    router = CostRouter(backend, SemanticCache(FakeEmbedder(), threshold=0.9))

    router.ask("how do I reset my password")
    second = router.ask("how do I reset my password")

    assert second.cached
    assert second.cost_usd == 0.0
    assert len(backend.calls) == 1          # only the first call reached a model


def test_errors_are_not_cached():
    class Failing:
        def __call__(self, spec, prompt, **kwargs):
            return Completion(text="", model="x", tier=spec.tier,
                              input_tokens=1, output_tokens=0, cost_usd=0.0,
                              latency_ms=1, error="boom")

    cache = SemanticCache(FakeEmbedder())
    CostRouter(Failing(), cache, allow_escalation=False).ask("what is the backup policy")
    assert cache.size() == 0


def test_trace_records_each_stage():
    router = CostRouter(ScriptedBackend(), NoCache())
    result = router.ask("What is the capital of France?")
    stages = [s.stage for s in result.trace]
    assert "classify" in stages and "cache" in stages and "call" in stages


# ---------------------------------------------------------------- ledger

def test_ledger_accumulates():
    router = CostRouter(ScriptedBackend(), NoCache())
    for q in EASY:
        router.ask(q)

    ledger = router.ledger
    assert ledger.calls == len(EASY)
    assert ledger.saved_pct > 0
    assert ledger.by_tier.get("small") == len(EASY)


def test_ledger_reports_zero_saving_when_forced_to_baseline():
    """Routing everything to the baseline must show no saving — a router that
    claims a saving while doing nothing is the failure mode to guard against."""
    router = CostRouter(ScriptedBackend(), NoCache(),
                        baseline_tier="large", force_tier="large")
    router.ask("What is the capital of France?")
    assert router.ledger.saved_pct == pytest.approx(0.0)


def test_ledger_counts_cache_hits_and_escalations():
    backend = ScriptedBackend(by_tier={"small": "I don't know.", "medium": "Paris."})
    router = CostRouter(backend, SemanticCache(FakeEmbedder(), threshold=0.9))
    router.ask("what is the backup policy")
    router.ask("what is the backup policy")
    assert router.ledger.cache_hits == 1
    assert router.ledger.escalations >= 1


def test_escalated_answers_are_cached_under_the_lookup_tier():
    """Regression: escalated answers were stored under the ESCALATED tier but
    looked up under the INITIAL tier, so they were never found — every
    escalated question re-escalated forever and paid double every time. The
    cache failed exactly the queries that cost the most, silently."""
    backend = ScriptedBackend(by_tier={"small": "I don't know.", "medium": "Paris."})
    router = CostRouter(backend, SemanticCache(FakeEmbedder(), threshold=0.9))

    first = router.ask("what is the backup policy")
    assert first.escalated
    calls_after_first = len(backend.calls)

    second = router.ask("what is the backup policy")
    assert second.cached
    assert second.cost_usd == 0.0
    assert len(backend.calls) == calls_after_first    # no model call at all
    assert router.ledger.cache_hits == 1
    assert router.ledger.escalations == 1             # not 2


def test_cached_escalated_answer_records_who_produced_it():
    backend = ScriptedBackend(by_tier={"small": "I don't know.", "medium": "Paris."})
    cache = SemanticCache(FakeEmbedder(), threshold=0.9)
    CostRouter(backend, cache).ask("what is the backup policy")

    entry = next(iter(cache.entries.values()))[0]
    assert entry.metadata["served_by"] == "medium"
    assert entry.metadata["escalated"] is True
