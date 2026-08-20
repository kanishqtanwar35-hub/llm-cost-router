"""Does the router actually save money without losing quality?

    python evaluate.py                    # simulated backend, no key needed
    python evaluate.py --backend gemini   # real calls (costs money on a paid tier)
    python evaluate.py --sweep            # threshold sweep

Three arms, same golden set, same order:

  **baseline**  everything to the large tier — what you pay today
  **routed**    the classifier picks a tier, with escalation
  **cheapest**  everything to the small tier — the naive "just use flash" plan

The third arm exists to make the comparison honest. Routing looks impressive
next to the baseline and unimpressive next to "always cheap" — until you look
at the quality column, which is exactly the point. Anyone can cut cost by 94%
by always using the smallest model; the question is what it costs in answers.

The headline number this produces is a sentence with two figures in it:
*"N% cheaper for M percentage points of quality."* Either figure alone is
marketing.
"""

import argparse
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

from src.router.logger import logger
from src.router.models.registry import REGISTRY, TIER_ORDER, get_backend
from src.router.routing.cache import NoCache, SemanticCache
from src.router.routing.classifier import DifficultyClassifier
from src.router.routing.pipeline import CostRouter
from src.router.utils import load_jsonl, read_yaml, save_json


def build_simulated_answers(cases: List[Dict]) -> Dict[str, Dict[str, str]]:
    """Fixture for the offline backend.

    Models the one property routing depends on: **a tier answers correctly only
    if it is at least as strong as the question requires.** Weaker tiers return
    a non-answer, which is also what triggers escalation — so the simulation
    exercises the real control flow rather than short-circuiting it.
    """
    answers: Dict[str, Dict[str, str]] = {}
    for case in cases:
        required = TIER_ORDER.index(case["min_tier"])
        per_tier = {}
        for i, tier in enumerate(TIER_ORDER):
            per_tier[tier] = (
                f"{case['answer']} — a complete answer."
                if i >= required else "I don't know."
            )
        answers[case["question"]] = per_tier
    return answers


def correct(answer: str, expected: str) -> bool:
    return expected.lower() in (answer or "").lower()


def run_arm(label: str, cases: List[Dict], backend, cache, classifier,
            baseline_tier: str, force_tier: Optional[str] = None,
            allow_escalation: bool = True, replay: int = 1) -> Dict:
    router = CostRouter(
        backend, cache, classifier,
        baseline_tier=baseline_tier,
        allow_escalation=allow_escalation,
        force_tier=force_tier,
    )
    cache.clear()

    rows = []
    start = time.perf_counter()
    # `replay` models repeated traffic. The golden set has no duplicate
    # questions, so with replay=1 the cache hit rate is 0 BY CONSTRUCTION —
    # which would make the cache look worthless rather than untested. Real
    # traffic repeats heavily; replaying the set is the honest minimum
    # demonstration of that.
    schedule = [c for _ in range(replay) for c in cases]
    for case in schedule:
        result = router.ask(case["question"])
        rows.append({
            "id": case["id"],
            "tier": result.tier,
            "escalated": result.escalated,
            "cached": result.cached,
            "cost_usd": result.cost_usd,
            "latency_ms": result.latency_ms,
            "correct": correct(result.answer, case["answer"]),
            "min_tier": case["min_tier"],
        })

    wall = time.perf_counter() - start
    ledger = router.ledger
    accuracy = sum(1 for r in rows if r["correct"]) / len(rows)

    by_difficulty: Dict[str, Dict] = {}
    for row in rows:
        bucket = by_difficulty.setdefault(row["min_tier"], {"n": 0, "correct": 0})
        bucket["n"] += 1
        bucket["correct"] += int(row["correct"])
    for bucket in by_difficulty.values():
        bucket["accuracy"] = round(bucket["correct"] / bucket["n"], 4)

    return {
        "label": label,
        "accuracy": round(accuracy, 4),
        "cost_usd": round(ledger.cost_usd, 6),
        "mean_latency_ms": int(ledger.latency_ms / len(rows)) if rows else 0,
        "escalations": ledger.escalations,
        "cache_hits": ledger.cache_hits,
        "by_tier": ledger.by_tier,
        "by_difficulty": by_difficulty,
        "wall_s": round(wall, 2),
        "rows": rows,
    }


def render(arms: List[Dict], backend_name: str, cache_on: bool) -> str:
    base = next(a for a in arms if a["label"] == "baseline")
    routed = next(a for a in arms if a["label"] == "routed")
    cheap = next((a for a in arms if a["label"] == "cheapest"), None)

    saving = 1 - (routed["cost_usd"] / base["cost_usd"]) if base["cost_usd"] else 0
    quality_delta = routed["accuracy"] - base["accuracy"]

    lines = [
        "# Cost routing evaluation", "",
        f"Backend: `{backend_name}` · cache: {'on' if cache_on else 'off'} · "
        f"{len(routed['rows'])} requests", "",
        "| Arm | Accuracy | Cost (USD) | vs baseline | Mean latency |",
        "|---|---|---|---|---|",
    ]
    for arm in arms:
        delta = (
            f"{1 - arm['cost_usd'] / base['cost_usd']:+.1%}"
            if base["cost_usd"] else "—"
        )
        lines.append(
            f"| `{arm['label']}` | {arm['accuracy']:.1%} | "
            f"${arm['cost_usd']:.6f} | {delta} | {arm['mean_latency_ms']}ms |"
        )

    lines += [
        "", "## Headline", "",
        f"> **Routing is {saving:.1%} cheaper than the baseline for "
        f"{quality_delta * 100:+.1f} percentage points of accuracy.**", "",
    ]

    if cheap:
        cheap_saving = 1 - (cheap["cost_usd"] / base["cost_usd"])
        cheap_quality = cheap["accuracy"] - base["accuracy"]
        lines += [
            f"For contrast, sending everything to the cheapest tier saves "
            f"{cheap_saving:.1%} — and costs {cheap_quality * 100:+.1f} points of "
            "accuracy. That is the comparison that matters: anyone can cut cost "
            "by always using the smallest model.", "",
        ]

    lines += ["## Accuracy by question difficulty", "",
              "| Difficulty | " + " | ".join(f"`{a['label']}`" for a in arms) + " |",
              "|---" * (len(arms) + 1) + "|"]
    for tier in TIER_ORDER:
        cells = []
        for arm in arms:
            bucket = arm["by_difficulty"].get(tier)
            cells.append(f"{bucket['accuracy']:.0%}" if bucket else "—")
        lines.append(f"| needs `{tier}` | " + " | ".join(cells) + " |")

    lines += ["", "## Routing decisions", "",
              f"- tiers used: `{routed['by_tier']}`",
              f"- escalations: {routed['escalations']}",
              f"- cache hits: {routed['cache_hits']}"]

    return "\n".join(lines) + "\n"


def sweep(cases, backend, classifier_cls, baseline_tier) -> str:
    """Threshold sweep — the honest way to pick the numbers in the config.

    Every row is a real cost/quality point, so the choice is a decision rather
    than a guess.
    """
    lines = ["", "## Threshold sweep", "",
             "| small_max | medium_max | Accuracy | Cost | vs baseline |",
             "|---|---|---|---|---|"]

    base = run_arm("baseline", cases, backend, NoCache(),
                   DifficultyClassifier(), baseline_tier, force_tier=baseline_tier)

    for small_max in (-2.0, 0.0, 2.0):
        for medium_max in (2.0, 4.0, 6.0):
            if medium_max <= small_max:
                continue
            arm = run_arm(
                f"s{small_max}/m{medium_max}", cases, backend, NoCache(),
                classifier_cls(small_max=small_max, medium_max=medium_max),
                baseline_tier,
            )
            delta = 1 - arm["cost_usd"] / base["cost_usd"] if base["cost_usd"] else 0
            lines.append(
                f"| {small_max} | {medium_max} | {arm['accuracy']:.1%} | "
                f"${arm['cost_usd']:.6f} | {delta:+.1%} |"
            )
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate cost routing.")
    parser.add_argument("--config", type=Path, default=Path("config/config.yaml"))
    parser.add_argument("--backend", choices=["simulated", "gemini"], default=None)
    parser.add_argument("--no-cache", action="store_true")
    parser.add_argument("--sweep", action="store_true")
    parser.add_argument("--replay", type=int, default=1,
                        help="replay the golden set N times to model repeated traffic")
    args = parser.parse_args()

    cfg = read_yaml(args.config)
    cases = load_jsonl(cfg.evaluation.golden_file)
    logger.info("loaded %d cases", len(cases))

    if args.backend == "gemini":
        from src.router.models.registry import GeminiBackend
        backend, name = GeminiBackend(), "gemini"
    elif args.backend == "simulated":
        from src.router.models.registry import SimulatedBackend
        backend, name = SimulatedBackend(build_simulated_answers(cases)), "simulated"
    else:
        backend = get_backend(build_simulated_answers(cases))
        name = getattr(backend, "name", "unknown")

    # The cache needs an embedder only when it is enabled — keeping the import
    # lazy means the offline path never downloads a model it will not use.
    if args.no_cache:
        cache_factory = NoCache
    else:
        from src.router.models.embedder import get_embedder
        embedder = get_embedder()
        cache_factory = lambda: SemanticCache(  # noqa: E731
            embedder, threshold=float(cfg.cache.threshold)
        )

    classifier = DifficultyClassifier(
        small_max=float(cfg.routing.small_max),
        medium_max=float(cfg.routing.medium_max),
    )
    baseline_tier = str(cfg.routing.baseline_tier)

    arms = [
        run_arm("baseline", cases, backend, cache_factory(), classifier,
                baseline_tier, force_tier=baseline_tier, replay=args.replay),
        run_arm("routed", cases, backend, cache_factory(), classifier,
                baseline_tier, replay=args.replay),
        run_arm("cheapest", cases, backend, cache_factory(), classifier,
                baseline_tier, force_tier="small", allow_escalation=False,
                replay=args.replay),
    ]

    base = arms[0]
    routed = arms[1]
    saving = 1 - (routed["cost_usd"] / base["cost_usd"]) if base["cost_usd"] else 0
    quality_delta = routed["accuracy"] - base["accuracy"]

    print(f"\n=== backend: {name} · replay x{args.replay} ===")
    print(f"{'arm':<12} {'accuracy':>9} {'cost':>12} {'vs base':>9} "
          f"{'latency':>9} {'cached':>7}")
    for arm in arms:
        delta = (1 - arm["cost_usd"] / base["cost_usd"]) if base["cost_usd"] else 0
        hits = f"{arm['cache_hits']}/{len(arm['rows'])}"
        print(f"{arm['label']:<12} {arm['accuracy']:>8.1%} "
              f"${arm['cost_usd']:>11.6f} {delta:>+8.1%} "
              f"{arm['mean_latency_ms']:>8}ms {hits:>7}")

    print(f"\n  ROUTED: {saving:.1%} cheaper for {quality_delta * 100:+.1f}pp accuracy")
    print(f"  tiers used: {routed['by_tier']}  escalations: {routed['escalations']}")

    report = render(arms, name, not args.no_cache)
    if args.sweep:
        report += sweep(cases, backend, DifficultyClassifier, baseline_tier)

    Path(cfg.evaluation.report_file).parent.mkdir(parents=True, exist_ok=True)
    Path(cfg.evaluation.report_file).write_text(report, encoding="utf-8")
    save_json(cfg.evaluation.results_file,
              {"backend": name, "arms": [{k: v for k, v in a.items()} for a in arms]})
    print(f"\nreport -> {cfg.evaluation.report_file}")

    # Both gates. A saving that costs too much quality is not a saving.
    min_saving = float(cfg.evaluation.min_cost_saving)
    max_drop = float(cfg.evaluation.max_quality_drop)
    failures = []
    if saving < min_saving:
        failures.append(f"cost saving {saving:.1%} < {min_saving:.0%}")
    if quality_delta < -max_drop:
        failures.append(f"quality drop {abs(quality_delta):.1%} > {max_drop:.0%}")

    if failures:
        print("\nGATE FAILED: " + "; ".join(failures))
        return 1

    print("\nGATE PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
