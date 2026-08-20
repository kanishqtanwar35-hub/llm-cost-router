"""Command-line router.

    python ask.py "What is the capital of France?"
    python ask.py --explain "Explain why p99 latency degrades under load"
"""

import argparse
import sys
from pathlib import Path

from src.router.models.embedder import get_embedder
from src.router.models.registry import get_backend
from src.router.routing.cache import SemanticCache
from src.router.routing.classifier import DifficultyClassifier
from src.router.routing.pipeline import CostRouter
from src.router.utils import read_yaml


def main() -> int:
    parser = argparse.ArgumentParser(description="Route a question to the cheapest capable model.")
    parser.add_argument("question", nargs="+")
    parser.add_argument("--config", type=Path, default=Path("config/config.yaml"))
    parser.add_argument("--explain", action="store_true", help="show the routing trace")
    parser.add_argument("--no-cache", action="store_true")
    args = parser.parse_args()

    cfg = read_yaml(args.config)
    question = " ".join(args.question)

    classifier = DifficultyClassifier(
        small_max=float(cfg.routing.small_max),
        medium_max=float(cfg.routing.medium_max),
    )

    if args.no_cache:
        from src.router.routing.cache import NoCache
        cache = NoCache()
    else:
        cache = SemanticCache(get_embedder(), threshold=float(cfg.cache.threshold))

    router = CostRouter(get_backend({}), cache, classifier,
                        baseline_tier=str(cfg.routing.baseline_tier))
    result = router.ask(question)

    print(f"\nQ: {result.question}")
    print(f"\ntier: {result.tier}"
          + (f" (escalated from {result.initial_tier})" if result.escalated else "")
          + (" [cached]" if result.cached else ""))
    print(f"cost: ${result.cost_usd:.6f}   "
          f"baseline would be ${result.baseline_cost_usd:.6f}   "
          f"saved ${result.saved_usd:.6f}")
    print(f"\n{result.answer or '(no answer — set GEMINI_API_KEY for real output)'}")

    if args.explain:
        print("\ntrace:")
        for step in result.trace:
            print(f"  {step.stage:<10} {step.detail}")
        if result.signals:
            print(f"\n  signals: {', '.join(result.signals)}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
