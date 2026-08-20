"""Semantic cache — reuse an answer when the question is close enough.

An exact-match cache is nearly useless for natural language: "how do I reset my
password" and "password reset steps" are the same question and share no key. A
semantic cache compares meaning, which is where the hit rate actually comes
from.

It is also the single most dangerous component in this repository, and the
comments below say why. A cache that returns *almost* the right answer is worse
than no cache — it is a wrong answer delivered fast and cheap, with no signal
that anything went wrong.

Two guards against that:

  1. **A high similarity threshold.** 0.93 by default, not 0.80. The cost of a
     false hit is a wrong answer; the cost of a miss is one model call. Those
     are not symmetric, so the threshold should not be tuned as if they were.
  2. **Namespacing.** Entries are keyed by tier and by an optional tenant, so a
     cheap-tier answer is never served for an expensive-tier request, and one
     tenant's answers never reach another.
"""

import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from src.router.logger import logger


@dataclass
class CacheEntry:
    question: str
    answer: str
    tier: str
    vector: np.ndarray
    created_at: float
    hits: int = 0
    metadata: Dict = field(default_factory=dict)


@dataclass
class CacheStats:
    lookups: int = 0
    hits: int = 0
    misses: int = 0
    evictions: int = 0
    near_misses: int = 0        # above 0.85 but below threshold

    @property
    def hit_rate(self) -> float:
        return self.hits / self.lookups if self.lookups else 0.0

    def as_dict(self) -> Dict:
        return {
            "lookups": self.lookups, "hits": self.hits, "misses": self.misses,
            "near_misses": self.near_misses, "evictions": self.evictions,
            "hit_rate": round(self.hit_rate, 4),
        }


class SemanticCache:
    def __init__(self, embedder, threshold: float = 0.93,
                 max_entries: int = 5000, ttl_s: Optional[float] = None):
        self.embedder = embedder
        self.threshold = threshold
        self.max_entries = max_entries
        self.ttl_s = ttl_s
        self.entries: Dict[str, List[CacheEntry]] = {}
        self.stats = CacheStats()

    @staticmethod
    def _namespace(tier: str, tenant: Optional[str]) -> str:
        # Tier is part of the key on purpose. Serving a `small` answer to a
        # request that was routed to `large` silently undoes the routing
        # decision and makes the quality measurement meaningless.
        return f"{tenant or '_'}::{tier}"

    def _expired(self, entry: CacheEntry) -> bool:
        return self.ttl_s is not None and (time.time() - entry.created_at) > self.ttl_s

    def lookup(self, question: str, tier: str,
               tenant: Optional[str] = None) -> Optional[Tuple[CacheEntry, float]]:
        self.stats.lookups += 1
        bucket = self.entries.get(self._namespace(tier, tenant), [])

        if not bucket:
            self.stats.misses += 1
            return None

        vector = self.embedder.encode_one(question)
        matrix = np.vstack([e.vector for e in bucket])
        # Vectors are L2-normalised at encode time, so a dot product IS cosine
        # similarity. Doing the division again here would be wrong as often as
        # it was redundant.
        sims = matrix @ vector

        best = int(np.argmax(sims))
        score = float(sims[best])
        entry = bucket[best]

        if self._expired(entry):
            bucket.pop(best)
            self.stats.misses += 1
            return None

        if score >= self.threshold:
            entry.hits += 1
            self.stats.hits += 1
            logger.info("cache HIT (%.3f) for %r", score, question[:50])
            return entry, score

        if score >= 0.85:
            # Worth counting: a large near-miss population means the threshold
            # may be too strict for this traffic — or that the questions really
            # are different and it is doing its job.
            self.stats.near_misses += 1

        self.stats.misses += 1
        return None

    def store(self, question: str, answer: str, tier: str,
              tenant: Optional[str] = None, metadata: Optional[Dict] = None) -> None:
        if not answer:
            return          # never cache an error or an empty completion

        key = self._namespace(tier, tenant)
        bucket = self.entries.setdefault(key, [])

        bucket.append(CacheEntry(
            question=question, answer=answer, tier=tier,
            vector=self.embedder.encode_one(question),
            created_at=time.time(), metadata=metadata or {},
        ))

        total = sum(len(b) for b in self.entries.values())
        if total > self.max_entries:
            # Evict least-used first. LRU would be better; this is enough for a
            # single process and the limitation is stated rather than hidden.
            victim_key = max(self.entries, key=lambda k: len(self.entries[k]))
            victims = self.entries[victim_key]
            victims.sort(key=lambda e: (e.hits, e.created_at))
            victims.pop(0)
            self.stats.evictions += 1

    def clear(self) -> None:
        self.entries.clear()

    def size(self) -> int:
        return sum(len(b) for b in self.entries.values())


class NoCache:
    """Passthrough, for measuring what the cache is actually worth."""

    def __init__(self):
        self.stats = CacheStats()

    def lookup(self, question, tier, tenant=None):
        self.stats.lookups += 1
        self.stats.misses += 1
        return None

    def store(self, *args, **kwargs) -> None:
        return None

    def clear(self) -> None:
        return None

    def size(self) -> int:
        return 0
