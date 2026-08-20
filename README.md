# LLM Cost Router

Route each request to the cheapest model that can actually answer it — and
**prove the quality held** rather than asserting it.

Runs with no API key: the classifier, cache, ledger and full evaluation work
against a simulated backend that still produces real cost arithmetic.

**Status:** verified running. 48 tests pass, both evaluation gates green.

---

## The result

22-case golden set, three arms over the same questions in the same order:

| Arm | Accuracy | Cost | vs baseline | Mean latency |
|---|---|---|---|---|
| `baseline` — everything to the large tier | 100.0% | $0.001137 | — | 34 ms |
| **`routed`** — classifier picks a tier | **100.0%** | **$0.000462** | **−59.4%** | 29 ms |
| `cheapest` — everything to the small tier | 45.5% | $0.000053 | −95.3% | 27 ms |

> **Routing is 59.4% cheaper than the baseline for +0.0 percentage points of
> accuracy.**

### The third arm is the whole point

Routing looks impressive next to the baseline and *unimpressive* next to
"always use the cheap model" — until you read the accuracy column.

**Anyone can cut cost by 95% by always using the smallest model.** It costs
54.5 percentage points of accuracy to do it. That arm exists in the report
specifically so the saving cannot be quoted without the price of it, and it is
why the headline is a sentence with **two** numbers in it. Either figure alone
is marketing.

### Accuracy by question difficulty

| Question needs | baseline | routed | cheapest |
|---|---|---|---|
| `small` | 100% | 100% | 100% |
| `medium` | 100% | 100% | 0% |
| `large` | 100% | 100% | 0% |

The cheap arm answers every easy question perfectly and nothing else. That is
exactly the failure a router exists to avoid.

---

## Quickstart

```bash
python -m venv .venv && .venv\Scripts\activate
pip install -r requirements.txt

pytest -q                       # 48 tests, no models, no network
python evaluate.py              # the table above
python evaluate.py --sweep      # threshold sweep
python evaluate.py --replay 3   # repeated traffic, to exercise the cache
python ask.py --explain "Explain why p99 latency degrades under load"
```

```
Q: Explain why p99 latency degrades under load

tier: large
cost: $0.000094   baseline would be $0.000094   saved $0.000000

trace:
  classify   score 6.0 -> large (+2 explanation, +2 analysis, +2 diagnosis)
  cache      miss
  call       large -> 41 tok, $0.000094, 812ms
```

---

## How it works

```
ask ─► classify ─► cache lookup ─┬─hit────────────────────────► return ($0)
                                 │
                                 └─miss─► call tier ─► confident?
                                                          │
                                          ┌──yes──────────┴──no──┐
                                          │                      │
                                      store + return      escalate one tier
                                                                 │
                                                          (once) ─┘
```

### The classifier must be nearly free

A router that calls a model to decide which model to call has spent the money
it was trying to save. So classification is **pure text feature extraction** —
regex signals, token count, code detection — costing microseconds and nothing.

That is a real constraint, not laziness: any classifier accurate enough to be
worth its inference cost defeats the purpose.

It is also **legible**. When a query routes to `large` you can see which
signals fired, because the first question anyone asks a router is *"why did it
pick that?"*

### Escalation is what makes a cheap classifier viable

Misrouting is not symmetric:

- **Too cheap** → a low-confidence answer, detected, retried one tier up. Recoverable.
- **Too expensive** → you just overpaid. Not recoverable, but harmless.

So the thresholds lean toward routing *down*, and escalation catches the
mistakes. **The escalated request pays for both calls** in the ledger — hiding
the first would make the router look better than it is, and there is a test
asserting an escalated request costs more than going straight to the higher
tier.

### The ledger is the deliverable

Every request is priced against **what it would have cost on the baseline
tier**. Without that counterfactual there is no saving to report, only a bill.

There is a test asserting that forcing every request to the baseline reports
**zero** saving — because a router that claims a saving while doing nothing is
precisely the failure mode to guard against.

---

## The bug worth reading about

The semantic cache stored answers under the tier that **produced** them, but
looked them up under the tier the classifier **initially chose**.

For escalated questions those differ. So an escalated answer was never found
again: every escalated question re-escalated, forever, paying for two model
calls every single time. **The cache failed exactly the queries that cost the
most** — and it failed silently. Nothing errored; the hit rate simply looked
lower than it should have.

Fixed by storing under the lookup tier and recording the producing tier in
metadata. That does not weaken the tier namespace, because the invariant that
matters is *"never serve an answer from a weaker tier than the one requested"* —
and an escalated answer is stronger, not weaker.

Two regression tests pin it. `test_ledger_counts_cache_hits_and_escalations`
found it.

---

## The cache

Exact-match caching is nearly useless for natural language: *"how do I reset my
password"* and *"password reset steps"* are the same question and share no key.
Semantic caching compares meaning, which is where the hit rate comes from.

It is also **the most dangerous component here**, because a false hit is a
*wrong answer delivered fast and cheap, with no signal that anything went
wrong*. Two guards:

1. **Threshold 0.93, not 0.80.** A false hit costs a wrong answer; a miss costs
   one model call. Those are not symmetric, so the threshold is not tuned as if
   they were.
2. **Namespaced by tier and tenant.** One tenant's answers never reach another.

The golden set has no duplicate questions, so with `--replay 1` the cache hit
rate is **0 by construction** — which would make the cache look worthless
rather than untested. `--replay 3` models repeated traffic: 44 of 66 requests
served from cache, cost flat across 3× the volume.

---

## Configuration

`config/config.yaml`. The thresholds are not magic numbers — they came from
`python evaluate.py --sweep`, which prints a real cost/quality point for each
combination:

| small_max | medium_max | Accuracy | Cost | vs baseline |
|---|---|---|---|---|
| −2.0 | 2.0 | 100.0% | $0.000460 | −59.5% |
| 0.0 | 4.0 | 100.0% | $0.000462 | −59.4% |
| 2.0 | 6.0 | 100.0% | $0.000507 | −55.4% |

Model prices live in `src/router/models/registry.py` and **will be out of
date**. The point of the ledger is that changing one number immediately shows
what it does to the routed cost — not that these particular figures are
authoritative.

---

## Limitations, stated plainly

- **The default backend is simulated.** It models the one property routing
  depends on (stronger tiers answer harder questions) and nothing else. The
  cost arithmetic is real; the "accuracy" is a fixture. Run
  `--backend gemini` for a number that means something about models.
- **22 cases with a hand-labelled `min_tier`.** The labels are my judgement, so
  100% routed accuracy partly measures how well the classifier matches my own
  labelling. A larger, independently-labelled set would be more honest.
- **The regex classifier is English-only** and will misroute domain jargon it
  has no signal for.
- **Confidence detection is phrase-matching.** A model that is confidently
  wrong is not detected — that is the hard version of the problem, and it needs
  a judge model or a verifier.
- **Token counts are estimated at ~4 chars/token** when the provider does not
  return usage. Good enough for relative comparison, not for billing.
- **The cache is in-process.** Correct for one container, wrong for a fleet —
  use Redis with a vector index for that.
- **Prices are illustrative** and drift constantly.

## Roadmap

1. Learned classifier trained on routed traffic labelled by outcome, compared
   against the regex baseline using this same harness.
2. Judge-model verification so confidently-wrong answers trigger escalation.
3. Per-tenant budget enforcement with hard cut-off.
4. Latency-aware routing — sometimes the cheap model is chosen for speed, not
   price.
