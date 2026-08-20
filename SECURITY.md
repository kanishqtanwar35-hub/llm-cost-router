# Security

A cost router has a smaller attack surface than a RAG system — it holds no
corpus and executes no queries — but it has two failure modes that are
specifically about *money* and one that is about correctness.

---

## 1. Cost as a denial-of-wallet vector

An LLM endpoint converts requests into spend. Without limits, one caller in a
loop is a bill, not an outage.

| Control | Default | Why |
|---|---|---|
| Rate limit | 60 / 60 s per client | Bounds spend per caller |
| Request size cap | 1 MB | Input tokens are what you pay for |
| Question length cap | 2,000 chars | Enforced on the **parsed** body — `Content-Length` is client-supplied and can lie |
| `maxOutputTokens` | 512 | Output tokens cost 4–5× input; unbounded output is the expensive half |
| Escalation cap | one tier, once | An unbounded retry ladder is an unbounded bill |

**The escalation cap is the interesting one.** Retry logic that escalates on
low confidence will, given an adversarial or simply confusing prompt, walk to
the most expensive model every time. Bounding it to a single step means the
worst case is *two* calls, not a ladder — and the ledger charges both.

## 2. Cache poisoning and cross-tenant leakage

The semantic cache is the most dangerous component here. A false hit is a
**wrong answer delivered fast and cheap, with no signal that anything went
wrong** — strictly worse than a miss.

- **Threshold 0.93, not 0.80.** A false hit costs a wrong answer; a miss costs
  one model call. Not symmetric, so not tuned as if they were.
- **Namespaced by tenant.** One tenant's answers can never be served to
  another. There is a test.
- **Namespaced by tier.** Serving a weak-tier answer for a strong-tier request
  silently undoes the routing decision and corrupts the quality measurement.
- **Errors and empty completions are never cached** — caching a failure serves
  it forever.

**Stated limitation:** the cache is in-process and unauthenticated. Anyone who
can reach the endpoint can seed it by asking questions. In a multi-tenant
deployment the tenant key must come from authenticated identity, never from a
request parameter.

## 3. Request-level controls

Constant-time API key comparison (`hmac.compare_digest`, never `==` — string
comparison short-circuits at the first differing byte and leaks the secret one
byte at a time through timing). Security headers applied by middleware so
**error responses carry them too**.

`X-Forwarded-For` is honoured **only** when `TRUST_PROXY` is set. Trust it
unconditionally and a caller presents a new identity per request, bypassing the
rate limit entirely — **while the limiter still appears to work, because it
never fires.** That is a spend control silently disabled.

## 4. Supply chain

Keys are read from the environment and sent as a **header**, never a query
string — a `?key=...` URL ends up in exception messages and from there into
logs. The key is stripped of whitespace and a possible UTF-8 BOM, because
secrets pasted from a form carry both and either one fails deep inside
`http.client` with a misleading codec error.

`gitleaks` scans **full history** in CI: a secret removed in the latest commit
is still in the repository. `pip-audit` runs advisorially.

---

## Deliberately not done

- **No spend cap.** The ledger *measures* cost; it does not stop at a budget. A
  production deployment needs a hard per-tenant ceiling that refuses requests,
  and this does not have one.
- **No authentication on the classifier.** Classification is free, so there is
  nothing to protect.
- **No audit log of routing decisions.** A real deployment wants to know which
  model answered which request, for both cost attribution and incident review.
- **Confidently-wrong answers are undetected.** Phrase-matching catches "I
  don't know"; it does not catch a fluent wrong answer. That needs a judge
  model, and it is on the roadmap rather than implemented.

## Checklist for your own routed LLM system

1. Cap output tokens, not just input — output costs several times more.
2. Bound escalation. An unbounded retry ladder is an unbounded bill.
3. Charge escalated requests for **every** call they made.
4. Set the cache threshold from the asymmetry between a false hit and a miss.
5. Namespace cache entries by tenant **and** by tier.
6. Never cache errors.
7. Price every request against the counterfactual, or you have no saving to report.
8. Write down what you did **not** protect against.
