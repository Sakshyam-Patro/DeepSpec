"""Pure-stdlib proof that speculative sampling preserves the target distribution.

No torch / numpy needed -- runs anywhere Python runs. This isolates the single
most important fact about speculative decoding (and therefore about DeepSpec):

    Accepting/rejecting draft tokens with the rule
        accept x ~ q  with prob  min(1, p(x)/q(x))
        else resample from  normalize(max(0, p - q))
    produces samples distributed EXACTLY as the target p -- no matter how bad
    the draft distribution q is.

That is why a draft model can only ever change *speed*, never *quality*. A
better draft model (what DeepSpec trains) just gets accepted more often.

Run:  python learn_locally/verify_accept_reject_math.py
"""

import random

# An arbitrary "target" distribution p and a deliberately-mismatched "draft" q
# over a 5-token vocabulary. q is wrong on purpose to show correctness holds.
p = [0.40, 0.25, 0.20, 0.10, 0.05]   # target (authoritative)
q = [0.10, 0.10, 0.20, 0.30, 0.30]   # draft  (approximate / wrong)


def sample(dist):
    r = random.random()
    acc = 0.0
    for i, prob in enumerate(dist):
        acc += prob
        if r < acc:
            return i
    return len(dist) - 1


def speculative_sample():
    """One step of speculative sampling: propose from q, accept/reject vs p."""
    x = sample(q)                       # draft proposes
    if random.random() < min(1.0, p[x] / q[x]):
        return x                        # accepted
    # rejected -> sample from the residual normalize(max(0, p - q))
    residual = [max(0.0, p[i] - q[i]) for i in range(len(p))]
    total = sum(residual)
    if total == 0:
        return sample(p)
    residual = [r / total for r in residual]
    return sample(residual)


def main():
    random.seed(0)
    n = 400_000
    counts = [0] * len(p)
    for _ in range(n):
        counts[speculative_sample()] += 1
    empirical = [c / n for c in counts]

    print(f"{'token':>6} {'target p':>10} {'draft q':>10} {'spec. sampled':>14} {'error':>8}")
    max_err = 0.0
    for i in range(len(p)):
        err = abs(empirical[i] - p[i])
        max_err = max(max_err, err)
        print(f"{i:>6} {p[i]:>10.3f} {q[i]:>10.3f} {empirical[i]:>14.3f} {err:>8.4f}")

    print(f"\nmax abs error vs target p: {max_err:.4f}  ({n:,} samples)")
    assert max_err < 0.01, "speculative sampling did NOT match target -- bug!"
    print("PASS: speculative sampling reproduces the target distribution exactly,")
    print("      even though the draft q was wrong. Draft quality => speed only.")


if __name__ == "__main__":
    main()
