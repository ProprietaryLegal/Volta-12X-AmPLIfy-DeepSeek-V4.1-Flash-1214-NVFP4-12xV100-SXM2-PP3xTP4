# SPDX-License-Identifier: Apache-2.0
"""The rule of VLLM_V41_MAX_COUPLING in plain Python, and the proof by enumeration that the written text keeps the target's law.

One round, from a text t. The drafter draws x1 ~ q(.|t), x2 ~ q(.|t, x1), ... up to n guesses. The target gives p after each of them.
Place k (1..n): accept x_k with chance min(1, p(x_k) / q(x_k)). At the first refusal write a draw from the part of p that q did not cover,
max(p - q, 0) / sum, and end the round. After n accepted guesses write a draw from p. Then the token written at every place has law p,
whatever q is (Leviathan et al. 2023, Chen et al. 2023), and a guess is kept with chance sum min(p, q), the most any coupling allows.

n may depend on the guesses only in one way: whether place k+1 is guessed at all is decided from x1..xk (live rows, `causal`). Choosing n from
all five guesses lets the text see guesses it does not use; `peeks_ahead` is that mistake and fails here.

    python law.py            the rule holds, every broken rule fails
"""
import itertools
import sys

import numpy as np


class Toy:
    """A target whose p depends on the whole text, a drafter whose q depends on where the round began and on the previous token."""

    def __init__(self, vocab: int, length: int, depth: int, seed: int) -> None:
        rng = np.random.default_rng(seed)
        self.V, self.H, self.D = vocab, length, depth
        self.texts = [t for n in range(length + 1) for t in itertools.product(range(vocab), repeat=n)]
        soft = lambda x: np.exp(x) / np.exp(x).sum(-1, keepdims=True)
        self.p = {t: soft(rng.normal(0, 1.3, vocab)) for t in self.texts}
        self.q = {t: soft(rng.normal(0, 1.3, (depth, vocab + 1, vocab))) for t in self.texts}
        self.trust = {t: rng.uniform(0.05, 0.99, (depth, vocab + 1)) for t in self.texts}
        for t in self.trust.values():  # the last place always has one doubtful and one sure guess before it
            t[-1, :2] = 0.2, 0.9

    def drafts(self, start):
        """Every (x1..xD) with its chance."""
        for x in itertools.product(range(self.V), repeat=self.D):
            w, prev = 1.0, self.V
            for s, v in enumerate(x):
                w *= self.q[start][s, prev, v]
                prev = v
            yield x, w


def live(trust, cost, causal=True):
    """How many guesses to check: go on while the next one raises tokens per time. trust[k] is known once x1..x(k-1) are."""
    chain, tokens, depth = 1.0, 1.0, len(trust)
    best, n = 1.0 / (1.0 - depth * cost), 0
    for k in range(depth):
        chain *= trust[k]
        tokens += chain
        rate = tokens / (1.0 - (depth - 1 - k) * cost)
        if rate > best:
            best, n = rate, k + 1
        elif causal:
            break
    return n


def by_the_last_guess(trust):  # broken on purpose: a guess that is not checked decides how many are
    return 1 if trust[-1] < 0.5 else len(trust)


def round_law(toy, start, rule):
    """{written tokens: chance} of one round from `start`."""
    out = {}
    room = toy.H - len(start)
    for x, w in toy.drafts(start):
        prevs = (toy.V, *x)
        trust = [toy.trust[start][s, prevs[s]] for s in range(toy.D)]
        n = by_the_last_guess(trust) if rule == "peeks_ahead" else live(trust, 0.12)
        n = min(n, room - 1)
        reach = w
        for k in range(n):
            text = start + x[:k]
            p, q = toy.p[text], toy.q[start][k, prevs[k]]
            if rule == "other_q":
                q = 0.9 * q + 0.1 / toy.V  # not the q the guess came from
            a = min(1.0, p[x[k]] / q[x[k]])
            rest = p if rule == "no_subtraction" else np.maximum(p - q, 0.0)
            total = rest.sum()
            if a < 1.0:
                for v in range(toy.V):
                    out[x[:k] + (v,)] = out.get(x[:k] + (v,), 0.0) + reach * (1.0 - a) * rest[v] / total
            reach *= a
        p = toy.p[start + x[:n]]
        for v in range(toy.V):
            out[x[:n] + (v,)] = out.get(x[:n] + (v,), 0.0) + reach * p[v]
    return out


def text_law(toy, rule):
    """The chance of every text of length H, written round after round."""
    done = {}
    open_ = {(): 1.0}
    while open_:
        nxt = {}
        for start, w in open_.items():
            for add, a in round_law(toy, start, rule).items():
                t = start + add
                to = done if len(t) == toy.H else nxt
                to[t] = to.get(t, 0.0) + w * a
        open_ = nxt
    return done


def error(toy, rule):
    law, worst = text_law(toy, rule), 0.0
    for t in itertools.product(range(toy.V), repeat=toy.H):
        want = np.prod([toy.p[t[:i]][t[i]] for i in range(toy.H)])
        worst = max(worst, abs(law.get(t, 0.0) - want))
    return worst


def main() -> int:
    bad = 0
    for vocab, length, depth in ((2, 6, 5), (3, 5, 3), (4, 4, 3)):
        for seed in range(4):
            toy = Toy(vocab, length, depth, seed)
            e = error(toy, "maximal")
            bad += e > 1e-12
            broken = {r: error(toy, r) for r in ("no_subtraction", "other_q", "peeks_ahead")}
            bad += any(v < 1e-6 for v in broken.values())
            print(f"vocabulary {vocab}, text {length}, guesses {depth}, seed {seed}: largest error {e:.1e}; broken rules", {k: f"{v:.1e}" for k, v in broken.items()})
    trust = np.random.default_rng(1).uniform(0, 1, (200000, 5))
    same = sum(live(t, 0.03) == live(t, 0.03, causal=False) for t in trust)
    print(f"live rows: the first stop is the best of all five in {same} of {len(trust)} draws")
    bad += same != len(trust)
    print("FAIL" if bad else "PASS")
    return int(bool(bad))


if __name__ == "__main__":
    sys.exit(main())
