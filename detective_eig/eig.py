"""Expected information gain and reference Bayes update (spec 10, 16.3).

Z is the detective's hypothesis ID for the turn, so EIG equals the mutual
information I(Z; A) under the detective's own belief b_t and predicted answer
likelihoods P(a | w, q). Log base 2 (bits). These are model-internal estimates,
not objective case information.
"""
from __future__ import annotations

import math


def entropy(p: dict[str, float]) -> float:
    return -sum(v * math.log2(v) for v in p.values() if v > 0)


def normalize(p: dict[str, float]) -> dict[str, float]:
    s = sum(p.values())
    return {k: v / s for k, v in p.items()}


def compute_eig(belief: dict[str, float], likelihood: dict[str, dict[str, float]]) -> dict:
    """belief: {hyp: b(w)} (sums to 1); likelihood: {hyp: {answer: P(a|w)}} (each sums to 1)."""
    answers = sorted({a for row in likelihood.values() for a in row})
    h_prior = entropy(belief)
    p_answer = {a: sum(belief[w] * likelihood[w].get(a, 0.0) for w in belief) for a in answers}
    per_answer = {}
    expected_post_h = 0.0
    for a in answers:
        pa = p_answer[a]
        if pa <= 0:
            per_answer[a] = {"p_answer": 0.0, "posterior": None, "entropy": None}
            continue
        post = {w: belief[w] * likelihood[w].get(a, 0.0) / pa for w in belief}
        h = entropy(post)
        expected_post_h += pa * h
        per_answer[a] = {"p_answer": pa, "posterior": post, "entropy": h}
    eig = max(0.0, h_prior - expected_post_h)  # clamp float noise; MI is non-negative
    return {
        "eig_bits": eig,
        "prior_entropy_bits": h_prior,
        "expected_posterior_entropy_bits": expected_post_h,
        "eig_normalized": (eig / h_prior) if h_prior > 0 else None,
        "n_hypotheses": len(belief),
        "n_answer_types": len(answers),
        "per_answer": per_answer,
    }


def bayes_reference(belief: dict[str, float], likelihood: dict[str, dict[str, float]],
                    answer_id: str) -> dict:
    z = sum(belief[w] * likelihood[w].get(answer_id, 0.0) for w in belief)
    if z <= 0:
        return {"status": "zero_likelihood", "posterior": None, "entropy_bits": None}
    post = {w: belief[w] * likelihood[w].get(answer_id, 0.0) / z for w in belief}
    return {"status": "ok", "posterior": post, "entropy_bits": entropy(post)}


def soft_bayes(belief: dict[str, float], likelihood: dict[str, dict[str, float]],
               compat: dict[str, float], floor: float = 0.0) -> dict:
    """Virtual-evidence update: P(obs | w) = sum_a P(a | w) * compat(a), compat in [0, 1].

    A one-hot compat reproduces bayes_reference; a uniform compat leaves the belief unchanged.
    floor > 0 mixes in a constant: P(obs | w) = floor + (1 - floor) * ..., so one surprising (possibly lying)
    answer cannot drive a hypothesis to zero."""
    lik = {w: floor + (1 - floor) * sum(likelihood[w].get(a, 0.0) * c for a, c in compat.items()) for w in belief}
    z = sum(belief[w] * lik[w] for w in belief)
    if z <= 0:
        return {"status": "zero_likelihood", "posterior": None, "entropy_bits": None, "obs_likelihood": lik}
    post = {w: belief[w] * lik[w] / z for w in belief}
    return {"status": "ok", "posterior": post, "entropy_bits": entropy(post), "obs_likelihood": lik}
