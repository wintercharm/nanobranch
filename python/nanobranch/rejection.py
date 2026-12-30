"""Mathematically exact point-mass rejection sampling for NanoBranch verification.

Theorem: For any target distribution P (post temperature / top_k / top_p truncation)
and any deterministic candidate token d proposed independently of the draw:
  1. Accept Y = d with probability P(d).
  2. Otherwise (when P(d) < 1), draw Y from residual P(x) / (1 - P(d)) for x != d.
Then Pr[Y = x] == P(x) identically for all x.
"""

from __future__ import annotations

from typing import Optional

import numpy as np


def truncated_probs(
    logits: np.ndarray,
    *,
    temperature: float = 1.0,
    top_k: int = 0,
    top_p: float = 1.0,
) -> np.ndarray:
    """Compute exact float32 target probabilities post temperature / top_k / top_p."""
    x = np.asarray(logits, dtype=np.float32)
    if temperature <= 0.0:
        out = np.zeros_like(x, dtype=np.float32)
        out[int(np.argmax(x))] = 1.0
        return out
    scaled = x / np.float32(temperature)
    if top_k > 0 and top_k < scaled.size:
        idx = np.argpartition(scaled, -top_k)[-top_k:]
        mask = np.full(scaled.shape, -np.inf, dtype=np.float32)
        mask[idx] = scaled[idx]
        scaled = mask
    m = np.max(scaled)
    ex = np.exp(scaled - m)
    probs = ex / np.sum(ex)
    if 0.0 < top_p < 1.0:
        order = np.argsort(-probs)
        sorted_p = probs[order]
        cdf = np.cumsum(sorted_p)
        keep = cdf - sorted_p < top_p
        keep[0] = True
        mask_p = np.zeros_like(probs)
        mask_p[order[keep]] = sorted_p[keep]
        s = float(np.sum(mask_p))
        probs = mask_p / s if s > 0.0 else probs
    return probs


def point_mass_rejection_step(
    probs: np.ndarray,
    draft_tok: int,
    rng: Optional[np.random.Generator] = None,
) -> tuple[bool, int]:
    """Exact single-step point-mass rejection test.

    Returns (accepted, token_id).
    """
    gen = rng if rng is not None else np.random.default_rng()
    p_d = float(probs[draft_tok]) if 0 <= draft_tok < probs.size else 0.0
    if p_d >= 1.0:
        return True, int(draft_tok)
    if p_d > 0.0 and float(gen.random()) < p_d:
        return True, int(draft_tok)
    # Draw strictly from residual distribution P(x) / (1 - P(d)) for x != d
    res = np.asarray(probs, dtype=np.float64).copy()
    if 0 <= draft_tok < res.size:
        res[draft_tok] = 0.0
    total = float(res.sum())
    if total <= 0.0:
        return True, int(draft_tok)
    res /= total
    y = int(gen.choice(res.size, p=res))
    return False, y


def verify_burst_exact(
    step_logits: np.ndarray,
    drafts: list[int],
    *,
    temperature: float = 0.0,
    top_k: int = 0,
    top_p: float = 1.0,
    rng: Optional[np.random.Generator] = None,
) -> tuple[int, int, list[int]]:
    """Verify a burst of W drafts against [W+1, V] target logits.

    Returns (n_accepted, bonus_token, emitted_tokens).
    """
    gen = rng if rng is not None else np.random.default_rng()
    w = len(drafts)
    emitted: list[int] = []
    accepted = 0
    for r in range(w):
        if temperature <= 0.0:
            y = int(np.argmax(step_logits[r]))
            if y == drafts[r]:
                accepted += 1
                emitted.append(drafts[r])
            else:
                emitted.append(y)
                return accepted, y, emitted
        else:
            p = truncated_probs(step_logits[r], temperature=temperature, top_k=top_k, top_p=top_p)
            ok, y = point_mass_rejection_step(p, drafts[r], rng=gen)
            emitted.append(y)
            if ok:
                accepted += 1
            else:
                return accepted, y, emitted
    # All W drafts accepted -> sample bonus token from position W
    if temperature <= 0.0:
        bonus = int(np.argmax(step_logits[w]))
    else:
        p = truncated_probs(step_logits[w], temperature=temperature, top_k=top_k, top_p=top_p)
        p64 = p.astype(np.float64)
        p64 /= p64.sum()
        bonus = int(gen.choice(p64.size, p=p64))
    emitted.append(bonus)
    return accepted, bonus, emitted
