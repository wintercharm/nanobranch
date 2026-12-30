"""Cacheless NanoBranch stepper for `ml-explore/mlx-lm`.

Unlike `mlx_lm.generate.speculative_generate_step()`, NanoBranch needs NO `draft_model`
and NO `draft_cache` — only `trim_prompt_cache(model_cache, num_draft - num_accept)`.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Generator, Optional, Sequence

import numpy as np

from ..core import NanoBranchBPDAG, NanoBranchPredictor
from ..rejection import verify_burst_exact


@dataclass
class StreamStep:
    token_id: int
    from_draft: bool
    n_accepted_round: int
    n_drafted_round: int


def _default_trim_cache(cache: Any, num_to_trim: int) -> None:
    if num_to_trim <= 0:
        return
    if hasattr(cache, "trim") and callable(cache.trim):
        cache.trim(num_to_trim)
        return
    if isinstance(cache, (list, tuple)):
        for c in cache:
            if c is None:
                continue
            if hasattr(c, "trim") and callable(c.trim):
                c.trim(num_to_trim)
            elif hasattr(c, "offset"):
                c.offset = max(0, int(c.offset) - num_to_trim)


def nanobranch_generate_step(
    prompt_tokens: Sequence[int],
    forward_logits_fn: Callable[[list[int], Any], np.ndarray],
    model_cache: Any,
    *,
    pack_path: Optional[str | Path] = None,
    predictor: Optional[NanoBranchPredictor] = None,
    max_tokens: int = 256,
    max_w: int = 8,
    min_conf: float = 0.58,
    temperature: float = 0.0,
    top_k: int = 0,
    top_p: float = 1.0,
    eos_token_ids: Sequence[int] = (),
    trim_cache_fn: Callable[[Any, int], None] = _default_trim_cache,
    rng: Optional[np.random.Generator] = None,
) -> Generator[StreamStep, None, None]:
    """Yield exact greedy/sampled tokens using cacheless NanoBranch + `trim_prompt_cache`."""
    owns_pred = predictor is None
    bpdag = None
    if predictor is None:
        bpdag = NanoBranchBPDAG.open_mmap(pack_path) if pack_path else None
        predictor = NanoBranchPredictor(bpdag=bpdag)
    try:
        eos_set = {int(x) for x in eos_token_ids}
        predictor.reset_lane(keep_tage=True)
        predictor.ingest_prompt(prompt_tokens[:-1], warm_tage=True)
        cur_tok = int(prompt_tokens[-1])
        emitted = 0
        cooldown = 0
        miss_streak = 0

        while emitted < max_tokens:
            drafts: list[int] = []
            if cooldown > 0:
                if predictor.has_momentum(0.68):
                    cooldown = 0
                else:
                    cooldown -= 1
            else:
                cap = min(max_w, max(0, max_tokens - emitted - 1))
                if cap > 0:
                    toks, confs, _ = predictor.predict(cur_tok, max_w=cap)
                    w = predictor.profile.choose_w(confs, active_lanes=1, max_w=cap)
                    if w > 0 and confs[0] >= min_conf:
                        drafts = toks[:w]

            burst = [cur_tok] + drafts
            step_logits = np.asarray(forward_logits_fn(burst, model_cache), dtype=np.float32)
            n_acc, bonus, out_toks = verify_burst_exact(
                step_logits, drafts, temperature=temperature, top_k=top_k, top_p=top_p, rng=rng
            )
            trim_n = len(drafts) - n_acc
            if trim_n > 0:
                trim_cache_fn(model_cache, trim_n)

            predictor.observe_retired([cur_tok] + out_toks[:-1], update_tage=True)
            if drafts:
                if n_acc == 0:
                    miss_streak += 1
                    cooldown = min(8, 1 << min(miss_streak, 4))
                else:
                    miss_streak = 0
                    cooldown = 0

            stop = False
            for i, tok in enumerate(out_toks):
                if emitted >= max_tokens:
                    break
                emitted += 1
                yield StreamStep(int(tok), i < n_acc, n_acc, len(drafts))
                if int(tok) in eos_set:
                    stop = True
                    break
            if stop:
                return
            cur_tok = int(bonus)
    finally:
        if owns_pred:
            predictor.close()
            if bpdag is not None:
                bpdag.close()


def stream_generate(
    model: Any,
    tokenizer: Any,
    prompt: Sequence[int] | str,
    *,
    prompt_cache: Any = None,
    pack_path: Optional[str | Path] = None,
    max_tokens: int = 256,
    max_w: int = 8,
    min_conf: float = 0.58,
    temperature: float = 0.0,
    top_k: int = 0,
    top_p: float = 1.0,
) -> Generator[tuple[str, StreamStep], None, None]:
    """Drop-in MLX-LM wrapper around `nanobranch_generate_step`."""
    import mlx.core as mx

    prompt_ids = tokenizer.encode(prompt) if isinstance(prompt, str) else [int(x) for x in prompt]
    eos_ids = getattr(tokenizer, "eos_token_ids", None) or (
        [tokenizer.eos_token_id] if getattr(tokenizer, "eos_token_id", None) is not None else []
    )

    def _fwd(burst: list[int], cache: Any) -> np.ndarray:
        x = mx.array([burst], dtype=mx.int32)
        logits = model(x, cache=cache)
        mx.eval(logits)
        return np.asarray(logits[0])

    for step in nanobranch_generate_step(
        prompt_ids,
        _fwd,
        prompt_cache,
        pack_path=pack_path,
        max_tokens=max_tokens,
        max_w=max_w,
        min_conf=min_conf,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        eos_token_ids=eos_ids,
    ):
        text = tokenizer.decode([step.token_id])
        yield text, step
