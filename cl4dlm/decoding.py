"""Greedy block decoding with proposal-conditioned selection.

Optional score_transform provides a current-selector control without an extra
model forward. decision_observer observes, but never changes, decisions.
Native and historical paths are unchanged when both hooks are absent.
"""

import torch


def _rows(callback, state, candidates, mask_id):
    logits = callback(state)
    if logits.ndim != 3 or logits.shape[:2] != state.shape:
        raise ValueError("A callback must return [1, sequence_length, vocabulary] logits")
    rows = logits[0].index_select(0, candidates).float()
    del logits
    rows[:, mask_id] = -torch.inf
    return rows


def _defer(scores, values, stop_ids, enabled):
    if enabled and stop_ids:
        stops = torch.tensor(sorted(stop_ids), dtype=values.dtype, device=values.device)
        scores = scores.masked_fill(torch.isin(values, stops), -torch.inf)
    return scores


@torch.no_grad()
def decode(
    prompt_ids,
    predict,
    *,
    mask_id,
    eos_id,
    gen_length=128,
    block_length=32,
    steps=128,
    select=None,
    selector_last_steps=None,
    capture=False,
    stop_at_eos=True,
    defer_stop_tokens=False,
    score_transform=None,
    decision_observer=None,
    selector_step_range=None,
):
    """Decode with optional historical selection on an interval of EVERY block.

    selector_step_range=(start, end) is a zero-based, half-open interval within
    each block's denoising schedule. For example, (8, 16) guides steps 9--16
    of every 32-step block. Outside the window, the current selector is used.
    None preserves existing selector_last_steps and full-historical semantics.

    score_transform(native_scores, values, candidates, block, step) returns
    transformed scores. Native scores are already stop-deferred if configured.
    decision_observer(native_scores, chosen_indices, reveal_count) receives
    scores and indices relative to the currently masked candidate positions.
    Neither callback may change committed token values.
    """
    if prompt_ids.ndim != 1 or prompt_ids.numel() == 0:
        raise ValueError("prompt_ids must be a nonempty 1D tensor")
    if gen_length < 1 or block_length < 1 or gen_length % block_length:
        raise ValueError("gen_length must be a positive multiple of block_length")
    blocks = gen_length // block_length
    if steps < blocks or steps > gen_length or steps % blocks:
        raise ValueError("steps must divide evenly across blocks")
    per_block = steps // blocks
    if selector_last_steps is not None and not 0 <= selector_last_steps <= per_block:
        raise ValueError("Invalid per-block selector interval")
    if selector_step_range is not None:
        if selector_last_steps is not None:
            raise ValueError("Specify only one historical-selection interval mode")
        if select is None:
            raise ValueError("selector_step_range requires a selector callback")
        if (
            not isinstance(selector_step_range, (tuple, list))
            or len(selector_step_range) != 2
            or any(type(x) is not int for x in selector_step_range)
            or not 0 <= selector_step_range[0] < selector_step_range[1] <= per_block
        ):
            raise ValueError("selector_step_range must satisfy 0 <= start < end <= steps per block")
    if score_transform is not None and select is not None:
        raise ValueError("Do not combine historical selection and score perturbation")
    stops = {eos_id} if isinstance(eos_id, int) else set(eos_id)
    prompt_length = prompt_ids.numel()
    state = torch.full(
        (1, prompt_length + gen_length), mask_id, dtype=torch.long, device=prompt_ids.device
    )
    state[0, :prompt_length] = prompt_ids
    base, remainder = divmod(block_length, per_block)
    trace, calls = [], {"predictor": 0, "selector": 0}
    completed_blocks = 0
    stopped = False
    for block in range(blocks):
        start = prompt_length + block * block_length
        end = start + block_length
        for step in range(per_block):
            candidates = (state[0, start:end] == mask_id).nonzero(as_tuple=True)[0] + start
            guided = select is not None and (
                (selector_step_range[0] <= step < selector_step_range[1])
                if selector_step_range is not None
                else (selector_last_steps is None or step >= per_block - selector_last_steps)
            )
            rows = _rows(predict, state, candidates, mask_id)
            values = rows.argmax(-1)
            maximum = rows.gather(1, values[:, None]).squeeze(1)
            if not torch.isfinite(maximum).all():
                raise RuntimeError("Nonfinite predictor proposal")
            calls["predictor"] += 1
            # Needed for ordinary selection or comparison on the same state.
            native_scores = None
            if not guided or decision_observer is not None:
                native_scores = maximum - rows.logsumexp(-1)
            if guided:
                del rows
                rows = _rows(select, state, candidates, mask_id)
                selected_logits = rows.gather(1, values[:, None]).squeeze(1)
                scores = selected_logits - rows.logsumexp(-1)
                calls["selector"] += 1
            else:
                scores = native_scores
            del rows
            if not torch.isfinite(scores).all():
                raise RuntimeError("Nonfinite selection confidence")
            scores = _defer(scores, values, stops, defer_stop_tokens)
            if decision_observer is not None:
                native_scores = _defer(native_scores, values, stops, defer_stop_tokens)
            if score_transform is not None:
                scores = score_transform(scores, values, candidates, block, step)
                if (
                    scores.shape != candidates.shape
                    or torch.isnan(scores).any()
                    or torch.isposinf(scores).any()
                ):
                    raise ValueError("Invalid perturbed scores")
            count = base + int(step < remainder)
            chosen = torch.argsort(scores, descending=True, stable=True)[:count]
            if decision_observer is not None:
                decision_observer(native_scores, chosen, count)
            positions, targets = candidates[chosen], values[chosen]
            if capture:
                trace.append(
                    {
                        "state": state[0].tolist(),
                        "positions": positions.tolist(),
                        "targets": targets.tolist(),
                        "candidates": candidates.tolist(),
                        "guided": guided,
                        "block": block,
                        "step": step,
                    }
                )
            state[0, positions] = targets
        completed_blocks += 1
        if stop_at_eos and stops and any(t in stops for t in state[0, start:end].tolist()):
            stopped = True
            break
    tokens = state[0, prompt_length : prompt_length + completed_blocks * block_length].tolist()
    if mask_id in tokens:
        raise RuntimeError("Unresolved MASK in completed blocks")
    end = next((i for i, token in enumerate(tokens) if token in stops), len(tokens))
    return {
        "token_ids": tokens,
        "response_ids": tokens[:end],
        "trace": trace,
        "calls": calls,
        "completed_blocks": completed_blocks,
        "generated_tokens": len(tokens),
        "stop_found": end != len(tokens),
        "stopped_early": stopped and completed_blocks < blocks,
    }
