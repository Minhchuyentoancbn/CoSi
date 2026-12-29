"""Supervised response formatting, batch schedule and masked denoising objective."""

import math
import random


def make_example(row, tokenizer, response_length, reference=0):
    """Return clean input IDs, labels (-100 outside target), target length."""
    if not isinstance(response_length, int) or response_length < 1:
        raise ValueError("response_length must be positive")
    prompt = list(row["prompt_ids"])
    targets = row["targets"]
    if not prompt or not 0 <= reference < len(targets):
        raise ValueError("Missing prompt or invalid reference index")
    target = list(targets[reference])
    eos, eot, mask = (tokenizer.eos_token_id, tokenizer.eot_token_id, tokenizer.mask_token_id)
    if any(x is None for x in (eos, eot, mask)) or len({eos, eot, mask}) != 3:
        raise ValueError("Expected distinct EOS, EOT and MASK tokens")
    if not target or target[-1] != eot:
        raise ValueError("Prepared response must end with one EOT")
    if any(x in (eos, eot, mask) for x in target[:-1]):
        raise ValueError("Unexpected special token inside supervised response")
    if len(target) > response_length:
        raise ValueError("Reference longer than generation budget")
    tail = response_length - len(target)
    input_ids = prompt + target + [mask] * tail
    labels = [-100] * len(prompt) + target + [-100] * tail
    return input_ids, labels, len(target)


def selected_training(rows, seed, limit):
    """Use all rows by default; deterministic subset only for smoke tests."""
    if not isinstance(limit, int) or limit < 0 or limit > len(rows):
        raise ValueError("Invalid train limit")
    if not limit:
        return rows
    indices = sorted(random.Random(seed + 313).sample(range(len(rows)), limit))
    return [rows[i] for i in indices]


def epoch_order(size, seed, epoch):
    if size < 1 or epoch < 1:
        raise ValueError("Invalid dataset size or epoch")
    order = list(range(size))
    random.Random(seed + 104729 * epoch).shuffle(order)
    return order


def epoch_batches(size, world, accumulation, seed, epoch):
    """Cover every row exactly once; final global batch may be smaller."""
    if world < 1 or accumulation < 1:
        raise ValueError("Invalid world size or accumulation")
    batch = world * accumulation
    order = epoch_order(size, seed, epoch)
    return [order[i : i + batch] for i in range(0, size, batch)]


def learning_rate_at_update(update, total, warmup, peak, minimum):
    """Linear warmup and cosine decay; update is 1-based."""
    if not (1 <= update <= total and 0 <= warmup < total):
        raise ValueError("Invalid optimizer update or warmup length")
    if not (0 <= minimum <= peak and peak > 0):
        raise ValueError("Invalid learning-rate bounds")
    if warmup and update <= warmup:
        return peak * update / warmup
    progress = (update - warmup) / (total - warmup)
    return minimum + 0.5 * (peak - minimum) * (1 + math.cos(math.pi * progress))


# Shared objective for current and replay examples


def zero_loss(model):
    """Keep unused masked batches graph-connected to the trainable adapter."""

    pieces = [
        parameter.reshape(-1)[0] * 0.0
        for parameter in model.parameters()
        if parameter.requires_grad
    ]
    if not pieces:
        raise RuntimeError("No trainable parameters: activate current before training")
    return sum(pieces)


def denoising_loss(model, input_ids, labels, mask_id, eps=1e-3, generator=None):
    """Mask supervised positions only; never predict the prompt or MASK tail."""
    import torch
    import torch.nn.functional as F

    if not 0.0 < eps < 1.0 or input_ids.shape != labels.shape:
        raise ValueError("Invalid corruption epsilon or input/label shapes")
    maskable = labels.ne(-100)
    if not maskable.any() or not torch.equal(input_ids[maskable], labels[maskable]):
        raise ValueError("Labels must equal clean tokens at all supervised positions")
    probability = eps + (1.0 - eps) * torch.rand(
        (input_ids.shape[0], 1), device=input_ids.device, generator=generator
    )
    probability = probability.expand_as(input_ids)
    masked = (
        torch.rand(input_ids.shape, device=input_ids.device, generator=generator) < probability
    ) & maskable
    if not masked.any():
        # Do not force a masked token: that would change the estimator.
        return zero_loss(model)
    corrupted = torch.where(masked, mask_id, input_ids)
    logits = model(input_ids=corrupted, use_cache=False).logits
    nll = F.cross_entropy(logits[masked].float(), labels[masked], reduction="none")
    return (nll / probability[masked]).sum() / maskable.sum()
