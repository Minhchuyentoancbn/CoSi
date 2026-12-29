"""Cached teacher log probabilities, selector MSE and gated interval training."""

import argparse
import hashlib
import inspect
import json
import math
import os
import sys
from numbers import Integral
from pathlib import Path
from unittest.mock import patch

from . import io
from . import train_selector as base

VERSION = "cached-log-confidence-v1"
GATED_VERSION = "gated-cached-log-confidence-v1"
MODES = ("mse",)


def ints(values):
    """Canonicalize token/position IDs without changing trainer arguments.

    Normalize integer IDs only; this function does not convert index spaces.
    Compact reconstruction returns a local candidate-list index, whereas
    decoder traces contain absolute sequence positions.
    """
    if hasattr(values, "detach"):
        values = values.detach().cpu().reshape(-1).tolist()
    if isinstance(values, Integral) and not isinstance(values, bool):
        return [int(values)]
    return [int(v) for v in values]


def absolute_selection(candidates, local_selected):
    """Convert candidate-relative positions to absolute sequence indices."""
    positions = ints(candidates)
    local = ints(local_selected)
    if len(set(positions)) != len(positions):
        raise ValueError("Duplicate candidate positions")
    if len(local) != 1 or not 0 <= local[0] < len(positions):
        raise ValueError("Expected one valid local selected candidate index")
    return [positions[local[0]]]


def state_key(ids, candidates):
    blob = json.dumps([ints(ids), ints(candidates)], separators=(",", ":"))
    return hashlib.sha256(blob.encode()).hexdigest()


def confidence_loss(logits, candidates, mask_id, target, mode):
    """Match fresh native student log-confidence to cached teacher scores."""
    import torch

    if mode not in MODES:
        raise ValueError(f"Unknown confidence loss: {mode}")
    pos = torch.as_tensor(candidates, dtype=torch.long, device=logits.device)
    if logits.ndim != 3 or logits.shape[0] != 1 or pos.ndim != 1 or not pos.numel():
        raise ValueError("Expected one decoding state and nonempty candidates")
    rows = logits[0].index_select(0, pos).float()
    rows[:, int(mask_id)] = -torch.inf
    native = rows.max(dim=-1).values - rows.logsumexp(-1)
    teacher = torch.as_tensor(target, dtype=torch.float32, device=logits.device).detach()
    if (
        teacher.shape != native.shape
        or not torch.isfinite(teacher).all()
        or not torch.isfinite(native).all()
    ):
        raise ValueError("Missing/nonfinite/misaligned confidence target")
    difference = native - teacher
    return difference.square().mean()


def insert(cache, key, record):
    if key in cache and cache[key] != record:
        raise ValueError("Conflicting teacher scores for the same state")
    cache[key] = record


def recording_decoder(decoding, cache):
    """Record pre-deferral scores of the predictor proposals."""
    import torch

    original = decoding.decode
    original_rows = decoding._rows
    signature = inspect.signature(original)

    def decode(*args, **kwargs):
        bound = signature.bind(*args, **kwargs)
        bound.apply_defaults()
        if bound.arguments.get("select") is None or not bound.arguments.get("capture"):
            raise ValueError("Confidence mining requires full hybrid capture")
        if bound.arguments.get("selector_last_steps") is not None:
            raise ValueError("Expected full historical guidance")
        # Only used to audit the actual selector decision; do not change scores.
        eos = bound.arguments["eos_id"]
        stops = {eos} if isinstance(eos, int) else set(eos)
        defer = bound.arguments.get("defer_stop_tokens", False)
        pending = None
        steps = []

        def rows(callback, state, candidates, mask_id):
            nonlocal pending
            result = original_rows(callback, state, candidates, mask_id)
            ids, pos = ints(state), ints(candidates)
            key = state_key(ids, pos)
            if pending is None:
                proposals = result.argmax(-1)
                pending = (key, pos, proposals)
            else:
                old_key, old_pos, proposals = pending
                if (key, pos) != (old_key, old_pos):
                    raise ValueError("Predictor and selector did not share a state")
                raw = result.gather(1, proposals[:, None]).squeeze(1) - result.logsumexp(-1)
                if not torch.isfinite(raw).all():
                    raise ValueError("Nonfinite historical confidence")
                proposed = ints(proposals)
                target = raw.float().cpu().tolist()
                ranked = list(target)
                if defer:
                    ranked = [
                        (-math.inf if token in stops else score)
                        for token, score in zip(proposed, ranked)
                    ]
                order = sorted(range(len(pos)), key=lambda j: -ranked[j])
                steps.append((key, pos, proposed, target, order))
                pending = None
            return result

        with patch.object(decoding, "_rows", rows):
            result = original(*args, **kwargs)
        trace = result["trace"]
        if pending is not None or not trace or len(steps) != len(trace):
            raise ValueError("Live decoder confidence-capture contract changed")
        if result["calls"]["selector"] != len(trace):
            raise ValueError("Expected historical guidance throughout")
        for event, (key, pos, proposals, target, order) in zip(trace, steps):
            selected = ints(event["positions"])
            if (
                not event["guided"]
                or key != state_key(event["state"], event["candidates"])
                or pos != ints(event["candidates"])
                or selected != [pos[j] for j in order[: len(selected)]]
                or ints(event["targets"]) != [proposals[j] for j in order[: len(selected)]]
            ):
                raise ValueError("Captured scores do not reproduce real hybrid decision")
            # Include singleton states in cache for provenance; existing
            # trajectory sampler decides which states are eligible for loss.
            insert(cache, key, {"selected": selected, "scores": target})
        return result

    return decode


def load_targets(folder, world=8):
    cache = {}
    for rank in range(world):
        data = io.read_json(Path(folder) / f"rank-{rank}.json")
        if data["version"] != VERSION or data["rank"] != rank or data["world"] != world:
            raise ValueError("Wrong confidence target shard")
        for key, record in data["targets"].items():
            scores = record["scores"]
            if not scores or not all(math.isfinite(x) and x <= 1e-5 for x in scores):
                raise ValueError("Invalid cached log confidence")
            insert(cache, key, record)
    return cache


def target_for(cache, ids, candidates, selected):
    """Low-level lookup; selected contains ABSOLUTE sequence positions."""
    key = state_key(ids, candidates)
    if key not in cache:
        raise ValueError(f"No teacher confidence for reconstructed state {key}")
    record = cache[key]
    if ints(selected) != record["selected"] or len(ints(candidates)) != len(record["scores"]):
        raise ValueError("Teacher target and reconstructed state disagree")
    return record["scores"]


def target_for_reconstructed(cache, ids, candidates, local_selected):
    """Lookup using the stock trainer's local selection representation."""
    return target_for(cache, ids, candidates, absolute_selection(candidates, local_selected))


def check_live_contract(base, decoding):
    """Run capture, target lookup and backpropagation on a toy example."""
    import torch

    def predictor(state):
        logits = torch.zeros((1, state.shape[1], 8))
        logits[..., 0] = 20.0  # MASK suppression
        logits[0, 1:, 2] = torch.arange(1, state.shape[1], dtype=torch.float32)
        return logits

    def historical(state):
        logits = torch.zeros((1, state.shape[1], 8))
        logits[0, 1:, 2] = -torch.arange(1, state.shape[1], dtype=torch.float32)
        return logits

    options = dict(
        mask_id=0,
        eos_id=7,
        gen_length=4,
        block_length=2,
        steps=4,
        select=historical,
        capture=True,
        defer_stop_tokens=True,
    )
    p = torch.tensor([6])
    native = decoding.decode(p, predictor, **options)
    cache = {}
    observed = recording_decoder(decoding, cache)(p, predictor, **options)
    if observed != native or len(cache) != 4:
        raise RuntimeError("Confidence capture changed live decoder behavior")
    event = observed["trace"][0]
    candidates, selected = event["candidates"], event["positions"]
    logits = predictor(torch.tensor([event["state"]])).requires_grad_()
    old_logits = logits.detach().clone()
    idx = candidates.index(selected[0])
    teacher = target_for_reconstructed(cache, event["state"], candidates, idx)
    value = confidence_loss(logits, candidates, 0, teacher, "mse")
    value.backward()
    if not torch.isfinite(logits.grad).all():
        raise RuntimeError("Nonfinite selector gradient")
    torch.testing.assert_close(logits.detach(), old_logits, rtol=0, atol=0)


def flag(name):
    try:
        return sys.argv[sys.argv.index(name) + 1]
    except (ValueError, IndexError):
        raise ValueError(f"Missing worker flag {name}") from None


def mine_worker():
    from . import decoding

    mode = os.environ["CL4DLM_CONF_MODE"]
    if mode not in MODES:
        raise ValueError("Unknown confidence mode")
    action = sys.argv[1]
    rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    if world != 8:
        raise ValueError("Expected eight workers")
    cache_path = os.environ.get("CL4DLM_CONF_CACHE")
    if action != "mine":
        raise ValueError(f"Unexpected worker action {action}")
    mine = io.read_json(io.runtime(flag("--job")))
    job = io.read_json(io.runtime(mine["stage_job"]))
    if job.get("confidence_match") != {"version": VERSION, "mode": mode}:
        raise ValueError("Worker mode disagrees with frozen training job")
    folder = io.runtime(cache_path)
    from .mining_journal import MiningJournal

    cache = {}
    journal = MiningJournal(
        io.runtime(flag("--job")), folder, rank, world, cache, sys.modules[__name__]
    )
    wrapped = recording_decoder(decoding, cache)
    with patch.object(decoding, "decode", wrapped):
        base.main(mining_journal=journal)
    journal.finish()
    print(f"[confidence mine rank={rank}] {journal.count} examples committed", flush=True)


# Bind accepted states to their original cache before training


def validate_gate_rows(rows, size):
    if len(rows) != size:
        raise ValueError("Gated pool does not cover the replay buffer")
    chosen = []
    for i, row in enumerate(rows):
        flag = row.get("gate_accepted")
        if type(flag) is not bool or flag != bool(any(row["eligible"])):
            raise ValueError(f"Gate eligibility mismatch at {i}")
        if flag:
            chosen.append(i)
    return chosen


def gate_binding(pool, job, cache):
    """Bind both complete mining targets and exact gated pool to training."""
    pool, job, cache = map(Path, (pool, job, cache))
    full_pool = pool.parent / "full_hybrid/trajectories.jsonl"
    marker = cache / "complete.json"
    record = io.read_json(marker)["binding"]
    if (
        record["version"] != VERSION
        or record["pool_sha256"] != io.digest(full_pool)
        or record["job_sha256"] != io.digest(job)
    ):
        raise ValueError("Full confidence cache binding changed")
    for i in range(8):
        name = f"rank-{i}.json"
        if record["shards"][name] != io.digest(cache / name):
            raise ValueError(f"Confidence shard changed: {name}")
    return {
        "version": GATED_VERSION,
        "gated_pool_sha256": io.digest(pool),
        "job_sha256": io.digest(job),
        "full_cache_manifest_sha256": io.digest(marker),
        "gate_job_sha256": io.digest(pool.parent / "gate_job.json"),
        "decisions_sha256": io.digest(pool.parent / "decisions.jsonl"),
        "native_sha256": io.digest(pool.parent / "native.jsonl"),
        "gate_summary_sha256": io.digest(pool.parent / "summary.json"),
    }


def train_interval(args, targets, chosen):
    if not chosen:
        args.pool = None
    calls = base.train_segment(args, targets=targets, accepted=chosen)
    if bool(calls) != bool(chosen):
        raise RuntimeError("Selector supervision does not match the corrective pool")
    return calls


def train_worker():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("train",))
    parser.add_argument("--job", required=True)
    parser.add_argument("--begin-update", dest="start", type=int, required=True)
    parser.add_argument("--stop", type=int, required=True)
    parser.add_argument("--pool")
    args = parser.parse_args()
    mode = os.environ["CL4DLM_CONF_MODE"]
    rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    if world != 8 or mode not in MODES:
        raise ValueError("Expected eight workers and MSE mode")
    job_path = io.runtime(args.job)
    job = io.read_json(job_path)
    if (
        job.get("confidence_match") != {"version": VERSION, "mode": mode}
        or job.get("gated_confidence") != GATED_VERSION
    ):
        raise ValueError("Wrong frozen gated confidence job")
    cache_path = os.environ.get("CL4DLM_CONF_CACHE")
    if bool(args.pool) != bool(cache_path):
        raise ValueError("Supply gated pool and confidence cache together")
    pool = io.runtime(args.pool) if args.pool else None
    supplied_pool = args.pool
    chosen, targets, binding_hash = [], {}, None
    if pool is not None:
        folder = io.runtime(cache_path)
        marker = folder / "gated_complete.json"
        chosen = validate_gate_rows(io.read_rows(pool), job["memory_size"])
        record = io.read_json(marker)
        if record["binding"] != gate_binding(pool, job_path, folder) or record["accepted"] != len(
            chosen
        ):
            raise ValueError("Gated confidence target cache is not bound to this pool")
        binding_hash = io.digest(marker)
        if chosen:
            targets = load_targets(folder, world)
    calls = train_interval(args, targets, chosen)
    folder = io.runtime(base.checkpoint(job, args.stop))
    io.write_json(
        folder / f"gated-confidence-rank-{rank}.json",
        {
            "version": GATED_VERSION,
            "mode": mode,
            "rank": rank,
            "update": args.stop,
            "accepted": len(chosen),
            "loss_calls": calls,
            "cache_manifest_sha256": binding_hash,
            "pool": supplied_pool,
        },
    )
    print(
        f"[gated confidence train rank={rank}] mode={mode}; "
        f"accepted={len(chosen)}; loss_calls={calls}",
        flush=True,
    )


def main():
    action = sys.argv[1] if len(sys.argv) > 1 else None
    if action == "mine":
        mine_worker()
    elif action == "train":
        train_worker()
    else:
        raise ValueError(f"Unexpected worker action {action}")


if __name__ == "__main__":
    main()
