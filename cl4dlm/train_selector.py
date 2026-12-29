"""Matched replay, corrective supervision and hybrid trajectory mining."""

import argparse
import gc
import math
import os
import random
import sys
import traceback
from types import SimpleNamespace

from . import benchmarks, io
from .sft import epoch_batches, learning_rate_at_update, make_example

VERSION = "cosi-selector-v1"


def boundaries(total, frequency=8):
    if not 1 <= frequency <= total:
        raise ValueError("Invalid refresh frequency")
    return [math.ceil(k * total / frequency) for k in range(1, frequency + 1)]


def cycle_indices(size, batch, seed, update):
    """Continuous shuffled traversals; update is one-based, globally indexed."""
    if min(size, batch, update) < 1:
        raise ValueError("Invalid cyclic sampler arguments")
    answer, permutations = [], {}
    for offset in range((update - 1) * batch, update * batch):
        cycle, index = divmod(offset, size)
        if cycle not in permutations:
            order = list(range(size))
            random.Random(seed + 104729 * (cycle + 1)).shuffle(order)
            permutations[cycle] = order
        answer.append(permutations[cycle][index])
    return answer


def updates(job):
    task, recipe = job["task"], job["recipe"]
    return task["epochs"] * math.ceil(
        task["train_count"] / (recipe["world_size"] * recipe["accumulation"])
    )


def checkpoint(job, update):
    name = (
        f"checkpoint-{job['task']['epochs']}" if update == updates(job) else f"refresh-{update:04d}"
    )
    return io.runtime(job["train_dir"]) / name


def reconstruct(trajectory, step):
    """State BEFORE action `step`; positions are response-relative."""
    if not 0 <= step < len(trajectory["actions"]):
        raise ValueError("Invalid trajectory step")

    length = trajectory.get("gen_length", 512)
    if length not in (256, 512) or len(trajectory["actions"]) > length:
        raise ValueError("Invalid trajectory length")
    ids = list(trajectory["prompt_ids"]) + [trajectory["mask_id"]] * length
    offset = len(trajectory["prompt_ids"])

    for position, token in trajectory["actions"][:step]:
        ids[offset + position] = token

    block_start = offset + (step // 32) * 32
    candidates = [
        position
        for position in range(block_start, block_start + 32)
        if ids[position] == trajectory["mask_id"]
    ]
    selected = offset + trajectory["actions"][step][0]

    if selected not in candidates:
        raise ValueError("Selected position is not currently masked")

    return ids, candidates, candidates.index(selected)


def compact(index, entry, result, valid, mask_id, length=512):
    trace = result["trace"]
    n = len(trace)

    if n != 32 * result["completed_blocks"] or len(valid) != n:
        raise ValueError("Incomplete captured trajectory")

    prompt = entry["row"]["prompt_ids"]
    actions = []
    eligible = [[] for _ in range(n // 32)]
    if length not in (256, 512) or not 1 <= result["completed_blocks"] <= length // 32:
        raise ValueError("Invalid number of completed blocks")
    state = list(prompt) + [mask_id] * length

    for step, event in enumerate(trace):
        if (
            event["block"] != step // 32
            or event["step"] != step % 32
            or not event["guided"]
            or event["state"] != state
            or len(event["positions"]) != 1
            or len(event["targets"]) != 1
        ):
            raise ValueError("Trace does not match monotone full-block decoding")

        position = event["positions"][0]
        token = event["targets"][0]
        start = len(prompt) + (step // 32) * 32
        candidates = [i for i in range(start, start + 32) if state[i] == mask_id]

        if event["candidates"] != candidates or position not in candidates or token == mask_id:
            raise ValueError("Invalid recorded commit")

        actions.append([position - len(prompt), token])

        if valid[step]:
            eligible[step // 32].append(step)

        state[position] = token

    if result["calls"] != {"predictor": n, "selector": n}:
        raise ValueError("Historical guidance did not cover every executed step")

    return {
        **({"gen_length": length} if length == 256 else {}),
        "index": index,
        "id": entry["row"]["id"],
        "task_id": entry["task_id"],
        "prompt_ids": prompt,
        "mask_id": mask_id,
        "actions": actions,
        "eligible": eligible,
        "calls": result["calls"],
    }


def selection_statistics(logits, candidates, selected, mask_id, stops, defer=True):
    """Validity, positive margin and disagreement for logging only."""
    import torch

    rows = logits[0, candidates].float()
    excluded = torch.arange(rows.shape[-1], device=rows.device).eq(mask_id)
    rows = rows.masked_fill(excluded[None, :], -torch.inf)

    proposals = rows.detach().argmax(-1)
    scores = rows.gather(1, proposals[:, None]).squeeze(1) - rows.logsumexp(-1)

    if not torch.isfinite(scores).all():
        raise FloatingPointError("Nonfinite selector confidences")

    eligible = torch.ones_like(proposals, dtype=torch.bool)

    if defer:
        eligible &= ~torch.isin(proposals, torch.tensor(stops, device=rows.device))

    if int(eligible.sum()) < 2 or not bool(eligible[selected]):
        return (0.0, 0.0, 0.0)

    other = eligible.clone()
    other[selected] = False

    loss = (scores[other].max() - scores[selected]).relu()
    native = scores.masked_fill(~eligible, -torch.inf).argmax()

    return (1.0, float(loss.detach() > 0), float(native != selected))


def cpu_tree(value):
    import torch

    if isinstance(value, torch.Tensor):
        return value.detach().cpu()
    if isinstance(value, dict):
        return {key: cpu_tree(item) for key, item in value.items()}
    if isinstance(value, list):
        return [cpu_tree(item) for item in value]
    if isinstance(value, tuple):
        return tuple(cpu_tree(item) for item in value)
    return value


def snapshot_and_release_optimizer(optimizer, *, rank, save_continuation):
    """Snapshot AdamW state on CPU, then free it on every GPU rank.

    At a refresh boundary the optimizer is re-created in the next torchrun
    process. Only rank 0 needs to serialize its synchronized AdamW moments.
    """
    optimizer.zero_grad(set_to_none=True)

    snapshot = cpu_tree(optimizer.state_dict()) if rank == 0 and save_continuation else None

    optimizer.state.clear()
    return snapshot


def _gpu_memory(label, rank, device):
    """Log per-rank CUDA memory, including device-wide free memory."""
    import torch

    if device.type != "cuda":
        return

    free, total = torch.cuda.mem_get_info(device)
    mb = 1024**2

    print(
        f"[selector-memory rank={rank}] {label} "
        f"allocated={torch.cuda.memory_allocated(device) / mb:.0f}MiB "
        f"reserved={torch.cuda.memory_reserved(device) / mb:.0f}MiB "
        f"peak_allocated={torch.cuda.max_memory_allocated(device) / mb:.0f}MiB "
        f"device_free={free / mb:.0f}MiB total={total / mb:.0f}MiB",
        flush=True,
    )


def train_segment(args, *, targets=None, accepted=()):
    calls = 0
    import torch
    import torch.distributed as dist

    from .checkpoints import inspect_initial_adapter
    from .confidence import confidence_loss, target_for_reconstructed
    from .distributed import (
        average_gradients,
        barrier,
        broadcast_trainable,
        cleanup,
        setup,
    )
    from .modeling import activate, load_model, save_adapter
    from .replay import load_memory
    from .sft import denoising_loss, zero_loss
    from .train import (
        initialize_run_directory,
        make_record,
        validate_lora,
        validate_trainable,
    )

    job = io.read_json(io.runtime(args.job))
    task, recipe = job["task"], job["recipe"]
    cfg = io.config(task["config"])

    for key in ("model", "decode", "max_prompt_tokens"):
        if cfg[key] != task["settings"][key]:
            raise ValueError(f"Changed task configuration: {key}")

    validate_lora(cfg)

    length = cfg["decode"]["gen_length"]
    if tuple(cfg["decode"][key] for key in ("gen_length", "block_length", "steps")) not in (
        (512, 32, 512),
        (256, 32, 256),
    ):
        raise ValueError("Invalid decoding schedule")

    manifest, current, _, primary, secondary = benchmarks.task_rows(task)
    memory, _ = load_memory(io.runtime(job["memory"]), job["memory_size"], task["id"])

    total, start, stop = updates(job), args.start, args.stop

    if not 0 <= start < stop <= total:
        raise ValueError("Invalid optimizer-update segment")

    pool = io.read_rows(io.runtime(args.pool)) if args.pool else None

    if pool is not None:
        if (
            not accepted
            or not targets
            or list(accepted)
            != [i for i, row in enumerate(pool) if row.get("gate_accepted") is True]
        ):
            raise ValueError("Expected accepted trajectories and frozen targets")
        if len(pool) != len(memory):
            raise ValueError("Pool must retain every buffer example")

        for i, (trajectory, item) in enumerate(zip(pool, memory)):
            if (
                trajectory.get("gen_length", 512) != length
                or trajectory["index"] != i
                or trajectory["id"] != item["row"]["id"]
                or trajectory["task_id"] != item["task_id"]
                or trajectory["prompt_ids"] != item["row"]["prompt_ids"]
            ):
                raise ValueError("Trajectory/buffer alignment failure")

    if pool is not None and any(not any(pool[i]["eligible"]) for i in accepted):
        raise ValueError("Accepted trajectory has no eligible positions")
    if job["beta"] == 0 and pool is not None:
        raise ValueError("beta=0 must not use a trajectory pool")

    rank, world, device = setup()
    optimizer = None

    try:
        if world != recipe["world_size"] or world != 8 or recipe["accumulation"] != 2:
            raise ValueError("Requires eight GPUs and global current batch 16")

        run = io.runtime(job["train_dir"])
        present = [(run / "run.json").exists() if rank == 0 else None]
        dist.broadcast_object_list(present, src=0, device=device)

        if not present[0]:
            if start:
                raise ValueError("Cannot resume without training metadata")

            initial = inspect_initial_adapter(job["init_adapter"], cfg["model"])

            options = SimpleNamespace(
                **{key: value for key, value in recipe.items() if key != "world_size"},
                dataset="prepared",
                task=task["id"],
                prepared_dir=task["settings"]["data_dir"],
                seed=job["seed"],
                epochs=task["epochs"],
                train_limit=0,
                stress_longest=False,
                eval_limit=0,
                skip_final_eval=True,
            )

            record = make_record(
                cfg,
                manifest,
                options,
                world,
                len(current),
                primary,
                secondary,
                source_adapter=initial,
            )
            record["objective"] = (
                "L_task + alpha*L_replay + beta*L_selector (gated log-MSE)"
                if job["beta"]
                else "L_task + alpha*L_replay"
            )
            record["selector_experiment"] = job

            initialize_run_directory(
                run, record, {"stage": task["name"], "updates": total}, rank, dist, device
            )

        barrier()

        record = io.read_json(run / "run.json")

        if record.get("selector_experiment") != job or record["total_updates"] != total:
            raise ValueError("Existing run has different scientific settings")

        parent = checkpoint(job, start) if start else io.runtime(job["init_adapter"])

        torch.manual_seed(job["seed"])

        model, tokenizer = load_model(cfg["model"], device, adapter_dir=parent)
        activate(model, "current", training=True)

        named = [
            (name, parameter)
            for name, parameter in model.named_parameters()
            if parameter.requires_grad
        ]

        validate_trainable(named, cfg)
        broadcast_trainable(named)

        optimizer = torch.optim.AdamW(
            [parameter for _, parameter in named],
            lr=recipe["lr"],
            weight_decay=recipe["weight_decay"],
            foreach=False,
        )

        if start:
            saved = torch.load(parent / "optimizer.pt", map_location="cpu", weights_only=True)

            if saved["update"] != start or saved["run_id"] != record["run_id"]:
                raise ValueError("Wrong optimizer continuation")

            optimizer.load_state_dict(saved["optimizer"])
            del saved

        torch.cuda.reset_peak_memory_stats(device)

        per_epoch = math.ceil(len(current) / 16)
        batches = {
            epoch: epoch_batches(len(current), world, 2, job["seed"], epoch)
            for epoch in range(1, task["epochs"] + 1)
        }

        mask_id = tokenizer.mask_token_id
        stops = (tokenizer.eos_token_id, tokenizer.eot_token_id)
        stats = torch.zeros(7, dtype=torch.float64, device=device)
        logged = 0

        def mdlm(row, reference_seed, corruption_seed):
            reference = random.Random(reference_seed).randrange(len(row["targets"]))
            ids, labels, _ = make_example(row, tokenizer, length, reference)

            if len(ids) > 4096:
                raise ValueError("Training sequence exceeds 4096 tokens")

            return denoising_loss(
                model,
                torch.tensor([ids], device=device),
                torch.tensor([labels], device=device),
                mask_id,
                generator=torch.Generator(device=device).manual_seed(corruption_seed),
            )

        for step in range(start + 1, stop + 1):
            epoch, batch_index = divmod(step - 1, per_epoch)
            epoch += 1
            batch = batches[epoch][batch_index]

            lr = learning_rate_at_update(
                step, total, record["warmup_updates"], recipe["lr"], recipe["min_lr"]
            )

            for group in optimizer.param_groups:
                group["lr"] = lr

            optimizer.zero_grad(set_to_none=True)
            values = torch.zeros_like(stats)

            for slot in range(rank, len(batch), world):
                position = batch_index * 16 + slot

                loss = mdlm(
                    current[batch[slot]],
                    job["seed"] + 961748941 * epoch + position,
                    job["seed"] + 1000003 * (epoch * len(current) + position),
                )

                scale = world / len(batch)
                (loss * scale).backward()
                values[0] += loss.detach().double() * scale

            # Replay cycles through every row, including rows rejected by the gate.
            if job["alpha"] > 0:
                chosen = cycle_indices(len(memory), 8, job["seed"] + 1009, step)

                loss = mdlm(
                    memory[chosen[rank]]["row"],
                    job["seed"] + 32452843 * step + rank,
                    job["seed"] + 49979687 * (step * 8 + rank),
                )

                (job["alpha"] * loss).backward()
                values[1] = loss.detach().double()

            # Only the selector term draws from accepted trajectories.
            if job["beta"] > 0 and pool is not None:
                chosen = cycle_indices(len(accepted), 8, job["seed"] + 2003, step - start)
                trajectory = pool[accepted[chosen[rank]]]

                nonempty = [block for block, states in enumerate(trajectory["eligible"]) if states]

                if nonempty:
                    rng = random.Random(job["seed"] + 67867967 * step + rank)
                    sampled_step = rng.choice(trajectory["eligible"][rng.choice(nonempty)])

                    ids, candidates, selected = reconstruct(trajectory, sampled_step)

                    logits = model(
                        input_ids=torch.tensor([ids], device=device), use_cache=False
                    ).logits

                    teacher = target_for_reconstructed(targets, ids, candidates, selected)
                    loss = confidence_loss(logits, candidates, mask_id, teacher, "mse")
                    with torch.no_grad():
                        diagnostic = selection_statistics(
                            logits,
                            candidates,
                            selected,
                            mask_id,
                            stops,
                            cfg["decode"].get("defer_stop_tokens", False),
                        )
                    calls += 1

                    (job["beta"] * loss).backward()
                    values[2] = loss.detach().double()
                    values[3:6] = torch.tensor(diagnostic, device=device)
                    del logits, loss

                else:
                    (job["beta"] * zero_loss(model)).backward()

            finite = torch.isfinite(values).all().to(torch.int32)
            dist.all_reduce(finite, op=dist.ReduceOp.MIN)

            gradients_ok = average_gradients(named)

            if not bool(finite) or not gradients_ok:
                raise FloatingPointError(f"Nonfinite loss/gradient at update {step}")

            norm = torch.nn.utils.clip_grad_norm_(
                [parameter for _, parameter in named], recipe["max_grad_norm"]
            )

            if not torch.isfinite(norm):
                raise FloatingPointError("Nonfinite gradient norm")

            optimizer.step()
            values[6] = norm.detach().double()

            stats += values
            logged += 1

            if step % 25 == 0 or step == stop:
                dist.all_reduce(stats)

                if rank == 0:
                    mean = (stats / (world * logged)).tolist()

                    entry = {
                        "update": step,
                        "total": total,
                        "task": mean[0],
                        "replay": mean[1],
                        "selector": mean[2],
                        "valid_fraction": mean[3],
                        "positive_fraction": mean[4],
                        "disagreement": mean[5],
                        "grad_norm": mean[6],
                        "lr": lr,
                        "pool_active": pool is not None,
                    }
                    print(entry, flush=True)

                    path = run / f"log_{start:04d}_{stop:04d}.jsonl"
                    previous = io.read_rows(path) if path.exists() else []
                    io.write_rows(path, previous + [entry])

                stats.zero_()
                logged = 0

                if pool is not None:
                    # This update is complete. Release gradients and
                    # cached activation blocks before later collectives.
                    optimizer.zero_grad(set_to_none=True)
                    torch.cuda.empty_cache()

        # Surface asynchronous CUDA errors here, instead of allowing
        # an earlier failure to appear only in NCCL cleanup.
        torch.cuda.synchronize(device)

        # Preserve AdamW continuation on CPU and release optimizer
        # GPU state on ALL ranks before the final barriers.
        cpu_optimizer = snapshot_and_release_optimizer(
            optimizer, rank=rank, save_continuation=(stop < total)
        )

        gc.collect()
        torch.cuda.empty_cache()

        _gpu_memory(f"before final barrier, update={stop}", rank, device)

        barrier()

        if rank == 0:
            folder = checkpoint(job, stop)
            folder.mkdir(parents=True, exist_ok=False)
            save_adapter(model, folder)

            if stop < total:
                torch.save(
                    {"update": stop, "run_id": record["run_id"], "optimizer": cpu_optimizer},
                    folder / "optimizer.pt",
                )

            io.write_json(
                folder / "complete.json",
                {
                    "format": VERSION,
                    "step": task["epochs"],
                    "update": stop,
                    "run_id": record["run_id"],
                    "pool": args.pool,
                },
            )
            del cpu_optimizer

        gc.collect()
        torch.cuda.empty_cache()

        _gpu_memory(f"after checkpoint, update={stop}", rank, device)

        barrier()
        return calls

    finally:
        # Do not let an NCCL cleanup failure hide an original error.
        already_failing = sys.exc_info()[0] is not None

        if optimizer is not None:
            optimizer.zero_grad(set_to_none=True)
            optimizer.state.clear()

        gc.collect()

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        try:
            cleanup()
        except Exception:
            print(f"[rank={rank}] distributed cleanup also failed:", flush=True)
            traceback.print_exc()

            if not already_failing:
                raise


def mine_worker(args, journal=None):
    import torch

    from .decoding import decode
    from .modeling import activate, load_adapter_into, load_model

    job = io.read_json(io.runtime(args.job))
    stage = io.read_json(io.runtime(job["stage_job"]))
    memory = io.read_rows(io.runtime(stage["memory"]))

    rank = int(os.environ["RANK"])
    world = int(os.environ["WORLD_SIZE"])
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)

    indices = list(range(len(memory)))[rank::world]
    shard = io.runtime(job["out"]) / f"rank-{rank}.jsonl"
    saved = (
        journal.load(indices, memory)
        if journal is not None
        else (io.read_rows(shard) if shard.exists() else [])
    )

    if [row["index"] for row in saved] != indices[: len(saved)]:
        raise ValueError("Invalid mining resume prefix")

    if len(saved) == len(indices):
        return

    cfg = stage["task"]["settings"]
    model, tokenizer = load_model(
        {**cfg["model"], "gradient_checkpointing": False},
        device,
        adapter_dir=io.runtime(job["teacher"]),
    )
    activate(model, "current", training=False)

    parameters = [
        (name, parameter)
        for name, parameter in model.named_parameters()
        if "lora_" in name and ".current." in name
    ]

    snapshots = {"current": [parameter.detach().clone() for _, parameter in parameters]}

    shared = {}
    for task_id, path in stage["histories"].items():
        if path in shared:
            snapshots[task_id] = shared[path]
            continue
        load_adapter_into(model, io.runtime(path), adapter="current")
        now = dict(model.named_parameters())

        if any(now[name] is not parameter for name, parameter in parameters):
            raise RuntimeError("Adapter loading replaced parameters")

        snapshots[task_id] = [parameter.detach().clone() for _, parameter in parameters]

        if cfg["decode"]["gen_length"] == 256:
            shared[path] = snapshots[task_id]

    activate(model, "current", training=False)
    active = None

    def logits(label, state):
        nonlocal active

        if active != label:
            for (_, parameter), value in zip(parameters, snapshots[label]):
                parameter.copy_(value)
            active = label

        return model(input_ids=state, use_cache=False).logits

    with torch.inference_mode():
        for index in indices[len(saved) :]:
            item = memory[index]
            prompt = torch.tensor(item["row"]["prompt_ids"], device=device)
            flags = []

            def observe(scores, selected, count):
                flags.append(
                    count == 1
                    and int(torch.isfinite(scores).sum()) >= 2
                    and bool(torch.isfinite(scores[selected]).all())
                )

            options = {
                "mask_id": tokenizer.mask_token_id,
                "eos_id": (tokenizer.eos_token_id, tokenizer.eot_token_id),
                **cfg["decode"],
            }

            if stage.get("smoke"):
                native = decode(prompt, lambda z: logits("current", z), **options)
                identity = decode(
                    prompt,
                    lambda z: logits("current", z),
                    select=lambda z: logits("current", z),
                    **options,
                )

                if native["token_ids"] != identity["token_ids"]:
                    raise RuntimeError("Same-selector identity parity failed")

            result = decode(
                prompt,
                lambda z: logits("current", z),
                select=lambda z: logits(item["task_id"], z),
                capture=True,
                decision_observer=observe,
                **options,
            )

            record = compact(
                index, item, result, flags, tokenizer.mask_token_id, cfg["decode"]["gen_length"]
            )
            record["prediction"] = tokenizer.decode(
                result["response_ids"], skip_special_tokens=True
            )
            saved.append(record)

            if journal is None:
                io.write_rows(shard, saved)
            else:
                journal.commit(record)
            print(f"[mine rank={rank}] {len(saved)}/{len(indices)} buffer examples", flush=True)


def main(mining_journal=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("train", "mine"))
    parser.add_argument("--job", required=True)
    parser.add_argument("--begin-update", dest="start", type=int, default=0)
    parser.add_argument("--stop", type=int, default=0)
    parser.add_argument("--pool")
    args = parser.parse_args()

    if args.action == "train":
        train_segment(args)
    else:
        mine_worker(args, journal=mining_journal)


if __name__ == "__main__":
    main()
