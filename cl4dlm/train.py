"""Whole-response masked denoising with a fresh optimizer per task."""

import argparse
import gc
import json
import platform
import random
import re
import time
import uuid

from . import io
from .benchmarks import load_dataset
from .checkpoints import inspect_initial_adapter
from .sft import epoch_batches, learning_rate_at_update, make_example, selected_training

VERSION = "cl4dlm-whole-response-sft-v1"

ATTENTION_TARGETS = ("q_proj", "k_proj", "v_proj", "attn_out")

BLOCK_TARGETS = ATTENTION_TARGETS + ("ff_proj", "up_proj", "ff_out")


def selected_lora_projections(cfg):
    """Allow only audited attention-only (4) or attention+FFN (7) LoRA."""
    target = cfg["model"]["targets"]

    if not isinstance(target, str):
        raise ValueError("A layer-scoped regex is required for LLaDA LoRA")

    pattern = re.compile(target)

    if pattern.fullmatch("model.transformer.ff_out"):
        raise ValueError("Vocabulary head must remain frozen")

    def selected_at(layer):
        return tuple(
            projection
            for projection in BLOCK_TARGETS
            if pattern.fullmatch(f"model.transformer.blocks.{layer}.{projection}")
        )

    selected = selected_at(0)

    if selected not in (ATTENTION_TARGETS, BLOCK_TARGETS):
        raise ValueError("LoRA must target either four attention or seven block projections")

    for layer in range(1, 32):
        if selected_at(layer) != selected:
            raise ValueError(f"Inconsistent LoRA projection coverage at layer {layer}")

    return selected


def validate_lora(cfg):
    """Enforce one of two audited LLaDA block-LoRA configurations."""
    model = cfg["model"]
    rank = model["lora_rank"]

    if not isinstance(rank, int) or rank < 1:
        raise ValueError("LoRA rank must be a positive integer")

    if model["lora_alpha"] != 2 * rank:
        raise ValueError("This configuration expects LoRA alpha = 2 * rank")

    selected_lora_projections(cfg)
    return rank


def validate_trainable(named, cfg):
    """Verify exactly one current A/B LoRA pair for each configured block."""
    projections = selected_lora_projections(cfg)

    expected = {(layer, projection) for layer in range(32) for projection in projections}

    found = {"A": set(), "B": set()}

    tensor_pattern = re.compile(
        r"model\.transformer\.blocks\.(\d+)\."
        r"([a-z_]+)\.lora_([AB])\.current\.weight$"
    )

    for name, _ in named:
        match = tensor_pattern.search(name)

        if match is None:
            raise RuntimeError(f"Unexpected trainable parameter: {name}")

        layer, projection, component = match.groups()
        key = (int(layer), projection)

        if key not in expected or key in found[component]:
            raise RuntimeError(f"Unexpected or duplicate LoRA parameter: {name}")

        found[component].add(key)

    if found["A"] != expected or found["B"] != expected:
        raise RuntimeError(
            f"Expected {len(expected)} current LoRA A/B pairs; "
            f"found A={len(found['A'])}, B={len(found['B'])}"
        )


def make_record(cfg, manifest, args, world, n, primary, secondary, source_adapter=None):
    updates_per_epoch = (n + world * args.accumulation - 1) // (world * args.accumulation)

    total_updates = args.epochs * updates_per_epoch
    warmup = int(total_updates * args.warmup_ratio + 0.5)

    if warmup >= total_updates:
        raise ValueError("Warmup must finish before training ends")

    core = {
        "version": VERSION,
        "dataset": args.dataset,
        "task": args.task,
        "prepared_dir": args.prepared_dir,
        "config": cfg,
        "data_manifest": manifest,
        "python": platform.python_version(),
        "seed": args.seed,
        "epochs": args.epochs,
        "world_size": world,
        "train_examples": n,
        "accumulation": args.accumulation,
        "global_batch": world * args.accumulation,
        "updates_per_epoch": updates_per_epoch,
        "total_updates": total_updates,
        "warmup_updates": warmup,
        "lr": args.lr,
        "min_lr": args.min_lr,
        "weight_decay": args.weight_decay,
        "warmup_ratio": args.warmup_ratio,
        "max_grad_norm": args.max_grad_norm,
        "train_limit": args.train_limit,
        "stress_longest": args.stress_longest,
        "eval_limit": args.eval_limit,
        "evaluation_subset_seed": 42,
        "primary_metric": primary,
        "secondary_metrics": secondary,
        "objective": ("Whole-response MDLM on content+EOT; MASK tail ignored"),
        "skip_final_eval": bool(getattr(args, "skip_final_eval", False)),
        "evaluation_epochs": ([] if getattr(args, "skip_final_eval", False) else [args.epochs]),
        "initialized_from_adapter": source_adapter,
    }

    return {**core, "run_id": str(uuid.uuid4())}


def initialize_run_directory(run, record, summary, rank, dist, device):
    """Initialize a run once and propagate startup failures to all ranks.

    Every worker must finish distributed initialization before rank zero
    creates the run directory. Otherwise slower workers can incorrectly
    reject a directory created by rank zero during the same launch.
    """
    error = None

    if rank == 0:
        try:
            run.mkdir(parents=True, exist_ok=False)
            io.write_json(run / "run.json", record)
            print(json.dumps(summary), flush=True)
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"

    status = [error]

    if dist.is_initialized():
        dist.broadcast_object_list(status, src=0, device=device)

    if status[0] is not None:
        raise RuntimeError(f"Failed to initialize training run: {status[0]}")


def train(args):
    import torch
    import torch.distributed as dist

    from .checkpoints import save_final
    from .distributed import (
        average_gradients,
        barrier,
        broadcast_trainable,
        cleanup,
        setup,
    )
    from .evaluate import evaluate_loaded, final_report, select_evaluation_rows
    from .modeling import activate, load_model
    from .sft import denoising_loss

    if args.log_every < 1:
        raise ValueError("--log-every must be a positive integer")

    if args.epochs < 1 or args.accumulation < 1 or args.max_grad_norm <= 0:
        raise ValueError("Invalid epochs/accumulation/clipping")

    if not 0 <= args.warmup_ratio < 1:
        raise ValueError("Warmup ratio must lie in [0,1)")

    if not (0 <= args.min_lr <= args.lr and args.lr > 0 and args.weight_decay >= 0):
        raise ValueError("Invalid learning rates or weight decay")

    if not 0 <= args.train_limit <= 64:
        raise ValueError("train-limit is for diagnostic subsets <= 64 only")

    if args.stress_longest and args.train_limit != 32:
        raise ValueError("--stress-longest requires --train-limit 32")

    cfg = io.config(args.config)
    validate_lora(cfg)

    source_adapter = (
        inspect_initial_adapter(args.init_adapter, cfg["model"]) if args.init_adapter else None
    )

    manifest, parts, primary, secondary = load_dataset(
        cfg, dataset=args.dataset, task=args.task, prepared_dir=args.prepared_dir
    )

    if args.stress_longest:
        selected = sorted(parts["train"], key=lambda r: len(r["prompt_ids"]), reverse=True)[:32]
    else:
        selected = selected_training(parts["train"], args.seed, args.train_limit)

    split = "diagnostic_train" if args.train_limit else "test"
    evaluation_rows = selected if args.train_limit else parts["test"]
    evaluation_rows = select_evaluation_rows(evaluation_rows, args.eval_limit)

    run = io.runtime(args.run_dir)

    # Distributed setup MUST precede run-directory creation.
    rank, world, device = setup()
    optimizer = None

    try:
        update_count = len(epoch_batches(len(selected), world, args.accumulation, args.seed, 1))

        record = make_record(
            cfg,
            manifest,
            args,
            world,
            len(selected),
            primary,
            secondary,
            source_adapter=source_adapter,
        )

        warmup = record["warmup_updates"]
        total_updates = record["total_updates"]

        initialize_run_directory(
            run,
            record,
            {
                "task": args.task,
                "train_n": len(selected),
                "eval_n": len(evaluation_rows),
                "epochs": args.epochs,
                "rank": cfg["model"]["lora_rank"],
                "global_batch": world * args.accumulation,
                "updates_per_epoch": update_count,
                "total_updates": total_updates,
                "warmup_updates": warmup,
                "weight_decay": args.weight_decay,
                "evaluation_epochs": (
                    [] if getattr(args, "skip_final_eval", False) else [args.epochs]
                ),
            },
            rank,
            dist,
            device,
        )

        barrier()

        torch.manual_seed(args.seed)

        model, tokenizer = load_model(
            cfg["model"], device, adapter_dir=(source_adapter["path"] if source_adapter else None)
        )

        activate(model, "current", training=True)

        named = [(name, p) for name, p in model.named_parameters() if p.requires_grad]

        validate_trainable(named, cfg)
        broadcast_trainable(named)

        optimizer = torch.optim.AdamW(
            [p for _, p in named], lr=args.lr, weight_decay=args.weight_decay, foreach=False
        )

        torch.cuda.reset_peak_memory_stats(device)

        for epoch in range(1, args.epochs + 1):
            batches = epoch_batches(len(selected), world, args.accumulation, args.seed, epoch)

            loss_sum = torch.zeros((), device=device, dtype=torch.float64)
            norm_sum = torch.zeros((), device=device, dtype=torch.float64)
            eligible = torch.zeros((), device=device, dtype=torch.float64)
            window_loss = torch.zeros((), device=device, dtype=torch.float64)
            window_norm = torch.zeros((), device=device, dtype=torch.float64)

            window_updates = 0
            first_lr = None
            last_lr = None
            epoch_start = time.monotonic()

            for batch_index, indices in enumerate(batches):
                step = (epoch - 1) * update_count + batch_index + 1

                lr = learning_rate_at_update(step, total_updates, warmup, args.lr, args.min_lr)

                for group in optimizer.param_groups:
                    group["lr"] = lr

                if first_lr is None:
                    first_lr = lr
                last_lr = lr

                activate(model, "current", training=True)
                optimizer.zero_grad(set_to_none=True)

                micro_loss = torch.zeros((), device=device, dtype=torch.float64)

                for micro in range(args.accumulation):
                    position = batch_index * world * args.accumulation + micro * world + rank
                    local_slot = micro * world + rank

                    if local_slot >= len(indices):
                        continue

                    row = selected[indices[local_slot]]

                    ref = random.Random(args.seed + 961748941 * epoch + position).randrange(
                        len(row["targets"])
                    )

                    ids, labels, n_targets = make_example(
                        row, tokenizer, cfg["decode"]["gen_length"], ref
                    )

                    if len(ids) > 4096:
                        raise ValueError("Input exceeds LLaDA's 4096-token context")

                    if sum(x != -100 for x in labels) != n_targets:
                        raise RuntimeError("Unexpected label coverage")

                    eligible += n_targets

                    generator = torch.Generator(device=device).manual_seed(
                        args.seed + 1000003 * (epoch * len(selected) + position)
                    )

                    loss = denoising_loss(
                        model,
                        torch.tensor([ids], device=device, dtype=torch.long),
                        torch.tensor([labels], device=device, dtype=torch.long),
                        tokenizer.mask_token_id,
                        generator=generator,
                    )

                    # Account for a partial final global batch.
                    scale = world / len(indices)
                    (loss * scale).backward()
                    micro_loss += loss.detach().double() * scale

                finite = torch.isfinite(micro_loss).to(torch.int32)

                if dist.is_initialized():
                    dist.all_reduce(finite, op=dist.ReduceOp.MIN)

                if not finite.item() or not average_gradients(named):
                    raise FloatingPointError(f"Nonfinite training gradient at update {step}")

                grad_norm = torch.nn.utils.clip_grad_norm_(
                    [p for _, p in named], args.max_grad_norm
                )

                if not torch.isfinite(grad_norm):
                    raise FloatingPointError(f"Nonfinite gradient norm at update {step}")

                optimizer.step()
                loss_sum += micro_loss
                norm_sum += grad_norm.detach().double()

                window_loss += micro_loss
                window_norm += grad_norm.detach().double()
                window_updates += 1

                if window_updates == args.log_every or batch_index + 1 == update_count:
                    stats = torch.stack((window_loss, window_norm))

                    if dist.is_initialized():
                        dist.all_reduce(stats, op=dist.ReduceOp.SUM)

                    if rank == 0:
                        elapsed = time.monotonic() - epoch_start
                        mean_loss = stats[0].item() / (world * window_updates)
                        mean_norm = stats[1].item() / (world * window_updates)

                        print(
                            f"[train] epoch={epoch}/{args.epochs} "
                            f"update={batch_index + 1}/{update_count} "
                            f"global_update={step}/{total_updates} "
                            f"loss_last_{window_updates}="
                            f"{mean_loss:.4f} "
                            f"grad_norm_last_{window_updates}="
                            f"{mean_norm:.4f} "
                            f"lr={lr:.3e} "
                            f"elapsed_epoch={elapsed:.0f}s",
                            flush=True,
                        )

                    window_loss.zero_()
                    window_norm.zero_()
                    window_updates = 0

            if dist.is_initialized():
                for tensor in (loss_sum, norm_sum, eligible):
                    dist.all_reduce(tensor, op=dist.ReduceOp.SUM)

            if rank == 0:
                log = {
                    "epoch": epoch,
                    "updates": epoch * update_count,
                    "mean_loss": (loss_sum.item() / (world * update_count)),
                    "mean_grad_norm": (norm_sum.item() / (world * update_count)),
                    "eligible_content_eot_tokens": int(eligible.item()),
                    "lr_first": first_lr,
                    "lr_last": last_lr,
                    "peak_reserved_gib_rank0": (torch.cuda.max_memory_reserved(device) / (2**30)),
                    "seconds": (time.monotonic() - epoch_start),
                }

                with (run / "training.jsonl").open("a", encoding="utf-8") as f:
                    f.write(json.dumps(log) + "\n")

                print(json.dumps(log), flush=True)

        if rank == 0:
            save_final(model, optimizer, run, args.epochs, record["run_id"])

        barrier()

        optimizer.zero_grad(set_to_none=True)
        optimizer.state.clear()
        gc.collect()
        torch.cuda.empty_cache()

        if args.skip_final_eval:
            if rank == 0:
                print(
                    json.dumps(
                        {
                            "status": "training_complete",
                            "checkpoint": str(run / f"checkpoint-{args.epochs}"),
                            "evaluation_skipped": True,
                        }
                    ),
                    flush=True,
                )
            barrier()
            return

        output = run / "evaluations" / split / str(args.epochs)

        evaluate_loaded(
            model,
            tokenizer,
            evaluation_rows,
            cfg,
            task=args.task,
            primary=primary,
            secondary=secondary,
            output_dir=output,
            rank=rank,
            world=world,
            device=device,
            checkpoint=str(run / f"checkpoint-{args.epochs}"),
            run_id=record["run_id"],
            log_every=args.log_every,
        )

        if rank == 0:
            print(
                json.dumps(
                    final_report(
                        run,
                        output,
                        task=args.task,
                        epoch=args.epochs,
                        primary=primary,
                        secondary=secondary,
                        weight_decay=args.weight_decay,
                        split=split,
                    ),
                    indent=2,
                ),
                flush=True,
            )

        barrier()

    finally:
        if optimizer is not None:
            optimizer.zero_grad(set_to_none=True)
            optimizer.state.clear()

        gc.collect()

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        cleanup()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--dataset", choices=("prepared",), default="prepared")
    parser.add_argument("--task", required=True)
    parser.add_argument("--prepared-dir")
    parser.add_argument("--run-dir", required=True)
    parser.add_argument(
        "--init-adapter",
        help=("Completed LoRA checkpoint; continue its current adapter with a fresh optimizer"),
    )
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--accumulation", type=int, default=2)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--min-lr", type=float, default=2e-6)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--warmup-ratio", type=float, default=0.05)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-limit", type=int, default=0)
    parser.add_argument(
        "--log-every",
        type=int,
        default=10,
        help=(
            "Print training progress every N optimizer updates; "
            "final evaluation every N examples per GPU"
        ),
    )
    parser.add_argument(
        "--eval-limit",
        type=int,
        default=0,
        help="0=full evaluation, otherwise deterministic subset",
    )
    parser.add_argument("--stress-longest", action="store_true")
    parser.add_argument(
        "--skip-final-eval",
        action="store_true",
        help=("Save the final LoRA checkpoint without automatic evaluation"),
    )

    train(parser.parse_args())


if __name__ == "__main__":
    main()
