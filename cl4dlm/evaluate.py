"""Native generation and validation of saved predictions and execution scores."""

import argparse
import json
import math
import time
from collections import Counter
from contextlib import nullcontext
from pathlib import Path

from . import benchmarks, io
from .benchmarks import load_dataset, score_prediction, select_rows


def select_evaluation_rows(rows, limit=0, seed=42):
    return select_rows(rows, limit=limit, seed=seed)


def evaluate_loaded(
    model,
    tokenizer,
    rows,
    cfg,
    *,
    task,
    primary,
    secondary,
    output_dir,
    rank,
    world,
    device,
    checkpoint=None,
    run_id=None,
    pretrained=False,
    log_every=10,
):
    """Generate each selected test example once; write a final completion summary."""
    import torch

    from .decoding import decode
    from .distributed import barrier, create_output_directory
    from .modeling import activate

    if log_every < 1:
        raise ValueError("--log-every must be a positive integer")

    output_dir = Path(output_dir)
    create_output_directory(output_dir, rank, device)

    activate(model, "current", training=False)
    stop_ids = (tokenizer.eos_token_id, tokenizer.eot_token_id)
    local = []
    start = time.monotonic()
    local_total = len(range(rank, len(rows), world))
    print(
        f"[eval rank={rank}] started: {local_total} local examples (total={len(rows)})", flush=True
    )
    context = model.disable_adapter() if pretrained else nullcontext()
    with torch.inference_mode(), context:
        for index in range(rank, len(rows), world):
            row = rows[index]
            prompt = torch.tensor(row["prompt_ids"], dtype=torch.long, device=device)
            generated = decode(
                prompt,
                lambda state: model(input_ids=state, use_cache=False).logits,
                mask_id=tokenizer.mask_token_id,
                eos_id=stop_ids,
                **cfg["decode"],
            )
            prediction = tokenizer.decode(generated["response_ids"], skip_special_tokens=True)
            all_tokens = generated["token_ids"]
            n = len(generated["response_ids"])
            ending = all_tokens[n] if n < len(all_tokens) else None
            local.append(
                {
                    "id": row["id"],
                    "index": index,
                    "prompt_ids": row["prompt_ids"],
                    "prediction": prediction,
                    "references": row["references"],
                    "scores": score_prediction(prediction, row["references"], primary, secondary),
                    "response_tokens": n,
                    "predictor_calls": generated["calls"]["predictor"],
                    "stop_type": (
                        "EOT"
                        if ending == tokenizer.eot_token_id
                        else "EOS"
                        if ending == tokenizer.eos_token_id
                        else "none"
                    ),
                }
            )
            completed = len(local)
            if completed % log_every == 0 or completed == local_total:
                print(
                    f"[eval rank={rank}] completed={completed}/{local_total} "
                    f"elapsed={time.monotonic() - start:.0f}s",
                    flush=True,
                )

    io.write_rows(output_dir / f"rank-{rank}.jsonl", local)
    print(f"[eval rank={rank}] saved={len(local)}", flush=True)
    barrier()
    if rank == 0:
        combined = [
            row for r in range(world) for row in io.read_rows(output_dir / f"rank-{r}.jsonl")
        ]
        combined.sort(key=lambda x: x["index"])
        if [row["index"] for row in combined] != list(range(len(rows))):
            raise RuntimeError("Missing or duplicate distributed evaluation rows")
        if any(row["id"] != rows[i]["id"] for i, row in enumerate(combined)):
            raise RuntimeError("Evaluation row identity mismatch")
        io.write_rows(output_dir / "predictions.jsonl", combined)
        metrics = [primary, *secondary]
        summary = {
            "task": task,
            "n": len(combined),
            "primary_metric": primary,
            "metrics": {
                metric: sum(row["scores"][metric] for row in combined) / len(combined)
                for metric in metrics
            },
            "scoring_status": "complete",
            "pretrained": bool(pretrained),
            "checkpoint": io.portable(checkpoint) if checkpoint else None,
            "run_id": run_id,
            "decoding": cfg["decode"],
            "mean_response_tokens": sum(row["response_tokens"] for row in combined) / len(combined),
            "mean_predictor_calls": sum(row["predictor_calls"] for row in combined) / len(combined),
            "stop_types": dict(Counter(row["stop_type"] for row in combined)),
            "empty_fraction": sum(not row["prediction"].strip() for row in combined)
            / len(combined),
            "seconds_rank0": time.monotonic() - start,
            "evaluation_ids": [r["id"] for r in combined],
            "evaluation_note": "Evaluation split may have been used for hyperparameter selection.",
        }
        io.write_json(output_dir / "summary.json", summary)
        print(json.dumps(summary, indent=2), flush=True)
    barrier()


def final_report(run, output_dir, *, task, epoch, primary, secondary, weight_decay, split="test"):
    """Summarize the final evaluation."""
    output_dir = Path(output_dir)
    summary = json.loads((output_dir / "summary.json").read_text())
    if summary["primary_metric"] != primary:
        raise ValueError("Unexpected primary evaluation metric")
    report = {
        "task": task,
        "split": split,
        "epoch": epoch,
        "n": summary["n"],
        "rouge_l": summary["metrics"].get("rouge_l"),
        "chrf_secondary": summary["metrics"].get("chrf"),
        "primary_metric": primary,
        "metrics": summary["metrics"],
        "weight_decay": weight_decay,
        "evaluation_epochs": [epoch],
        "baseline_evaluated_in_this_run": False,
        "checkpoint": summary.get("checkpoint"),
    }
    io.write_json(Path(run) / f"report_{split}.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--dataset", choices=["prepared"], default="prepared")
    parser.add_argument("--task", required=True)
    parser.add_argument("--prepared-dir")
    parser.add_argument("--eval-ids", help="JSON array of frozen test example IDs")
    parser.add_argument("--adapter", help="PEFT checkpoint directory; omit for pretrained")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument(
        "--log-every",
        type=int,
        default=10,
        help="Print progress every N completed examples per GPU",
    )
    parser.add_argument(
        "--eval-limit", type=int, default=0, help="0=full test, otherwise deterministic subset"
    )
    args = parser.parse_args()

    from .distributed import cleanup, setup
    from .modeling import load_model

    cfg = io.config(args.config)
    _, partitions, primary, secondary = load_dataset(
        cfg, dataset=args.dataset, task=args.task, prepared_dir=args.prepared_dir
    )
    evaluation_rows = select_rows(
        partitions["test"],
        limit=args.eval_limit,
        ids=io.read_json(args.eval_ids) if args.eval_ids else None,
    )
    out = io.runtime(args.output_dir)
    ckpt = io.runtime(args.adapter) if args.adapter else None
    if ckpt is not None:
        from .checkpoints import verify

        verify(ckpt)

    rank, world, device = setup()
    try:
        model, tokenizer = load_model(
            {**cfg["model"], "gradient_checkpointing": False}, device, adapter_dir=ckpt
        )
        evaluate_loaded(
            model,
            tokenizer,
            evaluation_rows,
            cfg,
            task=args.task,
            primary=primary,
            secondary=secondary,
            output_dir=out,
            rank=rank,
            world=world,
            device=device,
            checkpoint=ckpt,
            pretrained=ckpt is None,
            log_every=args.log_every,
        )
    finally:
        cleanup()


# Check a saved result before reusing it


def same_path(value, expected):
    return io.runtime(value) == Path(expected).resolve()


def verify_shards(folder, predictions, world=8):
    for rank in range(world):
        path = Path(folder) / f"rank-{rank}.jsonl"
        if io.read_rows(path) != predictions[rank::world]:
            raise ValueError(f"Worker predictions differ from merged results: {path}")


def verify_generation(folder, task, adapter, gold):
    """None means missing or a deliberately smaller evaluation; corrupt full is fatal."""
    folder = Path(folder)
    summary_path = folder / "summary.json"
    predictions_path = folder / "predictions.jsonl"
    if not summary_path.is_file():
        return None
    summary = io.read_json(summary_path)
    if summary.get("n") != len(gold):
        return None
    if not predictions_path.is_file():
        raise ValueError(f"Full evaluation missing predictions: {folder}")
    predictions = io.read_rows(predictions_path)
    verify_shards(folder, predictions)
    if (
        summary.get("task") != task["id"]
        or summary.get("pretrained") is not False
        or summary.get("scoring_status") != "complete"
        or summary.get("primary_metric") != task["metric"]
        or summary.get("decoding") != task["settings"]["decode"]
        or not summary.get("checkpoint")
        or not same_path(summary["checkpoint"], adapter)
        or len(predictions) != len(gold)
    ):
        raise ValueError(f"Untrusted full evaluation metadata: {folder}")
    if summary.get("evaluation_ids") != [r["id"] for r in gold]:
        raise ValueError(f"Full evaluation ID list changed: {folder}")
    _, _, _, metric, secondary = benchmarks.task_rows(task)
    for i, (pred, row) in enumerate(zip(predictions, gold)):
        if (
            pred.get("index") != i
            or pred.get("id") != row["id"]
            or pred.get("prompt_ids") != row["prompt_ids"]
            or pred.get("references") != row["references"]
            or not isinstance(pred.get("prediction"), str)
        ):
            raise ValueError(f"Full prediction alignment failure: {folder} row {i}")
    for name in (metric, *secondary):
        values = [float(r["scores"][name]) for r in predictions]
        if not all(math.isfinite(x) and 0 <= x <= 1 for x in values) or not math.isclose(
            sum(values) / len(values), float(summary["metrics"][name]), rel_tol=0, abs_tol=1e-10
        ):
            raise ValueError(f"Inconsistent {name} scores in {folder}")
    return summary


def verify_execution(folder, generation_folder, adapter, task):
    """Verify existing HumanEval pass@1 against EXACT generated predictions."""
    folder = Path(folder)
    summary_path = folder / "summary.json"
    results_path = folder / "results.jsonl"
    if not summary_path.is_file():
        return None
    if not results_path.is_file():
        raise ValueError(f"Missing HumanEval execution outcomes: {folder}")
    summary = io.read_json(summary_path)
    if (
        summary.get("complete_test") is not True
        or summary.get("gold_reference_check") is not False
        or summary.get("backend") != "rootless-bubblewrap-system-python"
        or summary.get("time_limit_seconds") != 10
        or summary.get("task") != task["id"]
    ):
        raise ValueError(f"Untrusted HumanEval execution metadata: {folder}")
    if summary.get("predictions_dir") and not same_path(
        summary["predictions_dir"], generation_folder
    ):
        raise ValueError(f"HumanEval execution bound to different predictions: {folder}")
    if summary.get("source_checkpoint") and not same_path(summary["source_checkpoint"], adapter):
        raise ValueError(f"HumanEval execution checkpoint mismatch: {folder}")
    predictions = io.read_rows(Path(generation_folder) / "predictions.jsonl")
    rows = io.read_rows(results_path)
    from .code_execution import read_suite

    _, gold, suites = read_suite(task["settings"]["data_dir"])
    ids = [r["id"] for r in gold]
    if (
        len(rows) != 164
        or len(predictions) != 164
        or len(suites) != 164
        or summary.get("evaluation_ids") != ids
    ):
        raise ValueError(f"Incomplete HumanEval binding: {folder}")
    for i, (run, pred, suite) in enumerate(zip(rows, predictions, suites)):
        if (
            run.get("id") != suite["id"]
            or pred.get("id") != suite["id"]
            or run.get("suite") != "humaneval"
            or type(run.get("passed")) is not bool
            or run.get("prediction") != pred.get("prediction")
        ):
            raise ValueError(f"HumanEval result/prediction mismatch: {folder} row {i}")
    stats = summary.get("results", {}).get("humaneval", {})
    passed = sum(row["passed"] for row in rows)
    if (
        set(summary["results"]) != {"humaneval"}
        or stats.get("n") != 164
        or stats.get("passed") != passed
        or not math.isclose(stats.get("pass_at_1", -1), passed / 164, rel_tol=0, abs_tol=1e-12)
    ):
        raise ValueError(f"Invalid HumanEval execution summary: {folder}")
    return 100 * passed / 164


if __name__ == "__main__":
    main()
