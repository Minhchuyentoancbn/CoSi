"""Multi-domain CoSi and matched experience replay."""

import argparse
import math
import os

from . import benchmarks, io, replay
from . import cosi_runtime as runtime
from . import evaluate as evaluation
from . import run_seqft as seq
from . import train_selector as base
from .code_execution import preflight


def aggregates(matrix):
    if not matrix:
        raise ValueError("Empty score matrix")
    means = [sum(row.values()) / len(row) for row in matrix]
    old = []
    seen = set()
    for i, row in enumerate(matrix):
        incoming = set(row) - seen
        if len(incoming) != 1 or not seen.issubset(row):
            raise ValueError("Expected a triangular seen-task score matrix")
        name = next(iter(incoming))
        if i < len(matrix) - 1:
            old.append(matrix[-1][name] - row[name])
        seen = set(row)
    return {
        "FA": means[-1],
        "CA": sum(means) / len(means),
        "BWT": sum(old) / len(old) if old else None,
    }


def validate_plan(plan):
    if plan["benchmark"] != "multidomain" or plan["order"] != ["math", "code", "cnn_dailymail"]:
        raise ValueError("CoSi gate currently supports only multidomain Order B")
    if plan["recipe"]["world_size"] != 8 or plan["recipe"]["accumulation"] != 2:
        raise ValueError("Training requires 8 GPUs and accumulation=2")
    for task in plan["tasks"]:
        decode = task["settings"]["decode"]
        if tuple(decode[k] for k in ("gen_length", "block_length", "steps")) != (512, 32, 512):
            raise ValueError("Multi-domain decoding requires 512/32/512")


def check_manifest(root, manifest):
    for rel, digest in manifest.items():
        if runtime.digest(root / rel) != digest:
            raise ValueError(f"Frozen input changed: {rel}")


def evaluate_row(plan, root, stage, source, adapter):
    """Native-only full evaluation; never reuse a mismatching checkpoint."""
    scores, evidence = {}, {}
    for task in plan["tasks"][: stage["stage"]]:
        name = task["name"]
        _, _, gold, _, _ = benchmarks.task_rows(task)
        ids = root / "full_eval_ids" / f"{name}.json"
        runtime.freeze(ids, task["evaluation_ids"])
        original = seq.stage_dir(source, stage) / "evaluations" / name
        dest = seq.stage_dir(root, stage) / "evaluations" / name
        generation, summary = None, None
        for candidate in dict.fromkeys((original, dest)):
            summary = evaluation.verify_generation(candidate, task, adapter, gold)
            if summary is not None:
                generation = candidate
                break
        if generation is None:
            if dest.exists():
                raise RuntimeError(f"Incomplete evaluation, inspect and remove only {dest}")
            runtime.launch(
                runtime.command(
                    "cl4dlm.evaluate",
                    [
                        "--config",
                        task["config"],
                        "--dataset",
                        "prepared",
                        "--task",
                        task["id"],
                        "--prepared-dir",
                        task["settings"]["data_dir"],
                        "--eval-ids",
                        ids,
                        "--adapter",
                        adapter,
                        "--output-dir",
                        dest,
                        "--log-every",
                        10,
                    ],
                ),
                dest.parent / f"eval_{name}_full.log",
            )
            generation = dest
            summary = evaluation.verify_generation(generation, task, adapter, gold)
            if summary is None:
                raise RuntimeError("Missing completed generation")
        evidence[name] = str(generation)
        if task.get("execution"):
            ex = seq.stage_dir(root, stage) / "execution"
            existing = seq.stage_dir(source, stage) / "execution"
            score = None
            for candidate in dict.fromkeys((ex, existing)):
                if not (candidate / "summary.json").exists():
                    continue
                try:
                    score = evaluation.verify_execution(candidate, generation, adapter, task)
                except ValueError:
                    if candidate == ex:
                        raise
                    continue
                if score is not None:
                    ex = candidate
                    break
            if score is None:
                if ex.exists():
                    raise RuntimeError(f"Incomplete execution, inspect and remove only {ex}")
                runtime.launch(
                    runtime.command(
                        "cl4dlm.code_execution",
                        [
                            "--prepared-dir",
                            task["settings"]["data_dir"],
                            "--predictions-dir",
                            generation,
                            "--output-dir",
                            ex,
                            "--temp-dir",
                            os.environ["TMPDIR"],
                            "--timeout",
                            10,
                            "--limit",
                            0,
                        ],
                        False,
                    ),
                    ex.parent / "execution_full.log",
                )
                score = evaluation.verify_execution(ex, generation, adapter, task)
                if score is None:
                    raise RuntimeError("Missing complete HumanEval outcomes")
            evidence["code_execution"] = str(ex)
        else:
            score = 100 * summary["metrics"][task["metric"]]
        scores[name] = score
    return scores, evidence


def train_stage(plan, root, task, previous, memory, cache, manifest, args):
    stage = seq.stage_dir(root, task)
    job = runtime.stage_job(
        plan,
        task,
        stage,
        previous,
        memory,
        frequency=args.frequency,
        replay_weight=args.replay_weight,
        selector_weight=args.selector_weight,
        size=args.memory_size,
        method=args.method,
    )
    job_path = stage / "job.json"
    runtime.freeze(job_path, job)
    runtime.freeze(
        stage / "teacher_policy.json",
        {
            "version": runtime.VERSION,
            "policy": "immediate_predecessor_only" if args.method == "cosi" else "none",
            "teacher": str(previous) if args.method == "cosi" else None,
            "for_replay_task": job["histories"],
            "outcome_gate": args.method == "cosi",
            "confidence_loss": "mse" if args.method == "cosi" else None,
            "f": args.frequency,
            "alpha_replay": job["alpha"],
            "alpha_selector": job["beta"],
        },
    )
    # Multi-domain ER used four checkpoint intervals with no mining.
    intervals = 4 if args.method == "er" and plan["benchmark"] == "multidomain" else args.frequency
    ends = base.boundaries(base.updates(job), intervals)
    begin, pool, targets, rounds = 0, None, None, []
    for end in ends:
        check_manifest(root, manifest)
        adapter = runtime.optimize(
            job_path, begin, end, pool, targets, args.method, root / "timing.jsonl"
        )
        if args.method == "cosi" and end != ends[-1]:
            pool, targets, stats = runtime.mine(
                job_path,
                adapter,
                stage / "pools" / f"update_{end:04d}",
                cache,
                root / "timing.jsonl",
                end,
            )
            rounds.append(
                {
                    "update": end,
                    "pool": str(pool),
                    "cache": str(targets),
                    "mining_checkpoint": str(adapter),
                    **stats,
                }
            )
            print(f"[CoSi {task['name']} refresh {end}] {stats}", flush=True)
        begin = end
    runtime.freeze(
        stage / "training_complete.json",
        {
            "version": runtime.VERSION,
            "checkpoint": str(adapter),
            "checkpoint_updates": ends,
            "teacher_map": job["histories"],
            "f": args.frequency,
            "input_sha256": manifest,
            "refreshes": rounds,
        },
    )
    return adapter, rounds


def run(args):
    if args.stream != "multidomain" or args.order not in ("order_b", "math,code,cnn_dailymail"):
        raise ValueError("CoSi currently supports only multidomain Order B")
    plan = benchmarks.plan(args.stream, args.order, args.seed)
    validate_plan(plan)
    if args.method == "er" and (args.frequency != 1 or args.selector_weight != 0):
        raise ValueError("ER requires no selector refreshes and no selector loss")
    if not 0 < args.replay_weight or (args.method == "cosi" and not 0 < args.selector_weight):
        raise ValueError("Positive loss weights required; use --method er for zero selector weight")
    if not math.isfinite(args.replay_weight) or not math.isfinite(args.selector_weight):
        raise ValueError("Nonfinite loss weight")
    for task in plan["tasks"][1:]:
        base.boundaries(base.updates({"task": task, "recipe": plan["recipe"]}), args.frequency)
    root = io.runtime(args.output_root)
    initial = io.runtime(args.initial_root)
    buffer_source = io.runtime(args.buffer_source) if args.buffer_source else None
    for source in (initial, buffer_source):
        if source is not None and (
            root == source or root.is_relative_to(source) or source.is_relative_to(root)
        ):
            raise ValueError("Output must not overlap any input run")
    preflight(io.runtime(os.environ["TMPDIR"]))
    if args.method == "cosi":
        from . import decoding

        runtime.confidence.check_live_contract(base, decoding)
    sources = runtime.source_hashes()
    with seq.run_lock(root):
        runtime.freeze(root / "sources.json", sources)
        runtime.freeze(root / "experiment.json", plan)
        first = plan["tasks"][0]
        if (initial / "experiment.json").exists() and io.read_json(
            initial / "experiment.json"
        ) != plan:
            raise ValueError("Initial run has a different frozen plan")
        if not args.prepare_only and not (seq.stage_dir(initial, first) / "train").exists():
            seq.run(plan, initial, 1)
        seq.check_train(initial, plan, first)
        previous = seq.checkpoint(initial, first).resolve()
        memories, cache, manifest = replay.prepare_multidomain(
            plan, root, args.memory_size, buffer_source
        )
        for task in plan["tasks"]:
            path = root / "full_eval_ids" / f"{task['name']}.json"
            runtime.freeze(path, task["evaluation_ids"])
            manifest[str(path.relative_to(root))] = runtime.digest(path)
        protocol = {
            "version": runtime.VERSION,
            "source_sha256": sources,
            "method": args.method,
            "initial_root": str(initial),
            "initial_checkpoint": str(previous),
            "initial_adapter_sha256": runtime.digest(previous / "adapter_model.safetensors"),
            "buffer_source": str(buffer_source) if buffer_source else None,
            "M": args.memory_size,
            "f": args.frequency,
            "alpha_replay": args.replay_weight,
            "alpha_selector": args.selector_weight if args.method == "cosi" else 0.0,
            "seed": args.seed,
            "outcome_gate": args.method == "cosi",
            "teacher_policy": "immediate_predecessor_only" if args.method == "cosi" else "none",
            "confidence_space": "log_probability_before_stop_deferral"
            if args.method == "cosi"
            else None,
            "selector_loss": "mse" if args.method == "cosi" else None,
            "input_sha256": manifest,
            "evaluation_counts": {t["name"]: len(t["evaluation_ids"]) for t in plan["tasks"]},
        }
        runtime.freeze(root / "protocol.json", protocol)
        if args.prepare_only:
            print(
                "PASS: verified initial checkpoint, data, replay buffers and protocol; no model training",
                flush=True,
            )
            return
        active = {1: (initial, previous)}
        rounds = {}
        for task in plan["tasks"][1:]:
            k = task["stage"]
            validation = root / "code_validation/unused_math_only.jsonl" if k == 2 else cache
            previous, rounds[task["name"]] = train_stage(
                plan, root, task, previous, memories[k - 1], validation, manifest, args
            )
            active[k] = (root, previous)
        matrix, evidence = [], []
        for task in plan["tasks"]:
            source, adapter = active[task["stage"]]
            scores, files = evaluate_row(plan, root, task, source, adapter)
            matrix.append(scores)
            evidence.append(files)
        runtime.freeze(
            root / "results.json",
            {
                **protocol,
                "matrix": matrix,
                "metrics": aggregates(matrix),
                "evidence": evidence,
                "checkpoints": {str(k): str(v[1]) for k, v in active.items()},
                "refreshes": rounds,
            },
        )
        print(aggregates(matrix), flush=True)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=("cosi", "er"), default="cosi")
    parser.add_argument("--stream", choices=benchmarks.FAMILIES, default="multidomain")
    parser.add_argument("--order", default="order_b")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--memory-size", type=int, choices=(100,), default=100)
    parser.add_argument(
        "--frequency",
        type=int,
        default=None,
        help="CoSi only: training intervals per replay stage (default 8)",
    )
    parser.add_argument("--replay-weight", type=float, default=1.0)
    parser.add_argument(
        "--selector-weight",
        type=float,
        default=None,
        help="CoSi only: selector-loss coefficient (default 1)",
    )
    parser.add_argument("--initial-root", required=True)
    parser.add_argument("--buffer-source", help="Optional existing frozen Math/Code memory root")
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args(argv)
    if args.method == "er":
        if args.frequency is not None or args.selector_weight is not None:
            parser.error("--frequency and --selector-weight are CoSi-only; omit them for ER")
        # Keep the existing job schema; f=1 is an internal scheduling constant.
        args.frequency = 1
        args.selector_weight = 0.0
    else:
        if args.frequency is None:
            args.frequency = 8
        if args.selector_weight is None:
            args.selector_weight = 1.0
    return args
