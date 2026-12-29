"""Full Spider-Stream continual learning: SeqFT, CoSi and matched ER."""

import argparse
import math
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

from . import benchmarks, io, replay, spider_data
from . import cosi_runtime as rt
from . import evaluate as evaluation
from . import run_cosi as cosi
from . import run_seqft as seq
from . import spider_runtime as sr
from . import train_selector as base
from .checkpoints import verify
from .spider_metrics import SpiderExecutionScorer

VERSION = "spider-stream-cl-filtered-v2"
EPOCHS = 40
M = 100
FREQUENCY = 8
TASKS = tuple(f"task_{i}" for i in range(11))
METHODS = ("seqft", "cosi", "er")
RECIPE = {
    "world_size": 8,
    "accumulation": 2,
    "lr": 2e-5,
    "min_lr": 2e-6,
    "weight_decay": 0.0,
    "warmup_ratio": 0.05,
    "max_grad_norm": 1.0,
}


def need(ok, message):
    if not ok:
        raise ValueError(message)


def fixed_rows(path, rows):
    sr.fixed_rows(path, rows)


def adapter_fingerprint(adapter):
    if adapter is None:
        return None
    verify(adapter)
    return {
        "path": str(adapter.resolve()),
        "files": {
            name: rt.digest(adapter / name)
            for name in ("adapter_model.safetensors", "adapter_config.json", "complete.json")
        },
    }


def build_plan(ctx, seed):
    cfg = ctx["config"]
    tasks = []
    for index, name in enumerate(TASKS):
        counts = ctx["filtered_counts"][name]
        train_count = counts["train"]
        test_count = counts["test"]
        task = {
            "stage": index + 1,
            "name": name,
            "id": name,
            "config": str(ctx["config_path"]),
            "settings": cfg,
            "epochs": EPOCHS,
            "train_count": train_count,
            "test_count": test_count,
            "metric": "exact",
            "eval_count": test_count,
            "scientific_metric": "EX-DB",
        }
        _, train, test, primary, secondary = benchmarks.task_rows(task)
        need(
            len(train) == train_count
            and len(test) == test_count
            and primary == "exact"
            and not secondary,
            "Unexpected prepared dataset",
        )
        need(
            not {r["source_id"] for r in train} & {r["source_id"] for r in test},
            "Training/test overlap",
        )
        task["evaluation_ids"] = [r["id"] for r in test]
        updates = base.updates({"task": task, "recipe": RECIPE})
        need(updates == EPOCHS * math.ceil(train_count / 16), "Wrong optimization budget")
        print(
            f"[plan] {name}: "
            f"train={train_count} "
            f"test={test_count} "
            f"epochs={EPOCHS} "
            f"updates={updates}",
            flush=True,
        )
        tasks.append(task)
    need(sum(t["train_count"] for t in tasks) == 5403, "Wrong filtered training size")
    need(sum(t["test_count"] for t in tasks) == 2717, "Wrong filtered test size")
    return {
        "format": VERSION,
        "benchmark": "spider-stream",
        "stream": "spider_perm_1",
        "order": list(TASKS),
        "seed": seed,
        "recipe": RECIPE,
        "tasks": tasks,
        "evaluation_note": "Official test sets excluding three invalid SQL references. "
        "Fixed 100-example subsets were used "
        "during acquisition epoch selection.",
    }


def verify_hashes(mapping):
    for path, expected in mapping.items():
        need(rt.digest(Path(path)) == expected, f"Frozen input changed: {path}")


def prepare_memory(plan, root):
    previous = None
    manifest = {}
    for stage in range(1, 11):
        rows = replay.build_entries(plan, stage, M, previous)
        replay.validate_entries(rows, plan["tasks"][:stage], M)
        if previous is not None:
            previous_ids = {(x["task_id"], x["row"]["id"]) for x in previous}
            incoming = plan["tasks"][stage - 1]["id"]
            retained = {(x["task_id"], x["row"]["id"]) for x in rows if x["task_id"] != incoming}
            need(retained <= previous_ids, "Historical replay examples were unexpectedly resampled")
        name = f"after_stage_{stage}.jsonl"
        path = root / "memory" / name
        fixed_rows(path, rows)
        manifest[name] = rt.digest(path)
        print(
            f"[memory] after task {stage - 1}:",
            dict(Counter(x["task_id"] for x in rows)),
            flush=True,
        )
        previous = rows
    return manifest


def import_memory(root, method_root, protocol):
    manifest = {}
    paths = {}
    for stage in range(1, 11):
        name = f"after_stage_{stage}.jsonl"
        source = root / "memory" / name
        dest = method_root / "memory" / name
        expected = protocol["memory_sha256"][name]
        need(rt.digest(source) == expected, "Canonical memory changed")
        if not dest.exists():
            io.atomic(dest, source.read_text(encoding="utf-8"))
        need(rt.digest(dest) == expected, "ER/CoSi replay memory differs")
        paths[stage] = dest
        manifest[str(dest.relative_to(method_root))] = expected
    return paths, manifest


def audit_gold(root, plan, scorer):
    folder = root / "gold_audit"
    protocol_path = root / "inputs.json"
    binding = rt.digest(protocol_path)
    reports = []
    failures = []
    for task in plan["tasks"]:
        _, train, test, _, _ = benchmarks.task_rows(task)
        for split, rows in (("train", train), ("test", test)):
            name = f"{task['name']}_{split}"
            marker = folder / f"{name}.json"
            outcomes_path = folder / f"{name}.jsonl"
            ids = [r["id"] for r in rows]
            if marker.exists():
                report = io.read_json(marker)
                need(
                    report["protocol_sha256"] == binding
                    and report["n"] == len(rows)
                    and report["outcomes_sha256"] == rt.digest(outcomes_path),
                    "Gold audit evidence changed",
                )
                outcomes = io.read_rows(outcomes_path)
                need([r["id"] for r in outcomes] == ids, "Gold audit IDs changed")
                need(
                    report["passed"] == sum(r["passed"] for r in outcomes),
                    "Gold audit count mismatch",
                )
            else:
                outcomes = []
                for row in rows:
                    try:
                        result = scorer.compare(row, row["references"][0])
                        passed = bool(result["ex_db"])
                        status = "ok" if passed else "self_comparison_failed"
                    except Exception as exc:
                        passed = False
                        status = f"{type(exc).__name__}: {exc}"
                    outcomes.append(
                        {
                            "id": row["id"],
                            "db_id": row["db_id"],
                            "gold_sql": row["references"][0],
                            "passed": passed,
                            "status": status,
                        }
                    )
                fixed_rows(outcomes_path, outcomes)
                report = {
                    "task": task["name"],
                    "split": split,
                    "n": len(rows),
                    "passed": sum(r["passed"] for r in outcomes),
                    "protocol_sha256": binding,
                    "outcomes_sha256": rt.digest(outcomes_path),
                }
                rt.freeze(marker, report)
            reports.append(report)
            failures.extend(
                {"task": task["name"], "split": split, **r} for r in outcomes if not r["passed"]
            )
            print(f"[gold audit] {name}: {report['passed']}/{report['n']}", flush=True)
    n = sum(r["n"] for r in reports)
    passed = sum(r["passed"] for r in reports)
    need(n == 8120, "Incomplete filtered-stream gold audit")
    fixed_rows(folder / "failures.jsonl", failures)
    summary = {
        "metric": "EX-DB",
        "n": n,
        "passed": passed,
        "failed": len(failures),
        "protocol_sha256": binding,
        "splits": reports,
    }
    rt.freeze(root / "gold_audit.json", summary)
    print(f"\nFULL GOLD AUDIT: {passed}/{n} passed", flush=True)
    need(
        not failures,
        f"{len(failures)} gold SQL failures. "
        "Inspect gold_audit/failures.jsonl. "
        "No training has been launched.",
    )
    return root / "gold_audit.json"


def evaluate(task, adapter, folder, root, scorer):
    _, _, gold, _, _ = benchmarks.task_rows(task)
    need(len(gold) == task["test_count"], "Evaluation must use the full test split")
    ids = root / "full_eval_ids" / f"{task['name']}.json"
    need(io.read_json(ids) == [r["id"] for r in gold], "Full evaluation IDs changed")
    generation = folder / "generation"
    binding_path = folder / "generation_binding.json"
    binding = {
        "task": task["name"],
        "adapter": adapter_fingerprint(adapter),
        "ids_sha256": rt.digest(ids),
        "protocol_sha256": rt.digest(root / "protocol.json"),
    }
    rt.freeze(binding_path, binding)
    result = evaluation.verify_generation(generation, task, adapter, gold)
    if result is None:
        need(
            not generation.exists(),
            f"Incomplete generation: {generation}. Inspect before restarting.",
        )
        rt.launch(
            rt.command(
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
                    generation,
                    "--log-every",
                    10,
                ],
            ),
            folder / "generation.log",
        )
        result = evaluation.verify_generation(generation, task, adapter, gold)
    need(result is not None and result["n"] == len(gold), "Missing full generation results")
    predictions = io.read_rows(generation / "predictions.jsonl")
    score_binding = {
        **binding,
        "predictions_sha256": rt.digest(generation / "predictions.jsonl"),
        "metric_version": sr.METRIC_VERSION,
    }
    summary_path = folder / "summary.json"
    outcomes_path = folder / "sql_outcomes.jsonl"
    if summary_path.exists():
        summary = io.read_json(summary_path)
        need(
            summary["binding"] == score_binding
            and summary["n"] == len(gold)
            and summary["outcomes_sha256"] == rt.digest(outcomes_path),
            "Completed EX-DB evaluation changed",
        )
        outcomes = io.read_rows(outcomes_path)
    else:
        outcomes = []
        for i, (row, pred) in enumerate(zip(gold, predictions), 1):
            need(
                row["id"] == pred["id"]
                and pred["index"] == i - 1
                and pred["prompt_ids"] == row["prompt_ids"]
                and pred["references"] == row["references"],
                "Prediction/SQL reference mismatch",
            )
            outcome = scorer.compare(row, pred["prediction"])
            outcomes.append(outcome)
            if i % 50 == 0:
                print(f"[EX-DB] {task['name']}: {i}/{len(gold)}", flush=True)
        fixed_rows(outcomes_path, outcomes)
        correct = sum(x["ex_db"] for x in outcomes)
        summary = {
            "metric": "EX-DB",
            "task": task["name"],
            "n": len(outcomes),
            "execution_correct": correct,
            "EX_DB": 100 * correct / len(outcomes),
            "binding": score_binding,
            "outcomes_sha256": rt.digest(outcomes_path),
        }
        rt.freeze(summary_path, summary)
    need(
        len(outcomes) == len(gold) and [r["id"] for r in outcomes] == [r["id"] for r in gold],
        "Incomplete execution outcomes",
    )
    correct = sum(x["ex_db"] for x in outcomes)
    need(
        correct == summary["execution_correct"]
        and math.isclose(summary["EX_DB"], 100 * correct / len(outcomes), rel_tol=0, abs_tol=1e-10),
        "EX-DB aggregation mismatch",
    )
    print(
        f"[evaluation] task={task['name']} EX-DB={summary['EX_DB']:.4f} ({correct}/{len(gold)})",
        flush=True,
    )
    return summary["EX_DB"], str(folder)


def initial_evaluation(root, plan, initial, scorer):
    task = plan["tasks"][0]
    folder = root / "shared_initial" / "evaluations" / task["name"]
    value, path = evaluate(task, initial, folder, root, scorer)
    return ({task["name"]: value}, {task["name"]: path})


def train_task(task, epochs, folder, config_path, data_root, initial, cfg, seed, count):
    train = folder / "train"
    checkpoint = train / f"checkpoint-{epochs}"
    expected_updates = epochs * math.ceil(count / 16)
    expected_parent = initial.resolve() if initial is not None else None
    if not (checkpoint / "complete.json").is_file():
        need(
            not train.exists(),
            f"Incomplete training directory: {train}. Inspect before restarting this stage.",
        )
        args = [
            "--config",
            config_path,
            "--dataset",
            "prepared",
            "--task",
            TASKS[task],
            "--prepared-dir",
            data_root,
            "--run-dir",
            train,
            "--epochs",
            epochs,
            "--accumulation",
            2,
            "--lr",
            2e-5,
            "--min-lr",
            2e-6,
            "--weight-decay",
            0.0,
            "--warmup-ratio",
            0.05,
            "--max-grad-norm",
            1.0,
            "--seed",
            seed,
            "--train-limit",
            0,
            "--skip-final-eval",
            "--log-every",
            10,
        ]
        if expected_parent is not None:
            args += ["--init-adapter", expected_parent]
        rt.launch(rt.command("cl4dlm.train", args), folder / "train.log")
    record = io.read_json(train / "run.json")
    complete = verify(checkpoint, run_id=record["run_id"])
    need(
        record["task"] == TASKS[task]
        and record["epochs"] == epochs
        and record["seed"] == seed
        and record["world_size"] == 8
        and record["accumulation"] == 2
        and record["global_batch"] == 16
        and record["train_examples"] == count
        and record["train_limit"] == 0
        and record["skip_final_eval"] is True
        and record["total_updates"] == expected_updates
        and record["config"] == cfg
        and complete["step"] == epochs,
        "Unexpected training metadata",
    )
    for key in ("lr", "min_lr", "weight_decay", "warmup_ratio", "max_grad_norm"):
        need(record[key] == RECIPE[key], f"Wrong training setting: {key}")
    source = record.get("initialized_from_adapter")
    if expected_parent is None:
        need(source is None, "Initial acquisition must use pretrained model")
    else:
        need(
            source is not None and io.runtime(source["path"]) == expected_parent,
            "Wrong parent adapter",
        )
    print(f"[train verified] task={task} epochs={epochs} updates={expected_updates}", flush=True)
    return checkpoint


def train_seqft_stage(root, task, previous, ctx):
    folder = seq.stage_dir(root, task)
    final = folder / "train/checkpoint-40"
    options = (
        task["stage"] - 1,
        task["epochs"],
        folder,
        ctx["config_path"],
        ctx["data_root"],
        previous,
        ctx["config"],
        ctx["seed"],
        task["train_count"],
    )
    if (final / "complete.json").is_file():
        adapter = train_task(*options)
    else:
        updates = base.updates({"task": task, "recipe": RECIPE})
        with rt.timed(
            root / "timing.jsonl", phase="optimization", stage=task["stage"], begin=0, end=updates
        ):
            adapter = train_task(*options)
    return adapter


def run_method(method, root, plan, ctx, protocol, scorer, shared, gold_marker):
    folder = root / method
    initial = ctx["initial"]
    with seq.run_lock(folder):
        rt.freeze(folder / "experiment.json", plan)
        manifest = {}
        memories = {}
        if method != "seqft":
            memories, manifest = import_memory(root, folder, protocol)
        method_protocol = {
            "version": VERSION,
            "method": method,
            "order": plan["order"],
            "seed": plan["seed"],
            "epochs": EPOCHS,
            "metric": "EX-DB",
            "initial_checkpoint": str(initial),
            "initial_adapter_sha256": rt.digest(initial / "adapter_model.safetensors"),
            "shared_protocol_sha256": rt.digest(root / "protocol.json"),
            "M": M if method != "seqft" else 0,
            "f": FREQUENCY if method == "cosi" else 1,
            "alpha_replay": 1.0 if method != "seqft" else 0.0,
            "alpha_selector": 1.0 if method == "cosi" else 0.0,
            "outcome_gate": method == "cosi",
            "selector_loss": "mse" if method == "cosi" else None,
            "teacher_policy": "immediate_predecessor_only" if method == "cosi" else "none",
            "input_sha256": manifest,
            "evaluation_counts": {t["name"]: t["test_count"] for t in plan["tasks"]},
        }
        rt.freeze(folder / "protocol.json", method_protocol)
        if method != "seqft":
            args = SimpleNamespace(
                method=method,
                frequency=(FREQUENCY if method == "cosi" else 1),
                memory_size=M,
                replay_weight=1.0,
                selector_weight=(1.0 if method == "cosi" else 0.0),
            )
        previous = initial
        matrix = [dict(shared[0])]
        evidence = [dict(shared[1])]
        checkpoints = {"1": str(initial)}
        refreshes = {}
        for task in plan["tasks"][1:]:
            stage = task["stage"]
            print("\n" + "=" * 85, flush=True)
            print(f"{method.upper()} | stage={stage}/11 | {task['name']}", flush=True)
            verify_hashes(protocol["source_sha256"])
            verify_hashes(protocol["data_sha256"]["prepared_files"])
            need(
                adapter_fingerprint(initial) == protocol["initial_adapter"],
                "Shared initial adapter changed",
            )
            if method == "seqft":
                previous = train_seqft_stage(folder, task, previous, ctx)
            else:
                with sr.parent_contract(root / "protocol.json", scorer):
                    previous, rounds = cosi.train_stage(
                        plan,
                        folder,
                        task,
                        previous,
                        memories[stage - 1],
                        gold_marker,
                        manifest,
                        args,
                    )
                refreshes[task["name"]] = rounds
            previous = Path(previous).resolve()
            verify(previous)
            checkpoints[str(stage)] = str(previous)
            scores = {}
            paths = {}
            stage_folder = seq.stage_dir(folder, task)
            for evaluated in plan["tasks"][:stage]:
                name = evaluated["name"]
                destination = stage_folder / "evaluations" / name
                score, path = evaluate(evaluated, previous, destination, root, scorer)
                scores[name] = score
                paths[name] = path
            matrix.append(scores)
            evidence.append(paths)
            rt.freeze(
                stage_folder / "stage_result.json",
                {
                    "stage": stage,
                    "task": task["name"],
                    "checkpoint": str(previous),
                    "scores_pct": scores,
                    "evidence": paths,
                    "metrics": cosi.aggregates(matrix),
                },
            )
            print(f"[{method}] completed stage {stage}/11:", cosi.aggregates(matrix), flush=True)
        need(len(matrix) == 11, "Incomplete Spider CL matrix")
        result = {
            **method_protocol,
            "matrix": matrix,
            "metrics": cosi.aggregates(matrix),
            "checkpoints": checkpoints,
            "evidence": evidence,
            "refreshes": refreshes,
            "stages_completed": 11,
        }
        rt.freeze(folder / "results.json", result)
        print(f"\n{method.upper()} COMPLETE:", result["metrics"], flush=True)
        return result


def report(root):
    print("\n" + "=" * 90)
    print("SPIDER-STREAM | EX-DB")
    print("=" * 90)
    records = []
    for method in METHODS:
        folder = root / method
        result_path = folder / "results.json"
        if result_path.exists():
            r = io.read_json(result_path)
            m = r["metrics"]
            print(f"{method:<10} FA={m['FA']:.4f} CA={m['CA']:.4f} BWT={m['BWT']:.4f}")
            records.append({"method": method, **m})
            continue
        completed = sorted((folder / "stages").glob("*/stage_result.json"))
        last = io.read_json(completed[-1]) if completed else None
        if last is None:
            print(f"{method:<10} PENDING")
        else:
            print(f"{method:<10} stage={last['stage']}/11", last["metrics"])
    print(f"\nCompleted methods: {len(records)}/3")
    return records


def run(args):
    from . import decoding

    root = io.runtime(args.output_root)
    c3, db, suite = map(io.runtime, (args.c3, args.db_root, args.testsuite))
    for p in (c3, db, suite):
        need(not root.is_relative_to(p) and not p.is_relative_to(root), "Output overlaps input")
    scorer = SpiderExecutionScorer(db, suite)
    sr.self_test()
    rt.confidence.check_live_contract(base, decoding)
    with seq.run_lock(root):
        sources = {str(io.REPO / k): v for k, v in rt.source_hashes().items()}
        for file in ("exec_eval.py", "parse.py"):
            sources[str(suite / file)] = rt.digest(suite / file)
        rt.freeze(root / "sources.json", sources)
        ctx = spider_data.prepare(root, c3, scorer)
        ctx["seed"] = args.seed
        plan = build_plan(ctx, args.seed)
        rt.freeze(root / "experiment.json", plan)
        memory = prepare_memory(plan, root)
        eval_ids = {}
        for task in plan["tasks"]:
            path = root / "full_eval_ids" / (task["name"] + ".json")
            rt.freeze(path, task["evaluation_ids"])
            eval_ids[task["name"]] = rt.digest(path)
        inputs = {
            "version": VERSION,
            "runtime_version": sr.VERSION,
            "plan": plan,
            "metric": {
                "name": "EX-DB",
                "version": sr.METRIC_VERSION,
                "testsuite_root": str(suite),
                "database_root": str(db),
            },
            "memory_sha256": memory,
            "full_eval_ids_sha256": eval_ids,
            "source_sha256": sources,
            "data_sha256": ctx["data_sha256"],
            "initial_adapter_trained_before_filtering": True,
            "memory_size": M,
            "replay_weight": 1.0,
            "selector_weight": 1.0,
            "frequency": FREQUENCY,
            "selector_loss": "log_mse",
            "teacher_policy": "immediate_predecessor_only",
            "initial_epochs": EPOCHS,
            "subsequent_epochs": EPOCHS,
        }
        rt.freeze(root / "inputs.json", inputs)
        gold_marker = audit_gold(root, plan, scorer)
        if args.prepare_only:
            return
        first = ctx["initial_config"]
        initial = train_task(
            0,
            EPOCHS,
            root / "shared_initial",
            ctx["initial_path"],
            Path(first["data_dir"]),
            None,
            first,
            args.seed,
            spider_data.COUNTS[0][0],
        )
        ctx["initial"] = initial
        protocol = {
            **inputs,
            "initial_adapter": adapter_fingerprint(initial),
            "initial_checkpoint": str(initial),
        }
        rt.freeze(root / "protocol.json", protocol)
        shared = initial_evaluation(root, plan, initial, scorer)
        for method in METHODS if args.method == "all" else (args.method,):
            run_method(method, root, plan, ctx, protocol, scorer, shared, gold_marker)
            report(root)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=(*METHODS, "all"), default="cosi")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--c3", default="data/C3")
    parser.add_argument("--db-root", default="data/spider")
    parser.add_argument("--testsuite", default="third_party/test-suite-sql-eval")
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args(argv)
    if args.seed < 0:
        parser.error("Seed must be nonnegative")
    return args
