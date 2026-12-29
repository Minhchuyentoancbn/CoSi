"""Sequential fine-tuning, shared acquisition and validation of saved outputs.

The Code domain is HumanEval pass@1. Syntax validity is a generation diagnostic.
"""

import csv
import math
import os
import subprocess
import sys
from contextlib import contextmanager
from io import StringIO

from . import benchmarks, io
from .checkpoints import verify


def stage_dir(root, task):
    return root / "stages" / f"{task['stage']:02d}_{task['name']}"


def checkpoint(root, task):
    return stage_dir(root, task) / "train" / f"checkpoint-{task['epochs']}"


def check_train(root, plan, task):
    record = io.read_json(stage_dir(root, task) / "train/run.json")
    done = verify(checkpoint(root, task), run_id=record.get("run_id"))
    expected = {
        "task": task["id"],
        "epochs": task["epochs"],
        "seed": plan["seed"],
        "train_examples": task["train_count"],
        "train_limit": 0,
        **plan["recipe"],
    }
    expected["global_batch"] = plan["recipe"]["world_size"] * plan["recipe"]["accumulation"]
    for key, value in expected.items():
        io.require(record.get(key) == value, f"{task['name']}: wrong {key}")
    updates = math.ceil(task["train_count"] / expected["global_batch"])
    io.require(
        record["total_updates"] == task["epochs"] * updates and done["step"] == task["epochs"],
        "Wrong checkpoint epoch/update count",
    )
    for key in ("model", "decode", "max_prompt_tokens"):
        io.require(
            record["config"][key] == task["settings"][key], f"Changed scientific config: {key}"
        )
    parent = record.get("initialized_from_adapter")
    if task["stage"] == 1:
        io.require(parent is None, "First stage must start from pretrained")
    else:
        previous = plan["tasks"][task["stage"] - 2]
        io.require(
            isinstance(parent, dict)
            and parent.get("source_task") == previous["id"]
            and parent.get("source_checkpoint_step") == previous["epochs"],
            "Wrong parent adapter",
        )
        if "source_run_id" in parent:
            old = io.read_json(stage_dir(root, previous) / "train/run.json")
            io.require(parent["source_run_id"] == old.get("run_id"), "Parent run identity mismatch")
    return record


def check_generation(root, plan, current, evaluated):
    folder = stage_dir(root, current) / "evaluations" / evaluated["name"]
    summary = io.read_json(folder / "summary.json")
    predictions = io.read_rows(folder / "predictions.jsonl")
    from .evaluate import verify_shards

    verify_shards(folder, predictions)
    _, _, gold, metric, secondary = benchmarks.task_rows(evaluated)
    io.require(
        summary.get("scoring_status") == "complete"
        and not summary.get("pretrained", True)
        and summary.get("task") == evaluated["id"]
        and summary.get("n") == len(gold)
        and summary.get("primary_metric") == metric
        and len(predictions) == len(gold)
        and summary.get("decoding") == evaluated["settings"]["decode"],
        f"Invalid evaluation: {folder}",
    )
    io.require([r["id"] for r in gold] == evaluated["evaluation_ids"], "Changed test selection")
    for i, (pred, row) in enumerate(zip(predictions, gold)):
        io.require(
            pred["index"] == i
            and pred["id"] == row["id"]
            and pred["references"] == row["references"],
            f"Evaluation example mismatch at {i}",
        )
        if "prompt_ids" in pred:
            io.require(pred["prompt_ids"] == row["prompt_ids"], "Different input prompt")
    for name in (metric, *secondary):
        values = [float(r["scores"][name]) for r in predictions]
        io.require(
            all(math.isfinite(x) and 0 <= x <= 1 for x in values), "Nonfinite/out-of-range scores"
        )
        io.require(
            math.isclose(sum(values) / len(values), summary["metrics"][name], abs_tol=1e-10),
            "Score aggregation mismatch",
        )
    if summary.get("checkpoint"):
        io.require(
            io.runtime(summary["checkpoint"]) == checkpoint(root, current).resolve(),
            "Wrong evaluated adapter",
        )
    return summary


def check_execution(root, plan, current, evaluated):
    generation = check_generation(root, plan, current, evaluated)
    folder = stage_dir(root, current) / "execution"
    summary = io.read_json(folder / "summary.json")
    rows = io.read_rows(folder / "results.jsonl")
    _, _, gold, _, _ = benchmarks.task_rows(evaluated)
    io.require(
        summary.get("complete_test") is True
        and not summary.get("gold_reference_check", True)
        and summary.get("backend") == "rootless-bubblewrap-system-python"
        and summary.get("time_limit_seconds") == 10,
        "Incomplete/nonstandard executable evaluation",
    )
    io.require([r["id"] for r in rows] == [r["id"] for r in gold], "Code result ID/order mismatch")
    predictions = io.read_rows(
        stage_dir(root, current) / "evaluations" / evaluated["name"] / "predictions.jsonl"
    )
    stats = summary["results"].get("humaneval", {})
    io.require(
        len(rows) == 164 and stats.get("n") == 164 and set(summary["results"]) == {"humaneval"},
        "Expected HumanEval-only execution",
    )
    for row, pred in zip(rows, predictions):
        io.require(
            row.get("suite") == "humaneval"
            and type(row.get("passed")) is bool
            and row.get("prediction") == pred["prediction"],
            "Execution is not bound to the saved prediction text",
        )
    passed = sum(r["passed"] for r in rows)
    io.require(
        passed == stats["passed"] and math.isclose(stats["pass_at_1"], passed / 164, abs_tol=1e-12),
        "Invalid pass@1",
    )
    if summary.get("source_checkpoint"):
        io.require(
            summary["source_checkpoint"] == generation.get("checkpoint"),
            "Code source checkpoint mismatch",
        )
    return summary


def command(module, args, world=None):
    prefix = [sys.executable, "-m"]
    if world:
        prefix += ["torch.distributed.run", "--standalone", f"--nproc_per_node={world}", "-m"]
    return prefix + [module] + list(map(str, args))


def train_command(plan, root, task):
    recipe = plan["recipe"]
    args = [
        "--config",
        task["config"],
        "--dataset",
        "prepared",
        "--task",
        task["id"],
        "--prepared-dir",
        task["settings"]["data_dir"],
        "--run-dir",
        stage_dir(root, task) / "train",
        "--epochs",
        task["epochs"],
        "--seed",
        plan["seed"],
        "--skip-final-eval",
        "--log-every",
        25,
    ]
    for name in ("accumulation", "lr", "min_lr", "weight_decay", "warmup_ratio", "max_grad_norm"):
        args += ["--" + name.replace("_", "-"), recipe[name]]
    if task["stage"] > 1:
        args += ["--init-adapter", checkpoint(root, plan["tasks"][task["stage"] - 2])]
    return command("cl4dlm.train", args, recipe["world_size"])


def eval_command(plan, root, current, task):
    args = [
        "--config",
        task["config"],
        "--dataset",
        "prepared",
        "--task",
        task["id"],
        "--prepared-dir",
        task["settings"]["data_dir"],
        "--adapter",
        checkpoint(root, current),
        "--output-dir",
        stage_dir(root, current) / "evaluations" / task["name"],
        "--log-every",
        25,
    ]
    if task.get("eval_ids"):
        args += ["--eval-ids", io.REPO / task["eval_ids"]]
    return command("cl4dlm.evaluate", args, plan["recipe"]["world_size"])


def execution_command(root, current, task):
    return command(
        "cl4dlm.code_execution",
        [
            "--prepared-dir",
            task["settings"]["data_dir"],
            "--predictions-dir",
            stage_dir(root, current) / "evaluations" / task["name"],
            "--output-dir",
            stage_dir(root, current) / "execution",
            "--temp-dir",
            os.environ["TMPDIR"],
            "--timeout",
            10,
            "--limit",
            0,
        ],
    )


def execute(args, log):
    log.parent.mkdir(parents=True, exist_ok=True)
    print("[exec]", " ".join(args), flush=True)
    with log.open("x", encoding="utf-8") as handle:
        child = subprocess.Popen(
            args,
            cwd=io.REPO,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        try:
            for line in child.stdout:
                handle.write(line)
                handle.flush()
                print(line, end="", flush=True)
            status = child.wait()
        except BaseException:
            child.terminate()
            child.wait()
            raise
    if status:
        raise RuntimeError(f"Command failed ({status}); preserve and inspect {log}")


@contextmanager
def run_lock(root):
    """Reject concurrent writers for this experiment; does not reserve GPUs."""
    import fcntl

    root.mkdir(parents=True, exist_ok=True)
    with (root / ".run.lock").open("a+") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("Another process is using this experiment") from exc
        yield


def report(plan, root, until=None, *, write=True):
    until = until or len(plan["tasks"])
    matrix = []
    for current in plan["tasks"][:until]:
        rec = check_train(root, plan, current)
        scores, details = {}, {}
        for task in plan["tasks"][: current["stage"]]:
            if task.get("execution"):
                s = check_execution(root, plan, current, task)
                he = 100 * s["results"]["humaneval"]["pass_at_1"]
                scores[task["name"]] = he
                details.update(humaneval_pct=he)
            else:
                s = check_generation(root, plan, current, task)
                scores[task["name"]] = 100 * s["metrics"][task["metric"]]
        matrix.append(
            {
                "stage": current["stage"],
                "trained_task": current["name"],
                "scores_pct": scores,
                "diagnostics": details,
                "mean_seen_pct": sum(scores.values()) / len(scores),
                "optimizer_updates": rec["total_updates"],
            }
        )

    last = matrix[-1]["scores_pct"]
    forgetting, bwt = {}, {}
    for i, task in enumerate(plan["tasks"][:until]):
        name = task["name"]
        history = [r["scores_pct"][name] for r in matrix[i:]]
        forgetting[name] = max(history) - last[name]
        if i < until - 1:
            bwt[name] = last[name] - history[0]

    result = {
        "benchmark": plan["benchmark"],
        "order": plan["order"],
        "seed": plan["seed"],
        "stages_completed": until,
        "matrix": matrix,
        "forgetting_pp": forgetting,
        "bwt_pp": bwt,
        "incoming_pct": {
            t["name"]: matrix[i]["scores_pct"][t["name"]]
            for i, t in enumerate(plan["tasks"][:until])
        },
        "final_ap_pct": matrix[-1]["mean_seen_pct"] if until == len(plan["tasks"]) else None,
        "average_forgetting_pp": (
            sum(forgetting[n] for n in plan["order"][: until - 1]) / (until - 1)
            if until > 1
            else None
        ),
        "average_bwt_pp": sum(bwt.values()) / len(bwt) if bwt else None,
        "note": "Macro AP averages heterogeneous metrics. Forgetting includes current stage in peak (nonnegative).",
    }
    from .run_cosi import aggregates

    result["metrics"] = aggregates([row["scores_pct"] for row in matrix])
    if write:
        io.write_json(root / "results.json", result)

    out = StringIO()
    fields = [
        "stage",
        "trained_task",
        *plan["order"],
        "humaneval_pct",
        "mean_seen_pct",
        "optimizer_updates",
    ]
    writer = csv.DictWriter(out, fieldnames=fields)
    writer.writeheader()
    print("STAGE | TRAINED | " + " | ".join(plan["order"]) + " | MEAN SEEN")
    for row in matrix:
        writer.writerow(
            {
                "stage": row["stage"],
                "trained_task": row["trained_task"],
                **row["scores_pct"],
                **row["diagnostics"],
                "mean_seen_pct": row["mean_seen_pct"],
                "optimizer_updates": row["optimizer_updates"],
            }
        )
        print(
            " | ".join(
                [
                    str(row["stage"]),
                    row["trained_task"],
                    *[
                        f"{row['scores_pct'][n]:.2f}" if n in row["scores_pct"] else "--"
                        for n in plan["order"]
                    ],
                    f"{row['mean_seen_pct']:.2f}",
                ]
            )
        )
    if write:
        io.atomic(root / "results.csv", out.getvalue())
    print("Forgetting (pp):", forgetting)
    print("BWT (pp):", bwt)
    return result


def run(plan, root, until, defer=False):
    with run_lock(root):
        record = root / "experiment.json"
        if record.exists():
            io.require(
                io.read_json(record) == plan,
                "Existing experiment has different data/settings/order",
            )
        else:
            io.require(
                not any(p.name != ".run.lock" for p in root.iterdir()),
                "Nonempty output lacks experiment.json",
            )
            io.write_json(record, plan)

        for current in plan["tasks"][:until]:
            folder = stage_dir(root, current)
            if (folder / "train").exists():
                check_train(root, plan, current)
                print(f"[skip] completed training: {current['name']}", flush=True)
            else:
                execute(train_command(plan, root, current), folder / "train.log")
                check_train(root, plan, current)

            for task in plan["tasks"][: current["stage"]]:
                if not (folder / "evaluations" / task["name"]).exists():
                    execute(
                        eval_command(plan, root, current, task),
                        folder / f"eval_{task['name']}.log",
                    )
                check_generation(root, plan, current, task)
                if task.get("execution"):
                    if not (folder / "execution").exists() and not defer:
                        execute(execution_command(root, current, task), folder / "execution.log")
                    if (folder / "execution").exists():
                        check_execution(root, plan, current, task)

            complete = all(
                (stage_dir(root, prev) / "execution/summary.json").is_file()
                for prev in plan["tasks"][: current["stage"]]
                if any(t.get("execution") for t in plan["tasks"][: prev["stage"]])
            )
            if complete:
                report(plan, root, current["stage"])
            else:
                print("[pending] GPU work retained; executable Code scores pending", flush=True)
