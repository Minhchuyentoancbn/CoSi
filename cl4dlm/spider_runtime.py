"""Spider-Stream runtime for CoSi and matched replay."""

import os
import sys
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from . import confidence, io
from . import cosi_runtime as rt
from . import gated_selector as gate
from . import train_selector as base
from .spider_metrics import VERSION as METRIC_VERSION
from .spider_metrics import SpiderExecutionScorer

VERSION = "spider-cosi-ex-db-v1"
WORKER = "cl4dlm.spider_runtime"
TASKS = tuple(f"task_{i}" for i in range(11))
WORLD = 8
MEMORY_SIZE = 100
FREQUENCY = 8
GEN_LENGTH = 256
PROTOCOL_ENV = "CL4DLM_SPIDER_PROTOCOL"
ORIGINAL_AUDIT_TARGETS = rt.audit_targets
ORIGINAL_AUDIT_GATED = rt.audit_gated


def need(ok, message):
    if not ok:
        raise ValueError(message)


def fixed_rows(path, rows):
    path = Path(path)
    if path.exists():
        need(io.read_rows(path) == rows, f"Frozen rows changed: {path}")
    else:
        io.write_rows(path, rows)


def read_protocol(path=None):
    if path is None:
        path = os.environ[PROTOCOL_ENV]
    path = io.runtime(path)
    protocol = io.read_json(path)
    need(protocol["runtime_version"] == VERSION, "Wrong Spider runtime version")
    need(
        protocol["metric"]["name"] == "EX-DB" and protocol["metric"]["version"] == METRIC_VERSION,
        "Wrong execution metric",
    )
    return path, protocol


def make_scorer(protocol):
    metric = protocol["metric"]
    return SpiderExecutionScorer(
        io.runtime(metric["database_root"]), io.runtime(metric["testsuite_root"])
    )


def validate_job(job, protocol):
    plan = protocol["plan"]
    task = job["task"]
    stage = task["stage"]
    need(2 <= stage <= 11, "Invalid replay stage")
    need(task == plan["tasks"][stage - 1], "Wrong task configuration")
    need(
        tuple(plan["order"]) == TASKS
        and job["seed"] == plan["seed"]
        and job["recipe"] == plan["recipe"],
        "Wrong Spider training plan",
    )
    need(task["epochs"] == 40, "Expected 40 epochs per task")
    decode = task["settings"]["decode"]
    need(
        (decode["gen_length"], decode["block_length"], decode["steps"]) == (256, 32, 256),
        "Expected 256/32/256 decoding",
    )
    need(job["memory_size"] == MEMORY_SIZE and job["alpha"] == 1.0, "Wrong replay configuration")
    cosi = "confidence_match" in job
    if cosi:
        need(job["beta"] == 1.0 and job["f"] == FREQUENCY, "Wrong CoSi configuration")
        expected = {t["id"]: job["init_adapter"] for t in plan["tasks"][: stage - 1]}
        need(
            job["histories"] == expected,
            "Expected immediate-predecessor teacher for every historical task",
        )
        need(
            job["confidence_match"] == {"version": confidence.VERSION, "mode": "mse"},
            "Wrong selector objective",
        )
    else:
        need(
            job["beta"] == 0.0 and job["f"] == 1 and job["histories"] == {},
            "ER must use continuous optimization without historical selectors",
        )
    memory = io.runtime(job["memory"])
    expected_sha = protocol["memory_sha256"][f"after_stage_{stage - 1}.jsonl"]
    need(rt.digest(memory) == expected_sha, "Wrong historical replay buffer")


@contextmanager
def selector_contract():
    with patch.object(gate, "REPLAY_TASKS", TASKS):
        yield


def native_generate(job_path):
    job_path = io.runtime(job_path)
    job = io.read_json(job_path)
    stage, memory = gate.load_memory(job)
    out = io.runtime(job["out"])
    dest = out / "native.jsonl"
    if dest.exists():
        rows = io.read_rows(dest)
    else:
        rt.launch(rt.command(WORKER, ["worker", "native", "--job", job_path]), out / "native.log")
        rows = sorted(
            (r for rank in range(WORLD) for r in io.read_rows(out / f"native-rank-{rank}.jsonl")),
            key=lambda r: r["index"],
        )
    need(
        len(rows) == len(memory) == MEMORY_SIZE
        and [r["index"] for r in rows] == list(range(MEMORY_SIZE))
        and [r["id"] for r in rows] == [x["row"]["id"] for x in memory],
        "Native predictions are incomplete or misaligned",
    )
    need(
        all(
            0 < r["predictor_calls"] <= GEN_LENGTH and r["predictor_calls"] % 32 == 0 for r in rows
        ),
        "Invalid native decoding trace",
    )
    fixed_rows(dest, rows)
    return rows


def accepted(native, hybrid, eligible):
    need(native in (0, 1) and hybrid in (0, 1), "EX-DB must be binary")
    return bool(eligible and hybrid > native)


def gate_files(job_path, scorer, protocol_path, protocol, *, write=False):
    job_path = io.runtime(job_path)
    job = io.read_json(job_path)
    stage, memory = gate.load_memory(job)
    validate_job(stage, protocol)
    out = io.runtime(job["out"])
    hybrid_path = io.runtime(job["hybrid_pool"])
    native_path = out / "native.jsonl"
    hybrid = io.read_rows(hybrid_path)
    native = io.read_rows(native_path)
    specification = io.read_json(hybrid_path.parent / "job.json")
    need(
        specification["stage_job"] == job["stage_job"]
        and specification["teacher"] == job["teacher"],
        "Native and hybrid mining checkpoints differ",
    )
    need(len(hybrid) == len(native) == len(memory) == MEMORY_SIZE, "Incomplete mining pool")
    # Bind every decision to the exact SQL scorer,
    # mining checkpoint, replay buffer and predictions.
    inputs = (
        job_path,
        protocol_path,
        hybrid_path,
        native_path,
        io.runtime(job["stage_job"]),
        io.runtime(stage["memory"]),
        io.runtime(job["validation_cache"]),
    )
    binding = {str(p): rt.digest(p) for p in inputs}
    marker = out / "decision_record.json"
    saved = io.read_json(marker) if marker.exists() else None
    if saved is not None:
        need(
            saved["binding"] == binding and len(saved["decisions"]) == MEMORY_SIZE,
            "Committed corrective decisions changed",
        )
    else:
        need(write, "Missing committed corrective decisions")
    decisions = []
    filtered = []
    for i, (item, h, n) in enumerate(zip(memory, hybrid, native)):
        row = item["row"]
        need(
            h["index"] == n["index"] == i
            and h["id"] == n["id"] == row["id"]
            and h["task_id"] == item["task_id"]
            and h["prompt_ids"] == row["prompt_ids"]
            and "gate_accepted" not in h,
            f"Mining example alignment error: {i}",
        )
        need(
            0 < len(h["actions"]) <= GEN_LENGTH and len(h["actions"]) % 32 == 0,
            "Invalid 256-token hybrid trajectory",
        )
        eligible = bool(any(h["eligible"]))
        if saved is None:
            native_score = scorer.score(row, n["prediction"])
            hybrid_score = scorer.score(row, h["prediction"])
        else:
            previous = saved["decisions"][i]
            native_score = previous["native_score"]
            hybrid_score = previous["hybrid_score"]
        flag = accepted(native_score, hybrid_score, eligible)
        decision = {
            "index": i,
            "id": row["id"],
            "task_id": item["task_id"],
            "db_id": row["db_id"],
            "metric": "EX-DB",
            "native_prediction": n["prediction"],
            "hybrid_prediction": h["prediction"],
            "native_score": native_score,
            "hybrid_score": hybrid_score,
            "has_eligible_state": eligible,
            "accepted": flag,
        }
        if saved is not None:
            need(decision == saved["decisions"][i], f"Corrective decision changed: {i}")
        decisions.append(decision)
        trajectory = dict(h, gate_accepted=flag)
        if not flag:
            trajectory["eligible"] = [[] for _ in h["eligible"]]
        filtered.append(trajectory)
    # Commit the decisions before creating their
    # derived outputs. Missing derived files can
    # then be reconstructed after interruption.
    rt.freeze(marker, {"binding": binding, "decisions": decisions})
    count = sum(d["accepted"] for d in decisions)
    report = {
        "method": VERSION,
        "metric": "EX-DB",
        "buffer_examples": len(filtered),
        "accepted": count,
        "sql_accepted": count,
        "accepted_by_task": {
            task: sum(d["task_id"] == task and d["accepted"] for d in decisions)
            for task in TASKS[: stage["task"]["stage"] - 1]
        },
        "native_correct": sum(d["native_score"] for d in decisions),
        "hybrid_correct": sum(d["hybrid_score"] for d in decisions),
        "accepted_eligible_states": sum(sum(map(len, r["eligible"])) for r in filtered),
        "teacher": job["teacher"],
        "full_hybrid_pool": str(hybrid_path),
        "native_predictions": str(native_path),
        "gated_pool": str(out / "gated_pool.jsonl"),
        # Compatibility fields required by the
        # existing generic confidence-cache audit.
        # These are not Spider evaluation metrics.
        "math_accepted": 0,
        "code_accepted": 0,
    }
    fixed_rows(out / "decisions.jsonl", decisions)
    fixed_rows(out / "gated_pool.jsonl", filtered)
    rt.freeze(out / "summary.json", report)
    return report


def audit_targets(pool, job_path, adapter, cache):
    rows = io.read_rows(pool)
    eligible = sum(sum(map(len, r["eligible"])) for r in rows)
    if eligible > 0:
        return ORIGINAL_AUDIT_TARGETS(pool, job_path, adapter, cache)
    # A complete pool with no eligible states
    # is a valid ER-only interval.
    #
    # Still verify every stored confidence target
    # and commit the expected cache binding.
    cache = Path(cache)
    binding = {
        "version": confidence.VERSION,
        "pool_sha256": rt.digest(pool),
        "job_sha256": rt.digest(job_path),
        "mining_checkpoint": str(adapter),
        "shards": {f"rank-{i}.json": rt.digest(cache / f"rank-{i}.json") for i in range(WORLD)},
    }
    marker = cache / "complete.json"
    if marker.exists():
        need(
            io.read_json(marker) == {"binding": binding, "eligible_states": 0},
            "Empty target cache changed",
        )
        return 0
    targets = confidence.load_targets(cache, WORLD)
    for trajectory in rows:
        for step in range(len(trajectory["actions"])):
            ids, candidates, selected = base.reconstruct(trajectory, step)
            confidence.target_for_reconstructed(targets, ids, candidates, selected)
    rt.freeze(marker, {"binding": binding, "eligible_states": 0})
    return 0


def audit_gated(pool, job_path, adapter, cache):
    stats = ORIGINAL_AUDIT_GATED(pool, job_path, adapter, cache)
    return {
        "accepted": stats["accepted"],
        "sql_accepted": stats["accepted"],
        "eligible_states": stats["eligible_states"],
    }


@contextmanager
def parent_contract(protocol_path, scorer):
    protocol_path, protocol = read_protocol(protocol_path)
    original_command = rt.command
    original_stage_job = rt.stage_job
    routes = {
        "cl4dlm.train_selector": "selector",
        "cl4dlm.confidence": "confidence",
        "cl4dlm.gated_selector": "gate",
    }

    def command(module, args, distributed=True):
        if module in routes:
            return original_command(WORKER, ["worker", routes[module], *args], distributed)
        return original_command(module, args, distributed)

    def stage_job(*args, **kwargs):
        job = original_stage_job(*args, **kwargs)
        if kwargs["method"] == "er":
            job["histories"] = {}
        validate_job(job, protocol)
        return job

    def audit(path):
        return gate_files(path, scorer, protocol_path, protocol, write=False)

    with (
        selector_contract(),
        patch.dict(os.environ, {PROTOCOL_ENV: str(protocol_path)}),
        patch.object(rt, "command", command),
        patch.object(rt, "stage_job", stage_job),
        patch.object(rt, "audit_targets", audit_targets),
        patch.object(rt, "audit_gated", audit_gated),
        patch.object(gate, "native_generate", native_generate),
        patch.object(gate, "audit", audit),
    ):
        yield


def worker_main():
    need(len(sys.argv) >= 4 and sys.argv[1] == "worker", "Invalid Spider worker command")
    kind = sys.argv[2]
    remaining = sys.argv[3:]
    protocol_path, protocol = read_protocol()
    job_flag = remaining.index("--job")
    job_path = io.runtime(remaining[job_flag + 1])
    record = io.read_json(job_path)
    if "stage_job" in record:
        stage_job = io.read_json(io.runtime(record["stage_job"]))
    else:
        stage_job = record
    validate_job(stage_job, protocol)
    sys.argv = [sys.argv[0], *remaining]
    with selector_contract():
        if kind == "selector":
            base.main()
        elif kind == "confidence":
            confidence.main()
        elif kind == "native":
            gate.native_worker(SimpleNamespace(job=str(job_path)))
        elif kind == "gate":
            action = remaining[0]
            need(action in ("gate", "audit"), f"Unexpected gate action: {action}")
            scorer = make_scorer(protocol)
            print(
                gate_files(job_path, scorer, protocol_path, protocol, write=action == "gate"),
                flush=True,
            )
        else:
            raise ValueError(f"Unknown Spider worker: {kind}")


def self_test():
    with selector_contract():
        trajectory = {"prompt_ids": [7], "mask_id": 0, "gen_length": 256, "actions": [[0, 1]]}
        ids, candidates, selected = base.reconstruct(trajectory, 0)
        need(len(ids) == 257 and len(candidates) == 32 and selected == 0, "Bad SQL trajectory")
        need(gate.REPLAY_TASKS == TASKS, "Bad SQL replay tasks")
    assert accepted(0, 1, True)
    assert not accepted(0, 1, False)
    assert not accepted(0, 0, True)
    assert not accepted(1, 1, True)
    assert not accepted(1, 0, True)
    print("Verified Spider trajectory reconstruction and gate")


if __name__ == "__main__":
    if sys.argv[1:] == ["--self-test"]:
        self_test()
    else:
        worker_main()
