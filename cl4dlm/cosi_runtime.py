"""Segmented optimization and corrective mining."""

import os
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path

from . import confidence, io
from . import gated_selector as gate
from . import train_selector as base
from .checkpoints import verify
from .io import digest

VERSION = "cosi-log-mse-v1"
WORLD = 8
MODE = "mse"


def freeze(path, value):
    path = Path(path)
    if path.exists():
        if io.read_json(path) != value:
            raise ValueError(f"Frozen metadata changed: {path}")
    else:
        io.write_json(path, value)


def source_hashes():
    files = [
        p
        for name, pattern in (("cl4dlm", "*.py"), ("configs", "*.json"))
        for p in (io.REPO / name).rglob(pattern)
    ]
    files.append(io.REPO / "requirements.txt")
    return {str(p.relative_to(io.REPO)): digest(p) for p in sorted(files)}


def command(module, args, distributed=True):
    prefix = [sys.executable, "-m"]
    if distributed:
        prefix += ["torch.distributed.run", "--standalone", f"--nproc_per_node={WORLD}", "-m"]
    return prefix + [module] + list(map(str, args))


def launch(cmd, log, *, cache=None, use_confidence=False):
    env = os.environ.copy()
    if use_confidence:
        env.update(CL4DLM_CONF_MODE=MODE, CL4DLM_CONF_CACHE=str(cache) if cache else "")
    log = Path(log)
    log.parent.mkdir(parents=True, exist_ok=True)
    print("[exec]", " ".join(cmd), flush=True)
    with log.open("a", encoding="utf-8") as handle:
        handle.write("\nCOMMAND: " + " ".join(cmd) + "\n")
        handle.flush()
        subprocess.run(
            cmd, cwd=io.REPO, env=env, stdout=handle, stderr=subprocess.STDOUT, check=True
        )


@contextmanager
def timed(path, *, phase, stage, begin, end):
    """New operations only: record real elapsed time without touching old logs.

    An unsuccessful operation is recorded separately in the JSONL; a completed
    artifact reused on resume never gets charged a second time by this wrapper.
    """
    start = time.perf_counter()
    started = time.time()
    status = "failed"
    try:
        yield
        status = "complete"
    finally:
        record = {
            "phase": phase,
            "stage": stage,
            "begin": begin,
            "end": end,
            "started_unix": started,
            "seconds": time.perf_counter() - start,
            "allocated_gpus": WORLD,
            "status": status,
        }
        path = Path(path)
        previous = io.read_rows(path) if path.exists() else []
        io.write_rows(path, previous + [record])


def stage_job(
    plan, task, stage, previous, memory, *, frequency, replay_weight, selector_weight, size, method
):
    """Bind all replay tasks to one predecessor for CoSi."""
    if method not in ("cosi", "er"):
        raise ValueError("Expected cosi or er")
    if task["stage"] < 2:
        raise ValueError("Replay stages must follow initial acquisition")
    if method == "er" and (frequency != 1 or selector_weight != 0):
        raise ValueError("ER requires no selector refreshes and no selector loss")
    teacher = str(Path(previous).resolve())
    job = {
        "version": base.VERSION,
        "task": task,
        "recipe": plan["recipe"],
        "seed": plan["seed"],
        "f": frequency,
        "alpha": replay_weight,
        "beta": selector_weight if method == "cosi" else 0.0,
        "memory_size": size,
        "memory": str(memory),
        "init_adapter": teacher,
        "histories": (
            {t["id"]: teacher for t in plan["tasks"][: task["stage"] - 1]}
            if method == "cosi"
            else {}
        ),
        "train_dir": str(Path(stage) / "train"),
        "smoke": False,
    }
    if method == "cosi":
        job.update(
            confidence_match={"version": confidence.VERSION, "mode": MODE},
            gated_confidence=confidence.GATED_VERSION,
        )
    return job


def effective_pool(pool):
    if pool is None:
        return None
    rows = io.read_rows(pool)
    if not rows or any(type(r.get("gate_accepted")) is not bool for r in rows):
        raise ValueError("Invalid gated pool")
    return str(pool) if any(r["gate_accepted"] for r in rows) else None


def audit_segment(job, end, pool, cache, method):
    folder = base.checkpoint(job, end)
    record = io.read_json(io.runtime(job["train_dir"]) / "run.json")
    done = verify(folder, run_id=record["run_id"])
    if (
        record["selector_experiment"] != job
        or done.get("format") != base.VERSION
        or done.get("update") != end
        or done.get("step") != job["task"]["epochs"]
        or done.get("pool") != effective_pool(pool)
    ):
        raise ValueError(f"Segment metadata differs: {folder}")
    if end < base.updates(job) and not (folder / "optimizer.pt").is_file():
        raise ValueError("Missing AdamW continuation")
    if method == "cosi":
        accepted = 0 if pool is None else io.read_json(cache / "gated_complete.json")["accepted"]
        binding = None if pool is None else digest(cache / "gated_complete.json")
        for rank in range(WORLD):
            saved = io.read_json(folder / f"gated-confidence-rank-{rank}.json")
            expected = {
                "version": confidence.GATED_VERSION,
                "mode": MODE,
                "rank": rank,
                "update": end,
                "accepted": accepted,
                "cache_manifest_sha256": binding,
                "pool": str(pool) if pool is not None else None,
            }
            if any(saved.get(k) != v for k, v in expected.items()):
                raise ValueError(f"Wrong worker evidence: {folder} rank {rank}")
            if (accepted and saved["loss_calls"] <= 0) or (
                not accepted and saved["loss_calls"] != 0
            ):
                raise ValueError("Wrong selector-loss evidence")
    return folder


def optimize(job_path, begin, end, pool, cache, method, timing):
    job = io.read_json(job_path)
    folder = base.checkpoint(job, end)
    if (folder / "complete.json").is_file():
        return audit_segment(job, end, pool, cache, method)
    if folder.exists():
        raise RuntimeError(f"Incomplete checkpoint: inspect and remove only this folder: {folder}")
    args = ["train", "--job", job_path, "--begin-update", begin, "--stop", end]
    if pool is not None:
        args += ["--pool", pool]
    module = "cl4dlm.confidence" if method == "cosi" else "cl4dlm.train_selector"
    with timed(timing, phase="optimization", stage=job["task"]["stage"], begin=begin, end=end):
        launch(
            command(module, args),
            job_path.parent / f"train_{begin:04d}_{end:04d}.log",
            cache=cache,
            use_confidence=method == "cosi",
        )
        return audit_segment(job, end, pool, cache, method)


def audit_targets(pool, job_path, adapter, cache):
    binding = {
        "version": confidence.VERSION,
        "pool_sha256": digest(pool),
        "job_sha256": digest(job_path),
        "mining_checkpoint": str(adapter),
        "shards": {f"rank-{i}.json": digest(cache / f"rank-{i}.json") for i in range(WORLD)},
    }
    marker = cache / "complete.json"
    if marker.is_file():
        saved = io.read_json(marker)
        if saved["binding"] != binding:
            raise ValueError("Cached teacher target binding changed")
        return saved["eligible_states"]
    targets = confidence.load_targets(cache, WORLD)
    count = 0
    for trajectory in io.read_rows(pool):
        for block in trajectory["eligible"]:
            for step in block:
                ids, candidates, selected = base.reconstruct(trajectory, step)
                confidence.target_for_reconstructed(targets, ids, candidates, selected)
                count += 1
    if count == 0:
        raise ValueError("No eligible states in full hybrid pool")
    freeze(marker, {"binding": binding, "eligible_states": count})
    return count


def hybrid_mine(job_path, adapter, folder, cache):
    specification = {"stage_job": str(job_path), "teacher": str(adapter), "out": str(folder)}
    freeze(folder / "job.json", specification)
    memory = io.read_rows(io.runtime(io.read_json(job_path)["memory"]))
    pool = folder / "trajectories.jsonl"
    cache.mkdir(parents=True, exist_ok=True)
    if pool.exists():
        rows = io.read_rows(pool)
    else:
        shard_files = [folder / f"rank-{i}.jsonl" for i in range(WORLD)]
        score_files = [cache / f"rank-{i}.json" for i in range(WORLD)]
        has_journal = (cache / "recovery").exists()
        existing = shard_files + score_files
        if not has_journal and any(p.exists() for p in existing):
            if not all(p.is_file() for p in existing):
                raise RuntimeError(
                    f"Interrupted hybrid mining: legacy shards in {folder} and {cache}; inspect before retrying"
                )
            # Completed legacy shards can still be audited and reused below.
        else:
            # The journal independently verifies each rank's committed prefix.
            # Ranks already finalized return without loading the model.
            launch(
                command("cl4dlm.confidence", ["mine", "--job", folder / "job.json"]),
                folder / "mining.log",
                cache=cache,
                use_confidence=True,
            )
        rows = [r for i in range(WORLD) for r in io.read_rows(folder / f"rank-{i}.jsonl")]
        rows.sort(key=lambda r: r["index"])
    if [r["index"] for r in rows] != list(range(len(memory))):
        raise ValueError("Incomplete hybrid pool")
    for row, item in zip(rows, memory):
        if (
            row["id"] != item["row"]["id"]
            or row["task_id"] != item["task_id"]
            or row["prompt_ids"] != item["row"]["prompt_ids"]
            or not row["actions"]
            or len(row["actions"]) % 32
            or "gate_accepted" in row
        ):
            raise ValueError("Invalid hybrid trajectory")
    if not pool.exists():
        io.write_rows(pool, rows)
    freeze(
        folder / "summary.json",
        {
            "examples": len(rows),
            "states": sum(len(r["actions"]) for r in rows),
            "eligible_states": sum(sum(map(len, r["eligible"])) for r in rows),
            "examples_without_eligible_states": sum(not any(r["eligible"]) for r in rows),
            "outcome_gate": False,
            "teacher": str(adapter),
        },
    )
    audit_targets(pool, job_path, adapter, cache)
    return pool


def audit_gated(pool, job_path, adapter, cache):
    job = io.read_json(job_path)
    full_pool = pool.parent / "full_hybrid/trajectories.jsonl"
    full_count = audit_targets(full_pool, job_path, adapter, cache)
    rows, originals = io.read_rows(pool), io.read_rows(full_pool)
    chosen = confidence.validate_gate_rows(rows, job["memory_size"])
    if len(originals) != len(rows):
        raise ValueError("Full and gated pool size differs")
    for i, (original, filtered) in enumerate(zip(originals, rows)):
        expected = dict(original, gate_accepted=filtered["gate_accepted"])
        if not filtered["gate_accepted"]:
            expected["eligible"] = [[] for _ in original["eligible"]]
        if original["index"] != i or expected != filtered:
            raise ValueError(f"Gate changed trajectory {i}")
    report = io.read_json(pool.parent / "summary.json")
    count = sum(len(block) for i in chosen for block in rows[i]["eligible"])
    if (
        report["accepted"] != len(chosen)
        or report["buffer_examples"] != len(rows)
        or io.runtime(report["teacher"]) != io.runtime(adapter)
        or report["accepted_eligible_states"] != count
        or count > full_count
    ):
        raise ValueError("Gate summary mismatch")
    binding = confidence.gate_binding(pool, job_path, cache)
    freeze(
        cache / "gated_complete.json",
        {"binding": binding, "accepted": len(chosen), "eligible_states": count},
    )
    return {
        "accepted": len(chosen),
        "math_accepted": report["math_accepted"],
        "code_accepted": report["code_accepted"],
        "eligible_states": count,
    }


def mine(job_path, adapter, folder, validation_cache, timing, update):
    folder = io.runtime(folder)
    cache = folder / "full_hybrid_confidence"
    pool = folder / "gated_pool.jsonl"
    gate_job_path = folder / "gate_job.json"
    stage = io.read_json(job_path)["task"]["stage"]
    specification = {"stage_job": str(job_path), "teacher": str(adapter), "out": str(folder)}
    freeze(folder / "full_hybrid/job_source.json", specification)
    if (cache / "gated_complete.json").is_file():
        gate.audit(gate_job_path)
        return pool, cache, audit_gated(pool, job_path, adapter, cache)
    with timed(timing, phase="mining", stage=stage, begin=update, end=update):
        hybrid = hybrid_mine(job_path, adapter, folder / "full_hybrid", cache)
        freeze(
            gate_job_path,
            {
                **specification,
                "hybrid_pool": str(hybrid),
                "validation_cache": str(validation_cache),
            },
        )
        gate.native_generate(gate_job_path)
        if not pool.exists():
            launch(
                command("cl4dlm.gated_selector", ["gate", "--job", gate_job_path], False),
                folder / "gate.log",
            )
        gate.audit(gate_job_path)
        return pool, cache, audit_gated(pool, job_path, adapter, cache)
