"""Deterministic balanced replay sampling (original seed and ordering)."""

import random
from collections import Counter

from . import benchmarks, io


def quotas(size, tasks):
    if size < 1 or tasks < 1:
        raise ValueError("Invalid memory allocation")
    return [size // tasks + int(i < size % tasks) for i in range(tasks)]


def build_entries(plan, stage, size, previous=None):
    """Build memory using only previous memory and the just-finished task."""
    tasks = plan["tasks"][:stage]
    amounts = quotas(size, stage)
    existing = previous or []
    output = []
    for i, (task, amount) in enumerate(zip(tasks, amounts)):
        if i == stage - 1:
            _, training, _, _, _ = benchmarks.task_rows(task)
            candidates = [{"task_id": task["id"], "row": row} for row in training]
        else:
            candidates = [x for x in existing if x["task_id"] == task["id"]]
        if len(candidates) < amount:
            raise ValueError(f"Insufficient memory candidates for {task['name']}")
        rng = random.Random(plan["seed"] + 10007 * stage + 101 * i)
        selected = sorted(rng.sample(range(len(candidates)), amount))
        output.extend(candidates[j] for j in selected)
    validate_entries(output, tasks, size)
    return output


def validate_entries(entries, tasks, size):
    if len(entries) != size:
        raise ValueError("Wrong global memory size")
    counts = Counter(x["task_id"] for x in entries)
    expected = {task["id"]: quota for task, quota in zip(tasks, quotas(size, len(tasks)))}
    if counts != expected:
        raise ValueError(f"Wrong memory task allocation: {counts}")
    keys = [(x["task_id"], x["row"]["id"]) for x in entries]
    if len(set(keys)) != len(keys):
        raise ValueError("Duplicate examples in replay memory")


def prepare_multidomain(plan, root, size, source=None):
    """Create or verify frozen training-only Math and Code buffers."""
    import os
    import shutil
    from pathlib import Path

    from . import io
    from .cosi_runtime import digest, freeze
    from .gated_selector import (
        CODE_REFERENCE_SOURCE,
        check_code,
        decoded_code_reference,
        parse_prompt_checks,
    )

    root = Path(root)
    if [t["id"] for t in plan["tasks"]] != ["metamath_gsm", "code_acquisition", "cnn_dailymail"]:
        raise ValueError("Validated Math/Code replay policy requires multidomain Order B")
    if size != 100:
        raise ValueError("Expected 100 examples")
    files = {i: root / "memory" / f"after_stage_{i}.jsonl" for i in (1, 2)}
    gate_cache = root / "code_validation/buffer_stage2.jsonl"
    policy = root / "memory/buffer_policy.json"

    def fixed_rows(path, values):
        if path.exists():
            if io.read_rows(path) != values:
                raise ValueError(f"Frozen rows changed: {path}")
        else:
            io.write_rows(path, values)

    def copy(path, target):
        if not path.is_file():
            raise FileNotFoundError(path)
        if target.exists():
            if digest(path) != digest(target):
                raise ValueError(f"Frozen file differs: {target}")
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, target)

    # Math is sampled before its symbolic reference is checked at mining time.
    first = build_entries(plan, 1, size)
    rng = random.Random(plan["seed"] + 10007 * 2)
    math_half = [first[i] for i in sorted(rng.sample(range(size), size // 2))]
    if source is not None:
        source = Path(source)
        for path in (*files.values(), gate_cache, policy):
            copy(source / path.relative_to(root), path)
        if io.read_rows(files[1]) != first:
            raise ValueError("Imported stage-A buffer differs from deterministic selection")
        info = io.read_json(policy)
        if info.get("memory_size") != size:
            raise ValueError("Imported buffer has wrong capacity")
        if info.get("policy") != "math-stage1-rebalance_code-tokenized-reference-validated-v2":
            raise ValueError("Wrong M100 buffer policy")
    elif all(p.is_file() for p in (*files.values(), gate_cache, policy)):
        # Fresh preparation on resume: validate the existing frozen inputs.
        if io.read_rows(files[1]) != first:
            raise ValueError("Stage-A buffer changed")
    else:
        from .code_execution import preflight
        from .modeling import load_tokenizer

        fixed_rows(files[1], first)
        tokenizer = load_tokenizer(plan["tasks"][1]["settings"]["model"])
        _, training, _, _, _ = benchmarks.task_rows(plan["tasks"][1])
        candidates = []
        for index, row in enumerate(training):
            prompt = tokenizer.decode(row["prompt_ids"], skip_special_tokens=True)
            suite = parse_prompt_checks(prompt)
            if suite is not None:
                candidates.append((index, row, prompt, suite))
        checked_path = root / "memory/code_reference_validation.jsonl"
        records = io.read_rows(checked_path) if checked_path.exists() else []
        if len(records) > len(candidates):
            raise ValueError("Unexpected Code cache length")
        for saved, (index, row, _, _) in zip(records, candidates):
            if (
                saved.get("source_index") != index
                or any(
                    saved.get(k) != row[k] for k in ("id", "prompt_ids", "references", "targets")
                )
                or saved.get("reference_source") != CODE_REFERENCE_SOURCE
                or type(saved.get("passed")) is not bool
            ):
                raise ValueError("Reference-validation cache changed")
        if len(records) < len(candidates):
            temp = io.runtime(os.environ["TMPDIR"])
            preflight(temp)
            for index, row, prompt, suite in candidates[len(records) :]:
                result = check_code(prompt, decoded_code_reference(row, tokenizer), suite, temp)
                records.append(
                    {
                        "source_index": index,
                        **{k: row[k] for k in ("id", "prompt_ids", "references", "targets")},
                        "reference_source": CODE_REFERENCE_SOURCE,
                        "passed": bool(result["passed"]),
                        "status": result["status"],
                    }
                )
                io.write_rows(checked_path, records)
                if len(records) % 25 == 0:
                    print(f"[reference validation] {len(records)}/{len(candidates)}", flush=True)
        valid = [(c[1], rec) for c, rec in zip(candidates, records) if rec["passed"]]
        quota = size // 2
        if len(valid) < quota:
            raise ValueError(
                f"Only {len(valid)} validated Code rows, need {quota}; do not fill with unverified examples"
            )
        rng = random.Random(plan["seed"] + 10007 * 2 + 101)
        chosen = [valid[i] for i in sorted(rng.sample(range(len(valid)), quota))]
        code_half = [{"task_id": "code_acquisition", "row": row} for row, _ in chosen]
        fixed_rows(files[2], math_half + code_half)
        fixed_rows(
            gate_cache,
            [
                {
                    "index": quota + i,
                    **{k: row[k] for k in ("id", "prompt_ids", "references", "targets")},
                    "reference_source": CODE_REFERENCE_SOURCE,
                    "suite_parseable": True,
                    "reference_passed": True,
                    "status": rec["status"],
                }
                for i, (row, rec) in enumerate(chosen)
            ],
        )
        freeze(
            policy,
            {
                "policy": "math-stage1-rebalance_code-tokenized-reference-validated-v2",
                "memory_size": size,
                "seed": plan["seed"],
                "math_count": quota,
                "code_count": quota,
                "prepared_code_count": len(training),
                "parseable_code_candidates": len(candidates),
                "reference_validated_code_candidates": len(valid),
                "selection_uses_model_outcomes": False,
            },
        )

    info = io.read_json(policy)
    if (
        info.get("memory_size") != size
        or info.get("seed", info.get("selection_seed")) != plan["seed"]
    ):
        raise ValueError("Invalid memory size or seed")
    second = io.read_rows(files[2])
    validate_entries(first, plan["tasks"][:1], size)
    validate_entries(second, plan["tasks"][:2], size)
    if second[: size // 2] != math_half:
        raise ValueError("Wrong retained Math examples")
    _, code_train, _, _, _ = benchmarks.task_rows(plan["tasks"][1])
    code_by_id = {row["id"]: row for row in code_train}
    if any(item["row"] != code_by_id.get(item["row"]["id"]) for item in second[size // 2 :]):
        raise ValueError("Code buffer is not drawn from the prepared training data")
    validation = io.read_rows(gate_cache)
    if [r.get("index") for r in validation] != list(range(size // 2, size)):
        raise ValueError("Code cache index alignment differs")
    for saved, item in zip(validation, second[size // 2 :]):
        if (
            any(
                saved.get(k) != item["row"][k]
                for k in ("id", "prompt_ids", "references", "targets")
            )
            or saved.get("reference_source") != CODE_REFERENCE_SOURCE
            or saved.get("reference_passed") is not True
            or saved.get("suite_parseable") is not True
        ):
            raise ValueError("Code cache is not bound to the frozen buffer")
    manifest = {str(p.relative_to(root)): digest(p) for p in (*files.values(), gate_cache, policy)}
    return files, gate_cache, manifest


def load_memory(path, expected, current_task):
    entries = io.read_rows(path)
    if len(entries) != expected:
        raise ValueError(f"Replay memory must contain {expected} examples")
    identities = set()
    counts = Counter()
    for item in entries:
        task, row = item.get("task_id"), item.get("row")
        if not isinstance(task, str) or task == current_task or not isinstance(row, dict):
            raise ValueError("Replay record has invalid/active task ID")
        if (
            not isinstance(row.get("id"), str)
            or not isinstance(row.get("prompt_ids"), list)
            or not isinstance(row.get("targets"), list)
            or not row["targets"]
        ):
            raise ValueError("Replay record lacks prepared tokens/target")
        identity = (task, row["id"])
        if identity in identities:
            raise ValueError("Duplicate replay example")
        identities.add(identity)
        counts[task] += 1
    return entries, dict(counts)
