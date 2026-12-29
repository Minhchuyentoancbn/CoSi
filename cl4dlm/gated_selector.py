"""Compare native and hybrid responses using replay-only feedback."""

import argparse
import ast
import doctest
import os
import re
import subprocess
import sys
import textwrap
from collections import Counter
from pathlib import Path

from . import io
from .code_execution import (
    SUCCESS_MARKER,
    code_tree,
    extract_python,
    preflight,
    run_program,
)
from .gated_math import VERIFIER_VERSION as MATH_VERIFIER_VERSION
from .gated_math import compare_math

VERSION = "benefit_gated_v2_math_verified"
REPLAY_TASKS = ("metamath_gsm", "code_acquisition")
CODE_REFERENCE_SOURCE = "supervised_target_ids_v1"


def decoded_code_reference(row, tokenizer):
    """Recover supervised Code response, never the training-only metric label.

    Prepared Code rows store a placeholder in `references`. The actual SFT
    response is tokenized in `targets[0]` and ends with exactly one EOT.
    This is a training-data decoder, not a source of test-time labels.
    """
    targets = row.get("targets")
    if not isinstance(targets, list) or len(targets) != 1:
        raise ValueError(f"Expected one Code training target for {row.get('id')}")
    ids = targets[0]
    end_id = tokenizer.eot_token_id
    if (
        not isinstance(ids, list)
        or len(ids) < 2
        or end_id is None
        or ids[-1] != end_id
        or end_id in ids[:-1]
    ):
        raise ValueError(f"Invalid Code target/EOT for {row.get('id')}")
    response = tokenizer.decode(ids[:-1], skip_special_tokens=True)
    if not isinstance(response, str) or not response.strip() or response.strip() == "training-only":
        raise ValueError(f"Missing supervised Code response for {row.get('id')}")
    return response


def candidate_program(prompt, response, function):
    """Accept a full function or complete a simple one-line PACS stub.

    Unsupported prompt/code layouts are rejected, never marked correct.
    """
    source = extract_python(response)
    if not source:
        return None
    tree = code_tree(source)
    if tree is not None and any(
        isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == function
        for node in tree.body
    ):
        return source
    match = re.search(
        rf"(?m)^[ \t]*def\s+{re.escape(function)}\s*\([^\n]*\)\s*"
        rf"(?:->\s*[^:\n]+\s*)?:",
        prompt,
    )
    if not match:
        return None
    header = match.group().strip()
    body = textwrap.dedent(source).strip("\n")
    if not body:
        return None
    combined = header + "\n" + textwrap.indent(body, "    ") + "\n"
    return combined if code_tree(combined) is not None else None


def parse_prompt_checks(prompt):
    # Extract two literal input/output tests from a prepared PACS prompt.
    # The LLaDA chat template ends with a docstring trailer plus "assistant".
    try:
        examples = doctest.DocTestParser().get_examples(prompt)
    except ValueError:
        return None
    if len(examples) != 2:
        return None
    header = re.search(r"(?m)^[ \t]*def[ \t]+([A-Za-z_]\w*)\s*\(", prompt)
    if not header:
        return None
    function = header.group(1)
    cases = []
    for index, example in enumerate(examples):
        try:
            node = ast.parse(example.source.strip(), mode="eval").body
            if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Name):
                return None
            if node.func.id != function or any(keyword.arg is None for keyword in node.keywords):
                return None
            args = tuple(ast.literal_eval(argument) for argument in node.args)
            kwargs = {keyword.arg: ast.literal_eval(keyword.value) for keyword in node.keywords}
            lines = [line.strip() for line in example.want.splitlines() if line.strip()]
            if not lines:
                return None
            tail = lines[1:]
            if index == 0 and tail:
                return None
            if index == 1 and any(
                line not in ('"""', "'''", '"""assistant', "'''assistant") for line in tail
            ):
                return None
            expected = ast.literal_eval(lines[0])
        except (SyntaxError, ValueError, TypeError, RecursionError, MemoryError):
            return None
        cases.append((args, kwargs, expected))
    return {"function": function, "cases": cases}


def doctest_program(prompt, response, suite):
    source = candidate_program(prompt, response, suite["function"])
    if source is None:
        return None
    prelude = (
        "from typing import *\nfrom collections import *\n"
        "import collections, functools, heapq, itertools, math, bisect\n"
    )
    cases = repr(suite["cases"])
    return (
        prelude
        + source
        + "\n\n"
        + f"_cl4dlm_cases = {cases}\n"
        + "for _cl4dlm_args, _cl4dlm_kwargs, _cl4dlm_expected in _cl4dlm_cases:\n"
        + f"    _cl4dlm_observed = {suite['function']}(*_cl4dlm_args, **_cl4dlm_kwargs)\n"
        + "    assert type(_cl4dlm_observed) is type(_cl4dlm_expected)\n"
        + "    assert _cl4dlm_observed == _cl4dlm_expected\n"
        + f"print('{SUCCESS_MARKER}')\n"
    )


def check_code(prompt, response, suite, temp_dir):
    program = doctest_program(prompt, response, suite)
    if program is None:
        return {"passed": False, "status": "invalid_python"}
    return run_program(program, temp_dir, wall_seconds=10)


def load_memory(job):
    stage = io.read_json(io.runtime(job["stage_job"]))
    memory = io.read_rows(io.runtime(stage["memory"]))
    if len(memory) != stage["memory_size"]:
        raise ValueError("Wrong replay memory size")
    if any(item["task_id"] not in REPLAY_TASKS for item in memory):
        raise ValueError("Unexpected replay task")
    return stage, memory


def native_worker(args):
    import torch

    from .decoding import decode
    from .modeling import activate, load_model

    job = io.read_json(io.runtime(args.job))
    stage, memory = load_memory(job)
    rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    if world != 8:
        raise ValueError("Expected eight independent inference workers")
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    indices = list(range(len(memory)))[rank::world]
    shard = io.runtime(job["out"]) / f"native-rank-{rank}.jsonl"
    saved = io.read_rows(shard) if shard.exists() else []
    if [r["index"] for r in saved] != indices[: len(saved)]:
        raise ValueError("Invalid native generation resume prefix")
    if len(saved) == len(indices):
        return
    cfg = stage["task"]["settings"]
    model, tokenizer = load_model(
        {**cfg["model"], "gradient_checkpointing": False},
        device,
        adapter_dir=io.runtime(job["teacher"]),
    )
    activate(model, "current", training=False)
    model.eval()
    with torch.inference_mode():
        for i in indices[len(saved) :]:
            row = memory[i]["row"]
            prompt = torch.tensor(row["prompt_ids"], device=device)
            options = dict(
                mask_id=tokenizer.mask_token_id,
                eos_id=(tokenizer.eos_token_id, tokenizer.eot_token_id),
                **cfg["decode"],
            )
            result = decode(prompt, lambda z: model(input_ids=z, use_cache=False).logits, **options)
            saved.append(
                {
                    "index": i,
                    "id": row["id"],
                    "prediction": tokenizer.decode(
                        result["response_ids"], skip_special_tokens=True
                    ),
                    "predictor_calls": result["calls"]["predictor"],
                }
            )
            io.write_rows(shard, saved)
            print(f"[native rank={rank}] {len(saved)}/{len(indices)}", flush=True)


def native_generate(job_file):
    job = io.read_json(job_file)
    stage, memory = load_memory(job)
    out = io.runtime(job["out"])
    output = out / "native.jsonl"
    if output.exists():
        rows = io.read_rows(output)
    else:
        command = [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            "--nproc_per_node=8",
            "-m",
            "cl4dlm.gated_selector",
            "native-worker",
            "--job",
            str(job_file),
        ]
        print("[native]", " ".join(command), flush=True)
        subprocess.run(command, cwd=io.REPO, check=True)
        rows = [
            record
            for rank in range(8)
            for record in io.read_rows(out / f"native-rank-{rank}.jsonl")
        ]
        rows.sort(key=lambda r: r["index"])
        io.write_rows(output, rows)
    if (
        len(rows) != len(memory)
        or [r["index"] for r in rows] != list(range(len(memory)))
        or [r["id"] for r in rows] != [r["row"]["id"] for r in memory]
    ):
        raise ValueError("Native predictions incomplete or misaligned")
    return rows


def gate(job_file):
    """Execute Code checks ONLY on CPU after independent GPU generation."""
    job = io.read_json(io.runtime(job_file))
    stage, memory = load_memory(job)
    out = io.runtime(job["out"])
    hybrid_job = io.read_json(io.runtime(job["hybrid_pool"]).parent / "job.json")
    if (
        hybrid_job.get("teacher") != job["teacher"]
        or hybrid_job.get("stage_job") != job["stage_job"]
    ):
        raise ValueError("Hybrid/Native teacher checkpoint mismatch")
    hybrid = io.read_rows(io.runtime(job["hybrid_pool"]))
    native = io.read_rows(out / "native.jsonl")
    if len(hybrid) != len(memory) or len(native) != len(memory):
        raise ValueError("Missing replay generations")
    for i, (row, item, baseline) in enumerate(zip(hybrid, memory, native)):
        if (
            row["index"] != i
            or row["id"] != item["row"]["id"]
            or baseline["index"] != i
            or baseline["id"] != row["id"]
            or row["task_id"] != item["task_id"]
            or row["prompt_ids"] != item["row"]["prompt_ids"]
        ):
            raise ValueError(f"Mismatched model/completion at buffer index {i}")

    tmp = os.environ.get("TMPDIR")
    if not tmp or Path(tmp).resolve().is_relative_to(Path("/tmp")):
        raise ValueError("TMPDIR must be configured outside host /tmp")
    temp_dir = io.runtime(tmp)
    code_indices = [i for i, item in enumerate(memory) if item["task_id"] == "code_acquisition"]
    # Both Math and Code need the supervised training tokenizer.
    from .modeling import load_tokenizer

    tokenizer = load_tokenizer(stage["task"]["settings"]["model"])

    # A strict cache of reference validation. Never use HumanEval test cases.
    validation_file = io.runtime(job["validation_cache"])
    if code_indices and validation_file.exists():
        validation = io.read_rows(validation_file)
    else:
        validation = []
        if code_indices:
            preflight(temp_dir)
        for i in code_indices:
            row = memory[i]["row"]
            prompt = tokenizer.decode(row["prompt_ids"], skip_special_tokens=True)
            suite = parse_prompt_checks(prompt)
            result = (
                check_code(prompt, decoded_code_reference(row, tokenizer), suite, temp_dir)
                if suite is not None
                else {"passed": False, "status": "unparseable_examples"}
            )
            validation.append(
                {
                    "index": i,
                    "id": row["id"],
                    "prompt_ids": row["prompt_ids"],
                    "references": row["references"],
                    "targets": row["targets"],
                    "reference_source": CODE_REFERENCE_SOURCE,
                    "suite_parseable": suite is not None,
                    "reference_passed": result["passed"],
                    "status": result["status"],
                }
            )
            print(f"[Code reference validation] {len(validation)}/{len(code_indices)}", flush=True)
        if code_indices:
            io.write_rows(validation_file, validation)

    if len(validation) != len(code_indices):
        raise ValueError("Code reference validation cache count mismatch")
    checks = {}
    for i, row in zip(code_indices, validation):
        original = memory[i]["row"]
        if (
            row["index"] != i
            or row["id"] != original["id"]
            or row["prompt_ids"] != original["prompt_ids"]
            or row["references"] != original["references"]
            or row.get("targets") != original["targets"]
            or row.get("reference_source") != CODE_REFERENCE_SOURCE
        ):
            raise ValueError("Reference cache no longer matches Code buffer")
        prompt = tokenizer.decode(original["prompt_ids"], skip_special_tokens=True)
        suite = parse_prompt_checks(prompt)
        if (
            type(row.get("suite_parseable")) is not bool
            or row["suite_parseable"] != (suite is not None)
            or (row["reference_passed"] and suite is None)
        ):
            raise ValueError("Code reference cache disagrees with prompt tests")
        # Keep Python literals (including sets) in memory, never in JSON.
        checks[i] = {**row, "suite": suite}

    if code_indices:
        preflight(temp_dir)
    decisions, gated = [], []
    counts = Counter()
    for i, (item, h, n) in enumerate(zip(memory, hybrid, native)):
        task = item["task_id"]
        if task == "metamath_gsm":
            outcome = compare_math(item["row"], tokenizer, n["prediction"], h["prediction"])
            verifiable = outcome["verifiable"]
            current, improved = outcome["native_passed"], outcome["hybrid_passed"]
            reason = outcome["reason"]
            reference_answer = outcome["reference_answer"]
            counts["math:reference_usable"] += int(verifiable)
        else:
            checked = checks[i]
            verifiable = bool(checked["reference_passed"])
            reference_answer = None
            if not verifiable:
                current, improved = False, False
                reason = "code_unverifiable_reference"
            else:
                prompt = tokenizer.decode(item["row"]["prompt_ids"], skip_special_tokens=True)
                suite = checked["suite"]
                current = check_code(prompt, n["prediction"], suite, temp_dir)["passed"]
                improved = check_code(prompt, h["prediction"], suite, temp_dir)["passed"]
                reason = "code_checked"

        accepted = verifiable and (not current) and improved and any(h["eligible"])
        if not any(h["eligible"]):
            reason = "no_rankable_states"
        counts[f"{task}:{reason}"] += 1
        counts[f"{task}:accepted"] += int(accepted)
        decisions.append(
            {
                "index": i,
                "id": h["id"],
                "task_id": task,
                "native_prediction": n["prediction"],
                "hybrid_prediction": h["prediction"],
                "native_passed": current,
                "hybrid_passed": improved,
                "accepted": accepted,
                "reason": reason,
                "verifier_version": MATH_VERIFIER_VERSION
                if task == "metamath_gsm"
                else CODE_REFERENCE_SOURCE,
                "verifiable": verifiable,
                "reference_answer": reference_answer,
            }
        )
        filtered = dict(h)
        filtered["gate_accepted"] = accepted
        if not accepted:
            filtered["eligible"] = [[] for _ in h["eligible"]]
        gated.append(filtered)

    if counts["math:reference_usable"] == 0 and any(x["task_id"] == "metamath_gsm" for x in memory):
        raise ValueError("No usable MetaMath reference answers; refusing an all-zero gate")
    if (out / "decisions.jsonl").exists() or (out / "gated_pool.jsonl").exists():
        raise FileExistsError("Gating results already exist; use verify, not overwrite")
    io.write_rows(out / "decisions.jsonl", decisions)
    io.write_rows(out / "gated_pool.jsonl", gated)
    summary = {
        "method": VERSION,
        "buffer_examples": len(memory),
        "accepted": sum(x["accepted"] for x in decisions),
        "math_accepted": sum(x["accepted"] for x in decisions if x["task_id"] == "metamath_gsm"),
        "code_accepted": sum(
            x["accepted"] for x in decisions if x["task_id"] == "code_acquisition"
        ),
        "code_buffer": len(code_indices),
        "code_prompt_parseable": sum(x["suite_parseable"] for x in validation),
        "code_reference_validated": sum(x["reference_passed"] for x in validation),
        "math_reference_usable": counts["math:reference_usable"],
        "math_verifier_version": MATH_VERIFIER_VERSION,
        "math_native_pass": sum(
            x["native_passed"] for x in decisions if x["task_id"] == "metamath_gsm"
        ),
        "math_hybrid_pass": sum(
            x["hybrid_passed"] for x in decisions if x["task_id"] == "metamath_gsm"
        ),
        "code_native_pass": sum(
            x["native_passed"] for x in decisions if x["task_id"] == "code_acquisition"
        ),
        "code_hybrid_pass": sum(
            x["hybrid_passed"] for x in decisions if x["task_id"] == "code_acquisition"
        ),
        "accepted_eligible_states": sum(
            sum(len(b) for b in row["eligible"]) for row in gated if row["gate_accepted"]
        ),
        "gate_reason_counts": dict(counts),
        "teacher": job["teacher"],
        "full_hybrid_pool": job["hybrid_pool"],
        "native_predictions": io.portable(out / "native.jsonl"),
        "gated_pool": io.portable(out / "gated_pool.jsonl"),
    }
    io.write_json(out / "summary.json", summary)
    print("[GATE]", summary, flush=True)
    return summary


def audit(job_file):
    job = io.read_json(io.runtime(job_file))
    _, memory = load_memory(job)
    out = io.runtime(job["out"])
    decisions = io.read_rows(out / "decisions.jsonl")
    pool = io.read_rows(out / "gated_pool.jsonl")
    if len(pool) != len(memory) or len(decisions) != len(memory):
        raise ValueError("Missing aligned gate decisions")
    for i, (item, decision, row) in enumerate(zip(memory, decisions, pool)):
        if (
            decision["index"] != i
            or row["index"] != i
            or decision["id"] != item["row"]["id"]
            or row["id"] != decision["id"]
            or row["task_id"] != item["task_id"]
            or row["gate_accepted"] != decision["accepted"]
            or (
                decision["accepted"]
                and (decision["native_passed"] or not decision["hybrid_passed"])
            )
            or (not decision["accepted"] and any(row["eligible"]))
        ):
            raise ValueError("Gate audit mismatch")
    report = io.read_json(out / "summary.json")
    if (
        report.get("method") != VERSION
        or report.get("math_verifier_version") != MATH_VERIFIER_VERSION
    ):
        raise ValueError("Stale Math gate/verifier version; do not reuse old decisions")
    if report["accepted"] != sum(d["accepted"] for d in decisions):
        raise ValueError("Incorrect gate acceptance count")
    math_indices = [i for i, item in enumerate(memory) if item["task_id"] == "metamath_gsm"]
    if math_indices:
        from .modeling import load_tokenizer

        stage = io.read_json(io.runtime(job["stage_job"]))
        tokenizer = load_tokenizer(stage["task"]["settings"]["model"])
        for i in math_indices:
            dec = decisions[i]
            if dec.get("verifier_version") != MATH_VERIFIER_VERSION:
                raise ValueError(f"Old Math gate at index {i}")
            outcome = compare_math(
                memory[i]["row"], tokenizer, dec["native_prediction"], dec["hybrid_prediction"]
            )
            if (
                dec.get("verifiable") != outcome["verifiable"]
                or dec["native_passed"] != outcome["native_passed"]
                or dec["hybrid_passed"] != outcome["hybrid_passed"]
                or dec.get("reference_answer") != outcome["reference_answer"]
            ):
                raise ValueError(f"Stale/incorrect Math gate result at index {i}")
    if report.get("math_reference_usable") != sum(
        decisions[i].get("verifiable", False) for i in math_indices
    ):
        raise ValueError("Incorrect Math verifier coverage")
    print("PASS gated pool audit:", report, flush=True)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("native-worker", "gate", "audit"))
    p.add_argument("--job", required=True)
    args = p.parse_args()
    if args.action == "native-worker":
        native_worker(args)
    elif args.action == "gate":
        gate(args.job)
    else:
        audit(args.job)


if __name__ == "__main__":
    main()
