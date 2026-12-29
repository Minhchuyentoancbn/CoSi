"""Python extraction and isolated evaluation of HumanEval completions."""

import argparse
import ast
import math
import os
import re
import resource
import shutil
import subprocess
import tempfile
import textwrap
from collections import Counter
from pathlib import Path

from . import io

FENCE = re.compile(r"```[ \t]*(?:python|py)?[ \t]*\r?\n(.*?)\r?\n?```", re.I | re.S)


def extract_python(text):
    if not isinstance(text, str) or not text.strip():
        return None
    matches = FENCE.findall(text)
    if "```" in text and len(matches) != 1:
        return None
    return (matches[0] if matches else text).strip() or None


def code_tree(text):
    try:
        return ast.parse(text)
    except (SyntaxError, ValueError, TypeError):
        return None


# Candidate assembly, execution and scoring

TASK = "code_acquisition"
PROMPT_PROTOCOL = "pacs-raw-function-stub-v1"
SUCCESS_MARKER = "CL4DLM_TEST_SUITE_COMPLETED_87a6bd1a"


def full_candidate(row, prediction):
    if row["suite"] != "humaneval":
        raise ValueError("Only HumanEval is supported")
    candidate = extract_python(prediction)
    if candidate is None:
        return None
    tree = code_tree(candidate)
    if tree is not None and any(
        getattr(node, "name", None) == row["entry_point"] for node in tree.body
    ):
        return candidate
    body = textwrap.dedent(candidate).strip("\n")
    if not body:
        return None
    completed = row["prompt"].rstrip() + "\n" + textwrap.indent(body, "    ") + "\n"
    return completed if code_tree(completed) is not None else None


def test_program(row, prediction, gold=False):
    if row["suite"] != "humaneval":
        raise ValueError("Only HumanEval is supported")
    candidate = row["gold_code"] if gold else full_candidate(row, prediction)
    if candidate is None or code_tree(candidate) is None:
        return None
    return (
        candidate
        + "\n\n"
        + row["test"]
        + "\n\n"
        + f"check({row['entry_point']})\nprint('{SUCCESS_MARKER}')\n"
    )


def bwrap_base():
    executable = shutil.which("bwrap")
    if not executable or not Path("/usr/bin/python3").is_file():
        raise RuntimeError("Rootless Bubblewrap and system Python are required")
    command = [
        executable,
        "--unshare-all",
        "--unshare-user",
        "--die-with-parent",
        "--new-session",
        "--clearenv",
    ]
    for name in ("/usr", "/bin", "/lib", "/lib64", "/etc"):
        if os.path.islink(name):
            command += ["--symlink", os.readlink(name), name]
        elif Path(name).exists():
            command += ["--ro-bind", name, name]
    return command + [
        "--dev",
        "/dev",
        "--proc",
        "/proc",
        "--tmpfs",
        "/tmp",
        "--dir",
        "/work",
        "--chdir",
        "/work",
        "--setenv",
        "HOME",
        "/tmp",
        "--setenv",
        "TMPDIR",
        "/tmp",
        "--setenv",
        "PYTHONNOUSERSITE",
        "1",
    ]


def limits(cpu_seconds, memory_mib):
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    resource.setrlimit(resource.RLIMIT_CPU, (math.ceil(cpu_seconds), math.ceil(cpu_seconds) + 1))
    resource.setrlimit(resource.RLIMIT_AS, (memory_mib * 1024 * 1024,) * 2)
    resource.setrlimit(resource.RLIMIT_FSIZE, (256 * 1024,) * 2)
    resource.setrlimit(resource.RLIMIT_NOFILE, (64, 64))


def run_program(program, temp_root, *, wall_seconds=10, cpu_seconds=4, memory_mib=1536):
    base = bwrap_base()
    with tempfile.TemporaryDirectory(prefix="cl4dlm-code-", dir=temp_root) as folder:
        path = Path(folder) / "submission.py"
        errors = Path(folder) / "error.txt"
        output = Path(folder) / "output.txt"
        path.write_text(program, encoding="utf-8")
        command = base + [
            "--ro-bind",
            str(path),
            "/work/submission.py",
            "/usr/bin/python3",
            "-I",
            "-B",
            "/work/submission.py",
        ]
        with errors.open("wb") as err, output.open("wb") as out:
            try:
                result = subprocess.run(
                    command,
                    stdin=subprocess.DEVNULL,
                    stdout=out,
                    stderr=err,
                    timeout=wall_seconds,
                    start_new_session=True,
                    check=False,
                    preexec_fn=lambda: limits(cpu_seconds, memory_mib),
                )
            except subprocess.TimeoutExpired:
                return {"passed": False, "status": "timeout"}
        text = output.read_text(encoding="utf-8", errors="replace")
        if result.returncode == 0 and text.strip().endswith(SUCCESS_MARKER):
            return {"passed": True, "status": "passed"}
        details = errors.read_text(encoding="utf-8", errors="replace")[-400:]
        if result.returncode and any(
            s in details.lower()
            for s in (
                "creating new namespace",
                "operation not permitted",
                "failed to mount",
                "user namespaces",
                "permission denied",
            )
        ):
            raise RuntimeError("Bubblewrap isolation failed: " + details)
        return {"passed": False, "status": "failed_or_error"}


def preflight(temp_root):
    temp_root = Path(temp_root)
    temp_root.mkdir(parents=True, exist_ok=True)
    if not run_program(f"assert 2 + 2 == 4\nprint('{SUCCESS_MARKER}')\n", temp_root)["passed"]:
        raise RuntimeError("Sandbox preflight failed; no generated code executed")
    print("PASS: rootless Bubblewrap executes isolated system Python", flush=True)


def read_suite(prepared_dir):
    folder = io.runtime(prepared_dir) / TASK
    manifest = io.read_json(folder / "manifest.json")
    if (
        manifest.get("task") != TASK
        or manifest.get("prompt_protocol") != PROMPT_PROTOCOL
        or manifest.get("test_count") != 164
    ):
        raise ValueError("Expected HumanEval prepared data (164 examples)")
    rows = io.read_rows(folder / "test.jsonl")
    suites = io.read_rows(folder / "execution_tests.jsonl")
    ids = [r["id"] for r in rows]
    if (
        len(rows) != 164
        or len(set(ids)) != 164
        or ids != [r["id"] for r in suites]
        or any(r["suite"] != "humaneval" for r in suites)
    ):
        raise ValueError("Incomplete/misaligned HumanEval prompts and tests")
    return manifest, rows, suites


def execution_stats(rows):
    if not rows or any(
        r.get("suite") != "humaneval" or type(r.get("passed")) is not bool for r in rows
    ):
        raise ValueError("Invalid HumanEval execution outcomes")
    return {
        "humaneval": {
            "n": len(rows),
            "passed": sum(r["passed"] for r in rows),
            "pass_at_1": sum(r["passed"] for r in rows) / len(rows),
            "statuses": dict(Counter(r["status"] for r in rows)),
        }
    }


def score_completions(suites, predictions, temp_root, timeout=10):
    """Bind every execution outcome to the exact input prediction string."""
    if len(suites) != len(predictions):
        raise ValueError("Suite/prediction counts differ")
    preflight(temp_root)
    checked = []
    for suite, pred in zip(suites, predictions):
        if suite["id"] != pred["id"] or not isinstance(pred.get("prediction"), str):
            raise ValueError("Execution input mismatch")
        program = test_program(suite, pred["prediction"])
        outcome = (
            {"passed": False, "status": "invalid_python"}
            if program is None
            else run_program(program, temp_root, wall_seconds=timeout)
        )
        checked.append(
            {"id": suite["id"], "suite": "humaneval", "prediction": pred["prediction"], **outcome}
        )
        if len(checked) % 25 == 0 or len(checked) == len(suites):
            print(f"[code-exec] {len(checked)}/{len(suites)}", flush=True)
    return checked


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--prepared-dir", required=True)
    p.add_argument("--predictions-dir")
    p.add_argument("--output-dir", required=True)
    p.add_argument("--temp-dir", required=True)
    p.add_argument("--gold-check", action="store_true")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--timeout", type=int, default=10)
    a = p.parse_args()
    if not 0 <= a.limit <= 164 or a.timeout < 1 or (not a.gold_check and not a.predictions_dir):
        p.error("Invalid limit/timeout, or missing --predictions-dir")
    _, gold, suites = read_suite(a.prepared_dir)
    out = io.runtime(a.output_dir)
    if out.exists():
        raise FileExistsError(out)
    source = None
    if a.gold_check:
        predictions = [{"id": s["id"], "prediction": s["gold_code"]} for s in suites]
    else:
        folder = io.runtime(a.predictions_dir)
        source = io.read_json(folder / "summary.json")
        predictions = io.read_rows(folder / "predictions.jsonl")
        if source.get("n") != 164 or source.get("task") != TASK or len(predictions) != 164:
            raise ValueError("Expected complete HumanEval generation")
        for i, (r, g) in enumerate(zip(predictions, gold)):
            if (
                r["index"] != i
                or r["id"] != g["id"]
                or r["references"] != g["references"]
                or r.get("prompt_ids") != g["prompt_ids"]
            ):
                raise ValueError(f"Prediction alignment failure at {i}")
    n = a.limit or 164
    checked = score_completions(suites[:n], predictions[:n], io.runtime(a.temp_dir), a.timeout)
    out.mkdir(parents=True, exist_ok=False)
    io.write_rows(out / "results.jsonl", checked)
    report = {
        "task": TASK,
        "gold_reference_check": a.gold_check,
        "complete_test": n == 164,
        "predictions_dir": io.portable(io.runtime(a.predictions_dir))
        if a.predictions_dir
        else None,
        "source_checkpoint": source.get("checkpoint") if source else None,
        "evaluation_ids": [r["id"] for r in checked],
        "backend": "rootless-bubblewrap-system-python",
        "time_limit_seconds": a.timeout,
        "metric": "HumanEval pass@1; one greedy completion per problem",
        "results": execution_stats(checked),
    }
    io.write_json(out / "summary.json", report)
    print(report, flush=True)


if __name__ == "__main__":
    main()
