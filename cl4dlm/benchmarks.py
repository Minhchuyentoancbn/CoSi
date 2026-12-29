"""Prepared examples, task plans and per-example generation metrics."""

import re
import string
from collections import Counter
from functools import lru_cache

from . import io

SUPPORTED_METRICS = {
    "rouge_l",
    "chrf",
    "exact",
    "qa_exact",
    "qa_f1",
    "gsm8k_last_number_exact",
    "python_syntax",
}


def _check_examples(rows, *, train, label):
    ids = set()

    if not rows:
        raise ValueError(f"No {label} examples")

    for row in rows:
        identifier = row.get("id")
        prompt = row.get("prompt_ids")

        if not isinstance(identifier, str) or not identifier or identifier in ids:
            raise ValueError(f"Invalid or duplicate ID in {label}: {identifier!r}")

        ids.add(identifier)

        if (
            not isinstance(prompt, list)
            or not prompt
            or any(not isinstance(x, int) or x < 0 for x in prompt)
        ):
            raise ValueError(f"Invalid prompt_ids in {label}: {identifier}")

        refs = row.get("references")

        if (
            not isinstance(refs, list)
            or not refs
            or any(not isinstance(x, str) or not x.strip() for x in refs)
        ):
            raise ValueError(f"Invalid references in {label}: {identifier}")

        if train:
            targets = row.get("targets")

            if (
                not isinstance(targets, list)
                or not targets
                or any(
                    not isinstance(t, list)
                    or not t
                    or any(not isinstance(x, int) or x < 0 for x in t)
                    for t in targets
                )
            ):
                raise ValueError(f"Invalid tokenized targets in {label}: {identifier}")


def load_dataset(cfg, *, dataset="prepared", task, prepared_dir=None):
    if dataset != "prepared":
        raise ValueError("Use the unified prepared-data format")
    root = io.runtime(prepared_dir or cfg["data_dir"])
    folder = root / task
    manifest = io.read_json(folder / "manifest.json")
    if manifest.get("protocol") not in ("cl4dlm-prepared-v1", "cl4dlm-prepared-v2"):
        raise ValueError("Unrecognized prepared-data format")
    if manifest.get("task") != task:
        raise ValueError("Task differs from dataset metadata")
    primary = manifest.get("primary_metric")
    secondary = manifest.get("secondary_metrics", [])
    if primary not in SUPPORTED_METRICS or not isinstance(secondary, list):
        raise ValueError("Invalid evaluation metric")
    if (
        primary in secondary
        or len(set(secondary)) != len(secondary)
        or any(m not in SUPPORTED_METRICS for m in secondary)
    ):
        raise ValueError("Invalid secondary metrics")
    parts = {}
    for split in ("train", "test"):
        rows = io.read_rows(folder / f"{split}.jsonl")
        _check_examples(rows, train=split == "train", label=f"{task}/{split}")
        if len(rows) != manifest.get(f"{split}_count"):
            raise ValueError(f"Incomplete {task}/{split}")
        for row in rows:
            if len(row["prompt_ids"]) > cfg["max_prompt_tokens"]:
                raise ValueError(f"Prompt exceeds configured budget: {row['id']}")
            if split == "train" and any(
                len(t) > cfg["decode"]["gen_length"] for t in row["targets"]
            ):
                raise ValueError(f"Target exceeds response canvas: {row['id']}")
        parts[split] = rows
    model = manifest.get("model", manifest.get("config", {}).get("model", {}).get("id"))
    revision = manifest.get("revision", manifest.get("config", {}).get("model", {}).get("revision"))
    if (
        model
        and model != cfg["model"]["id"]
        or revision
        and revision != cfg["model"].get("revision")
    ):
        raise ValueError("Prepared data uses a different tokenizer/model")
    return manifest, parts, primary, secondary


def score_prediction(prediction, references, primary, secondary):
    return {m: score(prediction, references, m) for m in (primary, *secondary)}


def select_rows(rows, limit=0, seed=42, ids=None):
    """Keep the original seeded-subsampling rule, or use explicit frozen IDs."""
    import random

    if ids is not None:
        if limit:
            raise ValueError("Specify IDs or a sample limit, not both")
        by_id = {r["id"]: r for r in rows}
        if len(by_id) != len(rows) or not ids or len(set(ids)) != len(ids):
            raise ValueError("Duplicate or empty evaluation IDs")
        if not set(ids) <= set(by_id):
            raise ValueError("Evaluation IDs missing from the test split")
        return [by_id[i] for i in ids]
    if not isinstance(limit, int) or not 0 <= limit <= len(rows):
        raise ValueError("Invalid evaluation sample limit")
    if not limit:
        return rows
    positions = sorted(random.Random(seed).sample(range(len(rows)), limit))
    return [rows[i] for i in positions]


# Multi-domain task order and frozen evaluation populations

FAMILIES = ("multidomain",)


def specification(family):
    if family not in FAMILIES:
        raise ValueError(f"Unknown stream: {family}")
    return io.read_json(io.REPO / "configs/experiment.json")[family]


def task_rows(task):
    cfg = task.get("settings") or io.config(task["config"])
    folder = cfg["data_dir"]
    manifest, parts, primary, secondary = load_dataset(cfg, task=task["id"], prepared_dir=folder)
    if len(parts["train"]) != task["train_count"] or len(parts["test"]) != task["test_count"]:
        raise ValueError(f"Unexpected sizes: {task['name']}")
    if primary != task["metric"]:
        raise ValueError(f"Unexpected metric: {task['name']}")
    ids = io.read_json(io.REPO / task["eval_ids"]) if task.get("eval_ids") else None
    selected = select_rows(parts["test"], ids=ids)
    if len(selected) != task.get("eval_count", task["test_count"]):
        raise ValueError(f"Wrong evaluation count: {task['name']}")
    return manifest, parts["train"], selected, primary, secondary


def plan(family, order, seed=42):
    spec = specification(family)
    names = spec["orders"].get(order, [s.strip() for s in order.split(",")])
    if len(names) != len(set(names)) or set(names) != set(spec["tasks"]):
        raise ValueError("Order must contain every stream task exactly once")
    if seed < 0:
        raise ValueError("Seed must be nonnegative")
    tasks = []
    for stage, name in enumerate(names, 1):
        task = {"stage": stage, "name": name, **spec["tasks"][name]}
        task["settings"] = io.config(task["config"])
        task["settings"]["data_dir"] = io.portable(task["settings"]["data_dir"])
        _, _, selected, _, _ = task_rows(task)
        task["evaluation_ids"] = [r["id"] for r in selected]
        tasks.append(task)
    return {
        "format": "cl4dlm-seqft-v1",
        "benchmark": family,
        "order": names,
        "seed": seed,
        "recipe": spec["recipe"],
        "tasks": tasks,
        "evaluation_note": "Official test data were exposed during exploratory recipe development.",
    }


# GSM8K final-number scoring

NUMBER_TEXT = r"[-+]?(?:\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?|\.\d+)"

NUMBER = re.compile(r"(?<![A-Za-z0-9])(" + NUMBER_TEXT + r")(?![A-Za-z0-9])")

GOLD_NUMBER = re.compile(NUMBER_TEXT)


def extract_last_number(text):
    """Return the last number as a string, without commas."""
    if not isinstance(text, str):
        return None

    matches = list(NUMBER.finditer(text))

    if not matches:
        return None

    return matches[-1].group(1).replace(",", "")


def gold_number(answer):
    """Read GSM8K's official #### final answer."""
    if not isinstance(answer, str) or "####" not in answer:
        raise ValueError("GSM8K gold response needs a #### final answer")

    tail = answer.rsplit("####", 1)[1].strip()

    if GOLD_NUMBER.fullmatch(tail) is None:
        raise ValueError(f"Unrecognized GSM8K gold answer: {tail!r}")

    return tail.replace(",", "")


def last_number_accuracy(prediction, references):
    if not isinstance(references, list) or not references:
        raise ValueError("At least one GSM8K numeric reference is required")

    predicted = extract_last_number(prediction)

    if predicted is None:
        return 0.0

    return float(any(predicted == reference for reference in references))


# Per-example metrics


def normalize_qa(text):
    text = text.lower().translate(str.maketrans("", "", string.punctuation))
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", text).split())


@lru_cache(maxsize=1)
def _rouge():
    from rouge_score.rouge_scorer import RougeScorer

    return RougeScorer(["rougeL"], use_stemmer=True)


def score(prediction, references, metric):
    """Return reference-based scores for acquisition and evaluation."""
    references = [references] if isinstance(references, str) else references

    if (
        not isinstance(prediction, str)
        or not references
        or any(not isinstance(reference, str) for reference in references)
    ):
        raise ValueError("Provide a prediction string and nonempty references")

    values = []

    for reference in references:
        if metric == "exact":
            value = float(prediction == reference)

        elif metric == "qa_exact":
            value = float(normalize_qa(prediction) == normalize_qa(reference))

        elif metric == "qa_f1":
            pred = normalize_qa(prediction).split()
            gold = normalize_qa(reference).split()
            overlap = sum((Counter(pred) & Counter(gold)).values())
            value = (
                2.0 * overlap / (len(pred) + len(gold)) if pred and gold else float(pred == gold)
            )

        elif metric == "gsm8k_last_number_exact":
            value = last_number_accuracy(prediction, [reference])

        elif metric == "rouge_l":
            value = _rouge().score(reference, prediction)["rougeL"].fmeasure

        elif metric == "chrf":
            from sacrebleu import sentence_chrf

            value = sentence_chrf(prediction, [reference]).score / 100.0

        elif metric == "python_syntax":
            from .code_execution import code_tree, extract_python

            source = extract_python(prediction)
            value = float(source is not None and code_tree(source) is not None)

        else:
            raise ValueError(f"Unknown metric: {metric}")

        values.append(float(value))

    return max(values)
