"""Rebuild or import the fixed Multi-domain splits and verify public outputs."""

import ast
import os
import random
import re
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from . import benchmarks, io
from .benchmarks import gold_number, load_dataset, select_rows
from .code_execution import PROMPT_PROTOCOL, code_tree, read_suite
from .io import digest, sources
from .sft import make_example

MATH = (
    "Below is an instruction that describes a task. Write a response that "
    "appropriately completes the request.\n\n"
    "### Instruction:\n{question}\n\n"
    "### Response: Let's think step by step."
)
SUMMARY = (
    "Summarize the following news article. Write only the summary, "
    "without an introduction.\n\nArticle:\n"
)


def normalize(text):
    return " ".join(re.findall(r"[a-z0-9]+", text.casefold()))


def prompt(tokenizer, text):
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": text}], tokenize=True, add_generation_prompt=True
    )


def target(tokenizer, text, cfg):
    ids = tokenizer.encode(text, add_special_tokens=False)
    special = {tokenizer.eot_token_id, tokenizer.eos_token_id, tokenizer.mask_token_id}
    io.require(ids and not special.intersection(ids), "Empty response or embedded special token")
    if len(ids) + 1 > cfg["decode"]["gen_length"]:
        return None
    return ids + [tokenizer.eot_token_id]


def training_row(identifier, ids, response, reference="training-only"):
    return {
        "id": identifier,
        "prompt_ids": ids,
        "references": [reference],
        "targets": [response],
    }


def parquet(path, count):
    import pyarrow.parquet as pq

    rows = pq.read_table(path).to_pylist()
    io.require(len(rows) == count, f"Unexpected row count: {path.name}")
    return rows


def math_rows(raw, tokenizer, cfg):
    gsm = parquet(raw / "gsm8k_test.parquet", 1319)
    held_out = {normalize(r["question"]) for r in gsm}
    test = [
        {
            "id": f"gsm8k-test-{i:05d}",
            "prompt_ids": prompt(tokenizer, MATH.format(question=r["question"].strip())),
            "references": [gold_number(r["answer"])],
        }
        for i, r in enumerate(gsm)
    ]

    # The released task uses the first 5,000 eligible rows of a larger shuffled pool.
    source = io.read_json(raw / "MetaMathQA-395K.json")
    io.require(len(source) == 395000, "Unexpected MetaMathQA source size")
    indices = list(range(len(source)))
    random.Random(42).shuffle(indices)
    train, seen = [], set()
    for i in indices:
        row = source[i]
        if "GSM" in (row.get("type") or ""):
            continue
        query = (row.get("query") or "").strip()
        answer = (row.get("response") or "").strip()
        key = normalize(query)
        if not key or not answer or key in seen or key in held_out:
            continue
        if normalize(row.get("original_question") or "") in held_out:
            continue
        ids = prompt(tokenizer, MATH.format(question=query))
        if len(ids) > cfg["max_prompt_tokens"]:
            continue
        response = target(tokenizer, answer, cfg)
        if response is None:
            continue
        train.append(training_row(f"metamath-train-{i:06d}", ids, response))
        seen.add(key)
        if len(train) == 5000:
            break
    return train, test, {}


def functions(text):
    tree = code_tree(text)
    return (
        [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
        if tree
        else []
    )


def fingerprints(text):
    # Compare both the full response and a possible single fenced Python block.
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)\n?```", text, re.IGNORECASE | re.DOTALL)
    candidates = [text]
    if len(blocks) == 1:
        candidates.append(blocks[0].strip())
    elif "```" not in text:
        candidates.append(text.strip())
    return {ast.dump(tree) for s in candidates if (tree := code_tree(s)) is not None}


def held_out_code(humaneval, mbpp):
    """Keep the original MBPP exclusions even though only HumanEval is scored."""
    names, questions, programs = set(), set(), set()
    for row in humaneval:
        names.add(row["entry_point"])
        questions.add(normalize(row["prompt"]))
        for node in functions(row["prompt"]):
            if doc := ast.get_docstring(node):
                questions.add(normalize(doc))
        programs.update(fingerprints(row["prompt"] + row["canonical_solution"]))
    for row in mbpp:
        questions.add(normalize(row["prompt"]))
        called = {
            node.func.id
            for assertion in row["test_list"]
            for node in ast.walk(ast.parse(assertion))
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
        }
        public = {n.name for n in functions(row["code"])} & called
        io.require(public, "Missing MBPP callable")
        names.update(public)
        programs.update(fingerprints(row["code"]))
    return names, questions, programs


def filter_code(rows, blocked, tokenizer, cfg):
    names, questions, programs = blocked
    train, seen, skipped = [], set(), Counter()
    for i, row in enumerate(rows):
        text, answer = row["prompt"], row["target"]
        nodes = functions(text)
        if len(nodes) != 1 or not (doc := ast.get_docstring(nodes[0])):
            skipped["invalid_stub"] += 1
            continue
        key = normalize(text)
        if nodes[0].name in names:
            skipped["entry_point"] += 1
        elif key in questions or normalize(doc) in questions:
            skipped["question"] += 1
        elif key in seen:
            skipped["duplicate"] += 1
        elif programs.intersection(fingerprints(answer)):
            skipped["solution"] += 1
        else:
            ids = prompt(tokenizer, text)
            response = target(tokenizer, answer, cfg)
            if len(ids) > cfg["max_prompt_tokens"] or response is None:
                skipped["length"] += 1
                continue
            train.append(training_row(f"pacs-opencoder-{i:05d}", ids, response))
            seen.add(key)
    return train, skipped


def code_rows(raw, tokenizer, cfg):
    human = parquet(raw / "humaneval_test.parquet", 164)
    mbpp = parquet(raw / "mbpp_sanitized_test.parquet", 257)
    rows = io.read_rows(raw / "opencoder2505.jsonl")
    io.require(len(rows) == 2505, "Expected 2,505 PACS OpenCoder examples")
    train, skipped = filter_code(rows, held_out_code(human, mbpp), tokenizer, cfg)
    io.require(
        skipped == {"entry_point": 44, "question": 1, "duplicate": 4},
        f"Unexpected Code exclusions: {skipped}",
    )
    test, suites = [], []
    for row in human:
        identifier = "humaneval-" + row["task_id"].split("/")[-1].zfill(3)
        stub = row["prompt"]
        test.append(
            {
                "id": identifier,
                "prompt_ids": prompt(tokenizer, stub),
                "references": ["executable-test-suite"],
            }
        )
        suites.append(
            {
                "id": identifier,
                "suite": "humaneval",
                "entry_point": row["entry_point"],
                "prompt": stub,
                "test": row["test"],
                "gold_code": stub + row["canonical_solution"],
            }
        )
    return train, test, {"execution_tests.jsonl": suites}


def summary_indices():
    """Return source-order indices for the original splits, extension and reserve."""
    population = range(287113)
    initial = sorted(random.Random(42 + 11).sample(population, 4000))
    test = sorted(random.Random(42 + 37).sample(range(11490), 1000))
    used = set(initial)
    extra = sorted(random.Random(420051).sample([i for i in population if i not in used], 1000))
    used.update(extra)
    reserve = sorted(random.Random(420052).sample([i for i in population if i not in used], 512))
    return initial, test, extra, reserve


def articles(files, indices, expected_size):
    """Scan the Parquet shards in order, retaining only requested source rows."""
    import pyarrow.parquet as pq

    result = {}
    offset = 0
    positions = iter(sorted(indices))
    next_id = next(positions, None)
    for path in files:
        for batch in pq.ParquetFile(path).iter_batches(batch_size=1024):
            while next_id is not None and next_id < offset + len(batch):
                result[next_id] = batch.slice(next_id - offset, 1).to_pylist()[0]
                next_id = next(positions, None)
            offset += len(batch)
    io.require(
        offset == expected_size and len(result) == len(indices),
        "Incomplete CNN/DailyMail split",
    )
    return result


def summary_prompt(tokenizer, article, budget):
    ids = prompt(tokenizer, SUMMARY + article)
    if len(ids) <= budget:
        return ids
    tokens = tokenizer.encode(article, add_special_tokens=False)

    def prefix(n):
        text = tokenizer.decode(
            tokens[:n], skip_special_tokens=True, clean_up_tokenization_spaces=False
        )
        return prompt(tokenizer, SUMMARY + text)

    low, high = 0, len(tokens)
    while low < high:
        mid = (low + high + 1) // 2
        if len(prefix(mid)) <= budget:
            low = mid
        else:
            high = mid - 1
    io.require(low > 0, "Cannot fit article in prompt")
    return prefix(low)


def summary_rows(raw, tokenizer, cfg):
    initial, held_out, extra, reserve = summary_indices()
    pool = articles(
        [raw / f"cnn_train_{i}.parquet" for i in range(3)], initial + extra + reserve, 287113
    )
    evaluation = articles([raw / "cnn_test.parquet"], held_out, 11490)
    train, test = [], []
    seen_ids, seen_prompts, test_articles = set(), set(), set()
    for split, source, indices in (
        ("test", evaluation, held_out),
        ("train", pool, initial + extra + reserve),
    ):
        for i in indices:
            row = source[i]
            article = row["article"].strip()
            summary = " ".join(row["highlights"].split())
            io.require(article and summary and row["id"], "Incomplete CNN/DailyMail row")
            ids = summary_prompt(tokenizer, article, cfg["max_prompt_tokens"])
            key = tuple(ids)
            identifier = f"cnn-dm-{split}-{i:06d}"
            if split == "test":
                io.require(row["id"] not in seen_ids, "Duplicate test source ID")
                test_articles.add(" ".join(article.split()))
                test.append({"id": identifier, "prompt_ids": ids, "references": [summary]})
            else:
                response = target(tokenizer, summary, cfg)
                # The first 4K must stay intact. Only extension rows can be replaced.
                if len(train) >= 4000 and (
                    response is None or row["id"] in seen_ids or key in seen_prompts
                ):
                    continue
                io.require(
                    response and row["id"] not in seen_ids, f"Unexpected CNN/DailyMail row: {i}"
                )
                io.require(
                    " ".join(article.split()) not in test_articles, "Train/test article overlap"
                )
                train.append(training_row(identifier, ids, response, summary))
            seen_ids.add(row["id"])
            seen_prompts.add(key)
            if len(train) == 5000:
                break
    chosen = select_rows(test, limit=500, seed=42)
    return train, test, {"eval_ids.json": [r["id"] for r in chosen]}


# Prepare all tasks in a staging directory

BUILDERS = {"math": math_rows, "code": code_rows, "cnn_dailymail": summary_rows}


def verify(root):
    """Compare the public rebuild with the original preparation scripts' output."""
    expected = io.read_json(io.REPO / "configs/sources.json")["multidomain_checksums"]
    for filename, checksum in expected.items():
        io.require(digest(root / filename) == checksum, f"Prepared file mismatch: {filename}")
    print("Verified Multi-domain splits, evaluation IDs and HumanEval tests")


def existing(src, task, cfg):
    """Preserve the original import option for precomputed splits."""
    meta = io.read_json(src / "manifest.json")
    model = meta.get("config", {}).get("model", {})
    for key, field in (("model", "id"), ("revision", "revision")):
        saved = meta.get(key, model.get(field))
        io.require(not saved or saved == cfg["model"][field], "Model revision mismatch")
    io.require(
        meta["task"] == task["id"] and meta["primary_metric"] == task["metric"],
        f"Wrong task or metric: {src.name}",
    )
    for count in ("train_count", "test_count"):
        io.require(meta[count] == task[count], f"Wrong {src.name} {count}")

    def rows(filename, fields):
        return [{key: row[key] for key in fields} for row in io.read_rows(src / filename)]

    fields = ("id", "prompt_ids", "references")
    train = rows("train.jsonl", (*fields, "targets"))
    test = rows("test.jsonl", fields)
    extras = {}
    if task.get("execution"):
        io.require(meta["prompt_protocol"] == PROMPT_PROTOCOL, "Wrong prompt protocol")
        extras["execution_tests.jsonl"] = rows(
            "execution_tests.jsonl",
            ("id", "suite", "entry_point", "prompt", "test", "gold_code"),
        )
    if task.get("eval_ids"):
        extras["eval_ids.json"] = io.read_json(src / "eval_ids.json")
    return train, test, extras, meta.get("secondary_metrics", [])


def prepare(source, destination, offline=False):
    destination = io.runtime(destination)
    if destination.exists():
        raise FileExistsError(f"Refusing to overwrite {destination}")
    tasks = benchmarks.specification("multidomain")["tasks"]
    if source is None:
        if offline:
            os.environ["HF_HUB_OFFLINE"] = "1"
        from .modeling import load_tokenizer

        model = io.config(tasks["math"]["config"])["model"]
        tokenizer = load_tokenizer(model)
        raw = sources("multidomain", offline)
    else:
        source = Path(source).expanduser().resolve()

    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as tmp:
        stage = Path(tmp)
        for key, task in tasks.items():
            name = task["id"]
            cfg = io.config(task["config"])
            folder = stage / name
            print(f"Preparing {name}", flush=True)
            if source is None:
                io.require(cfg["model"] == model, "Tasks require different tokenizers")
                train, test, extras = BUILDERS[key](raw, tokenizer, cfg)
                for row in train:
                    make_example(row, tokenizer, cfg["decode"]["gen_length"])
                secondary = []
            else:
                train, test, extras, secondary = existing(source / name, task, cfg)

            manifest = {
                "protocol": "cl4dlm-prepared-v2",
                "task": name,
                "model": cfg["model"]["id"],
                "revision": cfg["model"]["revision"],
                "primary_metric": task["metric"],
                "secondary_metrics": secondary,
                "train_count": task["train_count"],
                "test_count": task["test_count"],
            }
            if task.get("execution"):
                manifest["prompt_protocol"] = PROMPT_PROTOCOL
                io.write_rows(folder / "execution_tests.jsonl", extras["execution_tests.jsonl"])
            ids = extras["eval_ids.json"] if task.get("eval_ids") else None
            if ids is not None:
                io.write_json(folder / "eval_ids.json", ids)
            io.write_rows(folder / "train.jsonl", train)
            io.write_rows(folder / "test.jsonl", test)
            io.write_json(folder / "manifest.json", manifest)
            _, parts, _, _ = load_dataset(cfg, task=name, prepared_dir=stage)
            selected = select_rows(parts["test"], ids=ids)
            io.require(
                len(selected) == task.get("eval_count", task["test_count"]),
                f"Wrong evaluation count for {name}",
            )
            print(f"{name}: {len(train)} train, {len(selected)} evaluated", flush=True)
        read_suite(stage)
        if source is None:
            verify(stage)
        stage.rename(destination)
