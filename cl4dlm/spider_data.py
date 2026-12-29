"""Prepare Spider permutation 1 and keep acquisition and replay splits distinct."""

import json
import re
import sqlite3
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from . import cosi_runtime as rt
from . import io
from .io import digest
from .io import sources as download_sources
from .sft import make_example
from .spider_metrics import database_path
from .spider_runtime import fixed_rows, need

COUNTS = (
    (2082, 518, 1049),
    (330, 82, 166),
    (238, 59, 120),
    (262, 65, 133),
    (296, 74, 148),
    (423, 105, 213),
    (200, 50, 101),
    (354, 88, 179),
    (336, 84, 169),
    (672, 168, 336),
    (212, 53, 106),
)
INSTRUCTION = (
    "Given the database schema and the question below, "
    "generate the SQL query that answers the question. "
    "Output only the SQL query, without explanation."
)


def task_name(index):
    return f"task_{index}"


def source_file(c3, task, split):
    return c3 / "train/data_train/spider/spider_perm_1" / task_name(task) / f"{split}_seq2seq.jsonl"


def normalize_source_row(raw):
    text = raw["text"]
    sql = raw["sql"].strip()
    example = raw["example"]
    need(isinstance(text, str) and text.strip(), "Missing C3 input text")
    need(bool(sql) and sql == example["query"].strip(), "Inconsistent gold SQL")
    need(bool(example["question"].strip()), "Missing question")
    return {
        "text": text,
        "sql": sql,
        "db_id": example["db_id"],
        "guid": str(example["guid"]),
        "question": example["question"],
    }


def tokenize_row(raw, tokenizer, task, split, index, cfg):
    r = normalize_source_row(raw)
    prompt = INSTRUCTION + "\n\n" + r["text"]
    rendered = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True
    )
    prompt_ids = tokenizer(rendered, add_special_tokens=False)["input_ids"]
    content = tokenizer(r["sql"], add_special_tokens=False)["input_ids"]
    special = {tokenizer.mask_token_id, tokenizer.eos_token_id, tokenizer.eot_token_id}
    need(not special.intersection(content), "Unexpected special token inside gold SQL")
    need(
        len(prompt_ids) <= cfg["max_prompt_tokens"],
        f"Prompt overflow: {task}/{split}/{index}, "
        f"{len(prompt_ids)} tokens. "
        "Increase the prompt budget after inspecting the audit.",
    )
    target = list(content) + [tokenizer.eot_token_id]
    if split == "train":
        need(
            len(target) <= cfg["decode"]["gen_length"],
            f"Training SQL overflow: {task}/{index}, "
            f"{len(target)} tokens. "
            "Audit before changing generation length.",
        )
    row = {
        "id": f"{task_name(task)}:{split}:{r['guid']}",
        "source_id": r["guid"],
        "source_index": index,
        "source_split": split,
        "db_id": r["db_id"],
        "question": r["question"],
        "prompt_ids": list(prompt_ids),
        "references": [r["sql"]],
        "gold_token_count": len(target),
    }
    if split == "train":
        row["targets"] = [target]
    return row


EXPECTED_FAILURES = Counter(
    {
        ("task_0", "train", "wta_1"): 1,
        ("task_0", "test", "wta_1"): 1,
        ("task_2", "train", "document_management"): 1,
        ("task_2", "test", "document_management"): 1,
        ("task_10", "test", "assets_maintenance"): 1,
    }
)


def verify_exclusions(exclusions):
    actual = Counter((x["task"], x["split"], x["db_id"]) for x in exclusions)
    if actual != EXPECTED_FAILURES or len({x["id"] for x in exclusions}) != 5:
        raise ValueError(f"Unexpected Spider reference failures: {actual}")


def save_split(folder, name, parts, cfg, sources):
    paths = []
    for split, rows in parts.items():
        p = folder / name / f"{split}.jsonl"
        fixed_rows(p, rows)
        paths.append(p)
    path = folder / name / "manifest.json"
    rt.freeze(
        path,
        {
            "protocol": "cl4dlm-prepared-v2",
            "task": name,
            "model": cfg["model"]["id"],
            "revision": cfg["model"]["revision"],
            "source_repo": cfg["source_repo"],
            "source_stream": "spider_perm_1",
            "primary_metric": "exact",
            "secondary_metrics": [],
            "scientific_primary_metric": "execution_accuracy",
            "source_sha256": sources,
            **{f"{k}_count": len(v) for k, v in parts.items()},
        },
    )
    return paths + [path]


def prepare(root, c3, scorer):
    from .modeling import load_tokenizer

    db_root = scorer.db_root
    tables_path = db_root / "tables.json"
    tables = {t["db_id"] for t in io.read_json(tables_path)}
    db_files = {tables_path}
    config = io.config("spider")
    tokenizer = load_tokenizer(config["model"])
    data_root = root / "stream"
    raw_root = root / "acquisition"
    cfg = dict(config, data_dir=str(data_root))
    first_cfg = dict(config, data_dir=str(raw_root))
    config_path = root / "spider_filtered_config.json"
    first_path = root / "acquisition_config.json"
    rt.freeze(config_path, cfg)
    rt.freeze(first_path, first_cfg)
    files = [config_path, first_path]
    counts, excluded, seen = {}, [], set()
    for task, sizes in enumerate(COUNTS):
        name = task_name(task)
        raw_rows, filtered, sources = {}, {}, {}
        for split, size in zip(("train", "dev", "test"), sizes):
            source = source_file(c3, task, split)
            rows = io.read_rows(source)
            need(len(rows) == size, f"Unexpected split size: {source}")
            sources[split] = rt.digest(source)
            raw_rows[split], filtered[split] = [], []
            for index, raw in enumerate(rows):
                row = tokenize_row(raw, tokenizer, task, split, index, cfg)
                guid = row["source_id"]
                need(guid not in seen, f"Duplicate GUID: {guid}")
                seen.add(guid)
                db = row["db_id"]
                need(db in tables, f"Unknown database: {db}")
                db_files.add(database_path(db_root, db))
                if split == "train":
                    make_example(row, tokenizer, cfg["decode"]["gen_length"])
                raw_rows[split].append(row)
                if split != "dev":
                    try:
                        scorer.gold_result(db, row["references"][0])
                    except RuntimeError as exc:
                        cause = exc.__cause__
                        if (
                            (name, split, db) not in EXPECTED_FAILURES
                            or not isinstance(cause, sqlite3.Error)
                            or "interrupted" in str(cause).lower()
                        ):
                            raise
                        excluded.append(
                            {"task": name, "split": split, "db_id": db, "id": row["id"]}
                        )
                        continue
                filtered[split].append(row)
        # Task 0 was fitted before the reference audit. Replay and testing use the filtered rows.
        if task == 0:
            files.extend(save_split(raw_root, name, raw_rows, first_cfg, sources))
        files.extend(save_split(data_root, name, filtered, cfg, sources))
        counts[name] = {k: len(v) for k, v in filtered.items()}
    verify_exclusions(excluded)
    rt.freeze(root / "filtering.json", excluded)
    files.append(root / "filtering.json")

    def hashes(paths):
        return {str(p): rt.digest(p) for p in sorted(paths)}

    return {
        "config": cfg,
        "config_path": config_path,
        "data_root": data_root,
        "initial_config": first_cfg,
        "initial_path": first_path,
        "filtered_counts": counts,
        "data_sha256": {"prepared_files": hashes(files), "databases": hashes(db_files)},
    }


# Install verified databases, stream files and comparator


def extract(raw, stage):
    # Extract only explicit members. Archive paths never determine output paths.
    with ZipFile(raw / "spider.zip") as archive:
        schema = archive.read("spider_data/tables.json")
        db = stage / "spider"
        db.mkdir()
        (db / "tables.json").write_bytes(schema)
        for table in json.loads(schema):
            name = table["db_id"]
            io.require(re.fullmatch(r"[A-Za-z0-9_-]+", name), "Invalid Spider database ID")
            relative = f"database/{name}/{name}.sqlite"
            target = db / relative
            target.parent.mkdir(parents=True)
            target.write_bytes(archive.read("spider_data/" + relative))

    with ZipFile(raw / "c3.zip") as archive:
        prefix = archive.namelist()[0].split("/")[0]
        for i in range(len(COUNTS)):
            for split in ("train", "dev", "test"):
                relative = source_file(Path("."), i, split)
                target = stage / "C3" / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(archive.read(f"{prefix}/{relative.as_posix()}"))

    comparator = stage / "test-suite-sql-eval"
    comparator.mkdir()
    for name in ("exec_eval.py", "parse.py"):
        (comparator / name).write_bytes((raw / name).read_bytes())


def install(offline=False):
    raw = download_sources("spider", offline)
    data = io.REPO / "data"
    destinations = {
        "spider": data / "spider",
        "C3": data / "C3",
        "test-suite-sql-eval": io.REPO / "third_party/test-suite-sql-eval",
    }
    with TemporaryDirectory(dir=data) as tmp:
        stage = Path(tmp)
        extract(raw, stage)
        for name, dest in destinations.items():
            if dest.exists():
                for path in (stage / name).rglob("*"):
                    if path.is_file():
                        current = dest / path.relative_to(stage / name)
                        io.require(
                            current.is_file() and digest(current) == digest(path),
                            f"Missing or different existing file: {current}",
                        )
        for name, dest in destinations.items():
            if not dest.exists():
                dest.parent.mkdir(parents=True, exist_ok=True)
                (stage / name).rename(dest)
    print("Verified Spider-Stream inputs. Run cosi check --benchmark spider")
