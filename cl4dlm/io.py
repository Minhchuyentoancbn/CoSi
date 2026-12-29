"""Atomic files, resolved experiment settings and verified public downloads."""

import hashlib
import json
import os
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def read_rows(path):
    text = Path(path).read_text(encoding="utf-8")
    rows = (
        json.loads(text)
        if text.lstrip().startswith("[")
        else [json.loads(line) for line in text.splitlines() if line.strip()]
    )
    require(
        isinstance(rows, list) and all(isinstance(r, dict) for r in rows),
        f"Expected JSON records: {path}",
    )
    return rows


def atomic(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = None
    try:
        with tempfile.NamedTemporaryFile(
            "w", encoding="utf-8", dir=path.parent, delete=False
        ) as handle:
            tmp = Path(handle.name)
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        tmp.replace(path)
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)


def write_json(path, value):
    atomic(path, json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def write_rows(path, rows):
    atomic(path, "".join(json.dumps(r, ensure_ascii=False, allow_nan=False) + "\n" for r in rows))


def runtime(value):
    """Resolve paths under the repository or explicitly configured runtime roots."""
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = REPO / path
    path = path.resolve()
    roots = [REPO.resolve()] + [
        Path(os.environ[k]).expanduser().resolve()
        for k in ("CL4DLM_ROOT", "CL4DLM_DATA_DIR", "CL4DLM_RUNS_DIR")
        if os.environ.get(k)
    ]
    require(
        any(path != r and path.is_relative_to(r) for r in roots),
        f"Path must be below repository/configured runtime root: {path}",
    )
    require(not path.is_relative_to(Path("/tmp")), "Do not use system /tmp")
    return path


def portable(path):
    path = Path(path).resolve()
    return str(path.relative_to(REPO)) if path.is_relative_to(REPO) else str(path)


def config(path):
    """Resolve a built-in task or a run-specific JSON file before validation."""
    name = str(path)
    named = name in ("math", "code", "summary", "spider")
    path = REPO / "configs/experiment.json" if named else Path(path)
    if not path.is_absolute():
        path = REPO / path
    text = os.path.expandvars(path.read_text(encoding="utf-8"))
    require("${" not in text, "Unresolved config environment variable")
    cfg = json.loads(text)
    if named:
        task = cfg["tasks"][name]
        cfg = {
            "data_dir": task["data_dir"],
            "source_repo": task["source_repo"],
            "max_prompt_tokens": task["max_prompt_tokens"],
            "model": cfg["model"],
            "decode": {**cfg["decode"], **task.get("decode", {})},
        }
    if "data_dir" in cfg:
        cfg["data_dir"] = str(runtime(cfg["data_dir"]))
    length, block, steps = (cfg["decode"][k] for k in ("gen_length", "block_length", "steps"))
    require(
        min(length, block, steps) > 0
        and length % block == 0
        and length // block <= steps <= length
        and steps % (length // block) == 0,
        "Invalid decoding schedule",
    )
    require(0 < cfg["max_prompt_tokens"] <= 4096 - length, "Invalid context budget")
    return cfg


# Raw data cache


def digest(path):
    sha = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            sha.update(block)
    return sha.hexdigest()


def fetch(path, spec, offline):
    if path.exists():
        require(digest(path) == spec["sha256"], f"Source checksum mismatch: {path}")
        return
    if offline:
        raise FileNotFoundError(f"Missing cached source: {path}")

    import requests

    print(f"Downloading {path.name}", flush=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        pending = Path(tmp) / path.name
        try:
            with requests.get(spec["url"], timeout=(30, 180), stream=True) as response:
                response.raise_for_status()
                with pending.open("xb") as output:
                    for block in response.iter_content(1 << 20):
                        output.write(block)
        except requests.RequestException as exc:
            raise RuntimeError(
                f"Download failed. Place the pinned file at {path} and retry."
            ) from exc
        require(
            digest(pending) == spec["sha256"],
            f"Unexpected download. Place the pinned file at {path} and retry.",
        )
        path.hardlink_to(pending)


def sources(benchmark, offline=False):
    folder = REPO / "data/raw"
    folder.mkdir(parents=True, exist_ok=True)
    specs = read_json(REPO / "configs/sources.json")[benchmark]
    for name, spec in specs.items():
        fetch(folder / name, spec, offline)
    return folder
