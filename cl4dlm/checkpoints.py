"""Final adapters and compatibility checks at task boundaries."""

from pathlib import Path

from . import io


def save_final(model, optimizer, run, epoch, run_id):
    from .modeling import save_adapter

    folder = Path(run) / f"checkpoint-{epoch}"
    folder.mkdir(parents=True, exist_ok=False)
    save_adapter(model, folder)
    io.write_json(
        folder / "complete.json",
        {"format": "cl4dlm-adapter-v2", "step": epoch, "run_id": run_id, "optimizer_saved": False},
    )
    return folder


def verify(folder, *, run_id=None):
    folder = Path(folder)
    done = io.read_json(folder / "complete.json")
    for name in ("adapter_model.safetensors", "adapter_config.json"):
        path = folder / name
        if not path.is_file() or path.stat().st_size == 0:
            raise ValueError(f"Missing or empty adapter file: {path}")
    if not isinstance(done.get("step"), int) or done["step"] < 1:
        raise ValueError("Invalid checkpoint epoch")
    if run_id is not None and done.get("run_id") != run_id:
        raise ValueError("Checkpoint belongs to a different run")
    return done


def inspect_initial_adapter(directory, model_config):
    folder = io.runtime(directory)
    done = verify(folder)
    saved = io.read_json(folder / "adapter_config.json")
    for key, expected in (
        ("r", model_config["lora_rank"]),
        ("lora_alpha", model_config["lora_alpha"]),
        ("target_modules", model_config["targets"]),
    ):
        if saved.get(key) != expected:
            raise ValueError(f"Source LoRA configuration mismatch: {key}")
    parent = io.read_json(folder.parent / "run.json")
    for key in ("id", "revision", "lora_rank", "lora_alpha", "targets"):
        if parent.get("config", {}).get("model", {}).get(key) != model_config.get(key):
            raise ValueError(f"Source model mismatch: {key}")
    if parent.get("train_limit", 0):
        raise ValueError("Cannot use a diagnostic-subset checkpoint")
    if parent.get("run_id") and done.get("run_id") != parent["run_id"]:
        raise ValueError("Checkpoint/run identity mismatch")
    return {
        "path": str(folder),
        "source_task": parent["task"],
        "source_run_id": parent.get("run_id"),
        "source_checkpoint_step": done["step"],
    }
