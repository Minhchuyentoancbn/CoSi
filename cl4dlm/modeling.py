"""Pinned LLaDA architecture, tokenizer, frozen base and LoRA adapters."""

import hashlib
import importlib
import json
import sys
import types
from copy import deepcopy
from pathlib import Path
from urllib.request import urlopen

import torch
from peft import (
    LoraConfig,
    PeftModel,
    get_peft_model,
    get_peft_model_state_dict,
    set_peft_model_state_dict,
)
from safetensors.torch import load_file, save_file
from transformers import AutoTokenizer

from .io import REPO

UPSTREAM_COMMIT = "b8d76ff74b2053d359cd88fedfbc6362db17e3d7"


MODEL_FILES = {
    "configuration_llada.py": "68a8f137dd3884941c46fd615a8f6baf10276cab9d0005dd2c28b63b8b2b52a6",
    "modeling_llada.py": "2c1b9bc3f19370fef98383f0670f98d5d803b0577484593f6b94857224cedbd0",
}


def vendor_classes():
    """Import the pinned architecture without loading optional trainers."""
    root = Path(__file__).resolve().parents[1] / "third_party" / "dllm"
    folder = root / "dllm/pipelines/llada/models"
    for filename, expected in MODEL_FILES.items():
        path = folder / filename
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise RuntimeError(f"Missing or changed {filename}. Run cosi install-model")
    package = "_cl4dlm_llada_vendor"
    if package not in sys.modules:
        module = types.ModuleType(package)
        module.__path__ = [str(root / "dllm/pipelines/llada/models")]
        module.__package__ = package
        sys.modules[package] = module
    config = importlib.import_module(package + ".configuration_llada")
    model = importlib.import_module(package + ".modeling_llada")
    return config.LLaDAConfig, model.LLaDAModelLM


def load_tokenizer(config):
    """Load the checkpoint tokenizer without downloading the backbone weights."""
    tokenizer = AutoTokenizer.from_pretrained(
        config["id"],
        revision=config.get("revision"),
        trust_remote_code=False,
        padding_side="right",
    )
    vocabulary = tokenizer.get_vocab()
    for token in ("<|mdm_mask|>", "<|eot_id|>"):
        if token not in vocabulary:
            raise ValueError(f"Expected a LLaDA-Instruct tokenizer containing {token}")
    tokenizer.mask_token = "<|mdm_mask|>"
    tokenizer.eot_token_id = vocabulary["<|eot_id|>"]
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    if tokenizer.pad_token_id is None or not tokenizer.chat_template:
        raise ValueError("Tokenizer needs a padding token and an instruction template")
    return tokenizer


def activate(model, adapter="current", training=True):
    """Select an adapter and explicitly undo PEFT's trainability side effects."""
    if adapter not in ("current", "history") or (adapter == "history" and training):
        raise ValueError("Only the current adapter can be trained")
    model.set_adapter(adapter)
    model.train(training)
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(training and "lora_" in name and ".current." in name)


@torch.no_grad()
def copy_to_history(model):
    """Snapshot only current LoRA tensors; never duplicate the frozen backbone."""
    parameters = dict(model.named_parameters())
    count = 0
    for name, parameter in parameters.items():
        if "lora_" in name and ".current." in name:
            historical = parameters[name.replace(".current.", ".history.")]
            historical.copy_(parameter)
            historical.requires_grad_(False)
            count += 1
    if not count:
        raise RuntimeError("No current/history LoRA parameter pairs found")


def load_model(config, device, adapter_dir=None):
    """Load BF16 LLaDA, then add trainable current and frozen historical LoRA."""
    device = torch.device(device)
    if device.type != "cuda":
        raise ValueError("The production loader requires a CUDA GPU")
    torch.cuda.set_device(device)
    tokenizer = load_tokenizer(config)
    Config, Model = vendor_classes()
    base_config = Config.from_pretrained(config["id"], revision=config.get("revision"))
    base_config.use_cache = False
    base_config.flash_attention = False  # Upstream uses PyTorch SDPA here.
    for name in ("attention_dropout", "residual_dropout", "embedding_dropout"):
        setattr(base_config, name, 0.0)

    # The upstream loader disables this HF allocation warm-up too. Its large
    # speculative allocation can otherwise exceed a 24GB GPU during loading.
    from transformers import modeling_utils

    warmup = getattr(modeling_utils, "caching_allocator_warmup", None)
    if warmup is not None:
        modeling_utils.caching_allocator_warmup = lambda *args, **kwargs: None
    try:
        base = Model.from_pretrained(
            config["id"],
            revision=config.get("revision"),
            config=base_config,
            torch_dtype=torch.bfloat16,
            low_cpu_mem_usage=True,
            device_map={"": device},
        )
    finally:
        if warmup is not None:
            modeling_utils.caching_allocator_warmup = warmup
    if config.get("gradient_checkpointing", True):
        base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    if adapter_dir is None:
        lora = LoraConfig(
            r=config.get("lora_rank", 16),
            lora_alpha=config.get("lora_alpha", 32),
            target_modules=config.get("targets", ["q_proj", "k_proj", "v_proj"]),
            lora_dropout=0.0,
            bias="none",
            revision=config.get("revision"),
        )
        model = get_peft_model(base, lora, adapter_name="current")
    else:
        # Load adapter weights through CPU memory.
        # Without an explicit device, PEFT can temporarily load
        # every distributed rank's adapter onto GPU 0.
        model = PeftModel.from_pretrained(
            base, str(adapter_dir), adapter_name="current", is_trainable=True, torch_device="cpu"
        )
    historical_config = deepcopy(model.peft_config["current"])
    historical_config.inference_mode = True
    model.add_adapter("history", historical_config)
    copy_to_history(model)
    activate(model, "current", training=True)
    return model, tokenizer


@torch.no_grad()
def predict(model, input_ids, adapter="current"):
    """Inference callback that restores the previous adapter and training mode."""
    previous, training = model.active_adapter, model.training
    activate(model, "current" if adapter == "base" else adapter, training=False)
    try:
        if adapter == "base":
            with model.disable_adapter():
                return model(input_ids=input_ids, use_cache=False).logits
        return model(input_ids=input_ids, use_cache=False).logits
    finally:
        activate(model, previous, training=training)


def save_adapter(model, directory):
    """Write a standard PEFT adapter directory without an extra current/ level."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    state = get_peft_model_state_dict(model, adapter_name="current", save_embedding_layers=False)
    save_file(
        {name: value.detach().cpu().contiguous() for name, value in state.items()},
        str(directory / "adapter_model.safetensors"),
        metadata={"format": "pt"},
    )
    model.peft_config["current"].save_pretrained(directory)


@torch.no_grad()
def load_adapter_into(model, directory, adapter="current"):
    """Replace an existing adapter after validating config and all tensor shapes."""
    if adapter not in ("current", "history") or adapter not in model.peft_config:
        raise ValueError("Expected an existing current or history adapter")
    directory = Path(directory)
    saved = json.loads((directory / "adapter_config.json").read_text())
    expected_config = model.peft_config[adapter].to_dict()
    fields = (
        "peft_type",
        "r",
        "lora_alpha",
        "lora_dropout",
        "target_modules",
        "rank_pattern",
        "alpha_pattern",
        "fan_in_fan_out",
        "bias",
        "lora_bias",
        "use_rslora",
        "use_dora",
        "modules_to_save",
        "layers_to_transform",
        "layers_pattern",
        "target_parameters",
    )
    for field in fields:
        old, new = expected_config.get(field), saved.get(field)
        if field == "target_modules" and not isinstance(old, str):
            old, new = set(old or []), set(new or [])
        if old != new:
            raise ValueError(f"Incompatible adapter configuration: {field}")
    for field in ("base_model_name_or_path", "revision"):
        old, new = expected_config.get(field), saved.get(field)
        if old and new and old != new:
            raise ValueError(f"Incompatible adapter backbone: {field}")
    state = load_file(str(directory / "adapter_model.safetensors"), device="cpu")
    expected = get_peft_model_state_dict(model, adapter_name=adapter, save_embedding_layers=False)
    if set(state) != set(expected) or any(
        state[name].shape != value.shape for name, value in expected.items()
    ):
        raise ValueError("Adapter tensor keys or shapes do not match this model")
    set_peft_model_state_dict(model, state, adapter_name=adapter)


# Install the upstream architecture and license


def install(source=None):
    dest = REPO / "third_party/dllm"
    files = {"LICENSE": "cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30"}
    files.update({f"dllm/pipelines/llada/models/{name}": sha for name, sha in MODEL_FILES.items()})
    for name, expected in files.items():
        target = dest / name
        if target.exists():
            data = target.read_bytes()
        elif source is not None:
            data = (Path(source) / name).read_bytes()
        else:
            url = f"https://raw.githubusercontent.com/ZHZisZZ/dllm/{UPSTREAM_COMMIT}/{name}"
            with urlopen(url, timeout=60) as response:
                data = response.read()
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError(f"Unexpected contents for {name}")
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("xb") as handle:
                handle.write(data)
    print(f"Verified LLaDA architecture at {UPSTREAM_COMMIT}")
