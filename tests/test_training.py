"""Training inputs, distributed initialization and adapter updates."""

import copy
import json
import os
import sys
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

import torch
from peft import LoraConfig, PeftModel, get_peft_model

from cl4dlm import train
from cl4dlm.modeling import (
    activate,
    copy_to_history,
    load_adapter_into,
    predict,
    save_adapter,
    vendor_classes,
)
from cl4dlm.sft import (
    denoising_loss,
    epoch_batches,
    learning_rate_at_update,
    make_example,
    selected_training,
    zero_loss,
)
from cl4dlm.train import validate_lora, validate_trainable
from cl4dlm.train_selector import snapshot_and_release_optimizer


def tiny_base():
    """Instantiate the real LLaDA architecture with small CPU dimensions."""
    Config, Model = vendor_classes()
    module = sys.modules[Model.__module__]
    config = Config(
        d_model=32,
        n_heads=4,
        n_layers=2,
        mlp_hidden_size=64,
        embedding_size=128,
        vocab_size=128,
        max_sequence_length=64,
        rope=True,
        alibi=False,
        block_type="llama",
        activation_type="silu",
        weight_tying=False,
        include_bias=False,
        include_qkv_bias=False,
        init_device="cpu",
        attention_dropout=0.0,
        embedding_dropout=0.0,
        residual_dropout=0.0,
    )
    internal_config = module.create_model_config_from_pretrained_config(config)
    internal_config.init_device = "cpu"
    core = module.LLaDAModel(internal_config, init_params=True)
    return Model(config, model=core)


def tiny_adapters(base):
    """Attach exactly the adapter structure used by the production loader."""
    model = get_peft_model(
        base,
        LoraConfig(
            r=4,
            lora_alpha=8,
            target_modules=["q_proj", "k_proj", "v_proj"],
            lora_dropout=0.0,
            bias="none",
        ),
        adapter_name="current",
    )
    historical = deepcopy(model.peft_config["current"])
    historical.inference_mode = True
    model.add_adapter("history", historical)
    copy_to_history(model)
    activate(model)
    return model


class ModelTests(unittest.TestCase):
    """Check training, history isolation, checkpointing, and portable saves."""

    def setUp(self):
        torch.manual_seed(17)
        self.base = tiny_base()
        self.base_state = {k: v.clone() for k, v in self.base.state_dict().items()}
        self.model = tiny_adapters(self.base)
        self.ids = torch.tensor([[4, 5, 6, 7, 8, 9, 10, 11]])
        self.labels = self.ids.clone()
        self.labels[:, :3] = -100

    def test_history_isolation_and_round_trip(self):
        before = predict(self.model, self.ids, "history")
        self.assertTrue(self.model.training)
        self.assertEqual(self.model.active_adapter, "current")
        trainable = [p for p in self.model.parameters() if p.requires_grad]
        optimizer = torch.optim.SGD(trainable, lr=0.1)
        torch.manual_seed(32)
        loss = denoising_loss(self.model, self.ids, self.labels, 127, eps=0.5)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(all(p.grad is not None for p in trainable))
        self.assertTrue(any(p.grad.abs().sum().item() > 0 for p in trainable))
        optimizer.step()
        current = predict(self.model, self.ids)
        historical = predict(self.model, self.ids, "history")
        torch.testing.assert_close(historical, before, rtol=0, atol=0)
        self.assertFalse(torch.equal(current, historical))
        for name, parameter in self.model.named_parameters():
            self.assertEqual(parameter.requires_grad, "lora_" in name and ".current." in name)

        with tempfile.TemporaryDirectory(dir=os.environ["TMPDIR"]) as directory:
            save_adapter(self.model, directory)
            restored_base = tiny_base()
            restored_base.load_state_dict(self.base_state)
            restored = PeftModel.from_pretrained(
                restored_base, directory, adapter_name="current", is_trainable=True
            )
            restored.eval()
            with torch.no_grad():
                restored_logits = restored(input_ids=self.ids, use_cache=False).logits
            torch.testing.assert_close(restored_logits, current, rtol=0, atol=0)

        copy_to_history(self.model)
        torch.testing.assert_close(
            predict(self.model, self.ids, "history"), current, rtol=0, atol=0
        )

    def test_checkpointed_gradients_match(self):
        gradients = []
        for checkpointing in (False, True):
            if checkpointing:
                self.base.gradient_checkpointing_enable(
                    gradient_checkpointing_kwargs={"use_reentrant": False}
                )
            self.model.zero_grad(set_to_none=True)
            activate(self.model)
            torch.manual_seed(31)
            loss = denoising_loss(self.model, self.ids, self.labels, 127, eps=0.5)
            loss.backward()
            gradients.append(
                {
                    name: p.grad.clone()
                    for name, p in self.model.named_parameters()
                    if p.requires_grad
                }
            )
        for name in gradients[0]:
            torch.testing.assert_close(gradients[0][name], gradients[1][name])

    def test_load_into_existing_adapters(self):
        with torch.no_grad():
            for p in self.model.parameters():
                if p.requires_grad:
                    p.add_(torch.randn_like(p) * 0.03)
        saved_logits = predict(self.model, self.ids)
        with tempfile.TemporaryDirectory(dir=os.environ["TMPDIR"]) as directory:
            save_adapter(self.model, directory)
            with torch.no_grad():
                for p in self.model.parameters():
                    if p.requires_grad:
                        p.add_(0.2)
            changed_logits = predict(self.model, self.ids)
            self.assertFalse(torch.equal(saved_logits, changed_logits))
            load_adapter_into(self.model, directory, "history")
            torch.testing.assert_close(
                predict(self.model, self.ids, "history"), saved_logits, rtol=0, atol=0
            )
            torch.testing.assert_close(
                predict(self.model, self.ids), changed_logits, rtol=0, atol=0
            )
            load_adapter_into(self.model, directory)
            torch.testing.assert_close(predict(self.model, self.ids), saved_logits, rtol=0, atol=0)
            self.assertTrue(self.model.training)
            self.assertEqual(self.model.active_adapter, "current")
            config_path = Path(directory) / "adapter_config.json"
            invalid = json.loads(config_path.read_text())
            invalid["r"] += 1
            config_path.write_text(json.dumps(invalid))
            with self.assertRaisesRegex(ValueError, "configuration: r"):
                load_adapter_into(self.model, directory)
            torch.testing.assert_close(predict(self.model, self.ids), saved_logits, rtol=0, atol=0)

    def test_zero_loss(self):
        zero_loss(self.model).backward()
        for parameter in self.model.parameters():
            if parameter.requires_grad:
                self.assertIsNotNone(parameter.grad)
                self.assertEqual(parameter.grad.abs().sum().item(), 0.0)

    def test_explicit_corruption_generator_isolated(self):
        first = torch.Generator().manual_seed(57)
        second = torch.Generator().manual_seed(57)
        loss_a = denoising_loss(self.model, self.ids, self.labels, 127, eps=0.5, generator=first)
        torch.rand(100)  # Simulate unrelated replay/rollout random draws.
        loss_b = denoising_loss(self.model, self.ids, self.labels, 127, eps=0.5, generator=second)
        torch.testing.assert_close(loss_a, loss_b, rtol=0, atol=0)


ATTENTION = ("q_proj", "k_proj", "v_proj", "attn_out")
FULL = ATTENTION + ("ff_proj", "up_proj", "ff_out")


def config(projections):
    return {
        "model": {
            "lora_rank": 32,
            "lora_alpha": 64,
            "targets": (r".*\.transformer\.blocks\.[0-9]+\.(" + "|".join(projections) + r")$"),
        }
    }


def parameters(projections):
    return [
        (
            f"base_model.model.model.transformer.blocks."
            f"{layer}.{projection}.lora_{which}.current.weight",
            None,
        )
        for layer in range(32)
        for projection in projections
        for which in "AB"
    ]


class LoRAVariantTests(unittest.TestCase):
    def test_attention_only(self):
        cfg = config(ATTENTION)

        self.assertEqual(validate_lora(cfg), 32)
        validate_trainable(parameters(ATTENTION), cfg)

    def test_original_seven(self):
        cfg = config(FULL)

        self.assertEqual(validate_lora(cfg), 32)
        validate_trainable(parameters(FULL), cfg)

    def test_reject_partial_and_head(self):
        with self.assertRaisesRegex(ValueError, "four attention or seven"):
            validate_lora(config(ATTENTION[:-1]))

        cfg = config(FULL)
        cfg["model"]["targets"] = (
            r".*\.transformer\.(?:blocks\.[0-9]+\.(?:" + "|".join(FULL) + r")|ff_out)$"
        )

        with self.assertRaisesRegex(ValueError, "head"):
            validate_lora(cfg)

    def test_reject_missing_trainable(self):
        cfg = config(ATTENTION)

        with self.assertRaisesRegex(RuntimeError, "Expected"):
            validate_trainable(parameters(ATTENTION)[:-1], cfg)


class Tokenizer:
    eos_token_id = 126081
    eot_token_id = 126348
    mask_token_id = 126336


class SFTTests(unittest.TestCase):
    def setUp(self):
        self.row = {"prompt_ids": [9, 8], "targets": [[4, 5, 126348]], "references": ["target"]}

    def test_supervision_and_masked_tail(self):
        ids, labels, n = make_example(self.row, Tokenizer(), 8)
        self.assertEqual(n, 3)
        self.assertEqual(ids, [9, 8, 4, 5, 126348] + [126336] * 5)
        self.assertEqual(labels, [-100] * 2 + [4, 5, 126348] + [-100] * 5)
        self.assertEqual(len(ids), 10)
        self.assertNotIn(126081, ids[2:])

    def test_validation(self):
        for invalid in ([4, 126081], [4, 126348, 126348], [4, 126336, 126348], []):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                make_example({**self.row, "targets": [invalid]}, Tokenizer(), 8)
        with self.assertRaisesRegex(ValueError, "longer"):
            make_example(self.row, Tokenizer(), 2)

    def test_full_epoch_and_subset(self):
        for epoch in range(1, 6):
            batches = epoch_batches(2000, 8, 2, 42, epoch)
            self.assertEqual(len(batches), 125)
            self.assertEqual(sorted(i for batch in batches for i in batch), list(range(2000)))
        partial = epoch_batches(2000, 8, 3, 42, 1)
        self.assertEqual(len(partial[-1]), 8)
        self.assertEqual(sorted(i for batch in partial for i in batch), list(range(2000)))
        rows = [{"id": str(i)} for i in range(100)]
        self.assertIs(selected_training(rows, 42, 0), rows)
        subset = selected_training(rows, 42, 32)
        self.assertEqual(subset, selected_training(rows, 42, 32))
        self.assertEqual(len(set(row["id"] for row in subset)), 32)

    def test_cosine_schedule(self):
        total, warmup = 625, 31
        self.assertAlmostEqual(learning_rate_at_update(1, total, warmup, 2e-5, 2e-6), 2e-5 / 31)
        self.assertAlmostEqual(learning_rate_at_update(31, total, warmup, 2e-5, 2e-6), 2e-5)
        self.assertAlmostEqual(learning_rate_at_update(625, total, warmup, 2e-5, 2e-6), 2e-6)

    def test_frozen_head_scoped_lora(self):
        cfg = {
            "model": {
                "lora_rank": 64,
                "lora_alpha": 128,
                "targets": r".*\.transformer\.blocks\.[0-9]+\."
                r"(q_proj|k_proj|v_proj|attn_out|ff_proj|up_proj|ff_out)$",
            }
        }
        self.assertEqual(validate_lora(cfg), 64)
        modified = copy.deepcopy(cfg)
        modified["model"]["targets"] = (
            r".*\.transformer\."
            r"(?:blocks\.[0-9]+\."
            r"(?:q_proj|k_proj|v_proj|attn_out|ff_proj|up_proj|ff_out)|ff_out)$"
        )
        with self.assertRaisesRegex(ValueError, "head"):
            validate_lora(modified)


class FakeDistributed:
    def __init__(self):
        self.current_rank = 0
        self.message = None
        self.broadcasts = 0

    def is_initialized(self):
        return True

    def broadcast_object_list(self, values, *, src, device):
        assert src == 0
        assert device == "fake-device"
        self.broadcasts += 1

        if self.current_rank == 0:
            self.message = values[0]
        else:
            values[0] = self.message


class RunDirectoryTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.run = Path(self.temp.name) / "experiment" / "train"
        self.record = {"task": "metamath_gsm", "run_id": "test"}
        self.dist = FakeDistributed()

    def start(self, rank):
        self.dist.current_rank = rank
        train.initialize_run_directory(
            self.run, self.record, {"task": "metamath_gsm"}, rank, self.dist, "fake-device"
        )

    def test_directory_created_only_by_rank_zero(self):
        self.start(rank=0)
        original = (self.run / "run.json").read_bytes()

        self.start(rank=1)

        self.assertEqual((self.run / "run.json").read_bytes(), original)
        self.assertEqual(self.dist.broadcasts, 2)

    def test_existing_directory_rejected_by_all_ranks(self):
        self.run.mkdir(parents=True)

        with self.assertRaisesRegex(RuntimeError, "FileExistsError"):
            self.start(rank=0)

        with self.assertRaisesRegex(RuntimeError, "FileExistsError"):
            self.start(rank=1)

        self.assertFalse((self.run / "run.json").exists())

    def test_rank_zero_write_error_propagates(self):
        with patch.object(train.io, "write_json", side_effect=OSError("disk failure")):
            with self.assertRaisesRegex(RuntimeError, "disk failure"):
                self.start(rank=0)

        with self.assertRaisesRegex(RuntimeError, "disk failure"):
            self.start(rank=1)


class SelectorMemoryTests(unittest.TestCase):
    @staticmethod
    def trained_optimizer():
        parameter = torch.nn.Parameter(torch.tensor([0.25, -0.5]))
        optimizer = torch.optim.AdamW([parameter], lr=0.01, foreach=False)
        optimizer.zero_grad(set_to_none=True)
        ((parameter - 1) ** 2).sum().backward()
        optimizer.step()
        return parameter, optimizer

    def test_cpu_snapshot(self):
        parameter, optimizer = self.trained_optimizer()

        snapshot = snapshot_and_release_optimizer(optimizer, rank=0, save_continuation=True)

        self.assertIsNotNone(snapshot)
        self.assertEqual(len(optimizer.state), 0)
        self.assertIsNone(parameter.grad)

        self.assertTrue(
            all(
                tensor.device.type == "cpu"
                for state in snapshot["state"].values()
                for tensor in state.values()
                if isinstance(tensor, torch.Tensor)
            )
        )

        other_parameter = torch.nn.Parameter(parameter.detach().clone())
        other = torch.optim.AdamW([other_parameter], lr=0.01, foreach=False)
        other.load_state_dict(snapshot)

        self.assertTrue(other.state)

    def test_nonzero_rank_releases_state(self):
        parameter, optimizer = self.trained_optimizer()

        result = snapshot_and_release_optimizer(optimizer, rank=7, save_continuation=True)

        self.assertIsNone(result)
        self.assertEqual(len(optimizer.state), 0)
        self.assertIsNone(parameter.grad)

    def test_final_checkpoint_needs_no_optimizer_state(self):
        _, optimizer = self.trained_optimizer()

        result = snapshot_and_release_optimizer(optimizer, rank=0, save_continuation=False)

        self.assertIsNone(result)
        self.assertEqual(len(optimizer.state), 0)
