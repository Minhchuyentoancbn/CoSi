"""Decoding, cyclic replay, trajectory reconstruction and confidence matching."""

import tempfile
import unittest
from pathlib import Path

import torch

from cl4dlm import decoding, io
from cl4dlm.confidence import (
    VERSION,
    absolute_selection,
    confidence_loss,
    insert,
    ints,
    load_targets,
    recording_decoder,
    state_key,
    target_for,
    target_for_reconstructed,
)
from cl4dlm.decoding import decode
from cl4dlm.train_selector import (
    boundaries,
    compact,
    cpu_tree,
    cycle_indices,
    reconstruct,
)

try:
    import torch
except ImportError:
    raise unittest.SkipTest("Requires PyTorch")


class DecodingTests(unittest.TestCase):
    def test_block_stopping_and_reveal_budget(self):
        def logits(state):
            out = torch.zeros((1, state.shape[1], 10))
            out[..., 1] = 5
            out[0, 3, 7] = 10
            return out

        args = dict(
            mask_id=0,
            eos_id=(7, 9),
            gen_length=8,
            block_length=4,
            steps=6,
            select=logits,
            selector_last_steps=1,
            capture=True,
        )
        short = decode(torch.tensor([0]), logits, **args)
        full = decode(torch.tensor([0]), logits, stop_at_eos=False, **args)
        self.assertEqual([len(r["positions"]) for r in short["trace"]], [2, 1, 1])
        self.assertEqual(short["calls"], {"predictor": 3, "selector": 1})
        self.assertEqual(full["calls"], {"predictor": 6, "selector": 2})
        self.assertEqual(short["response_ids"], full["response_ids"])
        self.assertTrue(short["stopped_early"])

        for row in full["trace"]:
            self.assertEqual(row["state"][0], 0)
            self.assertTrue(all(row["state"][p] == 0 for p in row["positions"]))

        with self.assertRaises(ValueError):
            decode(
                torch.tensor([8]),
                logits,
                mask_id=0,
                eos_id=9,
                gen_length=8,
                block_length=4,
                steps=5,
            )

    def test_deferral_uses_predictor_stop_proposals(self):
        def predictor(state):
            out = torch.zeros((1, state.shape[1], 10))
            out[0, 1, 9] = 8
            out[0, 2, 1] = 5
            return out

        def selector(state):
            out = torch.zeros((1, state.shape[1], 10))
            out[0, 1, 9] = 9
            out[0, 2, 3] = 9
            out[0, 2, 1] = 4
            return out

        out = decode(
            torch.tensor([8]),
            predictor,
            select=selector,
            mask_id=0,
            eos_id=9,
            gen_length=4,
            block_length=2,
            steps=4,
            capture=True,
            defer_stop_tokens=True,
        )
        self.assertEqual(out["trace"][0]["positions"], [2])
        self.assertEqual(out["token_ids"], [9, 1])
        self.assertTrue(out["stopped_early"])

    def test_identity_selection(self):
        def predictor(state):
            logits = torch.zeros((1, state.shape[1], 10))
            logits[..., 1] = 5
            return logits

        options = dict(mask_id=0, eos_id=9, gen_length=8, block_length=4, steps=8, capture=True)
        native = decode(torch.tensor([8]), predictor, **options)
        hybrid = decode(torch.tensor([8]), predictor, select=predictor, **options)
        self.assertEqual(native["token_ids"], hybrid["token_ids"])
        self.assertEqual(
            [r["positions"] for r in native["trace"]], [r["positions"] for r in hybrid["trace"]]
        )
        self.assertEqual(native["calls"]["predictor"], 8)


class ConfidenceTests(unittest.TestCase):
    def test_losses_and_gradient(self):
        for mode in ("mse",):
            logits = torch.tensor([[[90.0, 0.0, 1.0], [99.0, 2.0, 0.0]]], requires_grad=True)
            logp = torch.log_softmax(logits[0, :, 1:], dim=-1).max(-1).values
            target = torch.tensor([-1.0, -2.0], requires_grad=True)
            expected = (logp - target).square().mean()
            actual = confidence_loss(logits, [0, 1], 0, target, mode)
            torch.testing.assert_close(actual, expected)
            actual.backward()
            self.assertTrue(torch.isfinite(logits.grad).all())
            self.assertGreater(logits.grad.abs().sum().item(), 0.0)
            self.assertEqual(logits.grad[0, :, 0].abs().sum().item(), 0.0)
            self.assertIsNone(target.grad)

    def test_zero_and_validation(self):
        logits = torch.tensor([[[99.0, 3.0, 2.0, 0.0]]], requires_grad=True)
        target = torch.log_softmax(logits[0, 0, 1:], -1).max().detach().reshape(1)
        for mode in ("mse",):
            self.assertAlmostEqual(
                confidence_loss(logits, [0], 0, target, mode).item(), 0.0, places=6
            )
        with self.assertRaises(ValueError):
            confidence_loss(logits, [0], 0, [float("-inf")], "mse")
        with self.assertRaises(ValueError):
            confidence_loss(logits, [0], 0, [0.0, 0.0], "mse")

    def test_recording_decoder_parity_and_actual_teacher_score(self):
        calls = {"p": 0, "s": 0}

        def predictor(state):
            calls["p"] += 1
            logits = torch.zeros(1, state.shape[1], 8)
            logits[..., 0] = 100.0  # never propose MASK
            logits[0, 1, 7] = 10.0  # stop proposal: defer, not a -inf target
            logits[0, 2:, 2] = 5.0
            return logits

        def teacher(state):
            calls["s"] += 1
            logits = torch.zeros(1, state.shape[1], 8)
            logits[..., 0] = 100.0
            logits[..., 3] = 6.0  # teacher's own argmax is not student's proposal
            logits[0, 1, 7] = 4.0
            return logits

        opts = dict(
            mask_id=0,
            eos_id=7,
            gen_length=4,
            block_length=2,
            steps=4,
            select=teacher,
            capture=True,
            stop_at_eos=False,
            defer_stop_tokens=True,
        )
        p = torch.tensor([6])
        expected = decoding.decode(p, predictor, **opts)
        calls.update(p=0, s=0)
        cache = {}
        actual = recording_decoder(decoding, cache)(p, predictor, **opts)
        self.assertEqual(actual, expected)
        self.assertEqual(calls, {"p": 4, "s": 4})
        self.assertEqual(len(cache), 4)
        first = actual["trace"][0]
        self.assertEqual(first["positions"], [2])
        targets = target_for(cache, first["state"], first["candidates"], first["positions"])
        t = teacher(torch.tensor([first["state"]]))[0, 1:3].clone()
        t[:, 0] = -torch.inf
        values = torch.tensor([7, 2])
        expected_scores = t.gather(1, values[:, None]).squeeze(1) - t.logsumexp(-1)
        torch.testing.assert_close(torch.tensor(targets), expected_scores)
        self.assertTrue(torch.isfinite(torch.tensor(targets)).all())
        with self.assertRaises(ValueError):
            target_for(cache, first["state"], first["candidates"], [1])

    def test_scalar_position_normalization(self):
        self.assertEqual(ints(2), [2])
        self.assertEqual(ints([2]), [2])
        self.assertEqual(ints(torch.tensor(2)), [2])
        self.assertEqual(ints(torch.tensor([[1, 2]])), [1, 2])
        ids, candidates = [6, 0, 0], [1, 2]
        cache = {state_key(ids, candidates): {"selected": [2], "scores": [-1.0, -2.0]}}
        self.assertEqual(target_for_reconstructed(cache, ids, candidates, 1), [-1.0, -2.0])
        with self.assertRaises(ValueError):
            target_for_reconstructed(cache, ids, candidates, 0)

    def test_local_indices(self):
        for candidates, local, absolute in (
            (list(range(84, 116)), 0, 84),
            ([114, 115], 1, 115),
            (list(range(116, 148)), 0, 116),
        ):
            self.assertEqual(absolute_selection(candidates, local), [absolute])
            ids = [0] * 596
            scores = [-float(i + 1) for i in range(len(candidates))]
            cache = {state_key(ids, candidates): {"selected": [absolute], "scores": scores}}
            self.assertEqual(target_for_reconstructed(cache, ids, candidates, local), scores)
            with self.assertRaises(ValueError):
                target_for_reconstructed(cache, ids, candidates, absolute)
        for bad in (-1, 2, [], [0, 1]):
            with self.assertRaises(ValueError):
                absolute_selection([114, 115], bad)

    def test_cache_checks_absolute_selection_not_just_shape(self):
        candidates = [114, 115]
        ids = [0] * 596
        cache = {state_key(ids, candidates): {"selected": [115], "scores": [-1.0, -2.0]}}
        with self.assertRaises(ValueError):
            target_for_reconstructed(cache, ids, candidates, 0)
        with self.assertRaises(ValueError):
            target_for_reconstructed(cache, ids, candidates[::-1], 0)
        self.assertEqual(target_for_reconstructed(cache, ids, candidates, 1), [-1.0, -2.0])

    def test_shards_and_conflict(self):
        with tempfile.TemporaryDirectory(dir=io.REPO) as tmp:
            folder = Path(tmp)
            key = state_key([3, 0], [1])
            rec = {"selected": [1], "scores": [-0.5]}
            for rank in range(2):
                io.write_json(
                    folder / f"rank-{rank}.json",
                    {"version": VERSION, "rank": rank, "world": 2, "targets": {key: rec}},
                )
            self.assertEqual(load_targets(folder, 2), {key: rec})
            cache = {key: rec}
            with self.assertRaises(ValueError):
                insert(cache, key, {"selected": [1], "scores": [-2.0]})


class SelectorTests(unittest.TestCase):
    def test_refresh_schedule(self):
        self.assertEqual(boundaries(308, 8), [39, 77, 116, 154, 193, 231, 270, 308])
        self.assertEqual(boundaries(313, 8), [40, 79, 118, 157, 196, 235, 274, 313])

    def test_cyclic_coverage_and_rank_partition(self):
        draws = sum([cycle_indices(100, 8, 42, update) for update in range(1, 26)], [])
        self.assertEqual(sorted(draws[:100]), list(range(100)))
        self.assertEqual(sorted(draws[100:]), list(range(100)))
        self.assertNotEqual(draws[:100], draws[100:])
        self.assertEqual(draws[96:104], cycle_indices(100, 8, 42, 13))
        self.assertEqual(
            cycle_indices(100, 8, 42, 9), [cycle_indices(100, 8, 42, 9)[rank] for rank in range(8)]
        )

    def test_compact_reconstructs_all_blocks(self):
        for length in (256, 512):
            with self.subTest(length=length):
                self.check_blocks(length)

    def check_blocks(self, length):
        def current(state):
            logits = torch.zeros((1, state.shape[1], 5))
            logits[:, :, 1] = torch.arange(state.shape[1]) % 32 + 1
            return logits

        def historical(state):
            logits = torch.zeros((1, state.shape[1], 5))
            logits[:, :, 1] = 33 - torch.arange(state.shape[1]) % 32
            return logits

        flags = []
        output = decode(
            torch.tensor([2, 2]),
            current,
            select=historical,
            mask_id=0,
            eos_id=(3, 4),
            gen_length=length,
            block_length=32,
            steps=length,
            capture=True,
            stop_at_eos=False,
            decision_observer=lambda scores, chosen, count: flags.append(len(scores) > 1),
        )

        trajectory = compact(
            0,
            {"task_id": "math", "row": {"id": "x", "prompt_ids": [2, 2]}},
            output,
            flags,
            0,
            length,
        )

        self.assertEqual(len(trajectory["actions"]), length)
        self.assertEqual([len(block) for block in trajectory["eligible"]], [31] * (length // 32))

        for step, event in enumerate(output["trace"]):
            ids, candidates, selected = reconstruct(trajectory, step)
            self.assertEqual(ids, event["state"])
            self.assertEqual(candidates, event["candidates"])
            self.assertEqual(candidates[selected], event["positions"][0])

    def test_optimizer_resume_matches_uninterrupted(self):
        def update(parameter, optimizer, step):
            optimizer.zero_grad()
            optimizer.param_groups[0]["lr"] = 0.01 / step
            ((parameter - step) ** 2).sum().backward()
            optimizer.step()

        parameter = torch.nn.Parameter(torch.tensor([0.2]))
        optimizer = torch.optim.AdamW([parameter], foreach=False)

        for step in (1, 2):
            update(parameter, optimizer, step)

        with tempfile.TemporaryDirectory(dir=io.REPO) as folder:
            path = Path(folder) / "state.pt"
            torch.save(cpu_tree(optimizer.state_dict()), path)

            resumed = torch.nn.Parameter(parameter.detach().clone())
            other = torch.optim.AdamW([resumed], foreach=False)
            other.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))

            for step in (3, 4):
                update(parameter, optimizer, step)
                update(resumed, other, step)

            torch.testing.assert_close(parameter, resumed, rtol=0, atol=0)
