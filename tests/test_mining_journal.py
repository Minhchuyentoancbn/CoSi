"""CPU interruption/recovery checks; no model download or GPU required."""

import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from cl4dlm import confidence, io
from cl4dlm import cosi_runtime as runtime
from cl4dlm import train_selector as base
from cl4dlm.mining_journal import MiningJournal


class JournalTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(dir=io.REPO)

        self.addCleanup(temp.cleanup)

        self.root = Path(temp.name)

        self.folder = self.root / "hybrid"
        self.cache = self.root / "cache"

        self.memory = [
            {"task_id": "metamath_gsm", "row": {"id": str(i), "prompt_ids": [6 + i % 2]}}
            for i in range(10)
        ]

        self.memory_path = self.root / "memory.jsonl"
        self.stage = self.root / "stage.json"
        self.job = self.folder / "job.json"

        io.write_rows(self.memory_path, self.memory)

        io.write_json(self.stage, {"memory": str(self.memory_path)})

        io.write_json(
            self.job,
            {
                "stage_job": str(self.stage),
                "teacher": str(self.root / "adapter"),
                "out": str(self.folder),
            },
        )

    def journal(self, rank=0, world=1):
        return MiningJournal(self.job, self.cache, rank, world, {}, confidence)

    def example(self, index):
        item = self.memory[index]

        row = {
            "index": index,
            "id": item["row"]["id"],
            "task_id": item["task_id"],
            "prompt_ids": item["row"]["prompt_ids"],
            "mask_id": 0,
            "actions": [[i, 2] for i in range(32)],
            "eligible": [list(range(31))],
            "calls": {"predictor": 32, "selector": 32},
            "prediction": "sample",
        }

        targets = {}

        for step in range(32):
            ids, pos, local = base.reconstruct(row, step)

            targets[confidence.state_key(ids, pos)] = {
                "selected": [pos[local]],
                "scores": [-1.0] * len(pos),
            }

        return row, targets

    def commit(self, journal, index):
        row, scores = self.example(index)

        journal.pending.update(scores)
        journal.commit(row)

        self.assertFalse(journal.pending)

        return row

    def test_resume_and_byte_identical_shards(self):
        indices = list(range(10))

        j = self.journal()

        self.assertEqual(j.load(indices, self.memory), [])

        first = [self.commit(j, i) for i in indices[:3]]

        # Simulate process death while the next example
        # has uncommitted confidence scores in RAM.
        j.pending.update(self.example(3)[1])

        j = self.journal()

        self.assertEqual(j.load(indices, self.memory), first)

        for i in indices[3:]:
            self.commit(j, i)

        j.finish()

        expected_rows = []
        expected_targets = {}

        for i in indices:
            row, targets = self.example(i)

            expected_rows.append(row)

            for k, v in targets.items():
                confidence.insert(expected_targets, k, v)

        old_rows = self.root / "old.jsonl"
        old_targets = self.root / "old.json"

        io.write_rows(old_rows, expected_rows)

        io.write_json(
            old_targets,
            {"version": confidence.VERSION, "rank": 0, "world": 1, "targets": expected_targets},
        )

        self.assertEqual(j.shard.read_bytes(), old_rows.read_bytes())

        self.assertEqual(j.scores.read_bytes(), old_targets.read_bytes())

        self.assertFalse(list(j.root.glob("example-*.json")))

        # Simulate interruption during temporary-file cleanup.
        io.write_json(j.example(0), {"trajectory": first[0], "targets": self.example(0)[1]})

        resumed = self.journal()

        self.assertEqual(resumed.load(indices, self.memory), expected_rows)

        with patch.object(io, "write_json", side_effect=AssertionError("rewrite")):
            resumed.finish()

        self.assertFalse(resumed.example(0).exists())

    def test_crash_between_final_shard_writes(self):
        j = self.journal(0, 8)

        indices = [0, 8]

        j.load(indices, self.memory)

        for i in indices:
            self.commit(j, i)

        original = io.write_json

        def interrupted(path, value):
            if path == j.scores:
                raise RuntimeError("simulated interruption")

            return original(path, value)

        with patch.object(io, "write_json", side_effect=interrupted):
            with self.assertRaisesRegex(RuntimeError, "simulated interruption"):
                j.finish()

        self.assertTrue(j.shard.exists())

        self.assertFalse(j.done.exists())

        self.assertEqual(len(list(j.root.glob("example-*.json"))), 2)

        j = self.journal(0, 8)

        self.assertEqual([r["index"] for r in j.load(indices, self.memory)], indices)

        j.finish()

        self.assertTrue(j.done.exists())

        self.assertFalse(list(j.root.glob("example-*.json")))

    def test_failed_example_write_does_not_advance(self):
        j = self.journal(0, 8)

        j.load([0, 8], self.memory)

        row, scores = self.example(0)

        j.pending.update(scores)

        with patch.object(io, "write_json", side_effect=OSError("interrupted")):
            with self.assertRaises(OSError):
                j.commit(row)

        self.assertEqual(j.count, 0)

        self.assertFalse(j.example(0).exists())

        self.assertEqual(self.journal(0, 8).load([0, 8], self.memory), [])

    def test_reject_missing_score_nonprefix_and_modified_binding(self):
        j = self.journal(0, 8)

        j.load([0, 8], self.memory)

        row, scores = self.example(0)

        scores.pop(next(iter(scores)))

        j.pending.update(scores)

        with self.assertRaisesRegex(ValueError, "Incomplete teacher scores"):
            j.commit(row)

        self.assertFalse(j.example(0).exists())

        row, scores = self.example(8)

        io.write_json(j.example(8), {"trajectory": row, "targets": scores})

        with self.assertRaisesRegex(ValueError, "contiguous rank prefix"):
            self.journal(0, 8).load([0, 8], self.memory)

        io.write_json(self.stage, {"memory": str(self.memory_path), "changed": True})

        with self.assertRaisesRegex(ValueError, "binding changed"):
            self.journal(0, 8).load([0, 8], self.memory)

    def test_legacy_prefix_and_tampered_final_shard_rejected(self):
        j = self.journal(0, 8)

        io.write_rows(j.shard, [self.example(0)[0]])

        with self.assertRaisesRegex(RuntimeError, "Unbound legacy"):
            j.load([0, 8], self.memory)

        j.shard.unlink()

        j.load([0, 8], self.memory)

        for i in [0, 8]:
            self.commit(j, i)

        j.finish()

        io.write_json(j.scores, {})

        with self.assertRaisesRegex(ValueError, "Final mining shards changed"):
            self.journal(0, 8).load([0, 8], self.memory)

    def test_runtime_resumes_partial_ranks_and_audits_real_targets(self):
        j = self.journal(0, 8)

        j.load([0, 8], self.memory)

        self.commit(j, 0)

        def launch(*args, **kwargs):
            for rank in range(8):
                worker = self.journal(rank, 8)

                indices = list(range(len(self.memory)))[rank::8]

                saved = worker.load(indices, self.memory)

                for i in indices[len(saved) :]:
                    self.commit(worker, i)

                worker.finish()

        with patch.object(runtime, "launch", side_effect=launch) as mock:
            pool = runtime.hybrid_mine(self.stage, self.root / "adapter", self.folder, self.cache)

            self.assertEqual(mock.call_count, 1)

            self.assertEqual([r["index"] for r in io.read_rows(pool)], list(range(10)))

            self.assertEqual(io.read_json(self.cache / "complete.json")["eligible_states"], 310)

            self.assertEqual(
                runtime.hybrid_mine(self.stage, self.root / "adapter", self.folder, self.cache),
                pool,
            )

            self.assertEqual(mock.call_count, 1)

    def test_actual_worker_resume_with_cpu_decoder(self):
        import torch

        from cl4dlm import decoding

        indices = [0, 8]

        io.write_json(
            self.stage,
            {
                "memory": str(self.memory_path),
                "histories": {"metamath_gsm": str(self.root / "teacher")},
                "task": {
                    "settings": {
                        "model": {},
                        "decode": {
                            "gen_length": 512,
                            "block_length": 32,
                            "steps": 512,
                            "stop_at_eos": True,
                            "defer_stop_tokens": True,
                        },
                    }
                },
            },
        )

        class Model:
            def named_parameters(self):
                return []

            def __call__(self, input_ids, use_cache=False):
                logits = torch.zeros(1, input_ids.shape[1], 8)

                # EOS: exactly one completed block.
                logits[..., 7] = 10.0

                return SimpleNamespace(logits=logits)

        tokenizer = SimpleNamespace(
            mask_token_id=0, eos_token_id=7, eot_token_id=5, decode=lambda *a, **kw: "sample"
        )

        model = Model()

        fake = SimpleNamespace(
            load_model=lambda *a, **kw: (model, tokenizer),
            activate=lambda *a, **kw: None,
            load_adapter_into=lambda *a, **kw: None,
        )

        cpu = torch.device("cpu")

        args = SimpleNamespace(job=str(self.job))

        original = decoding.decode

        j = self.journal(0, 8)

        wrapped = confidence.recording_decoder(decoding, j.pending)

        commits = []

        def interrupt(*a, **kw):
            if len(commits) == 1:
                raise RuntimeError("interrupted in next decode")

            result = wrapped(*a, **kw)

            commits.append(1)

            return result

        with (
            patch.dict(sys.modules, {"cl4dlm.modeling": fake}),
            patch.dict(os.environ, {"RANK": "0", "WORLD_SIZE": "8", "LOCAL_RANK": "0"}),
            patch.object(torch, "device", return_value=cpu),
            patch.object(torch.cuda, "set_device"),
        ):
            with patch.object(decoding, "decode", interrupt):
                with self.assertRaisesRegex(RuntimeError, "interrupted in next decode"):
                    base.mine_worker(args, journal=j)

            self.assertEqual(j.count, 1)

            self.assertTrue(j.example(0).exists())

            j = self.journal(0, 8)

            wrapped = confidence.recording_decoder(decoding, j.pending)

            with patch.object(decoding, "decode", wraps=wrapped) as observed:
                base.mine_worker(args, journal=j)

                self.assertEqual(observed.call_count, 1)

            j.finish()

            self.assertEqual([r["index"] for r in io.read_rows(j.shard)], indices)

            j = self.journal(0, 8)

            with patch.object(fake, "load_model", side_effect=AssertionError("model reload")):
                base.mine_worker(args, journal=j)

                j.finish()

        self.assertIs(decoding.decode, original)

    def test_empty_rank(self):
        j = self.journal(11, 12)

        self.assertEqual(j.load([], self.memory), [])

        j.finish()

        self.assertEqual(io.read_rows(j.shard), [])

        self.assertEqual(io.read_json(j.scores)["targets"], {})
