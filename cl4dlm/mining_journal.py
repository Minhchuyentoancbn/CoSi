"""Process-interruption-safe persistence for log-confidence hybrid mining.

A committed example contains both the compact trajectory and all its teacher
scores. Final shards retain the historical schema and insertion order. No
changes to decoding, score computation, sampling, or the loss are made.
"""

import hashlib
import math
from pathlib import Path

from . import io

VERSION = "confidence-mining-journal-v1"


def digest(path):
    h = hashlib.sha256()

    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)

    return h.hexdigest()


class MiningJournal:
    """One writer per rank, under the parent experiment's exclusive lock."""

    def __init__(self, job_path, cache_path, rank, world, pending, confidence):
        self.rank, self.world = rank, world
        self.pending = pending
        self.confidence = confidence
        self.cache_path = Path(cache_path)

        spec = io.read_json(job_path)

        stage_path = io.runtime(spec["stage_job"])

        stage = io.read_json(stage_path)

        self.shard = io.runtime(spec["out"]) / f"rank-{rank}.jsonl"

        self.scores = self.cache_path / f"rank-{rank}.json"

        self.root = self.cache_path / "recovery" / f"rank-{rank}"

        self.metadata = self.root / "binding.json"
        self.done = self.root / "complete.json"

        self.binding = {
            "version": VERSION,
            "confidence_version": confidence.VERSION,
            "rank": rank,
            "world": world,
            "mining_job_sha256": digest(job_path),
            "stage_job_sha256": digest(stage_path),
            "memory_sha256": digest(io.runtime(stage["memory"])),
        }

        self.indices = None
        self.memory = None
        self.count = 0

    def example(self, index):
        return self.root / f"example-{index:08d}.json"

    def check_row(self, row, index):
        item = self.memory[index]

        if (
            row.get("index") != index
            or row.get("id") != item["row"]["id"]
            or row.get("task_id") != item["task_id"]
            or row.get("prompt_ids") != item["row"]["prompt_ids"]
            or not row.get("actions")
            or "gate_accepted" in row
        ):
            raise ValueError(f"Invalid mining journal trajectory: rank {self.rank}, index {index}")

    def check_bundle(self, bundle, index):
        from . import train_selector as base

        row = bundle["trajectory"]
        targets = bundle["targets"]

        self.check_row(row, index)

        if len(targets) != len(row["actions"]):
            raise ValueError(f"Incomplete teacher scores for example {index}")

        # Audit every state, including singleton/ineligible states.
        # The decoder has already verified the captured proposals.
        # This verifies alignment between the compact trajectory
        # and the persisted teacher scores.
        for step in range(len(row["actions"])):
            ids, candidates, selected = base.reconstruct(row, step)

            values = self.confidence.target_for_reconstructed(targets, ids, candidates, selected)

            if not all(math.isfinite(x) and x <= 1e-5 for x in values):
                raise ValueError(f"Invalid teacher scores for example {index}")

        return row, targets

    def final_binding(self):
        return {
            "binding": self.binding,
            "examples": len(self.indices),
            "trajectory_sha256": digest(self.shard),
            "targets_sha256": digest(self.scores),
        }

    def load(self, indices, memory):
        self.indices = list(indices)
        self.memory = memory

        if self.pending:
            raise ValueError("Unexpected pending teacher scores before mining")

        if self.metadata.exists():
            if io.read_json(self.metadata) != self.binding:
                raise ValueError(f"Mining journal binding changed: {self.root}")

        else:
            # A legacy prefix has no transactional guarantee.
            # Do not mix it with new examples or delete it
            # automatically.
            if (
                self.shard.exists()
                or self.scores.exists()
                or self.done.exists()
                or any(self.root.glob("example-*.json"))
            ):
                raise RuntimeError(
                    f"Unbound legacy mining artifacts: {self.root}; inspect before retrying"
                )

            io.write_json(self.metadata, self.binding)

        # Completed worker: validate the final shards and
        # return without running model inference again.
        if self.done.exists():
            if io.read_json(self.done) != self.final_binding():
                raise ValueError(f"Final mining shards changed: {self.root}")

            rows = io.read_rows(self.shard)

            if [r["index"] for r in rows] != self.indices:
                raise ValueError("Final mining shard has wrong indices")

            for row, index in zip(rows, self.indices):
                self.check_row(row, index)

            self.count = len(rows)

            return rows

        # Incomplete worker: recover its contiguous prefix
        # of fully committed examples.
        rows = []

        found = set(self.root.glob("example-*.json"))

        for index in self.indices:
            path = self.example(index)

            if path not in found:
                break

            row, _ = self.check_bundle(io.read_json(path), index)

            rows.append(row)
            found.remove(path)

        if found:
            raise ValueError(f"Mining journal is not a contiguous rank prefix: {self.root}")

        self.count = len(rows)

        return rows

    def commit(self, row):
        if self.indices is None or self.count >= len(self.indices):
            raise ValueError("Unexpected mining commit")

        index = self.indices[self.count]
        path = self.example(index)

        if path.exists():
            raise ValueError(f"Refusing to overwrite committed example: {path}")

        bundle = {"trajectory": row, "targets": self.pending}

        self.check_bundle(bundle, index)

        # io.write_json uses a same-directory atomic rename.
        # If the worker is killed before this rename, neither
        # object is considered committed.
        io.write_json(path, bundle)

        self.pending.clear()
        self.count += 1

    def finish(self):
        if self.indices is None or self.count != len(self.indices) or self.pending:
            raise ValueError("Cannot finalize incomplete mining journal")

        if self.done.exists():
            if io.read_json(self.done) != self.final_binding():
                raise ValueError("Final mining shard binding changed")

        else:
            rows = []
            targets = {}

            for index in self.indices:
                row, example_targets = self.check_bundle(io.read_json(self.example(index)), index)

                rows.append(row)

                for key, record in example_targets.items():
                    self.confidence.insert(targets, key, record)

            # Preserve the original output schema and order.
            # A crash between these writes leaves every
            # committed example available for recovery.
            io.write_rows(self.shard, rows)

            io.write_json(
                self.scores,
                {
                    "version": self.confidence.VERSION,
                    "rank": self.rank,
                    "world": self.world,
                    "targets": targets,
                },
            )

            io.write_json(self.done, self.final_binding())

        # Remove temporary example records only after both
        # final shards are bound to the completion marker.
        # A crash during cleanup is safe because the final
        # completion marker takes priority on resume.
        for index in self.indices:
            self.example(index).unlink(missing_ok=True)
