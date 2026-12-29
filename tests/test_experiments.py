"""Public data preparation, command dispatch, scheduling and comparison reports."""

import hashlib
import json
import sqlite3
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import call, patch
from zipfile import ZipFile

from cl4dlm import benchmarks, cli, io, run_cosi, spider_data, spider_runtime
from cl4dlm import confidence as gated
from cl4dlm import cosi_runtime as runtime
from cl4dlm import evaluate as evaluation
from cl4dlm import multidomain_data as md
from cl4dlm import run_seqft as seq
from cl4dlm import train_selector as base
from cl4dlm.benchmarks import last_number_accuracy, score, select_rows
from cl4dlm.code_execution import (
    code_tree,
    execution_stats,
    extract_python,
    full_candidate,
)
from cl4dlm.code_execution import test_program as build_test_program
from cl4dlm.io import REPO
from cl4dlm.spider_data import source_file
from cl4dlm.spider_metrics import safe_query


class Tokenizer:
    mask_token_id, eos_token_id, eot_token_id = 0, 1, 2

    def apply_chat_template(self, messages, tokenize, add_generation_prompt):
        assert tokenize and add_generation_prompt
        return [3, *map(ord, messages[0]["content"]), 4]

    def encode(self, text, **kwargs):
        return list(map(ord, text))

    def decode(self, ids, **kwargs):
        return "".join(map(chr, ids))


class PreparationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(dir=io.REPO)
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.tokenizer = Tokenizer()
        self.cfg = {"max_prompt_tokens": 512, "decode": {"gen_length": 512}}

    def test_source_cache(self):
        data = b"verified"
        spec = {"url": "https://example.org/test", "sha256": hashlib.sha256(data).hexdigest()}
        path = self.root / "test"
        with patch("requests.get") as get:
            with self.assertRaises(FileNotFoundError):
                io.fetch(path, spec, True)
            get.assert_not_called()
            response = get.return_value.__enter__.return_value
            response.iter_content.return_value = [b"error"]
            with self.assertRaisesRegex(ValueError, "Unexpected download"):
                io.fetch(path, spec, False)
            self.assertFalse(path.exists())
            response.iter_content.return_value = [data]
            io.fetch(path, spec, False)
            io.fetch(path, spec, True)
            path.write_bytes(b"tampered")
            with self.assertRaisesRegex(ValueError, "checksum mismatch"):
                io.fetch(path, spec, False)
            self.assertEqual(path.read_bytes(), b"tampered")
            self.assertEqual(get.call_count, 2)

    def test_no_overwrite(self):
        with self.assertRaises(FileExistsError):
            md.prepare(None, self.root)

    def test_math_boundaries(self):
        self.assertEqual(md.target(self.tokenizer, "x" * 511, self.cfg), [120] * 511 + [2])
        self.assertIsNone(md.target(self.tokenizer, "x" * 512, self.cfg))
        self.assertEqual(md.normalize("What is 2+2?"), md.normalize("WHAT is 2 + 2"))
        self.assertEqual(md.gold_number("Steps\n#### 1,200"), "1200")

    def test_code_training_exclusions(self):
        human = [
            {
                "prompt": 'def a():\n    "Test question"\n',
                "entry_point": "a",
                "canonical_solution": "    return 7\n",
            }
        ]
        mbpp = [
            {
                "prompt": "Another question",
                "code": "def b(): return 5",
                "test_list": ["assert b() == 5"],
            }
        ]
        blocked = md.held_out_code(human, mbpp)

        def sample(name, doc, answer="    return 0\n"):
            return {"prompt": f'def {name}():\n    "{doc}"\n', "target": answer}

        rows = [
            sample("a", "one"),
            sample("b", "two"),
            sample("c", "Test question"),
            sample("d", "new", "def b(): return 5"),
            sample("e", "yes"),
            sample("e", "yes"),
        ]
        train, skipped = md.filter_code(rows, blocked, self.tokenizer, self.cfg)
        self.assertEqual(skipped, {"entry_point": 2, "question": 1, "solution": 1, "duplicate": 1})
        self.assertEqual([r["id"] for r in train], ["pacs-opencoder-00004"])
        self.assertEqual(train[0]["targets"][0], self.tokenizer.encode(rows[4]["target"]) + [2])

    def test_summary_splits(self):
        initial, test, extra, reserve = md.summary_indices()
        self.assertEqual([len(x) for x in (initial, test, extra, reserve)], [4000, 1000, 1000, 512])
        self.assertEqual(len(set(initial + extra + reserve)), 5512)
        self.assertEqual([initial[0], test[0], extra[0], reserve[0]], [1, 12, 379, 10])
        selected = select_rows([{"id": f"cnn-dm-test-{i:06d}"} for i in test], limit=500, seed=42)
        path = self.root / "eval_ids.json"
        io.write_json(path, [r["id"] for r in selected])
        expected = io.read_json(io.REPO / "configs/sources.json")["multidomain_checksums"]
        self.assertEqual(io.digest(path), expected["cnn_dailymail/eval_ids.json"])

    def test_article_prefix(self):
        ids = md.summary_prompt(self.tokenizer, "abcdefgh", len(md.SUMMARY) + 5)
        self.assertEqual(ids, md.prompt(self.tokenizer, md.SUMMARY + "abc"))

    def test_spider_installation(self):
        raw = self.root / "data/raw"
        raw.mkdir(parents=True)
        with ZipFile(raw / "spider.zip", "w") as z:
            z.writestr("spider_data/tables.json", json.dumps([{"db_id": "db"}]))
            z.writestr("spider_data/database/db/db.sqlite", b"fixture")
            z.writestr("../unexpected", b"ignored")
        with ZipFile(raw / "c3.zip", "w") as z:
            for split in ("train", "dev", "test"):
                z.writestr(str(source_file(Path("C3"), 0, split)), b"{}")
        for f in ("exec_eval.py", "parse.py"):
            (raw / f).write_text("# fixture")
        with (
            patch.object(io, "REPO", self.root),
            patch.object(spider_data, "COUNTS", [1]),
            patch.object(spider_data, "download_sources", return_value=raw),
        ):
            spider_data.install()
            spider_data.install(offline=True)
            self.assertFalse((raw.parent / "unexpected").exists())
            path = raw.parent / "spider/database/db/db.sqlite"
            self.assertEqual(path.read_bytes(), b"fixture")
            path.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "different existing file"):
                spider_data.install()
            self.assertEqual(path.read_bytes(), b"changed")

    def test_spider_timestamp_default(self):
        path = self.root / "votes.sqlite"
        con = sqlite3.connect(path)
        try:
            con.execute("CREATE TABLE votes(created timestamp DEFAULT CURRENT_TIMESTAMP)")
            con.execute("INSERT INTO votes VALUES ('2000-01-01')")
            con.commit()
        finally:
            con.close()
        self.assertEqual(safe_query(path, "SELECT created FROM votes"), [("2000-01-01",)])
        with self.assertRaises(sqlite3.DatabaseError):
            safe_query(path, "SELECT CURRENT_TIMESTAMP")
        with self.assertRaises(ValueError):
            safe_query(path, "DELETE FROM votes")


class CodeSyntaxTests(unittest.TestCase):
    def test_unfenced_python_and_fenced_python(self):
        code = "def f(x):\n    return x + 1"
        self.assertEqual(extract_python(code), code)
        self.assertEqual(extract_python(f"```python\n{code}\n```"), code)
        self.assertIsNotNone(code_tree(code))
        self.assertEqual(score(code, ["executable-test-suite"], "python_syntax"), 1.0)

    def test_multiple_fences_and_invalid_syntax(self):
        self.assertIsNone(extract_python("```python\nx=1\n```\n```python\ny=2\n```"))
        self.assertIsNone(code_tree("def ("))
        self.assertEqual(score("def (", ["executable-test-suite"], "python_syntax"), 0.0)

    def test_raw_stub_completion(self):
        row = {"suite": "humaneval", "entry_point": "f", "prompt": "def f(x):"}
        self.assertEqual(full_candidate(row, "    return x + 1"), "def f(x):\n    return x + 1\n")


class CommandTests(unittest.TestCase):
    def test_default_training(self):
        with (
            patch("cl4dlm.modeling.vendor_classes"),
            patch.object(cli, "run") as run,
            patch.object(cli, "report") as report,
        ):
            cli.main(["train"])
        self.assertEqual(
            run.call_args_list,
            [
                call("multidomain", 42, ("cosi",), check=False),
                call("spider", 42, ("cosi",), check=False),
            ],
        )
        report.assert_called_once_with(("multidomain", "spider"), [42], ("cosi",), runs_dir=None)

    def test_multiple_seeds_and_matched_baselines(self):
        with (
            patch("cl4dlm.modeling.vendor_classes"),
            patch.object(cli, "run") as run,
            patch.object(cli, "report") as report,
        ):
            cli.main(["train", "--benchmark", "spider", "--method", "all", "--seeds", "0", "7"])
        self.assertEqual(
            run.call_args_list,
            [call("spider", seed, ("seqft", "cosi", "er"), check=False) for seed in (0, 7)],
        )
        report.assert_called_once_with(("spider",), [0, 7], cli.METHODS, runs_dir=None)

    def test_check_never_trains_or_reports(self):
        with (
            patch("cl4dlm.modeling.vendor_classes"),
            patch.object(cli.run_spider, "run") as launch,
            patch.object(cli, "report") as report,
        ):
            cli.main(["check", "--benchmark", "spider", "--seed", "0"])
        args = launch.call_args.args[0]
        self.assertTrue(args.prepare_only)
        self.assertEqual(args.seed, 0)
        self.assertEqual(Path(args.output_root), cli.directory(0, "spider"))
        report.assert_not_called()

    def test_read_previous_results(self):
        with (
            tempfile.TemporaryDirectory(dir=REPO) as tmp,
            patch("cl4dlm.modeling.vendor_classes") as model,
            patch.object(cli, "run") as run,
            patch.object(cli, "report") as report,
        ):
            cli.main(["report", "--benchmark", "multidomain", "--seed", "18", "--runs-dir", tmp])
            self.assertEqual(
                cli.directory(18, "multidomain", Path(tmp)),
                Path(tmp) / "seed_18/multidomain",
            )
            report.assert_called_once_with(("multidomain",), [18], ("cosi",), runs_dir=Path(tmp))
            model.assert_not_called()
            run.assert_not_called()

    def test_public_preparation(self):
        with (
            patch("cl4dlm.multidomain_data.prepare") as multi,
            patch("cl4dlm.spider_data.install") as spider,
        ):
            cli.main(["prepare"])
        multi.assert_called_once_with(None, REPO / "data/multidomain", False)
        spider.assert_called_once_with(False)

    def test_invalid_seeds(self):
        for args in (["--seed", "-1"], ["--seeds", "1", "1"], ["--seed", "1", "--seeds", "2"]):
            with (
                self.subTest(args=args),
                redirect_stderr(StringIO()),
                self.assertRaises(SystemExit) as error,
            ):
                cli.parse_args(["train", *args])
            self.assertEqual(error.exception.code, 2)


PLAN = {
    "benchmark": "multidomain",
    "order": ["math", "code", "cnn_dailymail"],
    "seed": 42,
    "recipe": {"world_size": 8, "accumulation": 2},
    "tasks": [
        {"stage": i, "id": ident, "name": name, "epochs": epochs, "train_count": n}
        for i, ident, name, epochs, n in (
            (1, "metamath_gsm", "math", 1, 5000),
            (2, "code_acquisition", "code", 2, 2456),
            (3, "cnn_dailymail", "cnn_dailymail", 1, 5000),
        )
    ],
}


class RuntimeTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(dir=io.REPO)
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def test_schedule_and_sole_predecessor(self):
        previous = self.root / "B"
        task = PLAN["tasks"][2]
        job = runtime.stage_job(
            PLAN,
            task,
            seq.stage_dir(self.root, task),
            previous,
            self.root / "memory",
            frequency=8,
            replay_weight=1.0,
            selector_weight=1.0,
            size=100,
            method="cosi",
        )
        self.assertEqual(job["histories"], {t["id"]: str(previous) for t in PLAN["tasks"][:2]})
        self.assertEqual(job["init_adapter"], str(previous))
        self.assertEqual(job["confidence_match"]["mode"], "mse")
        self.assertEqual(job["f"], 8)
        self.assertEqual(
            base.boundaries(base.updates(job), 8), [40, 79, 118, 157, 196, 235, 274, 313]
        )

    def test_cosi_and_er_orchestration(self):
        for method, frequency in (("cosi", 8), ("er", 1)):
            root = self.root / method
            calls, rounds = [], []

            def optimize(path, begin, end, pool, cache, kind, timing):
                job = io.read_json(path)
                calls.append((begin, end, pool, job))
                return base.checkpoint(job, end)

            def mine(path, adapter, folder, cache, timing, end):
                rounds.append(end)
                return folder / "gated_pool.jsonl", folder / "cache", {"accepted": 0}

            with (
                patch.object(runtime, "optimize", side_effect=optimize),
                patch.object(runtime, "mine", side_effect=mine),
            ):
                previous = self.root / "initial"
                args = SimpleNamespace(
                    method=method,
                    frequency=frequency,
                    replay_weight=1.0,
                    selector_weight=1.0 if method == "cosi" else 0.0,
                    memory_size=100,
                )
                for task in PLAN["tasks"][1:]:
                    previous, _ = run_cosi.train_stage(
                        PLAN,
                        root,
                        task,
                        previous,
                        self.root / "memory",
                        self.root / "cache",
                        {},
                        args,
                    )
            intervals = 4 if method == "er" else frequency
            self.assertEqual(len(calls), 2 * intervals)
            self.assertIsNone(calls[0][2])
            self.assertIsNone(calls[intervals][2])
            self.assertEqual(len(rounds), 2 * (frequency - 1) if method == "cosi" else 0)
            self.assertEqual(
                calls[intervals][3]["init_adapter"],
                str(base.checkpoint(calls[intervals - 1][3], 308)),
            )
            self.assertTrue(all(j["beta"] == (1.0 if method == "cosi" else 0.0) for *_, j in calls))

            if method == "er":
                self.assertEqual(
                    [(b, e) for b, e, _, _ in calls],
                    [
                        (0, 77),
                        (77, 154),
                        (154, 231),
                        (231, 308),
                        (0, 79),
                        (79, 157),
                        (157, 235),
                        (235, 313),
                    ],
                )
                for _, _, pool, job in calls:
                    self.assertIsNone(pool)
                    self.assertEqual(job["f"], 1)
                    self.assertEqual(job["histories"], {})
                    self.assertNotIn("confidence_match", job)
                    self.assertNotIn("gated_confidence", job)
                for task in PLAN["tasks"][1:]:
                    policy = io.read_json(seq.stage_dir(root, task) / "teacher_policy.json")
                    self.assertEqual(policy["policy"], "none")
                    self.assertIsNone(policy["teacher"])
                    self.assertEqual(policy["for_replay_task"], {})

    def test_method_specific_cli(self):
        required = ["--initial-root", "initial", "--output-root", "out"]

        er = run_cosi.parse_args(required + ["--method", "er"])
        self.assertEqual((er.frequency, er.selector_weight), (1, 0.0))

        cosi = run_cosi.parse_args(required)
        self.assertEqual((cosi.frequency, cosi.selector_weight), (8, 1.0))

        custom = run_cosi.parse_args(required + ["--frequency", "12", "--selector-weight", "0.5"])
        self.assertEqual((custom.frequency, custom.selector_weight), (12, 0.5))

        for flags in (["--frequency", "4"], ["--frequency", "1"], ["--selector-weight", "0"]):
            with self.assertRaises(SystemExit) as exc:
                run_cosi.parse_args(required + ["--method", "er"] + flags)
            self.assertEqual(exc.exception.code, 2)

    def test_er_job_rejects_segmented_schedule(self):
        task = PLAN["tasks"][1]

        for f, beta in ((4, 0.0), (1, 1.0)):
            with self.assertRaisesRegex(ValueError, "ER requires no selector refreshes"):
                runtime.stage_job(
                    PLAN,
                    task,
                    self.root / "stage",
                    self.root / "A",
                    self.root / "memory",
                    frequency=f,
                    replay_weight=1.0,
                    selector_weight=beta,
                    size=100,
                    method="er",
                )

    def test_partial_hybrid_fails_closed(self):
        folder, cache = self.root / "hybrid", self.root / "cache"
        job, memory = self.root / "job.json", self.root / "memory.jsonl"
        io.write_json(job, {"memory": str(memory)})
        io.write_rows(memory, [{"task_id": "math", "row": {"id": "1"}}])
        io.write_rows(folder / "rank-0.jsonl", [{"index": 0}])
        with patch.object(runtime, "launch") as launch:
            with self.assertRaisesRegex(RuntimeError, "Interrupted hybrid mining"):
                runtime.hybrid_mine(job, self.root / "adapter", folder, cache)
            launch.assert_not_called()

    def test_metrics(self):
        m = run_cosi.aggregates(
            [
                {"math": 80.0},
                {"math": 70.0, "code": 40.0},
                {"math": 60.0, "code": 30.0, "cnn_dailymail": 20.0},
            ]
        )
        self.assertAlmostEqual(m["FA"], 110 / 3)
        self.assertAlmostEqual(m["CA"], (80 + 55 + 110 / 3) / 3)
        self.assertAlmostEqual(m["BWT"], -15.0)

    def test_timing_success_and_failure(self):
        path = self.root / "timing.jsonl"
        with runtime.timed(path, phase="optimization", stage=2, begin=0, end=39):
            pass
        with self.assertRaises(RuntimeError):
            with runtime.timed(path, phase="mining", stage=2, begin=39, end=39):
                raise RuntimeError("interrupted")
        rows = io.read_rows(path)
        self.assertEqual([r["status"] for r in rows], ["complete", "failed"])
        self.assertTrue(all(r["seconds"] >= 0 and r["allocated_gpus"] == 8 for r in rows))

    def test_unsupported_stream(self):
        with self.assertRaisesRegex(ValueError, "currently supports only"):
            run_cosi.run(SimpleNamespace(stream="other", order="order1"))


class ExperimentTests(unittest.TestCase):
    def test_report(self):
        rows = [
            {"math": 80},
            {"math": 72, "code": 52},
            {"math": 68, "code": 40, "cnn_dailymail": 30},
        ]
        metrics = run_cosi.aggregates(rows)
        self.assertEqual(metrics, {"FA": 46, "CA": (80 + 62 + 46) / 3, "BWT": -12})
        self.assertEqual(cli.estimate([46]), "46.0000")
        self.assertEqual(cli.estimate([45, 47]), "46.0000 ± 1.4142")
        methods = ("seqft", "cosi", "er")
        with tempfile.TemporaryDirectory(dir=io.REPO) as tmp:
            root = Path(tmp)
            for method in methods:
                data = {"seed": 42, "metrics": metrics}
                if method == "seqft":
                    data["matrix"] = [{"scores_pct": row} for row in rows]
                else:
                    data.update(method=method, matrix=rows, initial_adapter_sha256="shared")
                    for stage in (1, 2):
                        io.write_rows(
                            root / method / f"memory/after_stage_{stage}.jsonl", [{"id": stage}]
                        )
                io.write_json(root / method / "results.json", data)
            self.assertEqual(
                cli.read_scores(root, "multidomain", 42, methods),
                dict.fromkeys(methods, metrics),
            )
            with self.assertRaisesRegex(ValueError, "Wrong run"):
                cli.read_scores(root, "multidomain", 1, methods)
            io.write_rows(root / "er/memory/after_stage_2.jsonl", [{"id": 1}])
            with self.assertRaisesRegex(ValueError, "Unmatched replay"):
                cli.read_scores(root, "multidomain", 42, methods)
            data["matrix"] = rows[:-1]
            io.write_json(root / "er/results.json", data)
            with self.assertRaisesRegex(ValueError, "Incomplete matrix"):
                cli.read_scores(root, "multidomain", 42, methods)

    def test_evaluation_workers(self):
        rows = [{"index": i} for i in range(19)]
        with tempfile.TemporaryDirectory(dir=io.REPO) as tmp:
            root = Path(tmp)
            for rank in range(8):
                io.write_rows(root / f"rank-{rank}.jsonl", rows[rank::8])
            evaluation.verify_shards(root, rows)
            io.write_rows(root / "rank-7.jsonl", rows[7:8])
            with self.assertRaisesRegex(ValueError, "Worker predictions"):
                evaluation.verify_shards(root, rows)

    def test_spider_populations(self):
        exclusions = [
            {"id": i, "task": t, "split": s, "db_id": d}
            for i, (t, s, d) in enumerate(spider_data.EXPECTED_FAILURES)
        ]
        spider_data.verify_exclusions(exclusions)
        with self.assertRaises(ValueError):
            spider_data.verify_exclusions(exclusions[:-1])
        self.assertEqual(spider_data.COUNTS[0][0], 2082)
        for idx, split, n in ((0, "train", 5403), (2, "test", 2717)):
            actual = sum(row[idx] for row in spider_data.COUNTS)
            self.assertEqual(actual - sum(e["split"] == split for e in exclusions), n)

    def test_corrective_intervals(self):
        outcomes = [(0, 1, True), (0, 1, False), (1, 0, True), (1, 1, True), (0, 0, True)]
        rows = []
        for a, b, eligible in outcomes:
            accepted = spider_runtime.accepted(a, b, eligible)
            rows.append({"gate_accepted": accepted, "eligible": [[1] if accepted else []]})
        self.assertEqual(gated.validate_gate_rows(rows, 5), [0])
        for chosen in ([], [0]):
            args = SimpleNamespace(pool="pool")
            with patch.object(gated.base, "train_segment", return_value=len(chosen)) as train:
                gated.train_interval(args, {}, chosen)
                train.assert_called_once_with(args, targets={}, accepted=chosen)
                self.assertEqual(args.pool, "pool" if chosen else None)


class ProtocolTests(unittest.TestCase):
    def test_multidomain_sizes(self):
        multi = benchmarks.specification("multidomain")
        self.assertEqual(multi["tasks"]["code"]["test_count"], 164)
        self.assertEqual(sum(t["train_count"] for t in multi["tasks"].values()), 12456)
        self.assertEqual(
            [multi["tasks"][n]["epochs"] for n in multi["orders"]["order_b"]], [1, 2, 1]
        )

    def test_report_uses_humaneval_only(self):
        tasks = [
            {"stage": i + 1, "name": n, "metric": "metric", "execution": n == "code"}
            for i, n in enumerate(("math", "code", "cnn_dailymail"))
        ]
        plan = {
            "benchmark": "multidomain",
            "order": [t["name"] for t in tasks],
            "seed": 42,
            "tasks": tasks,
        }

        def generation(root, plan, current, task):
            value = [0.8, 0.7, 0.6][current["stage"] - 1] if task["name"] == "math" else 0.3
            return {"metrics": {"metric": value}}

        executable = {"results": {"humaneval": {"pass_at_1": 0.4}}}
        with (
            patch.object(seq, "check_train", return_value={"total_updates": 10}),
            patch.object(seq, "check_generation", side_effect=generation),
            patch.object(seq, "check_execution", return_value=executable),
            redirect_stdout(StringIO()),
        ):
            result = seq.report(plan, Path("unused"), write=False)

        self.assertAlmostEqual(result["final_ap_pct"], (60 + 40 + 30) / 3)
        self.assertEqual(result["matrix"][-1]["scores_pct"]["code"], 40)
        self.assertEqual(result["matrix"][-1]["diagnostics"], {"humaneval_pct": 40})

    def test_atomic_io(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "rows.jsonl"
            rows = [{"id": "x", "text": "αΔ"}]
            io.write_rows(path, rows)
            self.assertEqual(io.read_rows(path), rows)
            self.assertEqual(list(path.parent.iterdir()), [path])

    def test_humaneval_construction_without_execution(self):
        suite = {
            "suite": "humaneval",
            "entry_point": "f",
            "prompt": 'def f():\n    """Return one."""',
            "test": "def check(candidate):\n    assert candidate() == 1",
        }
        self.assertIsNotNone(full_candidate(suite, "return 1"))
        self.assertIn("check(f)", build_test_program(suite, "def f():\n    return 1"))
        stats = execution_stats([{"suite": "humaneval", "passed": True, "status": "passed"}])
        self.assertEqual(stats["humaneval"]["pass_at_1"], 1)
        with self.assertRaises(ValueError):
            execution_stats([{"suite": "other", "passed": True}])

    def test_frozen_numeric_metric(self):
        self.assertEqual(last_number_accuracy("Result: 1,234", ["1234"]), 1)
        self.assertEqual(last_number_accuracy("1.0", ["1"]), 0)


class ConfigurationTests(unittest.TestCase):
    def test_task_overrides_and_shared_model(self):
        model = io.config("math")["model"]
        self.assertEqual((model["lora_rank"], model["lora_alpha"]), (64, 128))
        for name, prompt, length in (
            ("math", 512, 512),
            ("code", 512, 512),
            ("summary", 1536, 512),
            ("spider", 1536, 256),
        ):
            with self.subTest(task=name):
                cfg = io.config(name)
                self.assertEqual(cfg["max_prompt_tokens"], prompt)
                self.assertEqual(cfg["model"], model)
                self.assertEqual(
                    cfg["decode"],
                    {
                        "gen_length": length,
                        "steps": length,
                        "block_length": 32,
                        "stop_at_eos": True,
                        "defer_stop_tokens": True,
                    },
                )

    def test_confidence_worker_routing(self):
        import sys

        from cl4dlm import confidence

        for action in ("mine", "train"):
            with (
                self.subTest(action=action),
                patch.object(sys, "argv", ["confidence", action]),
                patch.object(confidence, "mine_worker") as mine,
                patch.object(confidence, "train_worker") as train,
            ):
                confidence.main()
                self.assertEqual(
                    (mine.call_count, train.call_count), (1, 0) if action == "mine" else (0, 1)
                )
