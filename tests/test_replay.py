"""Replay quotas, Code reference checks and corrective gates."""

import ast
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

from cl4dlm import io
from cl4dlm.gated_math import compare_math, decoded_math_reference, parsed_answer
from cl4dlm.gated_selector import (
    audit,
    candidate_program,
    check_code,
    decoded_code_reference,
    doctest_program,
    gate,
    parse_prompt_checks,
)
from cl4dlm.replay import build_entries, quotas, validate_entries


class ERTests(unittest.TestCase):
    def test_global_memory_allocations(self):
        self.assertEqual(quotas(500, 1), [500])
        self.assertEqual(quotas(500, 2), [250, 250])
        self.assertEqual(quotas(500, 3), [167, 167, 166])

    def test_buffer_uses_only_previous_memory(self):
        tasks = [
            {"id": "math_task", "name": "math"},
            {"id": "code_task", "name": "code"},
            {"id": "summary_task", "name": "cnn_dailymail"},
        ]
        plan = {"seed": 42, "tasks": tasks}
        raw = {
            name: [
                {"id": f"{name}_{i}", "prompt_ids": [1], "targets": [[2, 3]]} for i in range(1000)
            ]
            for name in ("math", "code", "cnn_dailymail")
        }

        def task_rows(task):
            return None, raw[task["name"]], None, None, None

        with patch("cl4dlm.replay.benchmarks.task_rows", side_effect=task_rows):
            a = build_entries(plan, 1, 500)
            b = build_entries(plan, 2, 500, a)
            c = build_entries(plan, 3, 500, b)
            self.assertEqual(b, build_entries(plan, 2, 500, a))

        validate_entries(a, tasks[:1], 500)
        validate_entries(b, tasks[:2], 500)
        validate_entries(c, tasks, 500)

        old_a = {e["row"]["id"] for e in a}
        old_b_a = {e["row"]["id"] for e in b if e["task_id"] == "math_task"}
        old_c_a = {e["row"]["id"] for e in c if e["task_id"] == "math_task"}
        self.assertTrue(old_b_a <= old_a)
        self.assertTrue(old_c_a <= old_b_a)

        old_b_code = {e["row"]["id"] for e in b if e["task_id"] == "code_task"}
        old_c_code = {e["row"]["id"] for e in c if e["task_id"] == "code_task"}
        self.assertTrue(old_c_code <= old_b_code)


CODE_REPLAY_PROMPT = '''user

def base10_to_n(num, base):
    """
    Convert a base-10 number.

    >>> base10_to_n(31, 16)
    '1f'
    >>> base10_to_n(1000, 8)
    '1750'
    """assistant

'''


class BufferTests(unittest.TestCase):
    def test_reference_uses_supervised_target_not_metric_placeholder(self):
        row = {"id": "code-1", "references": ["training-only"], "targets": [[3, 4, 99]]}
        tokenizer = SimpleNamespace(
            eot_token_id=99,
            decode=lambda ids, **kwargs: "return str(num)" if ids == [3, 4] else CODE_REPLAY_PROMPT,
        )
        self.assertEqual(decoded_code_reference(row, tokenizer), "return str(num)")
        with self.assertRaises(ValueError):
            decoded_code_reference({**row, "targets": [[3, 4]]}, tokenizer)

    def test_real_chat_doctest_trailer(self):
        suite = parse_prompt_checks(CODE_REPLAY_PROMPT)
        self.assertIsNotNone(suite)
        self.assertEqual(suite["function"], "base10_to_n")
        self.assertEqual(suite["cases"], [((31, 16), {}, "1f"), ((1000, 8), {}, "1750")])
        program = doctest_program(CODE_REPLAY_PROMPT, "return str(num)", suite)
        self.assertIn("_cl4dlm_observed", program)

    def test_reject_unsafe_tail(self):
        self.assertIsNone(
            parse_prompt_checks(
                CODE_REPLAY_PROMPT.replace('"""assistant', '"""assistant DO SOMETHING')
            )
        )
        self.assertIsNone(
            parse_prompt_checks(
                CODE_REPLAY_PROMPT.replace("base10_to_n(31, 16)", "base10_to_n(TreeNode(31), 16)")
            )
        )


GATED_SELECTOR_PROMPT = '''def base10_to_n(n, base):
    """
    >>> base10_to_n(31, 16)
    '1f'
    >>> base10_to_n(1000, 8)
    '1750'
    """'''


class GatedSelectorTests(unittest.TestCase):
    def test_parse_two_literal_prompt_checks(self):
        suite = parse_prompt_checks(GATED_SELECTOR_PROMPT)
        self.assertEqual(suite["function"], "base10_to_n")
        self.assertEqual(suite["cases"], [((31, 16), {}, "1f"), ((1000, 8), {}, "1750")])

    def test_reject_nonliteral_and_nonuniform_examples(self):
        bad = GATED_SELECTOR_PROMPT.replace("base10_to_n(31, 16)", "base10_to_n(variable, 16)")
        self.assertIsNone(parse_prompt_checks(bad))
        self.assertIsNone(
            parse_prompt_checks(GATED_SELECTOR_PROMPT.replace("'1750'", "unknown_variable"))
        )
        self.assertIsNone(
            parse_prompt_checks(
                GATED_SELECTOR_PROMPT.replace("base10_to_n(1000, 8)", "some_other(1000, 8)")
            )
        )
        self.assertIsNone(
            parse_prompt_checks(
                GATED_SELECTOR_PROMPT.replace("'1750'", "'1750'\n     EXTRA UNSAFE TEXT")
            )
        )

    def test_completes_body_and_accepts_full_function(self):
        body = "return str(n)"
        self.assertIn(
            "    return str(n)", candidate_program(GATED_SELECTOR_PROMPT, body, "base10_to_n")
        )
        full = "def base10_to_n(n, base):\n    return str(n)"
        self.assertEqual(candidate_program(GATED_SELECTOR_PROMPT, full, "base10_to_n"), full)
        self.assertIsNone(candidate_program(GATED_SELECTOR_PROMPT, "no !!! python", "base10_to_n"))

    def test_verification_script_contains_both_cases(self):
        suite = parse_prompt_checks(GATED_SELECTOR_PROMPT)
        source = doctest_program(GATED_SELECTOR_PROMPT, "return str(n)", suite)
        ast.parse(source)
        self.assertIn("(31, 16)", source)
        self.assertIn("(1000, 8)", source)
        self.assertIn("CL4DLM_TEST_SUITE_COMPLETED", source)

    def test_code_exec_is_delegated_to_rootless_sandbox(self):
        suite = parse_prompt_checks(GATED_SELECTOR_PROMPT)
        with patch(
            "cl4dlm.gated_selector.run_program", return_value={"passed": True, "status": "passed"}
        ) as executor:
            score = check_code(GATED_SELECTOR_PROMPT, "return str(n)", suite, "/some/safe/tmp")
            self.assertTrue(score["passed"])
            self.assertEqual(executor.call_count, 1)
            self.assertEqual(executor.call_args.args[1], "/some/safe/tmp")
        with patch("cl4dlm.gated_selector.run_program") as executor:
            score = check_code(
                GATED_SELECTOR_PROMPT, "this is invalid >>>", suite, "/some/safe/tmp"
            )
            self.assertFalse(score["passed"])
            executor.assert_not_called()

    def test_math_gate_retains_only_improved_trajectories(self):
        from cl4dlm import io

        with tempfile.TemporaryDirectory(dir=io.REPO) as temp:
            root = Path(temp)
            (root / "work").mkdir()
            memory = [
                {
                    "task_id": "metamath_gsm",
                    "row": {
                        "id": "m0",
                        "prompt_ids": [1],
                        "references": ["training-only"],
                        "targets": [[10, 5]],
                    },
                },
                {
                    "task_id": "metamath_gsm",
                    "row": {
                        "id": "m1",
                        "prompt_ids": [2],
                        "references": ["training-only"],
                        "targets": [[10, 5]],
                    },
                },
            ]
            io.write_rows(root / "memory.jsonl", memory)
            io.write_json(
                root / "stage.json",
                {
                    "memory": str(root / "memory.jsonl"),
                    "memory_size": 2,
                    "task": {"settings": {"model": {}}},
                },
            )
            hybrid = []
            for i in range(2):
                hybrid.append(
                    {
                        "index": i,
                        "id": f"m{i}",
                        "task_id": "metamath_gsm",
                        "prompt_ids": [i + 1],
                        "prediction": "The answer is 42.",
                        "actions": [[0, 5]],
                        "eligible": [[0]],
                    }
                )
            io.write_rows(root / "work/hybrid.jsonl", hybrid)
            io.write_json(
                root / "work/job.json",
                {"teacher": "teacher1", "stage_job": str(root / "stage.json")},
            )
            io.write_rows(
                root / "work/native.jsonl",
                [
                    {"index": 0, "id": "m0", "prediction": "The answer is 0."},
                    {"index": 1, "id": "m1", "prediction": "The answer is 42."},
                ],
            )
            job = {
                "stage_job": str(root / "stage.json"),
                "teacher": "teacher1",
                "out": str(root / "work"),
                "hybrid_pool": str(root / "work/hybrid.jsonl"),
                "validation_cache": str(root / "code_cache.jsonl"),
            }
            io.write_json(root / "job.json", job)
            fake_modeling = ModuleType("cl4dlm.modeling")
            fake_modeling.load_tokenizer = lambda _: type(
                "FakeTokenizer",
                (),
                {"decode": lambda self, ids, skip_special_tokens=True: "The answer is: 42"},
            )()
            with (
                patch.dict(os.environ, {"TMPDIR": str(root / "tmp")}),
                patch.dict(sys.modules, {"cl4dlm.modeling": fake_modeling}),
            ):
                summary = gate(root / "job.json")
                audit(root / "job.json")
            self.assertEqual(summary["accepted"], 1)
            self.assertEqual(summary["math_accepted"], 1)
            rows = io.read_rows(root / "work/gated_pool.jsonl")
            self.assertEqual([r["gate_accepted"] for r in rows], [True, False])
            self.assertEqual(rows[1]["eligible"], [[]])


class FakeTokenizer:
    eot_token_id = 5

    def decode(self, ids, skip_special_tokens=True):
        return {
            1: "The answer is: \\frac{1}{2}",
            2: "The answer is: 4\\pi",
            3: "The answer is: 3",
            4: "The answer is: 4",
            5: "",
        }[ids[0]]


class MetaMathGateTests(unittest.TestCase):
    def test_fraction_not_last_number(self):
        import sympy as sp

        answer = parsed_answer("We solve x^5.\\nThe answer is: \\frac{1}{2}")
        self.assertEqual(answer, sp.Rational(1, 2))
        self.assertNotEqual(answer, 2)
        self.assertEqual(parsed_answer("The answer is: 0.5"), answer)

    def test_pi_expression(self):
        import sympy as sp

        answer = parsed_answer("The answer is: 4\\pi")
        self.assertEqual(answer, 4 * sp.pi)
        self.assertNotEqual(answer, 4)
        self.assertEqual(parsed_answer("The answer is: 2*2*pi"), answer)

    def test_explicit_box_fallback(self):
        import sympy as sp

        self.assertEqual(
            parsed_answer(r"Thus x=\\boxed{\\frac{3}{4}}".replace("\\\\", "\\")), sp.Rational(3, 4)
        )
        self.assertEqual(
            parsed_answer(r"The answer is: \\boxed{\\sqrt{9}}".replace("\\\\", "\\")), 3
        )

    def test_fail_closed(self):
        invalid = (
            "Reasoning ends with x=2",
            "The answer is: 4 cm",
            "The answer is: 4 or 5",
            "The answer is: x=4",
            "The answer is: __import__('os').system('id')",
            "The answer is: 1/0",
            "The answer is: (3+4",
            "The answer is: 4, 5",
            "The answer is: \\frac{4}{3} meters",
        )
        for value in invalid:
            with self.subTest(value=value):
                self.assertIsNone(parsed_answer(value))

    def test_training_only_placeholder_never_scored(self):
        row = {"id": "train-0", "references": ["training-only"], "targets": [[1, 5]]}
        tok = FakeTokenizer()
        with self.assertRaises(ValueError):
            decoded_math_reference({**row, "references": ["42"]}, tok)
        answer = compare_math(row, tok, "The answer is: \\frac{1}{2}", "The answer is: 2")
        self.assertTrue(answer["verifiable"])
        self.assertTrue(answer["native_passed"])
        self.assertFalse(answer["hybrid_passed"])
        self.assertEqual(answer["reference_answer"], "1/2")

    def test_nonstrict_answer_both_fail_but_reference_valid(self):
        row = {"id": "train", "references": ["training-only"], "targets": [[3, 5]]}
        result = compare_math(row, FakeTokenizer(), "I think seven.", "I think eight.")
        self.assertTrue(result["verifiable"])
        self.assertFalse(result["native_passed"])
        self.assertFalse(result["hybrid_passed"])

    def test_reject_unparseable_gold(self):
        class BadTokenizer:
            def decode(self, *args, **kwargs):
                return "The answer is: red"

        row = {"id": "train", "references": ["training-only"], "targets": [[1, 5]]}
        self.assertFalse(
            compare_math(row, BadTokenizer(), "The answer is: 3", "The answer is: 4")["verifiable"]
        )


class DummyTokenizer:
    def decode(self, ids, skip_special_tokens=True):
        assert ids == [3, 5]
        return "The answer is: 3"


class TruncatedMathAnswerTests(unittest.TestCase):
    def test_empty_suffixes_are_unparseable(self):
        for prediction in (
            "The answer is:",
            "The answer is:   ",
            "Reasoning\nThe answer is: \n",
            "Final answer:\n\n",
            "Reasoning\n####",
            "Reasoning\n####   \n",
        ):
            with self.subTest(prediction=prediction):
                self.assertIsNone(parsed_answer(prediction))

    def test_empty_native_can_be_rescued(self):
        row = {"id": "train", "references": ["training-only"], "targets": [[3, 5]]}

        result = compare_math(
            row, DummyTokenizer(), "Reasoning\nThe answer is:", "The answer is: 3"
        )

        self.assertTrue(result["verifiable"])
        self.assertFalse(result["native_passed"])
        self.assertTrue(result["hybrid_passed"])
        self.assertEqual(result["reason"], "math_verified")

    def test_empty_hybrid_is_not_accepted(self):
        row = {"id": "train", "references": ["training-only"], "targets": [[3, 5]]}

        result = compare_math(row, DummyTokenizer(), "The answer is: 3", "####")

        self.assertTrue(result["native_passed"])
        self.assertFalse(result["hybrid_passed"])


GATED_CACHE_PROMPT = '''user

def double_set(items):
    """
    >>> double_set({1, 2})
    {2, 4}
    >>> double_set({3})
    {6}
    """assistant
'''


class GatedCacheTests(unittest.TestCase):
    def test_sets_not_written_to_json_cache_but_checks_remain_executable(self):
        suite = parse_prompt_checks(GATED_CACHE_PROMPT)
        self.assertIsNotNone(suite)
        self.assertIsInstance(suite["cases"][0][0][0], set)
        self.assertIsInstance(suite["cases"][0][2], set)

        with tempfile.TemporaryDirectory(dir=io.REPO) as tmp:
            root = Path(tmp)
            out = root / "gate"
            out.mkdir()
            item = {
                "task_id": "code_acquisition",
                "row": {
                    "id": "code-set-example",
                    "prompt_ids": [101],
                    "references": ["training-only"],
                    "targets": [[12, 99]],
                },
            }
            io.write_rows(root / "memory.jsonl", [item])
            stage_path = root / "stage.json"
            io.write_json(
                stage_path,
                {
                    "memory": str(root / "memory.jsonl"),
                    "memory_size": 1,
                    "task": {"settings": {"model": {}}},
                },
            )
            hybrid = {
                "index": 0,
                "id": "code-set-example",
                "task_id": "code_acquisition",
                "prompt_ids": [101],
                "prediction": "HYBRID",
                "eligible": [[0]],
            }
            io.write_rows(out / "hybrid.jsonl", [hybrid])
            io.write_json(out / "job.json", {"teacher": "ckpt-a", "stage_job": str(stage_path)})
            io.write_rows(
                out / "native.jsonl",
                [{"index": 0, "id": "code-set-example", "prediction": "NATIVE"}],
            )
            gate_job_file = root / "gate_job.json"
            io.write_json(
                gate_job_file,
                {
                    "teacher": "ckpt-a",
                    "stage_job": str(stage_path),
                    "out": str(out),
                    "hybrid_pool": str(out / "hybrid.jsonl"),
                    "validation_cache": str(root / "validation.jsonl"),
                },
            )

            class FakeTokenizer:
                eot_token_id = 99

                def decode(self, ids, skip_special_tokens=True):
                    if ids == [101]:
                        return GATED_CACHE_PROMPT
                    if ids == [12]:
                        return "def double_set(items):\n    return {2*x for x in items}"
                    raise AssertionError(f"unknown token ids {ids}")

            modeling = ModuleType("cl4dlm.modeling")
            modeling.load_tokenizer = lambda _: FakeTokenizer()

            def fake_check(prompt, response, test_suite, temp):
                self.assertIsInstance(test_suite["cases"][0][0][0], set)
                return {
                    "passed": response != "NATIVE",
                    "status": "passed" if response != "NATIVE" else "failed_or_error",
                }

            with (
                patch.dict(os.environ, {"TMPDIR": str(root / "runtime")}),
                patch.dict(sys.modules, {"cl4dlm.modeling": modeling}),
                patch("cl4dlm.gated_selector.preflight"),
                patch("cl4dlm.gated_selector.check_code", side_effect=fake_check) as check,
            ):
                summary = gate(gate_job_file)
                self.assertEqual(summary["code_accepted"], 1)
                self.assertEqual(summary["code_prompt_parseable"], 1)
                self.assertEqual(summary["code_reference_validated"], 1)
                self.assertEqual(check.call_count, 3)
                cache = io.read_rows(root / "validation.jsonl")
                self.assertEqual(len(cache), 1)
                self.assertTrue(cache[0]["suite_parseable"])
                self.assertNotIn("suite", cache[0])
                json.dumps(cache)
                audit(gate_job_file)
                # Verify cache re-use preserves the original Python set type.
                other = root / "gate2"
                other.mkdir()
                io.write_rows(other / "hybrid.jsonl", [hybrid])
                io.write_rows(
                    other / "native.jsonl",
                    [{"index": 0, "id": "code-set-example", "prediction": "NATIVE"}],
                )
                io.write_json(
                    other / "job.json", {"teacher": "ckpt-a", "stage_job": str(stage_path)}
                )
                second_job = root / "gate_job2.json"
                io.write_json(
                    second_job,
                    {
                        "teacher": "ckpt-a",
                        "stage_job": str(stage_path),
                        "out": str(other),
                        "hybrid_pool": str(other / "hybrid.jsonl"),
                        "validation_cache": str(root / "validation.jsonl"),
                    },
                )
                result2 = gate(second_job)
                self.assertEqual(result2["code_accepted"], 1)
                self.assertEqual(check.call_count, 5)  # reference was cached


class MathOnlyCacheTests(unittest.TestCase):
    def test_math_only_refresh_ignores_code_cache_and_does_not_overwrite_it(self):
        with tempfile.TemporaryDirectory(dir=io.REPO) as tmp:
            root = Path(tmp)
            out = root / "gate"
            memory = [
                {
                    "task_id": "metamath_gsm",
                    "row": {
                        "id": "math-0",
                        "prompt_ids": [3, 4],
                        "references": ["training-only"],
                        "targets": [[8, 99]],
                    },
                }
            ]
            io.write_rows(root / "memory.jsonl", memory)
            stage = root / "stage.json"
            io.write_json(
                stage,
                {
                    "memory": str(root / "memory.jsonl"),
                    "memory_size": 1,
                    "task": {"settings": {"model": {}}},
                },
            )
            io.write_rows(
                out / "trajectories.jsonl",
                [
                    {
                        "index": 0,
                        "id": "math-0",
                        "task_id": "metamath_gsm",
                        "prompt_ids": [3, 4],
                        "prediction": "hybrid correct",
                        "eligible": [[0, 1]],
                    }
                ],
            )
            io.write_rows(
                out / "native.jsonl", [{"index": 0, "id": "math-0", "prediction": "native wrong"}]
            )
            io.write_json(out / "job.json", {"teacher": "ckpt-77", "stage_job": str(stage)})
            cache = root / "code_validation.jsonl"
            io.write_rows(cache, [{"id": f"code-{i}", "reference_passed": True} for i in range(50)])
            original = cache.read_bytes()
            job_path = root / "gate_job.json"
            io.write_json(
                job_path,
                {
                    "teacher": "ckpt-77",
                    "stage_job": str(stage),
                    "out": str(out),
                    "hybrid_pool": str(out / "trajectories.jsonl"),
                    "validation_cache": str(cache),
                },
            )
            fake_modeling = ModuleType("cl4dlm.modeling")
            fake_modeling.load_tokenizer = lambda _: object()
            outcome = {
                "verifiable": True,
                "native_passed": False,
                "hybrid_passed": True,
                "reason": "math_verified",
                "reference_answer": "3",
            }
            with (
                patch.dict(os.environ, {"TMPDIR": str(root / "runtime")}),
                patch.dict(sys.modules, {"cl4dlm.modeling": fake_modeling}),
                patch("cl4dlm.gated_selector.compare_math", return_value=outcome),
            ):
                summary = gate(job_path)
            self.assertEqual(summary["accepted"], 1)
            self.assertEqual(summary["code_buffer"], 0)
            self.assertEqual(summary["code_reference_validated"], 0)
            self.assertEqual(cache.read_bytes(), original)
            self.assertEqual(len(io.read_rows(out / "gated_pool.jsonl")), 1)


class MatchedMemoryTests(unittest.TestCase):
    """Exercise the M100 policy with deterministic program outcomes."""

    def test_validated_code_and_identical_er_import(self):
        from cl4dlm.replay import prepare_multidomain

        tasks = [
            {"id": "metamath_gsm", "name": "math"},
            {"id": "code_acquisition", "name": "code", "settings": {"model": {}}},
            {"id": "cnn_dailymail", "name": "summary"},
        ]
        plan = {"tasks": tasks, "seed": 42}

        def task_rows(task):
            rows = [
                {
                    "id": str(i),
                    "prompt_ids": [200],
                    "targets": [[i, 201]],
                    "references": ["training-only"],
                }
                for i in range(120)
            ]
            return {}, rows, [], "exact", []

        def decode(ids, skip_special_tokens):
            return CODE_REPLAY_PROMPT if ids == [200] else str(ids[0])

        def execute(prompt, solution, suite, directory):
            passed = int(solution) % 2 == 0
            return {"passed": passed, "status": "passed" if passed else "failed"}

        tokenizer = SimpleNamespace(eot_token_id=201, decode=decode)
        with (
            tempfile.TemporaryDirectory(dir=io.REPO) as directory,
            patch.dict(os.environ, {"TMPDIR": directory}),
            patch("cl4dlm.benchmarks.task_rows", side_effect=task_rows),
            patch("cl4dlm.modeling.load_tokenizer", return_value=tokenizer),
            patch("cl4dlm.code_execution.preflight"),
            patch("cl4dlm.gated_selector.check_code", side_effect=execute) as check,
        ):
            root = Path(directory)
            files, _, manifest = prepare_multidomain(plan, root / "cosi", 100)
            self.assertEqual(check.call_count, 120)
            first, second = (io.read_rows(files[i]) for i in (1, 2))
            self.assertEqual(len(first), 100)
            self.assertEqual(len(second), 100)
            self.assertTrue(all(row in first for row in second[:50]))
            for item in second[50:]:
                self.assertEqual(item["task_id"], "code_acquisition")
                self.assertEqual(int(item["row"]["id"]) % 2, 0)

            check.reset_mock()
            copies, _, imported = prepare_multidomain(plan, root / "er", 100, root / "cosi")
            check.assert_not_called()
            self.assertEqual(manifest, imported)
            for stage in (1, 2):
                self.assertEqual(files[stage].read_bytes(), copies[stage].read_bytes())
            copies[2].write_text("changed\n")
            with self.assertRaisesRegex(ValueError, "Frozen file differs"):
                prepare_multidomain(plan, root / "er", 100, root / "cosi")

            check.side_effect = None
            check.return_value = {"passed": False, "status": "failed"}
            with self.assertRaisesRegex(ValueError, "do not fill with unverified"):
                prepare_multidomain(plan, root / "insufficient", 100)
