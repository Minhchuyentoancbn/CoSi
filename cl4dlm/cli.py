"""Prepare, train and evaluate continual learning experiments with CoSi."""

import argparse
import math
import os
from pathlib import Path
from statistics import mean, stdev

from . import benchmarks, code_execution, io, run_cosi, run_seqft, run_spider
from .io import digest

BENCHMARKS = ("multidomain", "spider")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(prog="cosi", description=__doc__, allow_abbrev=False)
    commands = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")
    install = commands.add_parser("install-model", help="Install the pinned LLaDA architecture")
    install.add_argument("--source", type=Path, help="Local dLLM checkout for offline setup")

    for name, help_text in (
        ("prepare", "Build datasets from public sources"),
        ("check", "Validate data and runtime requirements"),
        ("train", "Train and evaluate the selected methods"),
        ("report", "Summarize saved results"),
    ):
        cmd = commands.add_parser(name, help=help_text, description=help_text, allow_abbrev=False)
        cmd.add_argument(
            "--benchmark",
            choices=(*BENCHMARKS, "both"),
            default="both",
            help="Benchmark to use (default: both)",
        )
        if name == "prepare":
            cmd.add_argument("--offline", action="store_true", help="Use cached sources only")
            cmd.add_argument("--source", type=Path, help="Import existing Multi-domain splits")
            continue
        seeds = cmd.add_mutually_exclusive_group()
        seeds.add_argument("--seed", type=int, help="Training seed (default: 42)")
        seeds.add_argument(
            "--seeds", nargs="+", type=int, metavar="N", help="Multiple training seeds"
        )
        if name == "check":
            cmd.add_argument(
                "--data-only",
                action="store_true",
                help="Verify Multi-domain data without running Bubblewrap",
            )
        else:
            cmd.add_argument(
                "--method",
                choices=("cosi", "all"),
                default="cosi",
                help="Use CoSi alone (default) or include SeqFT and matched ER",
            )
        if name == "report":
            cmd.add_argument("--runs-dir", type=Path, help="Directory containing seed_<n> folders")

    args = parser.parse_args(argv)
    if args.command == "install-model":
        return args
    args.benchmarks = BENCHMARKS if args.benchmark == "both" else (args.benchmark,)
    if args.command == "prepare":
        if args.source is not None and (args.benchmark != "multidomain" or args.offline):
            parser.error(
                "--source requires --benchmark multidomain and cannot be combined with --offline"
            )
        return args
    if args.seeds is None:
        args.seeds = [args.seed if args.seed is not None else 42]
    if min(args.seeds) < 0 or len(set(args.seeds)) != len(args.seeds):
        parser.error("Training seeds must be distinct and nonnegative")
    return args


# Dispatch experiments and verify reported results

METHODS = run_spider.METHODS
ORDERS = {"multidomain": ("math", "code", "cnn_dailymail"), "spider": run_spider.TASKS}


def directory(seed, benchmark, runs_dir=None):
    root = runs_dir or Path(os.environ.get("CL4DLM_RUNS_DIR", io.REPO / "runs"))
    return root.expanduser().resolve() / f"seed_{seed}" / benchmark


def run(benchmark, seed, methods, check):
    root = directory(seed, benchmark)
    if benchmark == "spider":
        args = [
            "--method",
            "all" if "er" in methods else "cosi",
            "--output-root",
            str(root),
            "--seed",
            str(seed),
        ]
        if check:
            args.append("--prepare-only")
        run_spider.run(run_spider.parse_args(args))
        return

    plan = benchmarks.plan("multidomain", "order_b", seed)
    run_cosi.validate_plan(plan)
    code_execution.read_suite(plan["tasks"][1]["settings"]["data_dir"])
    code_execution.preflight(io.runtime(os.environ["TMPDIR"]))
    if check:
        from .modeling import load_tokenizer
        from .sft import make_example

        tokenizer = load_tokenizer(plan["tasks"][0]["settings"]["model"])
        for task in plan["tasks"]:
            length = task["settings"]["decode"]["gen_length"]
            for row in benchmarks.task_rows(task)[1]:
                for index in range(len(row["targets"])):
                    make_example(row, tokenizer, length, index)
        print("Multi-domain evaluation counts", [len(t["evaluation_ids"]) for t in plan["tasks"]])
        return

    initial = root / "seqft"
    if "seqft" in methods:
        run_seqft.run(plan, initial, 3)
    for method in ("cosi", "er"):
        if method not in methods:
            continue
        args = [
            "--method",
            method,
            "--initial-root",
            str(initial),
            "--seed",
            str(seed),
            "--output-root",
            str(root / method),
        ]
        if method == "er":
            args.extend(["--buffer-source", str(root / "cosi")])
        run_cosi.run(run_cosi.parse_args(args))


def read_scores(root, benchmark, seed, methods):
    order = ORDERS[benchmark]
    scores = {}
    initial = None
    adapters = set()
    for method in methods:
        path = root / method / "results.json"
        result = io.read_json(path)
        io.require(
            result["seed"] == seed and result.get("method", "seqft") == method,
            f"Wrong run: {path}",
        )
        if method in ("cosi", "er"):
            adapters.add(result["initial_adapter_sha256"])
        rows = [row.get("scores_pct", row) for row in result["matrix"]]
        io.require(len(rows) == len(order), f"Incomplete matrix: {path}")
        for i, row in enumerate(rows, 1):
            io.require(
                set(row) == set(order[:i]) and all(0 <= x <= 100 for x in row.values()),
                f"Invalid stage {i}: {path}",
            )
        if initial is None:
            initial = rows[0]
        io.require(rows[0] == initial, f"Initial scores differ: {path}")
        scores[method] = run_cosi.aggregates(rows)
        for key, value in scores[method].items():
            io.require(
                math.isclose(result["metrics"][key], value, abs_tol=1e-9, rel_tol=0),
                f"Incorrect {key}: {path}",
            )
    io.require(len(adapters) <= 1, "CoSi and ER used different initial adapters")
    if "er" in methods:
        for stage in range(1, len(order)):
            name = f"memory/after_stage_{stage}.jsonl"
            io.require(
                digest(root / "cosi" / name) == digest(root / "er" / name),
                f"Unmatched replay: {name}",
            )
    return scores


def estimate(values):
    text = f"{mean(values):.4f}"
    return text if len(values) == 1 else text + f" ± {stdev(values):.4f}"


def report(benchmarks, seeds, methods, *, runs_dir=None):
    print("Training seeds", *seeds)
    results = {}
    for benchmark in benchmarks:
        records = [
            read_scores(directory(s, benchmark, runs_dir), benchmark, s, methods) for s in seeds
        ]
        results[benchmark] = records
        print(f"{benchmark:<16}{'FA':>22}{'CA':>22}{'BWT':>22}")
        for method in methods:
            fields = [estimate([r[method][m] for r in records]) for m in ("FA", "CA", "BWT")]
            print(f"{method:<16}" + "".join(f"{f:>22}" for f in fields))
    if len(results) == 2:
        for method in methods:
            avg = mean(r[method]["FA"] for records in results.values() for r in records)
            print(f"{method} average FA {avg:.4f}")


def main(argv=None):
    args = parse_args(argv)
    if args.command == "install-model":
        from .modeling import install

        install(args.source)
        return

    if args.command == "prepare":
        if args.offline:
            os.environ["HF_HUB_OFFLINE"] = "1"
        if "multidomain" in args.benchmarks:
            from .multidomain_data import prepare

            prepare(args.source, io.REPO / "data/multidomain", args.offline)
        if "spider" in args.benchmarks:
            from .spider_data import install as prepare_spider

            prepare_spider(args.offline)
        return

    selected = args.benchmarks
    if args.command == "check" and args.data_only and "multidomain" in selected:
        from .multidomain_data import verify

        verify(io.REPO / "data/multidomain")
        selected = tuple(b for b in selected if b != "multidomain")
        if not selected:
            return

    methods = METHODS if getattr(args, "method", None) == "all" else ("cosi",)
    if args.command != "report":
        from .modeling import vendor_classes

        vendor_classes()
        for seed in args.seeds:
            for benchmark in selected:
                run(benchmark, seed, methods, check=args.command == "check")
    if args.command != "check":
        report(selected, args.seeds, methods, runs_dir=getattr(args, "runs_dir", None))


if __name__ == "__main__":
    main()
