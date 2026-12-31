# Corrective Selector Imitation (CoSi)

Official implementation of **Don’t Forget Where to Unmask: Continual Learning for Diffusion Language Models via Corrective Selector Imitation**.

Masked diffusion language models decide **which tokens to predict** and **which positions to unmask next**. Even with a fixed token predictor, different unmasking orders can produce different responses. CoSi mitigates forgetting by imitating the previous model’s selector on replay examples where it improves the response.

This repository supports CoSi, sequential fine-tuning (SeqFT), and experience replay (ER) with **LLaDA-8B-Instruct** on **Multi-domain** and **Spider-Stream**.

![CoSi method overview showing corrective trajectory mining and selector confidence matching](assets/cosi-method-overview.svg)

[Paper (arXiv)](https://arxiv.org/abs/2612.47477) · [Project Page](https://minhchuyentoancbn.github.io/CoSi-Project/) · [Quick start](#quick-start) · [Experiments](#experiments) · [Benchmarks](#benchmarks) · [Method](#method) · [Results](#results) · [Tests](#tests) · [License](#license)

## Quick start

Run all commands from the repository root.

- **Environment** — Linux, Python 3.10, and a driver compatible with CUDA 12.4.
- **Training** — The experiments use eight NVIDIA RTX A5000 GPUs with 24 GB of memory each.
- **Code execution** — Multi-domain requires rootless Bubblewrap (`bwrap`), unprivileged user namespaces, and `/usr/bin/python3` for Code evaluation and corrective mining.

### 1. Install CoSi

```bash
source scripts/env_cl4dlm.sh
CL4DLM_PYTHON=python3.10 bash scripts/setup_server.sh
source "$CL4DLM_VENV/bin/activate"
cosi install-model
```

Setup installs the `cosi` command. The model installer verifies the pinned LLaDA implementation from dLLM. The tokenizer and weights are downloaded on first use from the revision in [experiment.json](configs/experiment.json).

<details>
<summary>Reactivating the environment in a new shell</summary>

```bash
source scripts/env_cl4dlm.sh
source "$CL4DLM_VENV/bin/activate"
```

</details>

### 2. Prepare and validate the data

```bash
cosi prepare
cosi check
```

Both benchmarks can be built from public sources on CPU using the pinned tokenizer. No model weights or preprocessed datasets are required. To work with one benchmark, add `--benchmark multidomain` or `--benchmark spider` to both commands.

### 3. Train and evaluate CoSi

```bash
cosi train
```

By default, CoSi runs on both benchmarks with seed 42. After each stage, we evaluate all tasks learned so far using native decoding. The command saves the full performance matrix and prints the final metrics. Run `cosi train --help` for all options.

## Experiments

### Compare CoSi with SeqFT and ER

```bash
cosi train --method all
```

For each benchmark and seed, all three methods share the first-task adapter. **CoSi and ER use identical replay buffers at every stage.** Both sample from the full buffer. CoSi’s corrective gate filters only the trajectories used for the selector loss.

### Select a benchmark and training seed

```bash
cosi train --benchmark multidomain --seed 7
```

### Compare methods across seeds

Use the same seed list for training and reporting, as in this three-seed example.

```bash
cosi train --method all --seeds 42 43 44
cosi report --method all --seeds 42 43 44
```

### Training and decoding settings

We use LoRA with rank 64 and unmask one position per decoding step in blocks of 32 tokens. The maximum generation length is 512 tokens for Multi-domain and 256 for Spider-Stream. See the [experiment configuration](configs/experiment.json) and [Spider-Stream training schedule](cl4dlm/run_spider.py) for details.

## Benchmarks

### Multi-domain

The task order is Math → Code → Summarization.

| Task | Training data | Train | Evaluation data | Evaluated | Metric |
| --- | --- | ---: | --- | ---: | --- |
| Math | MetaMathQA | 5,000 | GSM8K | 1,319 | Final-answer accuracy |
| Code | [PACS OpenCoder](https://anonymous.4open.science/r/pacs-FB4E/README.md) | 2,456 | HumanEval | 164 | pass@1 |
| Summarization | CNN/DailyMail | 5,000 | CNN/DailyMail | 500 | ROUGE-L |

<details>
<summary>Sampling, overlap checks, and validation</summary>

- **Math.** We shuffle MetaMathQA with seed 42 and retain the first 5,000 eligible examples. We exclude GSM variants, duplicate questions, GSM8K test overlaps, and examples that exceed the token budgets.
- **Code.** We filter 2,505 PACS OpenCoder examples for duplicates, length, and overlap with evaluation data. We preserve the original function stubs and complete solutions. We evaluate on HumanEval and keep its executable tests separate from training and replay.
- **Summarization.** We sample 4,000 training examples from CNN/DailyMail 3.0.0 and add 1,000 from the remaining pool, using a fixed reserve for replacements. We truncate articles from the end to preserve the instructions, chat template, and complete highlights. We select 500 of the 1,000 prepared test examples with seed 42 and keep their IDs fixed across training seeds.

The [data preparation script](cl4dlm/multidomain_data.py) verifies all six splits, the HumanEval tests, and the evaluation IDs against the published checksums. It refuses to overwrite an existing `data/multidomain/` directory.

Run `cosi check --benchmark multidomain --data-only` to verify an existing build without downloading files or executing code. The full check also tests Bubblewrap.

</details>

### Spider-Stream

Spider-Stream comprises 11 text-to-SQL tasks from [C3](https://github.com/SEU-COIN/C3) permutation 1. We measure execution accuracy (EX-DB) by [comparing query results](https://github.com/taoyds/test-suite-sql-eval) on the corresponding [Spider 1.0](https://yale-lily.github.io/spider) SQLite database.

The [preparation pipeline](cl4dlm/spider_data.py) installs the databases, task files, and SQL comparator. The `cosi check` command tokenizes all 11 tasks, confirms the five known invalid SQL references, and verifies the remaining 5,403 training and 2,717 test queries.

We train the shared initial adapter on all 2,082 original Task 0 examples. Replay, subsequent training, and evaluation use the filtered splits.

<details>
<summary>Manual downloads and offline preparation</summary>

Raw files are cached in `data/raw/`. If a download fails, save the original file there under the filename listed in [sources.json](configs/sources.json) and rerun preparation. The scripts verify each file’s SHA-256 checksum before use.

If Google Drive requests confirmation, download the **Spider Dataset** archive from the [Spider website](https://yale-lily.github.io/spider) and save it as `data/raw/spider.zip`.

Use `cosi prepare --offline` to require cached inputs. Multi-domain also requires a locally cached tokenizer. Spider-Stream stores tokenized splits in each seed’s run directory.

</details>

## Method

After the first task, CoSi divides training on each new task into eight intervals. The first interval uses ordinary replay. CoSi refreshes its corrective supervision at the start of each of the seven remaining intervals.

1. **Compare native and hybrid decoding.** Both use the current model to propose tokens. Native decoding scores them with the current selector. Hybrid decoding scores the current model’s proposals with the selector from the immediately preceding checkpoint, regardless of the replay task.
2. **Identify corrections.** The gate accepts a hybrid trajectory only if its verified task score is strictly higher than the native score and it contains an eligible selection decision.
3. **Match selector confidence.** CoSi samples states from accepted trajectories and recomputes the current model’s log confidences. It minimizes their mean squared error against the cached historical log confidences across candidate positions. If no trajectory qualifies, training continues with ordinary replay.

### Replay buffer

| Training stage | Shared buffer of 100 examples |
| --- | --- |
| Multi-domain · Code | 100 randomly sampled Math examples |
| Multi-domain · Summarization | 50 retained Math examples and 50 validated Code examples |
| Spider-Stream · Each task after Task 0 | 100 examples balanced across completed tasks |

Code examples enter the sampling pool only if their supervised solutions pass both demonstrations in the training prompt. Math references are checked during mining. An unsupported Math reference remains available for replay but cannot provide corrective supervision.

<details>
<summary>Where to find the method in the code</summary>

| Component | Implementation |
| --- | --- |
| Shared replay buffer | [replay.py](cl4dlm/replay.py) |
| Native and hybrid decoding | [decoding.py](cl4dlm/decoding.py) |
| Corrective gate | [Multi-domain](cl4dlm/gated_selector.py) and [Spider-Stream](cl4dlm/spider_runtime.py) |
| Selector loss and confidence targets | [confidence.py](cl4dlm/confidence.py) |
| Training and sampling | [train_selector.py](cl4dlm/train_selector.py) |

In saved training jobs, `alpha` weights replay and `beta` weights the selector loss.

</details>

## Results

Use `cosi report` to summarize a completed run without starting training. Pass the same benchmark, method, and seed options used for training. Each run saves its scores in `runs/seed_<seed>/<benchmark>/<method>/results.json`.

| Metric | Definition |
| --- | --- |
| Final average performance (FA) | Mean score across all tasks after the final task. |
| Continual average performance (CA) | Mean of the per-stage scores, each averaged over the tasks learned up to that stage. |
| Backward transfer (BWT) | Mean change in earlier tasks’ scores from initial acquisition to the final stage. Positive values indicate improvement on average. |

For each benchmark, the report gives point estimates for one seed or means and sample standard deviations across multiple seeds. Average FA weights the two benchmarks equally.

<details>
<summary>Verifying comparisons and reading earlier runs</summary>

With `--method all`, the report recomputes metrics from the stage matrices, checks that initial scores agree across methods, and verifies that CoSi and ER used the same initial adapter and byte-identical replay files.

Training records source hashes. Use a fresh run directory when switching releases. To inspect earlier results, pass `--runs-dir` to `cosi report` with the directory containing the `seed_<seed>` folders.

</details>

## Tests

After installation, run the CPU test suite from the repository root.

```bash
python -m unittest discover -s tests
```

On a host with Gloo support, the following test compares two-worker distributed updates with a serial reference.

```bash
torchrun --standalone --nproc-per-node=2 tests/test_distributed.py
```

## License

CoSi is released under the [MIT License](LICENSE).
