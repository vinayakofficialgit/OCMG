# OCMG — Outcome-Calibrated Memory Governance

Code for the MSc dissertation *Outcome-Calibrated Memory Governance: A Learned Utility Approach to
Improving Long-Term Memory Capability in Large Language Model Agents* (Liverpool John Moores
University).

---

## 1. What this project is

Long-running conversational agents keep a memory of past conversations and retrieve from it to
answer new questions. Most systems decide what to store, what to delete and how much to retrieve
using fixed rules (keep everything, forget the oldest, always retrieve the top *k*). None of those
rules looks at whether a memory actually helped the agent answer correctly.

OCMG makes that decision from outcomes. During a warm-up phase the agent answers questions, and
each memory record that was retrieved is credited according to whether the answer was correct
(including a leave-one-out check: does removing this record change the answer?). A small
gradient-boosted classifier, the **utility estimator**, learns from those labels to predict how
useful a new record will be. Its prediction then governs the memory:

| Stage | File | What it does |
|---|---|---|
| 1. Ingest | `ocmg/ingest.py` | Filters, segments conversation turns into records, resolves dates, assigns a type |
| 2. Estimate | `ocmg/estimator.py` | Predicts each record's utility from write-time features |
| 3. Store | `ocmg/store.py`, `ocmg/governance.py` | Utility-gated admission, merging and forgetting in a two-tier store |
| 4. Retrieve | `ocmg/retrieval.py` | Hybrid dense + BM25 retrieval with an adaptive per-question budget |
| 5. Credit | `ocmg/credit.py` | Turns answer correctness back into utility labels for each record |

The framework is evaluated on the **LoCoMo** benchmark (10 long conversations, 1,986 questions)
against five baselines:

| Condition | What it does |
|---|---|
| Full context | Puts the whole conversation in the prompt; accuracy reference point |
| Naive RAG (top-k) | Fixed top-k retrieval over all records; token-cost reference point |
| Append-all | Same typed store as OCMG, keeps everything, never forgets |
| Decay-based | Forgets by retrieval frequency and recency (Ebbinghaus-style heuristic) |
| Generative judge | Counts one model call per candidate record (cost reference) |
| OCMG | Utility-gated admission, forgetting and adaptive retrieval budget |

Every condition reports accuracy, token F1, the official LoCoMo F1, tokens per query, store size
and number of model calls, with paired bootstrap significance tests across seeds.

### Reader and embedder modes

| Mode | Reader | Embedder | Hardware | Use |
|---|---|---|---|---|
| Default | Simulated reader (no language model) | Hashing embedder | Any laptop CPU | Pipeline validation, fast iteration |
| Real embedder | Simulated reader | `BAAI/bge-small-en-v1.5` | CPU | Checks retrieval with a real encoder |
| Real models | Hugging Face LLM (`--reader hf`) | `BAAI/bge-small-en-v1.5` | NVIDIA GPU | Language-model answers |

Runs made with the simulated reader or the hashing embedder are marked `"reportable": false` in
their JSON, and their figures carry a "Pipeline validation" stamp.

---

## 2. Architecture

### 2.1 Overview

![OCMG in four steps](docs/figures/flow_0_simple_architecture.png)

OCMG is a loop of four steps. The conversation is turned into memory records (**store**), the
most relevant records are picked for each question (**retrieve**), a frozen language model
answers from them (**answer**), and whether the answer was correct is fed back to learn which
records are worth keeping (**learn**). The language model is never trained; the only component
that learns is the utility estimator.

### 2.2 One experiment run

![OCMG pipeline: one experiment run](docs/figures/flow_1_pipeline.png)

Each seed splits the 10 LoCoMo conversations **by conversation** into 5 warm-up and 5
evaluation conversations, so no record or question appears on both sides.

**Phase A: warm-up (produces training labels)**

| Step | Component | What happens |
|---|---|---|
| Build store | `ingest.py` → `store.py` | Every candidate record is admitted; no estimator exists yet |
| Exploratory retrieval | `retrieval.py` | *k* drawn at random from 4–12, plus 20% random records, so labels are not limited to what the ranker already prefers |
| Answer and judge | `reader.py` | Frozen reader answers; judge scores 1 (correct) or 0 against the gold answer |
| Leave-one-out credit | `orchestrator.py`, `credit.py` | The question is re-asked once per retrieved record with that record removed; delta = correct(all) − correct(without record) |
| Labels | `orchestrator.run_phase_a` | A record is **useful** if its mean delta is above 0 over at least 2 observations |
| Utility estimator | `estimator.py` | Gradient-boosted trees on 30 write-time features, Platt calibration, 5-fold CV grouped by conversation; outputs U(m), the probability a record will be useful |
| Label audit | `metrics.label_validation` | Labels compared with LoCoMo's annotated evidence turns (audit only, never a feature or target) |
| Thresholds | `governance.calibrate` | Admission and forgetting cut-offs set as quantiles of predicted U(m) |

**Phase B: evaluation (compares the conditions)**

| Step | Component | What happens |
|---|---|---|
| Build stores | `experiment.run_all_conditions` | One store per condition on the 5 evaluation conversations |
| Retrieve and read | `orchestrator.evaluate` | For each question and condition: retrieve, build the prompt, reader answers |
| Score | `reader.py`, `locomo_eval.py`, `grounding.py` | Judge accuracy, official LoCoMo F1, and whether the evidence turns reached the prompt |
| Aggregate | `metrics.py` | Accuracy, tokens per question, paired bootstrap (10,000 resamples) against each baseline |
| Output | `reporting.py` | `results/*.json`, then tables and figures via `make_report.py` |

Steps repeat for each seed with a new split and a freshly trained estimator. The store is
SQLite in memory, so nothing carries over between runs.

### 2.3 The learning loop

![Leave-one-out learning loop](docs/figures/flow_3_learning_loop.png)

```
question  ->  retrieve records A B C D
answer with A B C D            -> judge -> correct(all) = 1
answer with   B C D (no A)     -> judge -> 0    delta(A) = 1   A carried the answer
answer with A   C D (no B)     -> judge -> 1    delta(B) = 0
answer with A B   D (no C)     -> judge -> 1    delta(C) = 0
answer with A B C   (no D)     -> judge -> 1    delta(D) = 0

label(record) = 1 if mean delta > 0 over all warm-up questions (at least 2 observations)
estimator learns: 30 write-time features -> label
```

The estimator never sees the question, the answer or the evidence annotations, so it can score
a record at the moment it is written. Leave-one-out costs one extra reader call per retrieved
record, during warm-up only. Cheaper credit rules (`rank_weighted`, `uniform`, `top1`) are
available for comparison through `--credit`.

### 2.4 Components in detail

**Ingest** (`ocmg/ingest.py`). Filler turns ("ok", "haha") are dropped. Remaining turns are
grouped into topic segments, relative dates are resolved against the session date
("yesterday" → 2023-05-07), and each segment is typed (profile, episodic or factual) and
embedded. Image captions are included in the turn text.

**Store** (`ocmg/store.py`, `ocmg/governance.py`). A two-tier store: a hot tier that is
searched normally and a cold tier whose records are ranked with a relevance discount
(`cold_tier_penalty`). A SQLite ledger records each record's realised utility. Near-duplicate
records (cosine similarity ≥ 0.92) are merged. Admission demotes low-utility candidates to the
cold tier instead of discarding them; forgetting runs every 50 queries and evicts the lowest
fraction (`forget_quantile`), ranked by ledger, estimator or a blend of the two.

**Retrieve** (`ocmg/retrieval.py`). Hybrid score = 0.65 × embedding similarity + 0.35 × BM25.
OCMG chooses *k* adaptively between 2 and 10 per question from how concentrated the score mass
is (`budget_mass_target`), with a per-question-type floor. Utility reranking multiplies
relevance by U(m), with strength `utility_weight` (0 turns it off).

**Read** (`ocmg/reader.py`). Each record is shown in the prompt as `[i] (type, date) text`. The
simulated reader decides correctness from whether the annotated evidence was retrieved; the
Hugging Face reader generates with greedy decoding. The judge uses exact match (simulated) or
token F1 ≥ 0.6 (real reader); adversarial questions count as correct only when the reader
abstains ("Not mentioned in the conversation").

**Estimate** (`ocmg/estimator.py`, `ocmg/features.py`). Thirty features computed at write time,
in four groups: content (record type, token length, entity count, temporal anchor, digit ratio,
IDF and rare-term count), relation to the store (similarity to existing records, novelty,
near-duplicate, modifies or contradicts an existing record), position (session index, position
in session, speaker, turn span) and usage history (retrieval count, recency gap, running
utility, accumulated credit). Model options: `gbdt` (default), `logistic`, and `rarity` (a rare-term-count
baseline used as an ablation).

**Evaluate** (`ocmg/metrics.py`, `ocmg/locomo_eval.py`, `ocmg/grounding.py`). Accuracy, token
F1, a reimplementation of the official LoCoMo scorer, evidence recall and context precision of
the prompt, tokens per question, and paired bootstrap confidence intervals.

All settings live in `ocmg/config.py`. A step-by-step walkthrough of the pipeline, with every
file it touches, is in [docs/PIPELINE_FLOW.md](docs/PIPELINE_FLOW.md); the remaining diagrams
(`flow_2_record_journey.png`, `flow_4_verification.png`) are in `docs/figures/` and can be
redrawn with `python scripts/make_flow_diagrams.py`.

---

## 3. Project structure

```
ocmg-thesis/
├── README.md
├── pyproject.toml              package metadata and pytest settings
├── requirements.txt            core dependencies (CPU only, no model downloads)
├── requirements-full.txt       adds real models (sentence-transformers, transformers, torch)
├── requirements-lock.txt       exact versions used for the reference runs
├── .vscode/                    interpreter, Run and Debug entries, one-click tasks
├── data/
│   ├── locomo10.json           LoCoMo benchmark
│   └── README.md               source, licence, contents, known issues handled by the loader
├── ocmg/                       the framework (importable package)
│   ├── types.py                data structures: Turn, Candidate, Record, Question, results
│   ├── config.py               every tunable setting in one place
│   ├── data/benchmarks.py      LoCoMo and LongMemEval loaders
│   ├── data/synthetic.py       synthetic data generator (tests and quick rehearsal)
│   ├── ingest.py               stage 1
│   ├── embedding.py            hashing embedder and sentence-transformers wrapper
│   ├── features.py             write-time features for the utility estimator
│   ├── estimator.py            stage 2: gradient-boosted estimator, grouped CV, calibration
│   ├── store.py                stage 3: two-tier store, SQLite utility ledger, cold store
│   ├── governance.py           admission, merging and forgetting rules
│   ├── retrieval.py            stage 4: hybrid retrieval, adaptive budget
│   ├── reader.py               simulated reader, Hugging Face reader, answer judge
│   ├── grounding.py            links records to the annotated evidence turns
│   ├── credit.py               stage 5: credit assignment (rank-weighted, uniform, top-1, LOO)
│   ├── orchestrator.py         warm-up phase and governed evaluation
│   ├── experiment.py           all experimental conditions and the decay baseline
│   ├── metrics.py              accuracy ratios, paired bootstrap, iso-cost frontier
│   ├── locomo_eval.py          reimplementation of the official LoCoMo scorer
│   ├── reporting.py            results to JSON for tables and figures
│   ├── runtime.py              thread pinning for reproducible CPU timing
│   └── console.py              coloured terminal output, tables, bar charts
├── scripts/                    command-line entry points (section 5)
├── tests/                      90 unit and pipeline tests
├── results/                    outputs written by the scripts
├── docs/                       pipeline flow document and diagrams
└── demo/                       pre-rendered PNGs of the architecture, pipeline and results
```

---

## 4. Setup

Prerequisites: Python 3.10 or newer (3.11 or 3.12 recommended). Commands below are for Windows
PowerShell; run them from the `ocmg-thesis` folder.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell blocks `Activate.ps1`, run this once and try again:

```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

On macOS or Linux use `python3 -m venv .venv` and `source .venv/bin/activate`.

| Install option | Command | When |
|---|---|---|
| Core | `pip install -r requirements.txt` | Everything except real models |
| Exact versions | `pip install -r requirements-lock.txt` | To reproduce the reference numbers exactly (Python 3.12) |
| Real models | `pip install -r requirements-full.txt` | Real embedder and/or LLM reader |

In VS Code: select the `.venv` interpreter (`Ctrl+Shift+P` → **Python: Select Interpreter**).
The task **Setup: create venv and install** does the steps above in one click.

**Windows torch fix.** If `import torch` fails with `WinError 126`, the machine is missing
`vcruntime140_threads.dll`. This repairs it inside the virtual environment, no administrator
rights needed:

```powershell
python scripts/fix_torch_dll.py
python scripts/fix_torch_dll.py --check      # only check, change nothing
```

For a real-reader run on GPU, install a CUDA build of PyTorch from
https://pytorch.org/get-started/locally/.

---

## 5. How to run

### Quick path (about 3 minutes, any laptop)

```powershell
python scripts/verify_data.py
python -m pytest
python scripts/run_experiment.py --dataset locomo --path data/locomo10.json --runs 1
python scripts/make_report.py
```

The same four steps run from VS Code with **Terminal → Run Build Task** (`Ctrl+Shift+B`).

### Step 1 — Verify the dataset

```powershell
python scripts/verify_data.py
```

Prints 10 conversations, 272 sessions, 5,882 turns and 1,986 questions, with the category
breakdown and the date range of each conversation. Writes `results/dataset_summary.json`.

### Step 2 — Run the tests

```powershell
python -m pytest
```

Expect `90 passed`. Tests also appear in the VS Code **Testing** panel.

### Step 3 — Run the main experiment

```powershell
# one seed, about 2 minutes
python scripts/run_experiment.py --dataset locomo --path data/locomo10.json --runs 1

# three seeds, mean and standard deviation
python scripts/run_experiment.py --dataset locomo --path data/locomo10.json --runs 3 --out results/run_locomo_3seeds.json
```

Results are saved to `results/run_locomo.json` unless `--out` is given. The console output is in
nine numbered sections (setup, warm-up, estimator, label audit, thresholds, conditions, targets,
significance, output). A green `▲` means better than the naive top-k baseline, a red `▼` worse,
`·` no measurable change.

Useful options:

| Option | Default | Meaning |
|---|---|---|
| `--runs N` | 1 | Number of seeds |
| `--seed N` | 0 | First seed |
| `--embedder` | `hashing` | `hashing` or `sentence-transformers` |
| `--reader` | `simulated` | `simulated` or `hf` |
| `--estimator` | `gbdt` | `gbdt`, `logistic`, or `rarity` (ablation) |
| `--credit` | `rank_weighted` | `rank_weighted`, `uniform`, `top1` |
| `--conditions` | all | Comma-separated subset, e.g. `naive_rag,ocmg` |
| `--k` | 10 | Top-k for the naive baseline |
| `--write-quantile` | from config | Admission gate fraction (0 disables the gate) |
| `--forget-quantile` | from config | Governed eviction fraction |
| `--utility-weight` | from config | Strength of utility reranking (0 disables it) |
| `--questions-per-conv N` | 0 (all) | Subsample questions, for a quick real-reader check |
| `--detail` | `auto` | `full` prints all sections for every seed, `brief` one row per seed |
| `--save FILE` | — | Also write the console output to a UTF-8 text file |
| `--no-color` | — | Plain output |

Run `python scripts/run_experiment.py --help` for the full list.

### Step 4 — Build the report

```powershell
python scripts/make_report.py
python scripts/make_report.py --input results/run_locomo_3seeds.json --outdir results/report_3seeds
```

| Output | Content |
|---|---|
| `results/summary.md` | Main results table and target checks |
| `results/tables/main_results.csv` | Accuracy, token F1, tokens per query, records, model calls |
| `results/tables/per_category_accuracy.csv` | Accuracy per question type |
| `results/tables/targets.csv` | Accuracy retention, token reduction and estimator AUC targets |
| `results/tables/significance.csv` | OCMG against each baseline, 95% CI and p-value |
| `results/tables/feature_importance.csv` | Features the estimator relies on |
| `results/figures/*.png` | 300-dpi figures |

---

## 6. Run every experiment with one command

```powershell
python scripts/run_all.py                      # full set on LoCoMo, 3 seeds
python scripts/run_all.py --quick              # synthetic data, 1 seed: a rehearsal
python scripts/run_all.py --seeds 1            # full set, 1 seed (about a third of the time)
python scripts/run_all.py --real               # also the steps that need torch
python scripts/run_all.py --only forgetting    # only steps whose label matches
python scripts/run_all.py --skip-tests --save results/run_all_output.txt
```

Steps, in order (outputs go to `results/full/`, or `results/quick/` with `--quick`):

| Step | Output |
|---|---|
| Tests | — |
| Main experiment | `run_main.json` |
| Rarity ablation (estimator replaced by a rare-term heuristic) | `run_rarity.json` |
| Forgetting fraction sweep | `forget_quantiles.json` |
| Forgetting criterion (ledger vs estimator vs recency vs none) | `forget_criterion.json` |
| Real embedder (`--real`) | `run_real_embed.json` |
| Real reader probe (`--real`, `--hf-model`, default Qwen2.5-1.5B) | `probe_hf.json` |

Then build the results page with tables and charts:

```powershell
python scripts/make_results_page.py --dir results/full
```

This writes `results/full/RESULTS.md` and `results/full/figures/`. Open it in VS Code with
`Ctrl+Shift+V`.

---

## 7. Additional experiments

### Iso-cost frontier and ablations

Compares conditions at matched token cost by sweeping the retrieval budget.

```powershell
python scripts/sweep_budget.py --dataset locomo --path data/locomo10.json --seeds 0 1 2 --out results/sweep_locomo.json
python scripts/sweep_budget.py --dataset locomo --path data/locomo10.json --ablations --out results/sweep_ablations.json
python scripts/sweep_budget.py --dataset locomo --path data/locomo10.json --admission --skip-sweep
python scripts/sweep_budget.py --dataset locomo --path data/locomo10.json --tiers --skip-sweep
```

| Option | Meaning |
|---|---|
| `--budgets` | Retrieval budgets to sweep (default `2 3 5 8 10 14`) |
| `--ablations` | Remove one OCMG component at a time |
| `--admission` | Sweep the admission gate fraction at a fixed budget |
| `--tiers` | Grid the admission fraction against the cold-tier penalty |
| `--write-quantile` | Admission fraction for the OCMG curve (0 removes the gate) |
| `--skip-sweep` | Skip the budget sweep, run only the selected study |

The same sweep with utility reranking switched off (`utility_weight = 0`):

```powershell
python scripts/sweep_w0.py --dataset locomo --path data/locomo10.json --seeds 2 --write-quantile 0.0 --out results/full/iso_cost_w0_s2.json
```

### Forgetting signal comparison

Which signal should rank records for eviction:

```powershell
python scripts/compare_forgetting.py --seeds 0 1 2 --arms ledger estimator recency none --out results/full/forget_criterion.json
python scripts/compare_forgetting.py --seeds 0 1 2 --signal estimator --quantiles 0.00 0.05 0.10 0.25 0.40 --out results/full/forget_quantiles.json
python scripts/compare_forgetting.py --seeds 0 1 2 --quantiles 0.05 0.10 0.25 --with-decay
```

### Feature check

Reports which estimator features carry information and flags constant columns
(exit status 1 if any are found):

```powershell
python scripts/check_features.py --seed 0
```

---

## 8. Running with real models

```powershell
pip install -r requirements-full.txt

# real embedder, simulated reader (CPU is enough)
python scripts/run_experiment.py --dataset locomo --path data/locomo10.json `
    --embedder sentence-transformers --runs 3 --out results/full/run_real_embed.json

# real embedder and LLM reader (GPU)
python scripts/run_experiment.py --dataset locomo --path data/locomo10.json `
    --embedder sentence-transformers --reader hf --device cuda --dtype bfloat16 `
    --runs 3 --out results/run_locomo_real.json

python scripts/make_report.py --input results/run_locomo_real.json --outdir results/real
```

Notes:

- The default reader model is `meta-llama/Llama-3.1-8B-Instruct` (set in `ocmg/config.py`); it
  needs about 24 GB of GPU memory in bfloat16. Choose another model with `--hf-model`, for example
  `--hf-model Qwen/Qwen2.5-1.5B-Instruct`.
- Llama 3.1 is gated: accept the licence on its Hugging Face page, then run `huggingface-cli login`.
- The embedder `BAAI/bge-small-en-v1.5` downloads automatically on first use and runs on CPU.
- A CPU-only real-reader run is impractically slow (roughly 1.5 minutes per generation). For a
  short check, subsample: `--questions-per-conv 5 --runs 1`.
- `--fast` is a preset for a quick real-reader run; `--batch-size` and `--max-new-tokens` control
  generation.

---

## 9. Viewing results

```powershell
python scripts/make_dashboard.py --open          # self-contained HTML page: results/dashboard.html
python scripts/show_demo.py                      # print stored results, no run needed
python scripts/show_demo.py --seeds              # per-seed table
python scripts/show_demo.py --answers            # sample real-reader answers
```

The dashboard works offline. A panel whose result file is missing shows the command that
produces it.

### Diagrams and images

```powershell
python scripts/make_flow_diagrams.py             # pipeline diagrams -> docs/figures/
python scripts/make_doc_png.py --doc docs/PIPELINE_FLOW.md
python scripts/terminal_to_png.py results/demo_seed0_color.txt
python scripts/terminal_to_png.py --record results/demo_seed0_color.txt -- python scripts/run_experiment.py --dataset locomo --path data/locomo10.json
python scripts/make_demo_pack.py                 # all demo PNGs -> demo/
```

`make_doc_png.py` and `terminal_to_png.py` use a locally installed Microsoft Edge or Chrome in
headless mode, plus `markdown-it-py` and `Pillow` (`pip install markdown-it-py pillow`).

---

## 10. Reproducibility

- Every random choice is seeded; the simulated reader's draw is fixed per question, so the same
  seed gives bit-identical results.
- `requirements-lock.txt` pins the exact library versions of the reference runs. Different
  versions can shift results in the third decimal place.
- Each result JSON stores its arguments, library versions, platform and a `reportable` flag.
- CPU threads are pinned (`ocmg/runtime.py`) so timings are comparable between runs.

---

## 11. Data

LoCoMo (Maharana et al., 2024, ACL) is included unchanged in `data/locomo10.json`; source
https://github.com/snap-research/locomo. See [data/README.md](data/README.md) for its contents and
the release issues the loader handles (adversarial reference answers, malformed evidence ids).

LongMemEval-S is supported by the loader but not included; download it from
https://github.com/xiaowu0162/LongMemEval into `data/` and run with `--dataset longmemeval --path <file>`.
