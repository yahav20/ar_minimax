# ar-minimax

Research code for adaptive robust scheduling of tasks on **m = 2 identical parallel machines** with uncertain task
durations (budgeted uncertainty set, budget Γ), minimizing the worst-case makespan. The model and notation follow

> I. Cohen, K. Postek, S. Shtern, *An Adaptive Robust Optimization Model for Parallel Machine Scheduling*
> (arXiv:2102.08677).

The paper is **not included in this repository**; search for it online.

Working rules for the collaboration (no assumptions, agreed pseudocode first, small reviewed code units) are in
[CLAUDE.md](CLAUDE.md), which also holds the **Decisions log** with every agreed technical choice.

## Status

| Component | File | State |
|---|---|---|
| Upper-bound minimax tree (scenario tree of paper Sec. 6.1; one incrementally modified LP; leaves solve an LP) | `src/ub_minimax.py` | implemented (v0, full unpruned tree, except root symmetry) |
| MILO (P) of the paper, Sec. 6.1.2 | `src/milo.py` | implemented; assumptions A1–A11 in `docs/milo_assumptions.md` |
| Random instances (paper Sec. 7.2) | `src/instance.py` | implemented |
| Shared utilities (Gurobi environment) | `src/utils.py` | implemented |
| Benchmark runner | `src/run_benchmarks.py` | implemented; runs `ub` and/or `milo` |
| Tests | `tests/` | `test_ub_minimax.py`, `test_milo.py` |
| Pseudocode (LaTeX) | `docs/pseudocode.tex` | covers the per-leaf LP version; **update pending**, see `docs/pseudocode_update_notes.md` |

Not done yet: the pruning rules of the paper's Table 4 (deferred), internal-node feasibility checks, any additional
policies/algorithms to compare, and analysis/conclusions of the experiments.

## Layout

```
CLAUDE.md                  working rules + decisions log
docs/                      pseudocode.tex, pseudocode_update_notes.md, milo_assumptions.md
src/                       instance.py, ub_minimax.py, milo.py, utils.py, run_benchmarks.py
tests/                     pytest tests (worked example of the pseudocode is used as test cases)
configs/                   experiment definitions (JSON)
results/                   one folder per experiment: results/<date>_<experiment_name>/
config/gurobi.lic          Gurobi license (private, never share)
```

## Setup

Python 3.12 on Windows.

```
python -m pip install -r requirements.txt     # numpy, gurobipy, pytest (pinned versions)
```

Gurobi needs a license; the code points `GRB_LICENSE_FILE` at `config/gurobi.lic` (see `src/utils.py`).

## Usage

Run the tests:

```
python -m pytest
```

Run an experiment (the results folder must not already exist for that date and name):

```
python src/run_benchmarks.py configs/n5_gamma2.5.json
```

Experiment config (JSON): `experiment_name`, `algorithms` (`"ub"`, `"milo"`), `n_values`, `gamma_ratios`
(Γ = ratio · n), `seeds`, `log_level` (`"full"` or `"summary"`), `results_root`.
The same instance (n, seed) is used for every Γ. See the docstring of `src/run_benchmarks.py` for details.

## Output of an experiment

Folder `results/<date>_<experiment_name>/`:

| File | Content |
|---|---|
| `config.json`, `config.csv` | copy of the config; versions, SHA-256 of sources/docs, Gurobi parameters |
| `instances.csv` | task durations of every instance (n, seed) |
| `results.csv` | `ub`: one row per run — t_0, leaf/node counters, pruning counters, wall/LP time, simplex iterations |
| `results_milo.csv` | `milo`: one row per run — t_0, M, model size, MIP gap, node count, build/solve time |
| `runs/run_<id>/nodes.csv`, `leaves.csv` | `ub`, `log_level = "full"`: every node and leaf with its value and its children's values |
| `runs/run_<id>/milo_nodes.csv`, `milo_leaves.csv` | `milo`, `log_level = "full"` |

Existing experiments (all dated 2026-12-12):

- `milo_vs_ub_n5`, `n4_gamma2.5`, `n5_gamma2.5` (10 seeds each; m = 2, Γ = 0.5·n for the last two).
- Observation about the files only: `policy_comparison.csv` in `n4_gamma2.5` and `n5_gamma2.5` is currently empty
  (0 bytes); no script in `src/` writes it. No conclusions from these experiments are recorded yet.

## Open items

- Update `docs/pseudocode.tex` to the incremental-LP approach (agreed, awaiting the user's wording approval).
- Notation for the completion-time expressions carried by the recursion.
- Which LP solution d to report when the optimum is not unique.
- Glossary section of `CLAUDE.md` is still empty.
