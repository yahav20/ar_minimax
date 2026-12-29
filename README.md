# ar-minimax

Research code for scheduling tasks on **two identical parallel machines** when task durations are uncertain and
the schedule can be adjusted as tasks finish. It computes an upper bound and a lower bound on the optimal worst-case
makespan, and an exact MILO formulation to check them against.

## Background

Real parallel-machine scheduling problems have two features: the exact duration of a task is unknown when the schedule
is made, and the remaining tasks can be re-planned each time a task finishes and a machine becomes idle. The paper below
builds the possibility of this adjustment into the planning stage, so that the first decisions and the worst-case
makespan guarantee take it into account. It gives the first mixed-integer linear model for adjustable robust
scheduling, plus a scalable two-stage heuristic, and shows numerically that adjustable scheduling gives better and
more stable makespans than static schedules.

> I. Cohen, K. Postek, S. Shtern. *An Adaptive Robust Optimization Model for Parallel Machine Scheduling.*
> arXiv:2102.08677, 2021.

The paper is not included in this repository; it is freely available online.

## The scheduler–adversary game

The problem is a game between a **scheduler** and an **adversary** (nature). Task durations are not known in advance:
each duration is `d_i = d0_i + dbar_i * u_i` with `0 <= u_i <= 1` and a budget `sum_i u_i <= Gamma`, so `Gamma`
controls how many tasks can be far from their nominal duration `d0_i`. Whenever a machine is idle, the scheduler
chooses which waiting task to start on it (at time 0 it starts one task on each machine). The adversary then decides
which of the running tasks finishes first, and with it the duration that task turns out to have. The scheduler sees
this outcome before its next move, so its decisions adapt to what has happened so far. The game ends when all tasks
are done; the scheduler tries to minimize the makespan, the adversary tries to maximize it, and the value of the root,
`t_0`, is the optimal worst-case makespan.

## The two bounds

Both algorithms walk the same game tree, whose nodes alternate between scheduler decisions (`D`) and adversary
decisions (`N`), and combine values with min at scheduler nodes and max at adversary nodes.

**Upper bound (UB).** The adversary is given extra power: it may choose all durations knowing the whole future of the
game, and only has to be consistent with the order in which tasks finish along the path. Therefore at every leaf of
the tree (a full order of finishing) the worst case is a simple linear program: maximize the completion time of the
last task subject to the finishing order and the budget. Leaves whose finishing order is impossible are infeasible
and are pruned. Because the adversary is stronger than in the real game, `t_0` of this tree is an upper bound on
the optimal value.

**Lower bound (LB).** The adversary is given less power: each duration must be one of a finite set `D_i`, which is
collected from the LP solutions of all optimal leaves of the UB tree. The duration is then chosen when the task
finishes, so the scheduler sees it, exactly as in the real game, and a branch is pruned if it breaks the budget or
the order of completion times. No LP is solved in this tree, since every leaf is evaluated directly from completion
times, and since the adversary is restricted, `t_0` is a lower bound on the optimal value. UB and LB use the same
instance and `Gamma`; when they coincide the optimal value is found. The exact MILO formulation of the paper
(`milo`) can be run too, as a check.

## Setup

Python 3.12 and a Gurobi license (`src/utils.py` shows where the code looks for it).

```
python -m pip install -r requirements.txt
python -m pytest        # optional: runs the tests
```

## Running experiments

An experiment is described by a small JSON file. Save the following as, e.g., `my_experiment.json`:

```json
{
  "experiment_name": "my_experiment",
  "algorithms": ["ub", "lb", "milo"],
  "n_values": [4, 5],
  "gamma_values": [1, 2, 3],
  "seeds": [0, 1, 2, 3, 4],
  "log_level": "full",
  "results_root": "output",
  "time_limit": 3600
}
```

Run it from the project root:

```
python src/run_benchmarks.py my_experiment.json
```

| Key | Meaning |
|---|---|
| `algorithms` | any of `"ub"`, `"lb"`, `"milo"`. `"lb"` requires `"ub"` (it takes the sets `D_i` from the UB run). |
| `n_values` | numbers of tasks (the number of machines is always 2). |
| `gamma_values` or `gamma_ratios` | the budget `Gamma`, absolute or as a ratio of `n` (`Gamma = ratio * n`); give exactly one of the two. |
| `seeds` | instance seeds. Durations are drawn per `(n, seed)`, and the same instance is used for every `Gamma`. |
| `log_level` | `"full"` writes every node and leaf of UB and MILO; `"summary"` writes only `t_0` and counters. |
| `results_root` | the folder under which the experiment's output folder is created. |
| `time_limit` | optional, in seconds, for one MILO run and one LB run; a run that hits it gets status `TIME_LIMIT`. |
| `lb_deferred` | optional list of `[n, Gamma]` pairs for which LB is skipped in the main run and run later with `python src/run_benchmarks.py --deferred-lb <output folder> <workers>`. |

The output goes to `<results_root>/<date>_<experiment_name>/`. The runner stops with an error if that folder already
exists, so earlier results are never overwritten.

## The paper experiment (layered runs)

`experiments/paper_n4_8.json` is the experiment of the paper: n = 4..8, seeds 0..9, `Gamma = (Gamma/n) * n` with
`Gamma/n` in {0.2, ..., 0.8} for n = 4, 5 and in {0.3, ..., 0.6} for n = 6, 7, 8. It runs with
`src/run_experiment.py`, which differs from `src/run_benchmarks.py` in this way:

- **Layers.** The runs are grouped in layers (A: n = 4, 5; B: n = 6; C: n = 7; D: n = 8). Inside a layer all UB runs
  come first, then all LB runs, then all MILO runs. After every layer, the summary is written, so every finished
  layer has complete tables.
- **One run at a time.** Every LB and MILO run runs in its own process. Gurobi uses one thread (`gurobi_threads`).
- **Limits.** `time_limit` (7200 s) stops an LB run and the Gurobi solve of a MILO run (status `TIME_LIMIT`; MILO keeps
  its best solution and bound). A MILO process still running after `milo_kill_after` (14400 s), for example while it
  builds the model, is stopped (status `KILLED`). A MILO run that runs out of memory gets status `ERROR` and the
  experiment continues.
- **Resume.** An interrupted experiment continues with `--resume`. Finished runs are kept, and an interrupted run
  starts again from scratch.

The docstring of `src/run_experiment.py` describes every config key and output file.

### Running it on a new machine

1. Install Python 3.12 and Git, clone the repository and install the dependencies:
   ```
   git clone <repository url>
   cd ar-minimax
   python -m pip install -r requirements.txt
   ```
2. Gurobi license: an academic license is bound to the machine it was created on, so create a new one for this
   machine on the Gurobi portal and run `grbgetkey <key>` on it. Put the license file where `src/utils.py`
   (`LICENSE_FILE`) looks for it.
3. Check the setup:
   ```
   python -m pytest
   python src/run_experiment.py experiments/pilot.json <output_root>
   ```
   The pilot takes about a minute. `<output_root>` is the folder under which the experiment folder is created.
4. Keep the machine awake for the whole run (PowerShell, as administrator):
   ```
   powercfg /change standby-timeout-ac 0
   powercfg /change hibernate-timeout-ac 0
   ```
   Avoid other heavy work on the machine during the run: it changes the runtimes.
5. Start the experiment:
   ```
   python src/run_experiment.py experiments/paper_n4_8.json <output_root>
   ```
   Over Remote Desktop, start it in a terminal and disconnect (do not sign out). Over SSH, a process started in
   the session can stop when the session closes. Start it outside the session instead (PowerShell, from the
   project folder, after creating `<output_root>`; the console output, including any error, goes to `console.txt`):
   ```
   Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{
     CommandLine = 'cmd /c python src\run_experiment.py experiments\paper_n4_8.json <output_root> > <output_root>\console.txt 2>&1';
     CurrentDirectory = (Get-Location).Path }
   ```
6. Follow the progress: `Get-Content <output_root>\<date>_paper_n4_8\run_log.txt -Tail 20 -Wait`.
7. If the run stops (restart, power loss, error), continue it:
   ```
   python src/run_experiment.py --resume <output_root>/<date>_paper_n4_8
   ```
   MILO runs with status `ERROR` can be run again later with `--retry-errors` instead of `--resume`.
8. The summary is `summary.tex` (one table per experiment), `summary.csv` (the same numbers) and `violations.csv`
   (runs that break `t_0(LB) <= t_0(MILO) <= t_0(UB)`; it should be empty) in the experiment folder. To write it
   again by hand: `python src/summarize_experiment.py <output_root>/<date>_paper_n4_8`.

## Reading the results

Every run has a `run_id`, and the same `run_id` identifies the same `(n, Gamma, seed)` in all result files.

- **`config.json`, `config.csv`**: the configuration you gave, plus code versions, a SHA-256 hash of every source file,
  Python/Gurobi versions and solver parameters.
- **`instances.csv`**: the nominal duration `d0` and perturbation `d_bar` of every task of every instance, with an
  `instance_hash`.
- **`results.csv`** (UB): `t_0` (the upper bound), the number of leaves (`leaves_optimal` / `leaves_infeasible`),
  node counters, and times (`wall_time`, `lp_time`, `simplex_iterations`).
- **`results_lb.csv`** (LB): `t_0` (the lower bound), `status`, the sizes of the sets `D_i` (`D_sizes`), counters of
  nodes, leaves and pruned branches (by budget or by order), and `wall_time` of the LB tree alone.
- **`results_milo.csv`** (MILO): `t_0`, `status`, the model size, `mip_gap`, `node_count`, and build/solve times.
  Values from different algorithms are considered equal when they differ by at most `1e-5`, which covers the
  numerical noise of the big-M formulation.

With `log_level = "full"`, the folder `runs/run_<id>/` inside the output folder holds the details of one run:

- **`nodes.csv`** (UB): one row per internal node. `node_type` is `D` (scheduler) or `N` (adversary); `S` is the list
  of tasks started so far and `F` the list of tasks finished so far, in order; `decision` is the edge that led here
  (`start [i,j]` or `finish i`); `t_sigma` is the node's value, and `children_values` lists the value of every child,
  so you can see which child gave the min or max. `PRUNED` means the node has no feasible continuation.
- **`leaves.csv`** (UB): one row per leaf, i.e. per complete finishing order `F`. `status` is `OPTIMAL` or
  `INFEASIBLE`; for optimal leaves, `t_sigma` is the LP value and `d_1..d_n`, `u_1..u_n` are the worst-case durations
  and their `u` values.
- **`D.csv`, `lb_root.csv`** (LB): the finite duration sets `D_i` (one row per task and value), and the root of the LB
  tree with the value of each first decision.
- **`milo_nodes.csv`, `milo_leaves.csv`** (MILO): the same tree as in the UB files, with the values from the MILO
  solution (`z_sigma` is the leaf binary).

### Examples

All examples come from one real experiment: `n = 4`, `Gamma = 2`, seed 0 (`run_id = 60`), with the instance
`d0 = (1.31, 0.61, 0.18, 0.13)` and `dbar = (4.09, 4.57, 3.07, 3.67)`.

**Comparing the three algorithms.** Row of `run_id = 60` in each summary file (some columns omitted):

```
results.csv       t_0 = 6.944506918431511   leaves = 96   leaves_optimal = 96   leaves_infeasible = 0
results_lb.csv   t_0 = 6.94450691843151    status = OPTIMAL   D_sizes = [13,14,9,12]
results_milo.csv  t_0 = 6.944506918431511   status = OPTIMAL
```

UB, LB and MILO agree (up to `1e-5`), so the optimal worst-case makespan of this instance is about 6.9445. If LB were
smaller than UB, the optimum would only be known to lie between them. `D_sizes = [13,14,9,12]` means that the LB
adversary may choose among 13 durations for task 1, 14 for task 2, 9 for task 3 and 12 for task 4 (`D.csv` lists them,
e.g. `1,1.3102...` and `1,2.3425...` are two of the 13 values of task 1).

**Which first move is best.** `lb_root.csv` shows the value of each possible first decision (the pair of tasks started
at time 0); the root value is the minimum of them:

```
t_0 = 6.94450691843151
start [1,2]=6.9445...; start [1,3]=7.6026...; start [1,4]=7.8091...; start [2,3]=7.5855...; start [2,4]=7.7783...; start [3,4]=7.8576...
```

So the scheduler should start tasks 1 and 2 first; every other pair has a worse worst case.

**An adversary node** (`nodes.csv`):

```
node_id=5, parent_id=4, node_type=N, S=[1,2,3,4], F=[1,2], decision=start [4],
t_sigma=7.0384..., children_values=finish 3=7.0384...; finish 4=6.3889...
```

All four tasks have been started and tasks 1 and 2 have finished, so tasks 3 and 4 are running. The adversary chooses
which of them finishes first, and picks the larger value (`finish 3`, 7.0384), which becomes this node's `t_sigma`.
At a scheduler node (`node_type = D`) the value is the smallest of the children instead, e.g. node 4 above it, whose
only child is `start [4]`.

**A leaf** (`leaves.csv`): the complete finishing order `F = [1,2,3,4]` with status `OPTIMAL`:

```
t_sigma = 7.0384...
d_1..d_4 = 3.0546..., 3.2325..., 0.1778..., 3.8059...
u_1..u_4 = 0.4270..., 0.5729..., 0.0, 1.0
```

These are the worst-case durations for this order. Here `u_3 = 0` (task 3 takes its nominal duration `d0_3 = 0.1778`),
`u_4 = 1` (task 4 takes its maximal duration) and the `u` values sum to 2.0 = `Gamma`, so the whole budget is used.

**Pruned nodes and infeasible leaves.** With a smaller budget some finishing orders cannot happen at all. In the
experiment with `Gamma = 0` (`run_id = 0`):

```
leaves.csv: leaf_id=6, F=[1,2,3,4], status=INFEASIBLE, t_sigma=PRUNED
nodes.csv:  node_id=5, F=[1,2], children_values=finish 3=PRUNED; finish 4=PRUNED, n_children=2, n_pruned_children=2
```

With no budget every task takes exactly `d0`, so the order `[1,2,3,4]` is impossible, its LP is infeasible and the
leaf is `PRUNED`. A node whose children are all pruned is pruned too, and is ignored by its parent when it takes the
min or max. `n_pruned_children` counts how many children were removed this way.

Task numbers are 1..n, as in the paper; lists are written like `[2,4,3,1]`, and floats are printed with full
precision.
