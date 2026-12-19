"""Benchmark runner for the upper-bound minimax tree (src/ub_minimax.py), the lower-bound minimax tree
(src/lb_minimax.py) and the MILO (P) (src/milo.py).

Usage:
    python src/run_benchmarks.py <experiment>.json
    python src/run_benchmarks.py --deferred-lb <results_root>/<date>_<experiment> <workers>
        runs the LB runs listed in lb_deferred (see below), <workers> LB processes in parallel
    python src/run_benchmarks.py --rerun-lb <results_root>/<date>_<experiment> <new_experiment_name> <workers> <n,n,...>
        runs the current LB again on the runs with these n (same D_i), into
        <results_root>/<date>_<new_experiment_name>/
    python src/run_benchmarks.py --rerun-lb-ids results/<date>_<experiment> <workers> <id,id,...> "<reason>"
        runs these LB runs again in the same folder; the new rows are appended to results_lb.csv

The config (JSON) defines:
    experiment_name  name of the experiment (used in the results folder name)
    algorithms       list with "ub", "lb" and/or "milo": the algorithms run on every (n, Gamma, seed).
                     "lb" needs "ub": the sets D_i of LB are taken from the UB run of the same (n, Gamma, seed),
                     so UB is solved once (no extra run of Algorithm 1 of LB).
    n_values         list of numbers of tasks n
    gamma_ratios     list of Gamma / n values (Gamma = ratio * n, as in the paper, Sec. 7.3), or
    gamma_values     list of Gamma values (absolute); exactly one of the two keys is given
    seeds            list of instance seeds (src/instance.py); the same instance (n, seed) is used for all Gamma
    log_level        "full" (every node and leaf) or "summary" (t_0 and counters only); LB always writes only
                     its root node (lb_root.csv) and its counters
    results_root     folder under which <date>_<experiment_name>/ is created
    time_limit       optional, seconds: limit of one MILO run (Gurobi TimeLimit) and of one LB run (the LB process
                     is stopped); such runs get status TIME_LIMIT
    lb_deferred      optional, list of [n, Gamma]: LB is not run for these (n, Gamma) in the main run; their
                     sets D_i are saved (runs/run_<id>/D.csv) and they are run later with --deferred-lb

Runs are ordered by n, then Gamma, then seed, so that every (n, Gamma) group is complete as early as possible.

Output folder results_root/<YYYY-MM-DD>_<experiment_name>/ (stops with an error if it already exists):
    config.json      copy of the config file
    config.csv       full configuration and versions (key, value)
    instances.csv    the task durations of every instance (n, seed)
    results.csv      "ub": one row per run (n, Gamma, seed): t_0 and the counters
    results_milo.csv "milo": one row per run (same run_id as in results.csv): status, t_0 and the counters
    results_lb.csv   "lb": one row per run (same run_id): status, t_0 and the counters (wall_time = the LB tree
                     only, without Algorithm 1)
    runs/run_<run_id>/D.csv, lb_root.csv                "lb": the sets D_i, and the root node of the LB tree
                                                        (alpha-beta: only the best root pair has its exact value;
                                                        the other values are bounds, and cut-off pairs are absent)
    runs/run_<run_id>/nodes.csv, leaves.csv             "ub", only with log_level = "full"
    runs/run_<run_id>/milo_nodes.csv, milo_leaves.csv   "milo", only with log_level = "full"
"""

import csv
import datetime
import hashlib
import json
import multiprocessing
import platform
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import gurobipy as gp
from gurobipy import GRB

from instance import generate_instance
from ub_minimax import CODE_VERSION, PRUNED, solve_ub
from milo import CODE_VERSION as MILO_CODE_VERSION, MILO_PARAMS, solve_milo
from lb_minimax import CODE_VERSION as LB_CODE_VERSION, EPS as LB_EPS, values_from_vectors, solve_lb_tree
from utils import GUROBI_PARAMS, make_env

PROJECT_ROOT = Path(__file__).resolve().parent.parent

STATUS_NAMES = {GRB.OPTIMAL: "OPTIMAL", GRB.INFEASIBLE: "INFEASIBLE"}

STATS_COLUMNS = ["leaves", "leaves_optimal", "leaves_infeasible",
                 "scheduler_nodes", "adversary_nodes", "scheduler_nodes_pruned", "adversary_nodes_pruned",
                 "wall_time", "lp_time", "simplex_iterations"]

MILO_STATS_COLUMNS = ["status", "M", "M3", "leaves", "leaves_z1", "scheduler_nodes", "adversary_nodes",
                      "nonanticipativity_pairs", "num_vars", "num_bin_vars", "num_constrs",
                      "mip_gap", "obj_bound", "node_count", "simplex_iterations",
                      "build_time", "solve_time", "wall_time"]

LB_STATS_COLUMNS = ["status", "D_sizes",
                    "scheduler_nodes", "adversary_nodes", "duration_nodes", "leaves",
                    "scheduler_nodes_pruned", "adversary_nodes_pruned", "duration_nodes_pruned", "leaves_pruned",
                    "duration_pruned_budget", "duration_pruned_order",
                    "leaf_values", "leaf_values_pruned_budget", "leaf_values_pruned_order",
                    "scheduler_cutoffs", "scheduler_skipped", "adversary_cutoffs", "adversary_skipped",
                    "duration_cutoffs", "duration_skipped", "leaf_cutoffs", "leaf_skipped_values",
                    "wall_time"]


# ---------------------------------------------------------------------------
# Formatting of values in the CSV files
# ---------------------------------------------------------------------------

def fmt_list(tasks):
    """A list of tasks as in the document, e.g. [2,4,3,1]."""
    return "[" + ",".join(str(i) for i in tasks) + "]"


def fmt_value(t):
    """t_sigma with full precision, or PRUNED."""
    if t == PRUNED:
        return PRUNED
    return repr(t)


def fmt_decision(node_type_of_parent, decision):
    """Edge label: 'start [2,4]' / 'start [3]' after a scheduler node, 'finish 2' after an adversary node."""
    if node_type_of_parent == "D":
        return "start " + fmt_list(decision)
    return "finish " + str(decision)


def sha256_text(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def instance_hash(n, seed, d0, d_bar):
    """Hash of the instance rows exactly as written to instances.csv."""
    rows = [f"{n},{seed},{i},{d0[i]!r},{d_bar[i]!r}" for i in range(1, n + 1)]
    return sha256_text("\n".join(rows))


# ---------------------------------------------------------------------------
# Logs passed to solve_ub (log.node / log.leaf)
# ---------------------------------------------------------------------------

class SummaryLog:
    """log_level = "summary": nothing is written per node or leaf."""

    def node(self, node_id, parent_id, node_type, S, F, decision, t, children):
        pass

    def leaf(self, leaf_id, parent_id, S, F, status, t, d_values, u_values):
        pass


class FullLog:
    """log_level = "full": one row per node (nodes.csv) and per leaf (leaves.csv) of one run."""

    def __init__(self, folder, n):
        folder.mkdir(parents=True)
        self.n = n
        self.nodes_file = open(folder / "nodes.csv", "w", newline="")
        self.leaves_file = open(folder / "leaves.csv", "w", newline="")
        self.nodes = csv.writer(self.nodes_file)
        self.leaves = csv.writer(self.leaves_file)
        self.nodes.writerow(["node_id", "parent_id", "node_type", "S", "F", "decision", "t_sigma",
                             "children_values", "n_children", "n_pruned_children"])
        self.leaves.writerow(["leaf_id", "parent_id", "S", "F", "status", "t_sigma"]
                             + [f"d_{i}" for i in range(1, n + 1)] + [f"u_{i}" for i in range(1, n + 1)])
    def node(self, node_id, parent_id, node_type, S, F, decision, t, children):
        # The edge into a node: an adversary node (N) is reached by a scheduler decision ("start ..."),
        # a scheduler node (D) other than the root by an adversary decision ("finish ...").
        if parent_id is None:
            decision_label = ""
            parent_label = ""
        elif node_type == "N":
            decision_label = fmt_decision("D", decision)
            parent_label = parent_id
        else:
            decision_label = fmt_decision("N", decision)
            parent_label = parent_id
        children_values = "; ".join(f"{fmt_decision(node_type, c)}={fmt_value(v)}" for (c, v) in children)
        n_pruned = sum(1 for (_, v) in children if v == PRUNED)
        self.nodes.writerow([node_id, parent_label, node_type, fmt_list(S), fmt_list(F), decision_label,
                             fmt_value(t), children_values, len(children), n_pruned])

    def leaf(self, leaf_id, parent_id, S, F, status, t, d_values, u_values):
        if d_values is None:
            d_cols = [""] * self.n
            u_cols = [""] * self.n
        else:
            d_cols = [repr(d_values[i]) for i in range(1, self.n + 1)]
            u_cols = [repr(u_values[i]) for i in range(1, self.n + 1)]
        self.leaves.writerow([leaf_id, parent_id, fmt_list(S), fmt_list(F),
                              STATUS_NAMES[status], fmt_value(t)] + d_cols + u_cols)

    def close(self):
        self.nodes_file.close()
        self.leaves_file.close()


# ---------------------------------------------------------------------------
# Logs passed to solve_milo (log.node / log.leaf), written after the MILO is solved
# ---------------------------------------------------------------------------

def fmt_milo_decision(decision):
    """Edge label of the MILO tree: 'start [2,4]', 'finish 2', or 'finish [x,y,k]' into a leaf."""
    kind, value = decision
    if isinstance(value, tuple):
        return kind + " " + fmt_list(value)
    return kind + " " + str(value)


class MiloSummaryLog:
    """log_level = "summary": nothing is written per node or leaf."""

    def node(self, node_id, parent_id, node_type, S, F, decision, t, children):
        pass

    def leaf(self, leaf_id, parent_id, S, F, z, t, d_values, u_values):
        pass


class MiloFullLog:
    """log_level = "full": one row per state of D and N (milo_nodes.csv) and per leaf in L (milo_leaves.csv)."""

    def __init__(self, folder, n):
        folder.mkdir(parents=True, exist_ok=True)  # the folder may already hold the "ub" logs of this run
        self.n = n
        self.nodes_file = open(folder / "milo_nodes.csv", "w", newline="")
        self.leaves_file = open(folder / "milo_leaves.csv", "w", newline="")
        self.nodes = csv.writer(self.nodes_file)
        self.leaves = csv.writer(self.leaves_file)
        # children_values: "<edge>=<t_delta>" for D states, "<edge>=<t_delta>|w=<w_sigma,delta>" for N states.
        self.nodes.writerow(["node_id", "parent_id", "node_type", "S", "F", "decision", "t_sigma",
                             "children_values", "n_children"])
        self.leaves.writerow(["leaf_id", "parent_id", "S", "F", "z_sigma", "t_sigma"]
                             + [f"d_{i}" for i in range(1, n + 1)] + [f"u_{i}" for i in range(1, n + 1)])

    def node(self, node_id, parent_id, node_type, S, F, decision, t, children):
        parts = []
        for (c, v, w) in children:
            if w is None:
                parts.append(f"{fmt_milo_decision(c)}={v!r}")
            else:
                parts.append(f"{fmt_milo_decision(c)}={v!r}|w={w!r}")
        self.nodes.writerow([node_id, "" if parent_id is None else parent_id, node_type, fmt_list(S), fmt_list(F),
                             "" if decision is None else fmt_milo_decision(decision), repr(t),
                             "; ".join(parts), len(children)])

    def leaf(self, leaf_id, parent_id, S, F, z, t, d_values, u_values):
        self.leaves.writerow([leaf_id, parent_id, fmt_list(S), fmt_list(F), repr(z), repr(t)]
                             + [repr(d_values[i]) for i in range(1, self.n + 1)]
                             + [repr(u_values[i]) for i in range(1, self.n + 1)])

    def close(self):
        self.nodes_file.close()
        self.leaves_file.close()


# ---------------------------------------------------------------------------
# The run
# ---------------------------------------------------------------------------

def write_key_value_csv(path, items):
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["key", "value"])
        for key, value in items:
            writer.writerow([key, value])


# ---------------------------------------------------------------------------
# LB: the sets D_i are taken from the UB run (CollectingLog), the LB tree runs in its own process (time limit)
# ---------------------------------------------------------------------------

class CollectingLog:
    """Wraps the UB log of a run and also keeps the LP solution d^sigma of every optimal leaf (for LB's D_i)."""

    def __init__(self, inner):
        self.inner = inner
        self.d_vectors = []

    def node(self, node_id, parent_id, node_type, S, F, decision, t, children):
        self.inner.node(node_id, parent_id, node_type, S, F, decision, t, children)

    def leaf(self, leaf_id, parent_id, S, F, status, t, d_values, u_values):
        self.inner.leaf(leaf_id, parent_id, S, F, status, t, d_values, u_values)
        if d_values is not None:  # None = infeasible leaf (pruned): it gives no vector
            self.d_vectors.append(d_values)


def write_D(path, D):
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["task", "value"])
        for i in sorted(D):
            for x in D[i]:
                writer.writerow([i, repr(x)])


def read_D(path):
    D = {}
    for row in csv.DictReader(open(path)):
        D.setdefault(int(row["task"]), []).append(float(row["value"]))
    return D


class LbRootLog:
    """LB log: only the root node (the values of all root pairs) is kept; nothing else is written."""

    def __init__(self):
        self.root = None

    def node(self, node_id, parent_id, node_type, S, F, decision, t, children):
        if parent_id is None:
            self.root = (t, children)

    def leaf(self, leaf_id, parent_id, S, F, a, b, t, best_pair, values, pruned_budget, pruned_order):
        pass

    def pruned(self, node_id, f, delta, reason):
        pass


def lb_process(d0, d_bar, Gamma, D, root_file, queue):
    """Runs the LB tree in a child process; writes lb_root.csv and puts (t_0, counters) on the queue."""
    log = LbRootLog()
    t0, stats = solve_lb_tree(d0, d_bar, Gamma, D, log)
    t_root, children = log.root
    with open(root_file, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["t_0", "children_values"])
        writer.writerow([fmt_value(t_root),
                         "; ".join(f"start {fmt_list(c)}={fmt_value(v)}" for (c, v) in children)])
    queue.put((t0, stats))


def start_lb(d0, d_bar, Gamma, D, run_folder):
    queue = multiprocessing.Queue()
    process = multiprocessing.Process(target=lb_process,
                                      args=(d0, d_bar, Gamma, D, run_folder / "lb_root.csv", queue))
    process.start()
    return process, queue, time.perf_counter()


def finish_lb(process, queue, D):
    """(t_0, stats) of a finished LB process. If the process ended without a result (it failed), queue.get
    raises queue.Empty after 30 s and the run stops with that error (the traceback of the child is printed)."""
    t0, stats = queue.get(timeout=30)
    process.join()
    stats["status"] = "OPTIMAL"
    stats["D_sizes"] = fmt_list(len(D[i]) for i in sorted(D))
    return t0, stats


def stop_lb(process, started, D):
    """Stops an LB process at the time limit; (None, stats) with status TIME_LIMIT."""
    process.terminate()
    process.join()
    stats = {c: "" for c in LB_STATS_COLUMNS}
    stats["status"] = "TIME_LIMIT"
    stats["D_sizes"] = fmt_list(len(D[i]) for i in sorted(D))
    stats["wall_time"] = time.perf_counter() - started
    return None, stats


def run_lb_blocking(d0, d_bar, Gamma, D, run_folder, time_limit):
    """One LB run in its own process, waiting for it; stopped at time_limit (None = no limit)."""
    process, queue, started = start_lb(d0, d_bar, Gamma, D, run_folder)
    while queue.empty() and process.is_alive():
        if time_limit is not None and time.perf_counter() - started > time_limit:
            return stop_lb(process, started, D)
        time.sleep(0.05)
    return finish_lb(process, queue, D)


def lb_row(run_id, n, ratio, Gamma, seed, h, t0, stats):
    return ([run_id, n, ratio, repr(Gamma), seed, h, "" if t0 is None else fmt_value(t0)]
            + [stats[c] for c in LB_STATS_COLUMNS])


# ---------------------------------------------------------------------------
# The run
# ---------------------------------------------------------------------------

def write_key_value_csv(path, items):
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["key", "value"])
        for key, value in items:
            writer.writerow([key, value])


def gamma_list(config, n):
    """[(Gamma_ratio, Gamma)] of the config for n tasks."""
    if "gamma_values" in config:
        return [(Gamma / n, Gamma) for Gamma in config["gamma_values"]]
    return [(ratio, ratio * n) for ratio in config["gamma_ratios"]]


def is_deferred(config, n, Gamma):
    return [n, Gamma] in config.get("lb_deferred", [])


RUN_COLUMNS = ["run_id", "n", "Gamma_ratio", "Gamma", "seed", "instance_hash", "t_0"]


def main(config_path):
    config_path = Path(config_path)
    config = json.loads(config_path.read_text())
    if config["log_level"] not in ("full", "summary"):
        raise ValueError(f"log_level must be 'full' or 'summary', got {config['log_level']!r}")
    for algorithm in config["algorithms"]:
        if algorithm not in ("ub", "lb", "milo"):
            raise ValueError(f"algorithms may contain 'ub', 'lb' and 'milo', got {algorithm!r}")
    if "lb" in config["algorithms"] and "ub" not in config["algorithms"]:
        raise ValueError("'lb' needs 'ub' (the sets D_i are taken from the UB run)")
    if ("gamma_values" in config) == ("gamma_ratios" in config):
        raise ValueError("give exactly one of 'gamma_values' and 'gamma_ratios'")
    time_limit = config.get("time_limit")

    date = datetime.date.today().isoformat()
    out = Path(config["results_root"]) / f"{date}_{config['experiment_name']}"
    out.mkdir(parents=True, exist_ok=False)  # never overwrite earlier results
    shutil.copy(config_path, out / "config.json")

    write_key_value_csv(out / "config.csv", [
        ("experiment_name", config["experiment_name"]),
        ("algorithms", config["algorithms"]),
        ("n_values", config["n_values"]),
        ("gamma_ratios", config.get("gamma_ratios", "")),
        ("gamma_values", config.get("gamma_values", "")),
        ("seeds", config["seeds"]),
        ("log_level", config["log_level"]),
        ("time_limit", time_limit),
        ("lb_deferred", config.get("lb_deferred", [])),
        ("date", date),
        ("start_time", datetime.datetime.now().isoformat(timespec="seconds")),
        ("code_version", CODE_VERSION),
        ("milo_code_version", MILO_CODE_VERSION),
        ("lb_code_version", LB_CODE_VERSION),
        ("lb_eps", LB_EPS),
    ] + [(f"sha256:src/{name}", sha256_file(PROJECT_ROOT / "src" / name))
         for name in ("ub_minimax.py", "milo.py", "lb_minimax.py", "instance.py", "utils.py", "run_benchmarks.py")]
      + [
        ("instance_generator", "paper Sec. 7.2: d0 ~ Unif([0.1,2.0]^n), d_bar ~ Unif([0.1,5.0]^n), numpy default_rng(seed)"),
        ("python_version", platform.python_version()),
        ("numpy_version", np.__version__),
        ("gurobi_version", ".".join(str(x) for x in gp.gurobi.version())),
        ("gurobi_params", GUROBI_PARAMS),
        ("milo_gurobi_params", MILO_PARAMS),
        ("milo_big_M", "M = sum_i (d0_i + d_bar_i) per instance in (5), (6) (A3); M3 = 2M in (3) (I1, deviation from the paper)"),
        ("lb_D_source", "D_i from the optimal leaves of the UB run of the same (n, Gamma, seed); LB wall_time = tree only"),
        ("platform", platform.platform()),
    ])

    env = make_env()

    instances_file = open(out / "instances.csv", "w", newline="")
    instances = csv.writer(instances_file)
    instances.writerow(["n", "seed", "task", "d0", "d_bar", "instance_hash"])

    if "ub" in config["algorithms"]:
        results_file = open(out / "results.csv", "w", newline="")
        results = csv.writer(results_file)
        results.writerow(RUN_COLUMNS + STATS_COLUMNS)
    if "milo" in config["algorithms"]:
        milo_results_file = open(out / "results_milo.csv", "w", newline="")
        milo_results = csv.writer(milo_results_file)
        milo_results.writerow(RUN_COLUMNS + MILO_STATS_COLUMNS)
    if "lb" in config["algorithms"]:
        lb_results_file = open(out / "results_lb.csv", "w", newline="")
        lb_results = csv.writer(lb_results_file)
        lb_results.writerow(RUN_COLUMNS + LB_STATS_COLUMNS)

    run_id = 0
    for n in config["n_values"]:
        for seed in config["seeds"]:
            d0, d_bar = generate_instance(n, seed)
            h = instance_hash(n, seed, d0, d_bar)
            for i in range(1, n + 1):
                instances.writerow([n, seed, i, repr(d0[i]), repr(d_bar[i]), h])
        instances_file.flush()

        for (ratio, Gamma) in gamma_list(config, n):
            for seed in config["seeds"]:
                d0, d_bar = generate_instance(n, seed)
                h = instance_hash(n, seed, d0, d_bar)
                run_folder = out / "runs" / f"run_{run_id}"
                if "ub" in config["algorithms"]:
                    if config["log_level"] == "full":
                        log = FullLog(run_folder, n)
                    else:
                        log = SummaryLog()
                    collecting = CollectingLog(log)
                    t0, stats = solve_ub(env, d0, d_bar, Gamma, collecting)
                    if config["log_level"] == "full":
                        log.close()
                    results.writerow([run_id, n, ratio, repr(Gamma), seed, h, fmt_value(t0)]
                                     + [stats[c] for c in STATS_COLUMNS])
                    results_file.flush()
                    print(f"run {run_id} ub: n={n} Gamma={Gamma:g} seed={seed} t_0={fmt_value(t0)} "
                          f"leaves={stats['leaves']} wall_time={stats['wall_time']:.1f}s", flush=True)
                if "lb" in config["algorithms"]:
                    run_folder.mkdir(parents=True, exist_ok=True)
                    D = values_from_vectors(d0, collecting.d_vectors)
                    write_D(run_folder / "D.csv", D)
                    if not is_deferred(config, n, Gamma):
                        t0, stats = run_lb_blocking(d0, d_bar, Gamma, D, run_folder, time_limit)
                        lb_results.writerow(lb_row(run_id, n, ratio, Gamma, seed, h, t0, stats))
                        lb_results_file.flush()
                        print(f"run {run_id} lb: n={n} Gamma={Gamma:g} seed={seed} status={stats['status']} "
                              f"t_0={'' if t0 is None else fmt_value(t0)} wall_time={stats['wall_time']:.1f}s",
                              flush=True)
                if "milo" in config["algorithms"]:
                    if config["log_level"] == "full":
                        log = MiloFullLog(run_folder, n)
                    else:
                        log = MiloSummaryLog()
                    t0, stats = solve_milo(env, d0, d_bar, Gamma, log, time_limit)
                    if config["log_level"] == "full":
                        log.close()
                    milo_results.writerow([run_id, n, ratio, repr(Gamma), seed, h, "" if t0 is None else repr(t0)]
                                          + ["" if stats[c] is None else stats[c] for c in MILO_STATS_COLUMNS])
                    milo_results_file.flush()
                    print(f"run {run_id} milo: n={n} Gamma={Gamma:g} seed={seed} status={stats['status']} "
                          f"t_0={t0!r} wall_time={stats['wall_time']:.1f}s", flush=True)
                run_id += 1

    instances_file.close()
    if "ub" in config["algorithms"]:
        results_file.close()
    if "milo" in config["algorithms"]:
        milo_results_file.close()
    if "lb" in config["algorithms"]:
        lb_results_file.close()
    print(f"results in {out}")


def run_lb_jobs(out, todo, workers, time_limit, lb_results, lb_results_file):
    """Runs the LB runs in todo (rows of results.csv: run_id, n, Gamma, seed, ...), <workers> processes in
    parallel, each stopped at time_limit; D_i from out/runs/run_<id>/D.csv; one row per run in results_lb.csv."""
    todo = list(todo)
    running = []  # (row, D, process, queue, started)
    while todo or running:
        while todo and len(running) < workers:
            row = todo.pop(0)
            n, seed, Gamma = int(row["n"]), int(row["seed"]), float(row["Gamma"])
            d0, d_bar = generate_instance(n, seed)
            if instance_hash(n, seed, d0, d_bar) != row["instance_hash"]:
                raise RuntimeError(f"instance hash mismatch for run {row['run_id']}")
            run_folder = out / "runs" / f"run_{row['run_id']}"
            D = read_D(run_folder / "D.csv")
            process, queue, started = start_lb(d0, d_bar, Gamma, D, run_folder)
            running.append((row, D, process, queue, started))
        time.sleep(0.2)
        still_running = []
        for (row, D, process, queue, started) in running:
            if not queue.empty() or not process.is_alive():
                t0, stats = finish_lb(process, queue, D)
            elif time_limit is not None and time.perf_counter() - started > time_limit:
                t0, stats = stop_lb(process, started, D)
            else:
                still_running.append((row, D, process, queue, started))
                continue
            lb_results.writerow(lb_row(row["run_id"], int(row["n"]), row["Gamma_ratio"], float(row["Gamma"]),
                                       int(row["seed"]), row["instance_hash"], t0, stats))
            lb_results_file.flush()
            print(f"run {row['run_id']} lb: n={row['n']} Gamma={row['Gamma']} seed={row['seed']} "
                  f"status={stats['status']} t_0={'' if t0 is None else fmt_value(t0)} "
                  f"wall_time={stats['wall_time']:.1f}s", flush=True)
        running = still_running


def main_deferred_lb(out, workers):
    """Runs the LB runs of lb_deferred (results.csv of the main run gives run_id, n, Gamma, seed),
    <workers> processes in parallel, each stopped at time_limit; rows are appended to results_lb.csv."""
    out = Path(out)
    config = json.loads((out / "config.json").read_text())
    time_limit = config.get("time_limit")
    done = {row["run_id"] for row in csv.DictReader(open(out / "results_lb.csv"))}
    todo = [row for row in csv.DictReader(open(out / "results.csv"))
            if is_deferred(config, int(row["n"]), float(row["Gamma"])) and row["run_id"] not in done]
    with open(out / "config.csv", "a", newline="") as f:
        csv.writer(f).writerow(["deferred_lb_start",
                                f"{datetime.datetime.now().isoformat(timespec='seconds')} workers={workers} runs={len(todo)}"])
    lb_results_file = open(out / "results_lb.csv", "a", newline="")
    lb_results = csv.writer(lb_results_file)
    run_lb_jobs(out, todo, workers, time_limit, lb_results, lb_results_file)
    lb_results_file.close()
    print(f"deferred LB runs done in {out}")


def main_rerun_lb(source, experiment_name, workers, n_values):
    """Runs the current LB again on the runs of an earlier experiment whose n is in n_values
    (same instances, same Gamma, same D_i), into a new folder results_root/<date>_<experiment_name>/.
    results.csv, results_milo.csv, instances.csv are copied from the earlier experiment (so UB and MILO are the
    same runs), and runs/run_<id>/D.csv of the selected runs; results_lb.csv and runs/run_<id>/lb_root.csv are new.
    config.json is copied from the earlier experiment. As in the earlier experiment, the runs of
    lb_deferred use <workers> parallel processes and all other runs one process."""
    source = Path(source)
    config = json.loads((source / "config.json").read_text())
    time_limit = config.get("time_limit")
    date = datetime.date.today().isoformat()
    out = Path(config["results_root"]) / f"{date}_{experiment_name}"
    out.mkdir(parents=True, exist_ok=False)  # never overwrite earlier results
    shutil.copy(source / "config.json", out / "config.json")
    copied = ["results.csv", "results_milo.csv", "instances.csv"]
    for name in copied:
        if (source / name).exists():
            shutil.copy(source / name, out / name)
    rows = [row for row in csv.DictReader(open(source / "results.csv")) if int(row["n"]) in n_values]
    for row in rows:
        (out / "runs" / f"run_{row['run_id']}").mkdir(parents=True)
        shutil.copy(source / "runs" / f"run_{row['run_id']}" / "D.csv", out / "runs" / f"run_{row['run_id']}" / "D.csv")
    write_key_value_csv(out / "config.csv", [
        ("experiment_name", experiment_name),
        ("rerun_of", str(source)),
        ("copied_from_rerun_of", copied + ["runs/run_<id>/D.csv"]),
        ("lb_code_version", LB_CODE_VERSION),
        ("lb_eps", LB_EPS),
        ("rerun_n_values", n_values),
        ("time_limit", time_limit),
        ("workers_lb_deferred", workers),
        ("lb_deferred", config.get("lb_deferred", [])),
        ("date", date),
        ("start_time", datetime.datetime.now().isoformat(timespec="seconds")),
    ] + [(f"sha256:src/{name}", sha256_file(PROJECT_ROOT / "src" / name))
         for name in ("lb_minimax.py", "instance.py", "run_benchmarks.py")]
      + [(f"sha256:{name} (copied)", sha256_file(out / name)) for name in copied if (out / name).exists()]
      + [
        ("python_version", platform.python_version()),
        ("platform", platform.platform()),
    ])
    lb_results_file = open(out / "results_lb.csv", "w", newline="")
    lb_results = csv.writer(lb_results_file)
    lb_results.writerow(RUN_COLUMNS + LB_STATS_COLUMNS)
    deferred = [row for row in rows if is_deferred(config, int(row["n"]), float(row["Gamma"]))]
    inline = [row for row in rows if not is_deferred(config, int(row["n"]), float(row["Gamma"]))]
    run_lb_jobs(out, inline, 1, time_limit, lb_results, lb_results_file)
    run_lb_jobs(out, deferred, workers, time_limit, lb_results, lb_results_file)
    lb_results_file.close()
    with open(out / "config.csv", "a", newline="") as f:
        csv.writer(f).writerow(["end_time", datetime.datetime.now().isoformat(timespec="seconds")])
    print(f"LB rerun done in {out}")


def main_rerun_lb_ids(out, workers, run_ids, reason):
    """Runs the LB runs run_ids again in the same folder (e.g. runs disturbed by a system sleep). The earlier rows
    stay in results_lb.csv; the new rows are appended after them (the last row of a run is its valid result), and
    config.csv records the run_ids and the reason."""
    out = Path(out)
    config = json.loads((out / "config.json").read_text())
    time_limit = config.get("time_limit")
    rows = {row["run_id"]: row for row in csv.DictReader(open(out / "results.csv"))}
    todo = [rows[run_id] for run_id in run_ids]
    with open(out / "config.csv", "a", newline="") as f:
        csv.writer(f).writerow(["rerun_lb_ids", f"{datetime.datetime.now().isoformat(timespec='seconds')} "
                                f"runs={','.join(run_ids)} workers={workers} reason: {reason}"])
    lb_results_file = open(out / "results_lb.csv", "a", newline="")
    lb_results = csv.writer(lb_results_file)
    run_lb_jobs(out, todo, workers, time_limit, lb_results, lb_results_file)
    lb_results_file.close()
    print(f"LB runs {','.join(run_ids)} done again in {out}")


if __name__ == "__main__":
    if sys.argv[1] == "--deferred-lb":
        main_deferred_lb(sys.argv[2], int(sys.argv[3]))
    elif sys.argv[1] == "--rerun-lb":
        main_rerun_lb(sys.argv[2], sys.argv[3], int(sys.argv[4]), [int(x) for x in sys.argv[5].split(",")])
    elif sys.argv[1] == "--rerun-lb-ids":
        main_rerun_lb_ids(sys.argv[2], int(sys.argv[3]), sys.argv[4].split(","), sys.argv[5])
    else:
        main(sys.argv[1])
