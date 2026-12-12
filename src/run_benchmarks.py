"""Benchmark runner for the upper-bound minimax tree (src/ub_minimax.py) and the MILO (P) (src/milo.py).

Usage:
    python src/run_benchmarks.py configs/<experiment>.json

The config (JSON) defines:
    experiment_name  name of the experiment (used in the results folder name)
    algorithms       list with "ub" and/or "milo": the algorithms run on every (n, Gamma, seed)
    n_values         list of numbers of tasks n
    gamma_ratios     list of Gamma / n values (Gamma = ratio * n, as in the paper, Sec. 7.3)
    seeds            list of instance seeds (src/instance.py); the same instance (n, seed) is used for all Gamma
    log_level        "full" (every node and leaf) or "summary" (t_0 and counters only)
    results_root     folder under which results/<date>_<experiment_name>/ is created (normally "results")

Output folder results_root/<YYYY-MM-DD>_<experiment_name>/ (stops with an error if it already exists):
    config.json      copy of the config file
    config.csv       full configuration and versions (key, value)
    instances.csv    the task durations of every instance (n, seed)
    results.csv      "ub": one row per run (n, Gamma, seed): t_0 and the counters
    results_milo.csv "milo": one row per run (same run_id as in results.csv): t_0 and the counters
    runs/run_<run_id>/nodes.csv, leaves.csv             "ub", only with log_level = "full"
    runs/run_<run_id>/milo_nodes.csv, milo_leaves.csv   "milo", only with log_level = "full"
"""

import csv
import datetime
import hashlib
import json
import platform
import shutil
import sys
from pathlib import Path

import numpy as np
import gurobipy as gp
from gurobipy import GRB

from instance import generate_instance
from ub_minimax import CODE_VERSION, PRUNED, solve_ub
from milo import CODE_VERSION as MILO_CODE_VERSION, MILO_PARAMS, solve_milo
from utils import GUROBI_PARAMS, make_env

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PSEUDOCODE_FILES = [PROJECT_ROOT / "docs" / "pseudocode.tex",
                    PROJECT_ROOT / "docs" / "pseudocode_update_notes.md"]

STATUS_NAMES = {GRB.OPTIMAL: "OPTIMAL", GRB.INFEASIBLE: "INFEASIBLE"}

STATS_COLUMNS = ["leaves", "leaves_optimal", "leaves_infeasible",
                 "scheduler_nodes", "adversary_nodes", "scheduler_nodes_pruned", "adversary_nodes_pruned",
                 "wall_time", "lp_time", "simplex_iterations"]

MILO_STATS_COLUMNS = ["M", "leaves", "leaves_z1", "scheduler_nodes", "adversary_nodes",
                      "nonanticipativity_pairs", "num_vars", "num_bin_vars", "num_constrs",
                      "mip_gap", "obj_bound", "node_count", "simplex_iterations",
                      "build_time", "solve_time", "wall_time"]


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


def main(config_path):
    config_path = Path(config_path)
    config = json.loads(config_path.read_text())
    if config["log_level"] not in ("full", "summary"):
        raise ValueError(f"log_level must be 'full' or 'summary', got {config['log_level']!r}")
    for algorithm in config["algorithms"]:
        if algorithm not in ("ub", "milo"):
            raise ValueError(f"algorithms may contain 'ub' and 'milo', got {algorithm!r}")

    date = datetime.date.today().isoformat()
    out = Path(config["results_root"]) / f"{date}_{config['experiment_name']}"
    out.mkdir(parents=True, exist_ok=False)  # never overwrite earlier results
    shutil.copy(config_path, out / "config.json")

    write_key_value_csv(out / "config.csv", [
        ("experiment_name", config["experiment_name"]),
        ("algorithms", config["algorithms"]),
        ("n_values", config["n_values"]),
        ("gamma_ratios", config["gamma_ratios"]),
        ("seeds", config["seeds"]),
        ("log_level", config["log_level"]),
        ("date", date),
        ("start_time", datetime.datetime.now().isoformat(timespec="seconds")),
        ("code_version", CODE_VERSION),
        ("milo_code_version", MILO_CODE_VERSION),
    ] + [(f"sha256:{p.relative_to(PROJECT_ROOT).as_posix()}", sha256_file(p)) for p in PSEUDOCODE_FILES]
      + [(f"sha256:src/{name}", sha256_file(PROJECT_ROOT / "src" / name))
         for name in ("ub_minimax.py", "milo.py", "instance.py", "utils.py", "run_benchmarks.py")]
      + [
        ("instance_generator", "paper Sec. 7.2: d0 ~ Unif([0.1,2.0]^n), d_bar ~ Unif([0.1,5.0]^n), numpy default_rng(seed)"),
        ("python_version", platform.python_version()),
        ("numpy_version", np.__version__),
        ("gurobi_version", ".".join(str(x) for x in gp.gurobi.version())),
        ("gurobi_params", GUROBI_PARAMS),
        ("milo_gurobi_params", MILO_PARAMS),
        ("milo_big_M", "M = sum_i (d0_i + d_bar_i) per instance (docs/milo_assumptions.md, A3)"),
        ("platform", platform.platform()),
    ])

    env = make_env()

    instances_file = open(out / "instances.csv", "w", newline="")
    instances = csv.writer(instances_file)
    instances.writerow(["n", "seed", "task", "d0", "d_bar", "instance_hash"])

    run_columns = ["run_id", "n", "Gamma_ratio", "Gamma", "seed", "instance_hash", "t_0"]
    if "ub" in config["algorithms"]:
        results_file = open(out / "results.csv", "w", newline="")
        results = csv.writer(results_file)
        results.writerow(run_columns + STATS_COLUMNS)
    if "milo" in config["algorithms"]:
        milo_results_file = open(out / "results_milo.csv", "w", newline="")
        milo_results = csv.writer(milo_results_file)
        milo_results.writerow(run_columns + MILO_STATS_COLUMNS)

    run_id = 0
    for n in config["n_values"]:
        for seed in config["seeds"]:
            d0, d_bar = generate_instance(n, seed)
            h = instance_hash(n, seed, d0, d_bar)
            for i in range(1, n + 1):
                instances.writerow([n, seed, i, repr(d0[i]), repr(d_bar[i]), h])
            instances_file.flush()

            for ratio in config["gamma_ratios"]:
                Gamma = ratio * n
                run_folder = out / "runs" / f"run_{run_id}"
                if "ub" in config["algorithms"]:
                    if config["log_level"] == "full":
                        log = FullLog(run_folder, n)
                    else:
                        log = SummaryLog()
                    t0, stats = solve_ub(env, d0, d_bar, Gamma, log)
                    if config["log_level"] == "full":
                        log.close()
                    results.writerow([run_id, n, ratio, repr(Gamma), seed, h, fmt_value(t0)]
                                     + [stats[c] for c in STATS_COLUMNS])
                    results_file.flush()
                    print(f"run {run_id} ub: n={n} Gamma={Gamma:g} seed={seed} t_0={fmt_value(t0)} "
                          f"leaves={stats['leaves']} wall_time={stats['wall_time']:.1f}s", flush=True)
                if "milo" in config["algorithms"]:
                    if config["log_level"] == "full":
                        log = MiloFullLog(run_folder, n)
                    else:
                        log = MiloSummaryLog()
                    t0, stats = solve_milo(env, d0, d_bar, Gamma, log)
                    if config["log_level"] == "full":
                        log.close()
                    milo_results.writerow([run_id, n, ratio, repr(Gamma), seed, h, repr(t0)]
                                          + [stats[c] for c in MILO_STATS_COLUMNS])
                    milo_results_file.flush()
                    print(f"run {run_id} milo: n={n} Gamma={Gamma:g} seed={seed} t_0={t0!r} "
                          f"leaves={stats['leaves']} wall_time={stats['wall_time']:.1f}s", flush=True)
                run_id += 1

    instances_file.close()
    if "ub" in config["algorithms"]:
        results_file.close()
    if "milo" in config["algorithms"]:
        milo_results_file.close()
    print(f"results in {out}")


if __name__ == "__main__":
    main(sys.argv[1])
