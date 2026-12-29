"""Runner of a layered experiment: UB, LB and MILO (P), one run at a time, layer by layer.

Usage:
    python src/run_experiment.py <experiment>.json <output_root>
        starts a new experiment in <output_root>/<YYYY-MM-DD>_<experiment_name>/ (error if it exists)
    python src/run_experiment.py --resume <output_root>/<YYYY-MM-DD>_<experiment_name>
        continues an interrupted experiment: the runs that already have a row are kept, an interrupted run
        starts again from scratch
    python src/run_experiment.py --retry-errors <output_root>/<YYYY-MM-DD>_<experiment_name>
        runs again the MILO runs whose last row has status ERROR (the earlier rows are kept; the last row of a
        run is its result)

Order: the layers in the order of the config; inside a layer all UB runs, then all LB runs, then all MILO runs;
inside each, by n, then Gamma, then seed. After every layer the summary (src/summarize_experiment.py) is written,
so complete tables exist for every finished layer.

Isolation: one run at a time. Every LB run and every MILO run runs in its own process. Gurobi uses
gurobi_threads threads (UB leaf LPs and MILO).

The config (JSON) defines:
    experiment_name      name of the experiment (used in the output folder name)
    seeds                list of instance seeds (src/instance.py); the same instance (n, seed) is used for all Gamma
    time_limit           seconds: LB process stopped (status TIME_LIMIT); MILO: Gurobi TimeLimit of the solve
                         (status TIME_LIMIT, the best solution and obj_bound are kept)
    milo_kill_after      seconds: a MILO process still running after this time (e.g. while building the model)
                         is stopped (status KILLED, no values)
    gurobi_threads       Gurobi parameter Threads (UB and MILO)
    milo_nodefile_start  Gurobi parameter NodefileStart of the MILO (GB; branch-and-bound nodes go to disk above it)
    layers               list of {"name": ..., "cells": [{"n": ..., "gamma_values": [...], "log_level": ...}]}
                         log_level "full" (every node and leaf of UB and MILO) or "summary" (t_0 and counters)

A MILO run that runs out of memory (MemoryError, or Gurobi error OUT_OF_MEMORY) gets status ERROR with the
message in the column error; the experiment continues with the next run.

Output folder:
    config.json, config.csv   the config and the full configuration (versions, hashes, hardware, git commit);
                              every start and resume adds rows
    plan.csv                  every run of the experiment: run_id, layer, n, Gamma, seed, log_level, instance_hash
    instances.csv             the task durations of every instance (n, seed)
    results.csv, results_lb.csv, results_milo.csv   one row per finished run (same run_id in all files)
    runs/run_<run_id>/        D.csv (sets D_i of LB), lb_root.csv; with log_level "full" also the UB files
                              nodes.csv, leaves.csv and the MILO files milo_nodes.csv, milo_leaves.csv
    run_log.txt               the progress lines printed during the run
    summary.csv, summary.tex, violations.csv   written by src/summarize_experiment.py
"""

import csv
import ctypes
import datetime
import json
import multiprocessing
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import gurobipy as gp
from gurobipy import GRB

from instance import generate_instance
from ub_minimax import CODE_VERSION, solve_ub
from milo import CODE_VERSION as MILO_CODE_VERSION, MILO_PARAMS, solve_milo
from lb_minimax import CODE_VERSION as LB_CODE_VERSION, EPS as LB_EPS, values_from_vectors
from utils import GUROBI_PARAMS, make_env
from run_benchmarks import (STATS_COLUMNS, MILO_STATS_COLUMNS, LB_STATS_COLUMNS, RUN_COLUMNS,
                            FullLog, SummaryLog, MiloFullLog, MiloSummaryLog, CollectingLog,
                            fmt_value, instance_hash, sha256_file, write_D, read_D, run_lb_blocking, lb_row)
from summarize_experiment import summarize

PROJECT_ROOT = Path(__file__).resolve().parent.parent

SOURCE_FILES = ("ub_minimax.py", "milo.py", "lb_minimax.py", "instance.py", "utils.py", "run_benchmarks.py",
                "run_experiment.py", "summarize_experiment.py")

PLAN_COLUMNS = ["run_id", "layer", "n", "Gamma_ratio", "Gamma", "seed", "log_level", "instance_hash"]
MILO_COLUMNS = RUN_COLUMNS + MILO_STATS_COLUMNS + ["error"]


# ---------------------------------------------------------------------------
# Progress lines: printed and appended to run_log.txt
# ---------------------------------------------------------------------------

class Progress:
    def __init__(self, out):
        self.path = out / "run_log.txt"

    def __call__(self, text):
        line = f"{datetime.datetime.now().isoformat(timespec='seconds')} {text}"
        print(line, flush=True)
        with open(self.path, "a") as f:
            f.write(line + "\n")


# ---------------------------------------------------------------------------
# Configuration record (config.csv)
# ---------------------------------------------------------------------------

def cpu_name():
    """Processor name from the Windows registry (the runs are on Windows)."""
    import winreg
    key = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
    return winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()


def ram_gb():
    """Installed RAM in GB (Windows GlobalMemoryStatusEx)."""
    class MEMORYSTATUSEX(ctypes.Structure):
        _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
    status = MEMORYSTATUSEX()
    status.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status))
    return round(status.ullTotalPhys / 2**30, 1)


def git(*args):
    return subprocess.run(["git", "-C", str(PROJECT_ROOT), *args], capture_output=True, text=True,
                          check=True).stdout.strip()


def record_start(out, kind):
    """Rows added to config.csv at every start, resume and retry: time, code hashes, git commit, machine."""
    rows = [
        (f"{kind}_time", datetime.datetime.now().isoformat(timespec="seconds")),
        (f"{kind}_git_commit", git("rev-parse", "HEAD")),
        (f"{kind}_git_uncommitted_changes", git("status", "--porcelain", "--untracked-files=no") != ""),
    ] + [(f"{kind}_sha256:src/{name}", sha256_file(PROJECT_ROOT / "src" / name)) for name in SOURCE_FILES] + [
        (f"{kind}_cpu", cpu_name()),
        (f"{kind}_logical_processors", multiprocessing.cpu_count()),
        (f"{kind}_ram_gb", ram_gb()),
        (f"{kind}_platform", platform.platform()),
    ]
    with open(out / "config.csv", "a", newline="") as f:
        writer = csv.writer(f)
        for key, value in rows:
            writer.writerow([key, value])


def write_config_csv(out, config):
    with open(out / "config.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["key", "value"])
        for key, value in [
            ("experiment_name", config["experiment_name"]),
            ("seeds", config["seeds"]),
            ("layers", json.dumps(config["layers"])),
            ("time_limit", config["time_limit"]),
            ("milo_kill_after", config["milo_kill_after"]),
            ("gurobi_threads", config["gurobi_threads"]),
            ("milo_nodefile_start", config["milo_nodefile_start"]),
            ("parallel_runs", 1),
            ("code_version", CODE_VERSION),
            ("milo_code_version", MILO_CODE_VERSION),
            ("lb_code_version", LB_CODE_VERSION),
            ("lb_eps", LB_EPS),
            ("instance_generator", "paper Sec. 7.2: d0 ~ Unif([0.1,2.0]^n), d_bar ~ Unif([0.1,5.0]^n), numpy default_rng(seed)"),
            ("python_version", platform.python_version()),
            ("numpy_version", np.__version__),
            ("gurobi_version", ".".join(str(x) for x in gp.gurobi.version())),
            ("gurobi_params", GUROBI_PARAMS),
            ("milo_gurobi_params", MILO_PARAMS),
            ("milo_big_M", "M = sum_i (d0_i + d_bar_i) per instance in (5), (6) (A3); M3 = 2M in (3) (I1, deviation from the paper)"),
            ("lb_D_source", "D_i from the optimal leaves of the UB run of the same (n, Gamma, seed); LB wall_time = tree only"),
        ]:
            writer.writerow([key, value])


# ---------------------------------------------------------------------------
# Plan: every run of the experiment, in the order of the layers
# ---------------------------------------------------------------------------

def make_plan(config):
    plan = []
    for layer in config["layers"]:
        for cell in layer["cells"]:
            n = cell["n"]
            for Gamma in cell["gamma_values"]:
                for seed in config["seeds"]:
                    d0, d_bar = generate_instance(n, seed)
                    plan.append({"run_id": str(len(plan)), "layer": layer["name"], "n": str(n),
                                 "Gamma_ratio": repr(Gamma / n), "Gamma": repr(float(Gamma)), "seed": str(seed),
                                 "log_level": cell["log_level"], "instance_hash": instance_hash(n, seed, d0, d_bar)})
    return plan


def write_instances(out, config):
    with open(out / "instances.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["n", "seed", "task", "d0", "d_bar", "instance_hash"])
        for layer in config["layers"]:
            for cell in layer["cells"]:
                n = cell["n"]
                for seed in config["seeds"]:
                    d0, d_bar = generate_instance(n, seed)
                    h = instance_hash(n, seed, d0, d_bar)
                    for i in range(1, n + 1):
                        writer.writerow([n, seed, i, repr(d0[i]), repr(d_bar[i]), h])


def read_rows(path):
    if not path.exists():
        return []
    return list(csv.DictReader(open(path)))


def open_results(path, columns):
    """Appends to a results file; the header is written if the file is new."""
    new = not path.exists()
    f = open(path, "a", newline="")
    writer = csv.writer(f)
    if new:
        writer.writerow(columns)
        f.flush()
    return f, writer


def instance_of(run):
    """(d0, d_bar) of a run, checked against the hash in plan.csv."""
    n, seed = int(run["n"]), int(run["seed"])
    d0, d_bar = generate_instance(n, seed)
    if instance_hash(n, seed, d0, d_bar) != run["instance_hash"]:
        raise RuntimeError(f"instance hash mismatch for run {run['run_id']}")
    return d0, d_bar


# ---------------------------------------------------------------------------
# UB (in this process); writes runs/run_<id>/D.csv for LB
# ---------------------------------------------------------------------------

def run_ub(env, out, run):
    n, Gamma = int(run["n"]), float(run["Gamma"])
    d0, d_bar = instance_of(run)
    folder = out / "runs" / f"run_{run['run_id']}"
    if folder.exists():  # files of an interrupted UB run (UB is the first algorithm of every run)
        shutil.rmtree(folder)
    if run["log_level"] == "full":
        log = FullLog(folder, n)
    else:
        folder.mkdir(parents=True)
        log = SummaryLog()
    collecting = CollectingLog(log)
    t0, stats = solve_ub(env, d0, d_bar, Gamma, collecting)
    if run["log_level"] == "full":
        log.close()
    write_D(folder / "D.csv", values_from_vectors(d0, collecting.d_vectors))
    row = [run["run_id"], n, run["Gamma_ratio"], run["Gamma"], run["seed"], run["instance_hash"], fmt_value(t0)]
    return row + [stats[c] for c in STATS_COLUMNS], f"t_0={fmt_value(t0)} wall_time={stats['wall_time']:.1f}s"


# ---------------------------------------------------------------------------
# LB (own process, stopped at time_limit; functions of src/run_benchmarks.py)
# ---------------------------------------------------------------------------

def run_lb(config, out, run):
    n, Gamma = int(run["n"]), float(run["Gamma"])
    d0, d_bar = instance_of(run)
    folder = out / "runs" / f"run_{run['run_id']}"
    D = read_D(folder / "D.csv")
    t0, stats = run_lb_blocking(d0, d_bar, Gamma, D, folder, config["time_limit"])
    row = lb_row(run["run_id"], n, run["Gamma_ratio"], Gamma, int(run["seed"]), run["instance_hash"], t0, stats)
    return row, (f"status={stats['status']} t_0={'' if t0 is None else fmt_value(t0)} "
                 f"wall_time={stats['wall_time']:.1f}s")


# ---------------------------------------------------------------------------
# MILO (own process; Gurobi TimeLimit on the solve; stopped after milo_kill_after)
# ---------------------------------------------------------------------------

def milo_process(d0, d_bar, Gamma, log_level, folder, time_limit, threads, nodefile_start, queue):
    """Runs (P) in a child process and puts ("done", t_0, stats) or ("error", None, message) on the queue."""
    try:
        env = make_env()
        env.setParam("Threads", threads)
        env.setParam("NodefileStart", nodefile_start)
        log = MiloFullLog(folder, len(d0)) if log_level == "full" else MiloSummaryLog()
        t0, stats = solve_milo(env, d0, d_bar, Gamma, log, time_limit)
        if log_level == "full":
            log.close()
        queue.put(("done", t0, stats))
    except MemoryError as e:  # agreed: out of memory -> status ERROR, the experiment continues
        queue.put(("error", None, f"MemoryError: {e}"))
    except gp.GurobiError as e:
        if e.errno != GRB.Error.OUT_OF_MEMORY:
            raise
        queue.put(("error", None, f"GurobiError {e.errno}: {e}"))


def run_milo(config, out, run):
    n, Gamma = int(run["n"]), float(run["Gamma"])
    d0, d_bar = instance_of(run)
    folder = out / "runs" / f"run_{run['run_id']}"
    queue = multiprocessing.Queue()
    process = multiprocessing.Process(target=milo_process, args=(
        d0, d_bar, Gamma, run["log_level"], folder, config["time_limit"], config["gurobi_threads"],
        config["milo_nodefile_start"], queue))
    started = time.perf_counter()
    process.start()
    killed = False
    while queue.empty() and process.is_alive():
        if time.perf_counter() - started > config["milo_kill_after"]:
            process.terminate()
            killed = True
            break
        time.sleep(0.2)
    if killed:
        process.join()
        t0, stats, error = None, {c: None for c in MILO_STATS_COLUMNS}, ""
        stats["status"] = "KILLED"
        stats["wall_time"] = time.perf_counter() - started
    else:
        # If the process ended without a result (any other failure), queue.get raises queue.Empty after 30 s
        # and the experiment stops (the traceback of the child is printed).
        kind, t0, payload = queue.get(timeout=30)
        process.join()
        if kind == "done":
            stats, error = payload, ""
        else:
            stats, error = {c: None for c in MILO_STATS_COLUMNS}, payload
            stats["status"] = "ERROR"
            stats["wall_time"] = time.perf_counter() - started
    row = ([run["run_id"], n, run["Gamma_ratio"], run["Gamma"], run["seed"], run["instance_hash"],
            "" if t0 is None else repr(t0)]
           + ["" if stats[c] is None else stats[c] for c in MILO_STATS_COLUMNS] + [error])
    return row, f"status={stats['status']} t_0={t0!r} wall_time={stats['wall_time']:.1f}s"


# ---------------------------------------------------------------------------
# The experiment
# ---------------------------------------------------------------------------

PHASES = [("ub", "results.csv", RUN_COLUMNS + STATS_COLUMNS),
          ("lb", "results_lb.csv", RUN_COLUMNS + LB_STATS_COLUMNS),
          ("milo", "results_milo.csv", MILO_COLUMNS)]


def run_all(out, todo_of):
    """Runs the layers in order; inside a layer UB, LB, MILO. todo_of(algorithm, path, runs) gives the runs
    still to do of one phase."""
    config = json.loads((out / "config.json").read_text())
    plan = read_rows(out / "plan.csv")
    progress = Progress(out)
    env = make_env()
    env.setParam("Threads", config["gurobi_threads"])
    for layer in config["layers"]:
        runs = [run for run in plan if run["layer"] == layer["name"]]
        for algorithm, name, columns in PHASES:
            todo = todo_of(algorithm, out / name, runs)
            progress(f"layer {layer['name']} {algorithm}: {len(todo)} runs to do")
            f, writer = open_results(out / name, columns)
            for run in todo:
                if algorithm == "ub":
                    row, text = run_ub(env, out, run)
                elif algorithm == "lb":
                    row, text = run_lb(config, out, run)
                else:
                    row, text = run_milo(config, out, run)
                writer.writerow(row)
                f.flush()
                progress(f"run {run['run_id']} {algorithm}: layer={layer['name']} n={run['n']} "
                         f"Gamma={float(run['Gamma']):g} seed={run['seed']} {text}")
            f.close()
        summarize(out)
        progress(f"layer {layer['name']} done; summary written")
    progress(f"experiment done: {out}")


def not_done(algorithm, path, runs):
    """Runs of a phase without a row in its results file."""
    done = {row["run_id"] for row in read_rows(path)}
    return [run for run in runs if run["run_id"] not in done]


def milo_errors(algorithm, path, runs):
    """MILO runs whose last row has status ERROR; nothing for UB and LB."""
    if algorithm != "milo":
        return []
    last = {row["run_id"]: row for row in read_rows(path)}
    return [run for run in runs if run["run_id"] in last and last[run["run_id"]]["status"] == "ERROR"]


def main_start(config_path, output_root):
    config_path = Path(config_path)
    config = json.loads(config_path.read_text())
    date = datetime.date.today().isoformat()
    out = Path(output_root) / f"{date}_{config['experiment_name']}"
    out.mkdir(parents=True, exist_ok=False)  # never overwrite earlier results
    shutil.copy(config_path, out / "config.json")
    write_config_csv(out, config)
    record_start(out, "start")
    plan = make_plan(config)
    with open(out / "plan.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=PLAN_COLUMNS)
        writer.writeheader()
        writer.writerows(plan)
    write_instances(out, config)
    run_all(out, not_done)


def main_resume(out):
    out = Path(out)
    record_start(out, "resume")
    run_all(out, not_done)


def main_retry_errors(out):
    out = Path(out)
    record_start(out, "retry_errors")
    run_all(out, milo_errors)


if __name__ == "__main__":
    if sys.argv[1] == "--resume":
        main_resume(sys.argv[2])
    elif sys.argv[1] == "--retry-errors":
        main_retry_errors(sys.argv[2])
    else:
        main_start(sys.argv[1], sys.argv[2])
