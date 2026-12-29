r"""Summary of a layered experiment (src/run_experiment.py): summary.csv, summary.tex and violations.csv.

Usage: python src/summarize_experiment.py <output_root>/<YYYY-MM-DD>_<experiment_name>
(it is also called by src/run_experiment.py after every layer). Partial experiments are allowed: every row
shows how many runs of each algorithm are done.

One row per (n, Gamma), in the order of plan.csv. If a run has more than one row in a results file
(--retry-errors), its last row is used.

Definitions (MILO is the optimal baseline):
  equal values:   |a - b| <= TOL (1e-5)
  GAP_UB    = (t0_UB   - t0_MILO) / t0_MILO * 100   runs where MILO is OPTIMAL
  GAP_LB    = (t0_MILO - t0_LB)   / t0_MILO * 100   runs where MILO and LB are OPTIMAL
  GAP_UB-LB = (t0_UB   - t0_LB)   / t0_UB   * 100   runs where LB is OPTIMAL
  The GAP mean and max are over the compared runs that are not equal ("--" if all are equal), as in the
  earlier summaries; "equal" gives the number of equal runs / compared runs.
  MILO gap: Gurobi mip_gap * 100 of the MILO runs with status TIME_LIMIT that have a solution.
  Runtimes (wall_time): UB whole tree; LB tree only; UB+LB per run (LB needs the UB run for D_i);
  MILO build + solve. Runs stopped at a limit enter the mean/max with their time at the stop.
Checks (violations.csv; count in column viol): t0_LB <= t0_UB; if MILO is OPTIMAL t0_LB <= t0_MILO <= t0_UB;
if MILO is TIME_LIMIT its best solution (a lower bound on (P)) <= t0_UB and t0_LB <= obj_bound (an upper bound);
a check is broken if it fails by more than TOL.
"""

import csv
import json
import statistics as st
import sys
from pathlib import Path

TOL = 1e-5


def read_last(path):
    """{run_id: last row} of a results file ({} if it does not exist)."""
    if not path.exists():
        return {}
    rows = {}
    for row in csv.DictReader(open(path)):
        rows[row["run_id"]] = row
    return rows


def status(row):
    return None if row is None else row.get("status", "OPTIMAL")


def value(row):
    return float(row["t_0"]) if row is not None and row["t_0"] not in ("", "PRUNED") else None


def gaps(pairs):
    """pairs: [(gap in %, equal?)] -> (mean, max over the not equal, number equal, number compared)."""
    not_equal = [g for g, eq in pairs if not eq]
    return (st.mean(not_equal) if not_equal else None, max(not_equal) if not_equal else None,
            sum(eq for _, eq in pairs), len(pairs))


def mean_max(xs):
    return (st.mean(xs), max(xs)) if xs else (None, None)


def cell_rows(out):
    plan = list(csv.DictReader(open(out / "plan.csv")))
    ub, lb, milo = (read_last(out / name) for name in ("results.csv", "results_lb.csv", "results_milo.csv"))
    cells, violations = [], []
    keys = []
    for run in plan:
        key = (run["layer"], int(run["n"]), float(run["Gamma"]))
        if key not in keys:
            keys.append(key)
    for (layer, n, Gamma) in keys:
        runs = [r for r in plan if (r["layer"], int(r["n"]), float(r["Gamma"])) == (layer, n, Gamma)]
        g_ub, g_lb, g_ulb, milo_gap = [], [], [], []
        t_ub, t_lb, t_ublb, t_milo = [], [], [], []
        v_ub, v_lb, v_milo = [], [], []
        viol = 0
        for run in runs:
            rid = run["run_id"]
            u, l, m = ub.get(rid), lb.get(rid), milo.get(rid)
            tu = value(u)
            tl = value(l) if status(l) == "OPTIMAL" else None
            tm = value(m) if status(m) == "OPTIMAL" else None
            if tu is not None:
                v_ub.append(tu)
                t_ub.append(float(u["wall_time"]))
            if l is not None:
                t_lb.append(float(l["wall_time"]))
                if u is not None:
                    t_ublb.append(float(u["wall_time"]) + float(l["wall_time"]))
            if tl is not None:
                v_lb.append(tl)
            if m is not None:
                t_milo.append(float(m["wall_time"]))
            if tm is not None:
                v_milo.append(tm)
            if status(m) == "TIME_LIMIT" and m["mip_gap"] != "":
                milo_gap.append(float(m["mip_gap"]) * 100)
            if tu is not None and tm is not None:
                g_ub.append(((tu - tm) / tm * 100, abs(tu - tm) <= TOL))
            if tm is not None and tl is not None:
                g_lb.append(((tm - tl) / tm * 100, abs(tm - tl) <= TOL))
            if tu is not None and tl is not None:
                g_ulb.append(((tu - tl) / tu * 100, abs(tu - tl) <= TOL))
            checks = []
            if tu is not None and tl is not None:
                checks.append(("t0_LB <= t0_UB", tl, tu))
            if tm is not None and tu is not None:
                checks.append(("t0_MILO <= t0_UB", tm, tu))
            if tm is not None and tl is not None:
                checks.append(("t0_LB <= t0_MILO", tl, tm))
            if status(m) == "TIME_LIMIT":
                incumbent = value(m)
                if incumbent is not None and tu is not None:
                    checks.append(("MILO best solution <= t0_UB", incumbent, tu))
                if tl is not None and m["obj_bound"] != "":
                    checks.append(("t0_LB <= MILO obj_bound", tl, float(m["obj_bound"])))
            for (check, a, b) in checks:
                if a > b + TOL:
                    viol += 1
                    violations.append({"run_id": rid, "n": n, "Gamma": Gamma, "seed": run["seed"], "check": check,
                                       "left": repr(a), "right": repr(b), "difference": repr(a - b)})

        def count(rows, name):
            return sum(status(rows.get(r["run_id"])) == name for r in runs)

        cell = {"layer": layer, "n": n, "Gamma_ratio": Gamma / n, "Gamma": Gamma, "runs": len(runs),
                "ub_done": sum(ub.get(r["run_id"]) is not None for r in runs),
                "lb_optimal": count(lb, "OPTIMAL"), "lb_time_limit": count(lb, "TIME_LIMIT"),
                "milo_optimal": count(milo, "OPTIMAL"), "milo_time_limit": count(milo, "TIME_LIMIT"),
                "milo_killed": count(milo, "KILLED"), "milo_error": count(milo, "ERROR"),
                "t0_ub_mean": mean_max(v_ub)[0], "t0_lb_mean": mean_max(v_lb)[0], "t0_milo_mean": mean_max(v_milo)[0]}
        for name, pairs in (("gap_ub", g_ub), ("gap_lb", g_lb), ("gap_ub_lb", g_ulb)):
            cell[f"{name}_mean"], cell[f"{name}_max"], cell[f"{name}_equal"], cell[f"{name}_compared"] = gaps(pairs)
        cell["milo_gap_time_limit_mean"], cell["milo_gap_time_limit_max"] = mean_max(milo_gap)
        cell["violations"] = viol
        for name, xs in (("ub", t_ub), ("lb", t_lb), ("ub_plus_lb", t_ublb), ("milo", t_milo)):
            cell[f"time_{name}_mean"], cell[f"time_{name}_max"] = mean_max(xs)
        cells.append(cell)
    return cells, violations


# ---------------------------------------------------------------------------
# LaTeX
# ---------------------------------------------------------------------------

def f(x, digits=2):
    return "--" if x is None else f"{x:.{digits}f}"


def time_fmt(x):
    if x is None:
        return "--"
    if x >= 100:
        return f"{x:.0f}"
    if x >= 10:
        return f"{x:.1f}"
    return f"{x:.2f}"


def config_value(out, key):
    """The last value of a key in config.csv (the latest start/resume)."""
    found = None
    for row in csv.reader(open(out / "config.csv")):
        if row and row[0] == key:
            found = row[1]
    return found


def tex_escape(text):
    return text.replace("_", r"\_").replace("&", r"\&").replace("%", r"\%")


def write_tex(out, cells):
    config = json.loads((out / "config.json").read_text())
    rows, previous_layer = [], None
    for c in cells:
        if previous_layer is not None and c["layer"] != previous_layer:
            rows.append(r"\midrule")
        previous_layer = c["layer"]
        rows.append(" & ".join([
            str(c["n"]), f"{c['Gamma_ratio']:.2f}", f"{c['Gamma']:g}",
            f"{c['ub_done']}/{c['runs']}",
            f"{c['lb_optimal']}/{c['lb_time_limit']}",
            f"{c['milo_optimal']}/{c['milo_time_limit']}/{c['milo_killed']}/{c['milo_error']}",
            f(c["gap_ub_mean"]), f(c["gap_ub_max"]), f"{c['gap_ub_equal']}/{c['gap_ub_compared']}",
            f(c["gap_lb_mean"]), f(c["gap_lb_max"]), f"{c['gap_lb_equal']}/{c['gap_lb_compared']}",
            f(c["gap_ub_lb_mean"]), f(c["gap_ub_lb_max"]), f"{c['gap_ub_lb_equal']}/{c['gap_ub_lb_compared']}",
            f(c["milo_gap_time_limit_mean"]), f(c["milo_gap_time_limit_max"]),
            str(c["violations"]),
            time_fmt(c["time_ub_mean"]), time_fmt(c["time_ub_max"]),
            time_fmt(c["time_lb_mean"]), time_fmt(c["time_lb_max"]),
            time_fmt(c["time_ub_plus_lb_mean"]), time_fmt(c["time_ub_plus_lb_max"]),
            time_fmt(c["time_milo_mean"]), time_fmt(c["time_milo_max"]),
        ]) + r" \\")
    machine = tex_escape(f"{config_value(out, 'start_cpu')}, {config_value(out, 'start_ram_gb')} GB RAM")
    commit = config_value(out, "start_git_commit")[:10]
    seeds = config["seeds"]
    tex = r"""\documentclass[10pt]{article}
\usepackage[landscape,a4paper,margin=1.2cm]{geometry}
\usepackage{booktabs}
\usepackage{graphicx}
\pagestyle{empty}
\begin{document}
\begin{center}
{\large\bfseries UB vs.\ LB vs.\ MILO (P): two machines, %(k)d instances per row (seeds %(s0)d--%(s1)d)}\\[2pt]
{\small Instances: $d^0 \sim U[0.1,2]^n$, $\bar d \sim U[0.1,5]^n$ (paper Sec.~7.2); $\Gamma = (\Gamma/n)\cdot n$.
One run at a time; Gurobi Threads = %(threads)s. Time limit %(tl)s\,s per LB run and per MILO solve; MILO stopped after
%(kill)s\,s in total. Machine: %(machine)s. Code: git %(commit)s.}
\end{center}
\resizebox{\textwidth}{!}{%%
\begin{tabular}{rrr ccc rrr rrr rrr rr c rr rr rr rr}
\toprule
 & & & \multicolumn{3}{c}{runs done} & \multicolumn{3}{c}{GAP UB vs MILO (\%%)} & \multicolumn{3}{c}{GAP LB vs MILO (\%%)} & \multicolumn{3}{c}{GAP LB vs UB (\%%)} & \multicolumn{2}{c}{MILO gap TL (\%%)} & & \multicolumn{2}{c}{UB time (s)} & \multicolumn{2}{c}{LB time (s)} & \multicolumn{2}{c}{UB+LB time (s)} & \multicolumn{2}{c}{MILO time (s)} \\
\cmidrule(lr){4-6}\cmidrule(lr){7-9}\cmidrule(lr){10-12}\cmidrule(lr){13-15}\cmidrule(lr){16-17}\cmidrule(lr){19-20}\cmidrule(lr){21-22}\cmidrule(lr){23-24}\cmidrule(lr){25-26}
$n$ & $\Gamma/n$ & $\Gamma$ & UB & LB & MILO & mean & max & equal & mean & max & equal & mean & max & equal & mean & max & viol. & mean & max & mean & max & mean & max & mean & max \\
\midrule
%(rows)s
\bottomrule
\end{tabular}}

\vspace{6pt}
{\footnotesize
\textbf{Columns.} Runs done: UB = done/planned; LB = OPTIMAL/TIME\_LIMIT; MILO = OPTIMAL/TIME\_LIMIT/KILLED/ERROR
(KILLED: still running after %(kill)s\,s, e.g.\ while building the model; ERROR: out of memory).
Two values are \emph{equal} if they differ by at most $10^{-5}$; ``equal'' = equal runs / compared runs.
GAP UB vs MILO $=(t_0^{UB}-t_0^{MILO})/t_0^{MILO}\cdot 100$; GAP LB vs MILO $=(t_0^{MILO}-t_0^{LB})/t_0^{MILO}\cdot 100$;
GAP LB vs UB $=(t_0^{UB}-t_0^{LB})/t_0^{UB}\cdot 100$. GAPs use only runs where both algorithms finished (OPTIMAL); their
\emph{mean} and \emph{max} are over the compared runs that are not equal (``--'' if all are equal).
MILO gap TL: Gurobi MIP gap of the MILO runs stopped at the time limit with a solution.
\emph{viol.}: broken checks $t_0^{LB}\le t_0^{MILO}\le t_0^{UB}$ (for MILO at the time limit: its best solution $\le t_0^{UB}$
and $t_0^{LB}\le$ its bound), tolerance $10^{-5}$; listed in violations.csv.
UB time: whole tree with LPs. LB time: LB tree only; UB+LB: both per run (LB takes the sets $D_i$ from the UB run).
MILO time: build + solve. Runs stopped at a limit enter the mean/max with their time at the stop.}
\end{document}
""" % {"k": len(seeds), "s0": min(seeds), "s1": max(seeds), "threads": config["gurobi_threads"],
       "tl": config["time_limit"], "kill": config["milo_kill_after"], "machine": machine, "commit": commit,
       "rows": "\n".join(rows)}
    (out / "summary.tex").write_text(tex)


def summarize(out):
    out = Path(out)
    cells, violations = cell_rows(out)
    with open(out / "summary.csv", "w", newline="") as fcsv:
        writer = csv.DictWriter(fcsv, fieldnames=list(cells[0].keys()))
        writer.writeheader()
        for c in cells:
            writer.writerow({k: ("" if v is None else repr(v) if isinstance(v, float) else v) for k, v in c.items()})
    with open(out / "violations.csv", "w", newline="") as fcsv:
        writer = csv.DictWriter(fcsv, fieldnames=["run_id", "n", "Gamma", "seed", "check", "left", "right",
                                                  "difference"])
        writer.writeheader()
        writer.writerows(violations)
    write_tex(out, cells)


if __name__ == "__main__":
    summarize(sys.argv[1])
