"""Shared utilities for all algorithms of the project."""

import os
from pathlib import Path

import gurobipy as gp


# ---------------------------------------------------------------------------
# Gurobi environment (Decisions log, 2026-12-12): one Env per run, academic license config/gurobi.lic.
#   OutputFlag = 0      no solver output
#   DualReductions = 0  an infeasible LP is reported as INFEASIBLE (not INF_OR_UNBD)
# All other parameters keep Gurobi's defaults.
# ---------------------------------------------------------------------------

LICENSE_FILE = Path(__file__).resolve().parent.parent / "config" / "gurobi.lic"

# The parameters set on the Env; recorded in the benchmark configuration.
GUROBI_PARAMS = {"OutputFlag": 0, "DualReductions": 0}


def make_env():
    """Create and start one Gurobi environment, to be used for the whole run."""
    os.environ["GRB_LICENSE_FILE"] = str(LICENSE_FILE)
    env = gp.Env(empty=True)
    for name, value in GUROBI_PARAMS.items():
        env.setParam(name, value)
    env.start()
    return env
