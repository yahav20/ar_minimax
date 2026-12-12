"""Random problem instances (task durations).

Implements the instance generation of the paper, Sec. 7.2 ("Small problem instances", p. 31):
    d0  ~ Unif([0.1, 2.0]^n)   nominal durations
    d_bar ~ Unif([0.1, 5.0]^n) maximal perturbations
Only d0 and d_bar are generated here. n and the seed are inputs; Gamma is a parameter of the
uncertainty set U and is passed to the algorithm, not to this module.
"""

import numpy as np


def generate_instance(n, seed):
    """Draw the nominal durations d0 and perturbations d_bar of n tasks (paper, Sec. 7.2).

    Returns two dicts keyed by task i = 1..n (paper indexing): d0[i] = d^0_i, d_bar[i] = \\bar d_i.
    """
    rng = np.random.default_rng(seed)

    # Draw order is fixed: first the whole vector d0, then the whole vector d_bar.
    d0_vector = rng.uniform(0.1, 2.0, size=n)
    d_bar_vector = rng.uniform(0.1, 5.0, size=n)

    d0 = {}
    d_bar = {}
    for i in range(1, n + 1):
        d0[i] = float(d0_vector[i - 1])
        d_bar[i] = float(d_bar_vector[i - 1])

    return d0, d_bar
