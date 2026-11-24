"""Starved case: P and θ from the analytical solution, FD, and the PINN with 3 seeds.

The PINN results are read from results/starved_pinn_seeds.npz (made by
experiments/run_starved_pinn_seeds.py, because training takes minutes).
The analytical and FD solutions are computed here, at every run.

Run: uv run python figures/starved_pinn_vs_fd.py
"""

import matplotlib.pyplot as plt
import numpy as np

from analytical_solution import solution_1d as analytical
from fd import reynolds_1d_starved as fd
from pinn.plotting import plot_starved_comparison
from pinn.reynolds_1d_starved import SAVED_RESULTS
from pri.load import load

saved = np.load(SAVED_RESULTS)
H_oil = float(saved["H_oil"])
seeds = [int(seed) for seed in saved["seeds"]]

X, u, _ = fd.solve(len(saved["X"]), H_oil)
assert np.allclose(X, saved["X"]), "PINN results were saved on another grid: re-run the experiment"
P_fd, theta_fd = fd.pressure_and_void_fraction(u)
exact = analytical.solve(H_oil, X)
pinn_results = list(zip(saved["P"], saved["theta"]))

W_errors = ", ".join(f"{100 * abs(load(X, P) / exact.W - 1):.0f} %" for P, _ in pinn_results)
plot_starved_comparison(
    X, exact.P, exact.theta, P_fd, theta_fd, pinn_results, seeds,
    title=(f"Starved case, H_oil = {H_oil}\n"
           f"Error on W: FD {100 * abs(load(X, P_fd) / exact.W - 1):.1f} %, "
           f"PINN (seeds {seeds}) {W_errors}"),
)
plt.show()
