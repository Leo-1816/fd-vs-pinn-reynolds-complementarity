"""Starved case, PINN with two learning rates: error against the analytical
solution vs epoch, for 3 seeds.

The error histories are read from results/starved_pinn_multiple_lr_seeds.npz (made by
experiments/run_starved_pinn_multiple_lr_seeds.py, because training takes minutes).

Run: uv run python figures/starved_pinn_multiple_lr_error_vs_epochs.py
"""

import matplotlib.pyplot as plt
import numpy as np

from pinn.plotting import plot_errors_vs_epochs
from pinn.reynolds_1d_starved_multiple_lr import SAVED_RESULTS

saved = np.load(SAVED_RESULTS)
seeds = [int(seed) for seed in saved["seeds"]]
error_W_final = ", ".join(f"{100 * error:.1f} %" for error in saved["error_W"][:, -1])
switch = int(saved["lr_switch_epoch"])

plot_errors_vs_epochs(
    saved["error_epochs"], saved["error_P"], saved["error_theta"], saved["error_W"], seeds,
    n_epochs=saved["loss_history"].shape[1],
    title=(f"Starved case, H_oil = {float(saved['H_oil'])}: PINN error vs analytical solution\n"
           f"learning rate {float(saved['learning_rate']):.0e} then "
           f"{float(saved['second_learning_rate']):.0e} after epoch {switch}\n"
           f"error on W at the end (seeds {seeds}): {error_W_final}"),
    lr_switch_epoch=switch,
)
plt.show()
