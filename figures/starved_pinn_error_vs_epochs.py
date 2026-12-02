"""Starved case: PINN error against the analytical solution vs epoch, for 3 seeds.

Shown right after the loss figure (starved_pinn_loss_vs_epochs.py): the loss says
how well the equations hold, the error says how close the PINN is to the answer.

The error histories are read from results/starved_pinn_seeds.npz (made by
experiments/run_starved_pinn_seeds.py, because training takes minutes).

Run: uv run python figures/starved_pinn_error_vs_epochs.py
"""

import matplotlib.pyplot as plt
import numpy as np

from pinn.plotting import plot_errors_vs_epochs
from pinn.reynolds_1d_starved import SAVED_RESULTS

saved = np.load(SAVED_RESULTS)
seeds = [int(seed) for seed in saved["seeds"]]
error_W_final = ", ".join(f"{100 * error:.1f} %" for error in saved["error_W"][:, -1])

plot_errors_vs_epochs(
    saved["error_epochs"], saved["error_P"], saved["error_theta"], saved["error_W"], seeds,
    n_epochs=saved["loss_history"].shape[1],
    title=(f"Starved case, H_oil = {float(saved['H_oil'])}: PINN error vs analytical solution\n"
           f"checked every {int(saved['error_epochs'][0])} epochs\n"
           f"error on W at the end (seeds {seeds}): {error_W_final}"),
)
plt.show()
