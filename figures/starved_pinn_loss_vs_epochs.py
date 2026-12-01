"""Starved case: PINN loss vs epoch for 3 seeds, to see how many epochs are really needed.

The loss histories are read from results/starved_pinn_seeds.npz (made by
experiments/run_starved_pinn_seeds.py, because training takes minutes).

Run: uv run python figures/starved_pinn_loss_vs_epochs.py
"""

import matplotlib.pyplot as plt
import numpy as np

from pinn.plotting import plot_loss_vs_epochs
from pinn.reynolds_1d_starved import SAVED_RESULTS

saved = np.load(SAVED_RESULTS)
seeds = [int(seed) for seed in saved["seeds"]]
loss_histories = saved["loss_history"]

plot_loss_vs_epochs(
    loss_histories, seeds,
    title=(f"Starved case, H_oil = {float(saved['H_oil'])}: PINN loss during training\n"
           f"Adam, learning rate {float(saved['learning_rate']):.0e}, "
           f"{loss_histories.shape[1]} epochs"),
)
plt.show()
