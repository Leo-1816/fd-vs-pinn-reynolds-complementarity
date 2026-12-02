"""Starved case, PINN with two learning rates: loss vs epoch for 3 seeds.

The loss histories are read from results/starved_pinn_multiple_lr_seeds.npz (made by
experiments/run_starved_pinn_multiple_lr_seeds.py, because training takes minutes).

Run: uv run python figures/starved_pinn_multiple_lr_loss_vs_epochs.py
"""

import matplotlib.pyplot as plt
import numpy as np

from pinn.plotting import plot_loss_vs_epochs
from pinn.reynolds_1d_starved_multiple_lr import SAVED_RESULTS

saved = np.load(SAVED_RESULTS)
seeds = [int(seed) for seed in saved["seeds"]]
loss_histories = saved["loss_history"]
switch = int(saved["lr_switch_epoch"])

plot_loss_vs_epochs(
    loss_histories, seeds,
    title=(f"Starved case, H_oil = {float(saved['H_oil'])}: PINN loss during training\n"
           f"Adam, learning rate {float(saved['learning_rate']):.0e} then "
           f"{float(saved['second_learning_rate']):.0e} after epoch {switch}"),
    lr_switch_epoch=switch,
)
plt.show()
