"""Where does the time go? FD solve vs PINN training on the starved 1D case (measured on this machine).

Run: uv run python figures/fd_vs_pinn_timing.py   (a few seconds)
"""

import matplotlib.pyplot as plt

from pinn.plotting import plot_timing
from pri.timing import measure

timing = measure()
plot_timing(timing.fd_solve, timing.epoch_total, timing.pinn_training, timing.n_epochs,
            timing.epoch_forward, timing.epoch_derivatives, timing.epoch_backward_and_step)
plt.show()
