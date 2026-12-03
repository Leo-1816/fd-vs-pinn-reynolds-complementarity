"""2D starved case (TESTING): P and θ from the PINN, cut at Z = 0, flow rate check.

The PINN result is read from results/starved_pinn_2d.npz (made by
experiments/run_starved_pinn_2d.py, because training takes minutes).
The flow rate is computed here from the saved fields.

Run: uv run python figures/starved_pinn_2d.py
"""

import matplotlib.pyplot as plt
import numpy as np

from pinn.plotting import plot_2d_starved_solution
from pinn.reynolds_2d_starved import SAVED_RESULTS, Solution2D, flow_rate_along_x, load

saved = np.load(SAVED_RESULTS)
solution = Solution2D(X=saved["X"], Z=saved["Z"], P=saved["P"], theta=saved["theta"],
                      dPdX=saved["dPdX"])
flow_rate = flow_rate_along_x(solution)
expected_flow_rate = 2.0 * float(saved["z_max"]) * float(saved["H_oil"])
oil_lost = 1.0 - flow_rate.min() / expected_flow_rate

plot_2d_starved_solution(
    solution.X, solution.Z, solution.P, solution.theta, flow_rate, expected_flow_rate,
    title=(f"TESTING: 2D starved PINN, D = {float(saved['D']):g}, H_oil = {float(saved['H_oil'])}, "
           f"seed {int(saved['seed'])}, {len(saved['loss_history'])} epochs\n"
           f"P max = {solution.P.max():.4f}, W = {load(solution):.4f}, "
           f"oil lost = {100 * oil_lost:.1f} %"),
)
plt.show()
