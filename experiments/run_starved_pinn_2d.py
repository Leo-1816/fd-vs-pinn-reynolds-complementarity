"""Train the 2D starved PINN (seed 0) and save P, θ, ∂P/∂X on a grid and the
loss history to a fixed file.

TESTING only: there is no 2D reference yet, so this is a first look, not a result.

Why a saved file: training takes about 8 minutes, too slow to redo at every
report build. EXCEPTION 3 to the "everything recomputed at build time" rule
(agreed on 2026-12-03). Re-run this script after any change to
src/pinn/reynolds_2d_starved.py, then rebuild the report.

Run: uv run python experiments/run_starved_pinn_2d.py
Output: results/starved_pinn_2d.npz, read by figures/starved_pinn_2d.py
"""

import time

import numpy as np

from pinn import reynolds_2d_starved as pinn

SEED = 0
N_GRID_X = 226        # output grid, spacing 0.02 in X and Z
N_GRID_Z = 101


def main() -> None:
    print(f"seed = {SEED}, D = {pinn.D}, H_oil = {pinn.H_OIL}, FB_WEIGHT = {pinn.FB_WEIGHT}")
    start = time.perf_counter()
    network, loss_history = pinn.solve(SEED)
    print(f"training time {time.perf_counter() - start:.0f} s")
    solution = pinn.evaluate_on_grid(network, np.linspace(pinn.X_IN, pinn.X_OUT, N_GRID_X),
                                     np.linspace(-pinn.Z_MAX, pinn.Z_MAX, N_GRID_Z))
    np.savez(
        pinn.SAVED_RESULTS,
        X=solution.X, Z=solution.Z, P=solution.P, theta=solution.theta, dPdX=solution.dPdX,
        # float32 is enough here: the loss is only plotted, and it halves the file size.
        loss_history=np.array(loss_history, dtype=np.float32),
        seed=SEED, D=pinn.D, H_oil=pinn.H_OIL, z_max=pinn.Z_MAX,
        fb_weight=pinn.FB_WEIGHT, learning_rate=pinn.LEARNING_RATE,
    )
    print(f"saved {pinn.SAVED_RESULTS}")


if __name__ == "__main__":
    main()
