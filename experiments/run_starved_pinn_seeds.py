"""Train the starved-case PINN (approach A) with 3 seeds and save P, θ, the
loss history and the error history (against the analytical solution) to a fixed file.

Why a saved file: training takes about 2.5 minutes, too slow to redo at every
report build. This is the ONLY exception to the "everything recomputed at build
time" rule (agreed on 2026-11-23, extended to the loss history on 2026-12-01
and to the error history on 2026-12-02).
Re-run this script after any change to src/pinn/reynolds_1d_starved.py, then
rebuild the report.

Run: uv run python experiments/run_starved_pinn_seeds.py
Output: results/starved_pinn_seeds.npz, read by figures/starved_pinn_vs_fd.py
and figures/starved_pinn_loss_vs_epochs.py
"""

import numpy as np

from fd import reynolds_1d_starved as fd
from pinn import reynolds_1d_starved as pinn

SEEDS = [0, 1, 2]
N_GRID = 641          # same grid as the FD solution in the figure


def main() -> None:
    X = np.linspace(fd.X_IN, fd.X_OUT, N_GRID)
    print(f"seeds = {SEEDS}, FB_WEIGHT = {pinn.FB_WEIGHT}, H_oil = {pinn.H_OIL}")
    results = pinn.solve_for_seeds(SEEDS, X)
    np.savez(
        pinn.SAVED_RESULTS,
        X=X,
        P=np.array([result.P for result in results]),
        theta=np.array([result.theta for result in results]),
        # float32 is enough here: the loss is only plotted (7 significant digits),
        # and it halves the size of this versioned file.
        loss_history=np.array([result.loss_history for result in results], dtype=np.float32),
        # Errors every pinn.ERROR_CHECK_EVERY epochs, shape (n_seeds, n_checks).
        error_epochs=np.array(results[0].error_history.epochs),
        error_P=np.array([result.error_history.error_P for result in results]),
        error_theta=np.array([result.error_history.error_theta for result in results]),
        error_W=np.array([result.error_history.error_W for result in results]),
        seeds=np.array(SEEDS),
        H_oil=pinn.H_OIL,
        fb_weight=pinn.FB_WEIGHT,
        learning_rate=pinn.LEARNING_RATE,
    )
    print(f"saved {pinn.SAVED_RESULTS}")


if __name__ == "__main__":
    main()
