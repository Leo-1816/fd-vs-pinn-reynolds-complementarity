"""Train the starved-case PINN (approach A) with 3 seeds and save P and θ to a fixed file.

Why a saved file: training takes about 2.5 minutes, too slow to redo at every
report build. This is the ONLY exception to the "everything recomputed at build
time" rule (agreed on 2026-11-23). Re-run this script after any change to
src/pinn/reynolds_1d_starved.py, then rebuild the report.

Run: uv run python experiments/run_starved_pinn_seeds.py
Output: results/starved_pinn_seeds.npz (read by figures/starved_pinn_vs_fd.py)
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
        P=np.array([P for P, _ in results]),
        theta=np.array([theta for _, theta in results]),
        seeds=np.array(SEEDS),
        H_oil=pinn.H_OIL,
        fb_weight=pinn.FB_WEIGHT,
    )
    print(f"saved {pinn.SAVED_RESULTS}")


if __name__ == "__main__":
    main()
