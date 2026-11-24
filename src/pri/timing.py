"""Where does the time go? FD vs PINN on the starved 1D case.

Measures, on this machine:
- the time of one full FD solve (fd/reynolds_1d_starved.py, 641 points, 5 levels);
- the time of one PINN training epoch (pinn/reynolds_1d_starved.py), split into
  forward pass, autograd derivatives of the residual, and backward pass + Adam step.
The time of a full PINN training is estimated as (time of one epoch) × (number of epochs).
"""

import time
from dataclasses import dataclass

import torch

from fd import reynolds_1d_starved as fd
from pinn import reynolds_1d_starved as pinn


@dataclass(frozen=True)
class TimingResult:
    """All times in seconds."""

    fd_solve: float
    epoch_forward: float
    epoch_derivatives: float
    epoch_backward_and_step: float
    epoch_total: float
    n_epochs: int

    @property
    def pinn_training(self) -> float:
        return self.epoch_total * self.n_epochs


def _mean_time(function, repeats: int) -> float:
    start = time.perf_counter()
    for _ in range(repeats):
        function()
    return (time.perf_counter() - start) / repeats


def measure(repeats: int = 200) -> TimingResult:
    """Mean times over `repeats` calls (FD: 5 solves)."""
    fd_solve = _mean_time(lambda: fd.solve(641, pinn.H_OIL), repeats=5)

    torch.manual_seed(pinn.SEED)
    network = pinn.PressureAndVoidFractionNetwork()
    X = pinn.make_sample_points(n_points=400)
    optimizer = torch.optim.Adam(network.parameters(), lr=1e-3)

    def one_epoch() -> None:
        optimizer.zero_grad()
        loss = pinn.pinn_loss(network, X)
        loss.backward()
        optimizer.step()

    forward = _mean_time(lambda: network(X), repeats)
    residuals = _mean_time(lambda: pinn.residuals(network, X), repeats)   # forward + derivatives
    loss = _mean_time(lambda: pinn.pinn_loss(network, X), repeats)
    total = _mean_time(one_epoch, repeats)
    return TimingResult(
        fd_solve=fd_solve,
        epoch_forward=forward,
        epoch_derivatives=residuals - forward,
        epoch_backward_and_step=total - loss,
        epoch_total=total,
        n_epochs=len(pinn.LEARNING_RATES) * 20000,
    )
