"""PINN for 1D Reynolds, starved case with the void fraction θ (approach A, HL-nets).

Same problem as fd/reynolds_1d_starved.py. Following HL-nets (Cheng et al.,
arXiv:2304.10476, §2.3.3): the network has TWO outputs, P and θ, and the loss
contains the conservative Reynolds equation and the Fischer-Burmeister function:

    r   = d/dX (H³ dP/dX) − d/dX ((1 − θ) H)     (report, eq. eq-reynolds-theta)
    φ   = P + θ − √(P² + θ²)                      (report, eq. eq-fischer-burmeister)
    loss = mean(r²) + FB_WEIGHT mean(φ²) + INLET_WEIGHT (θ(X_IN) − θ_in)²

Conditions built into the network (so they hold exactly, no loss term):
    P = (X − X_IN)² (X_OUT − X) · softplus(N_P)²
        → P ≥ 0 everywhere, P = 0 at both ends, AND dP/dX = 0 at the inlet
    θ = sigmoid(N_θ)
        → 0 ≤ θ ≤ 1

What a quick prototype taught us (H_oil = 1.1 on [−5, 2], seed 0):
- dP/dX = 0 at the inlet is ESSENTIAL. With only P = 0 there, the network lets
  part of the oil leave backwards through the inlet: a tiny pressure gradient
  (≈ 5e-5) times H³ ≈ 2500 is enough. Upstream of the meniscus there is no
  pressure at all, so dP/dX = 0 is the right physics. The square (X − X_IN)²
  imposes it.
- softplus² instead of ReLU² (HL-nets): with ReLU², the P output often starts
  negative everywhere, gets no gradient ("dead"), and P stays 0 forever.
- Do NOT divide r by H³ here (unlike the flooded PINN): it makes errors near the
  inlet almost free, and the network lets the oil disappear there.
- Start from a good guess, as in the FD solver: before the PINN training, fit θ
  to "oil simply carried along", θ₀ = max(1 − H_oil/H, 0), and P to 0. This uses
  no reference solution.
- Training is slow: with 3 × 5000 epochs P stays ≈ 0; with 3 × 20000 epochs the
  error on P is about 6e-3 (P max ≈ 0.056) and the error on W about 13 %.
"""

import multiprocessing
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch
from torch import nn

from analytical_solution import solution_1d as analytical

DTYPE = torch.float64
SEED = 0
FB_WEIGHT = 1.0
INLET_WEIGHT = 10.0
SQRT_EPSILON = 1e-20
LEARNING_RATES = (1e-3, 1e-4, 1e-5)   # decreasing learning rates, as in HL-nets
# Saved PINN results (3 seeds), made by experiments/run_starved_pinn_seeds.py
SAVED_RESULTS = Path(__file__).resolve().parents[2] / "results" / "starved_pinn_seeds.npz"

# ---------------------------------------------------------------------------
# 1. The problem
# ---------------------------------------------------------------------------
X_IN = -5.0
X_OUT = 2.0
H_OIL = 1.1

SamplePoints = torch.Tensor    # column of X values, shape (n_points, 1)
ColumnValues = torch.Tensor    # matching values, shape (n_points, 1)


def film_thickness(X: SamplePoints) -> ColumnValues:
    """H(X) = 1 + X²/2."""
    return 1.0 + 0.5 * X**2


THETA_IN = 1.0 - H_OIL / (1.0 + 0.5 * X_IN**2)   # inlet: only the oil layer H_oil comes in


def make_sample_points(n_points: int) -> SamplePoints:
    """Evenly spaced points on [X_IN, X_OUT], shape (n_points, 1), with requires_grad."""
    X = torch.linspace(X_IN, X_OUT, n_points, dtype=DTYPE).reshape(-1, 1)
    return X.requires_grad_(True)


# ---------------------------------------------------------------------------
# 2. The network
# ---------------------------------------------------------------------------
class PressureAndVoidFractionNetwork(nn.Module):
    """X -> (P, θ). X is scaled to [−1, 1]; two outputs N_P and N_θ, then the
    built-in conditions of the module docstring.

    A class (subclass of nn.Module, layers in __init__, calculation in forward)
    because nn.Sequential cannot scale X, split the output, or reuse X at the end.
    Pattern from the PyTorch docs: torch.nn.Module and the tutorial
    "Build the Neural Network". Distance function for the boundary conditions:
    Sukumar & Srivastava (arXiv:2104.08426), also used by HL-nets (eq. 23).
    """

    def __init__(self, hidden_width: int = 30, n_hidden_layers: int = 3) -> None:
        super().__init__()
        layers: list[nn.Module] = [nn.Linear(1, hidden_width), nn.Tanh()]
        for _ in range(n_hidden_layers - 1):
            layers += [nn.Linear(hidden_width, hidden_width), nn.Tanh()]
        layers.append(nn.Linear(hidden_width, 2))
        self.layers = nn.Sequential(*layers).to(DTYPE)

    def forward(self, X: SamplePoints) -> tuple[ColumnValues, ColumnValues]:
        X_scaled = (2.0 * X - (X_IN + X_OUT)) / (X_OUT - X_IN)    # in [−1, 1]
        outputs = self.layers(X_scaled)
        distance = (1.0 + X_scaled) ** 2 * (1.0 - X_scaled)        # 0 at both ends, flat at the inlet
        P = distance * nn.functional.softplus(outputs[:, :1]) ** 2
        theta = torch.sigmoid(outputs[:, 1:])
        return P, theta


# ---------------------------------------------------------------------------
# 3. The residuals
# ---------------------------------------------------------------------------
def residuals(network: nn.Module, X: SamplePoints) -> tuple[ColumnValues, ColumnValues]:
    """Returns (r, φ), both of shape (n_points, 1).
    r = d/dX (H³ dP/dX) − d/dX ((1 − θ) H)
    φ = P + θ − √(P² + θ² + SQRT_EPSILON)
    """
    P, theta = network(X)
    H = film_thickness(X)
    dPdX = torch.autograd.grad(P, X, torch.ones_like(X), create_graph=True)[0]
    r1 = torch.autograd.grad(H**3 * dPdX, X, torch.ones_like(X), create_graph=True)[0]
    r2 = torch.autograd.grad((1 - theta) * H, X, torch.ones_like(X), create_graph=True)[0]
    r = r1 - r2
    phi = P + theta - torch.sqrt(P**2 + theta**2 + SQRT_EPSILON)
    return r, phi


# ---------------------------------------------------------------------------
# 4. The loss
# ---------------------------------------------------------------------------
def pinn_loss(network: nn.Module, X: SamplePoints) -> torch.Tensor:
    """Returns a SCALAR: mean(r²) + FB_WEIGHT mean(φ²) + INLET_WEIGHT (θ(X_IN) − THETA_IN)².

    θ(X_IN): evaluate the network at torch.tensor([[X_IN]], dtype=DTYPE).
    """
    r, phi = residuals(network, X)
    theta_in = network(torch.tensor([[X_IN]], dtype=DTYPE))[1]
    loss = torch.mean(r**2) + FB_WEIGHT * torch.mean(phi**2) + INLET_WEIGHT * (theta_in - THETA_IN).squeeze()**2
    return loss


# ---------------------------------------------------------------------------
# 5. The warm start
# ---------------------------------------------------------------------------
def warm_start(network: nn.Module, X: SamplePoints, n_epochs: int = 2000) -> None:
    """Fit θ to θ₀ = max(1 − H_oil/H, 0) and P to 0 (supervised, Adam, lr = 1e-3).

    Loss: mean((θ − θ₀)²) + mean(P²). Use X.detach(): no derivative in X is needed.
    Same 4 steps per epoch as usual.
    """
    optimizer = torch.optim.Adam(network.parameters(), lr=1e-3)
    theta_target = torch.clamp(1.0 - H_OIL / film_thickness(X.detach()), min=0.0)
    for epoch in range(n_epochs):
        optimizer.zero_grad()
        P, theta = network(X.detach())
        loss = torch.mean((theta - theta_target)**2) + torch.mean(P**2)
        loss.backward()
        optimizer.step()


# ---------------------------------------------------------------------------
# 6. The training loop
# ---------------------------------------------------------------------------
def train(network: nn.Module, X: SamplePoints, n_epochs_per_rate: int = 20000) -> list[float]:
    """Minimises pinn_loss with Adam, n_epochs_per_rate epochs for each learning
    rate of LEARNING_RATES. Returns the loss history.

    Hint: create the optimizer once, then for each learning rate set
    `for group in optimizer.param_groups: group["lr"] = rate` and run the usual loop.
    """
    loss_history = []
    optimizer = torch.optim.Adam(network.parameters(), lr=LEARNING_RATES[0])
    for rate in LEARNING_RATES:
        for group in optimizer.param_groups:
            group["lr"] = rate
        for epoch in range(n_epochs_per_rate):
            optimizer.zero_grad()
            loss = pinn_loss(network, X)
            loss.backward()
            optimizer.step()
            loss_history.append(loss.item())
    return loss_history


# ---------------------------------------------------------------------------
# 7. The check
# ---------------------------------------------------------------------------
def solve_for_seed(seed: int, X_grid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Warm start + training with one seed, then P and θ on X_grid (numpy).

    One CPU thread per run, so that several seeds can run side by side.
    """
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    network = PressureAndVoidFractionNetwork()
    X_collocation = make_sample_points(n_points=400)
    warm_start(network, X_collocation)
    train(network, X_collocation)
    with torch.no_grad():
        P, theta = network(torch.as_tensor(X_grid, dtype=DTYPE).reshape(-1, 1))
    return P.numpy().ravel(), theta.numpy().ravel()


def solve_for_seeds(seeds: list[int], X_grid: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    """solve_for_seed for each seed, in parallel processes (one per seed).

    "spawn": each child process starts a fresh Python. ("fork" crashes when
    autograd was already used in the parent, e.g. by earlier figures in Sphinx.)
    """
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=len(seeds), mp_context=context) as pool:
        return list(pool.map(solve_for_seed, seeds, [X_grid] * len(seeds)))


def main() -> None:
    torch.manual_seed(SEED)
    print(f"seed = {SEED}, dtype = {DTYPE}, H_oil = {H_OIL}, domain = [{X_IN}, {X_OUT}]")

    network = PressureAndVoidFractionNetwork()
    X_collocation = make_sample_points(n_points=400)
    warm_start(network, X_collocation)
    train(network, X_collocation)

    X_test = np.linspace(X_IN, X_OUT, 2001)
    exact = analytical.solve(H_OIL, X_test)
    with torch.no_grad():
        P, theta = network(torch.as_tensor(X_test, dtype=DTYPE).reshape(-1, 1))
    P, theta = P.numpy().ravel(), theta.numpy().ravel()
    away_from_meniscus = np.abs(X_test - exact.Xa) > 0.1
    print(f"Max error on P: {np.max(np.abs(P - exact.P)):.3e}  (P max = {exact.P.max():.3f})")
    print(f"Max error on θ away from Xa: "
          f"{np.max(np.abs(theta - exact.theta)[away_from_meniscus]):.3e}")
    print(f"W PINN = {np.trapezoid(P, X_test):.4f}, W exact = {exact.W:.4f}")


if __name__ == "__main__":
    main()
