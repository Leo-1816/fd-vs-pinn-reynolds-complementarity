"""PINN for 2D Reynolds (elliptical contact), starved case with the void fraction θ.

Same method as pinn/reynolds_1d_starved.py (two outputs P and θ,
Fischer-Burmeister in the loss), now on the plane (X, Z):

    H   = 1 + X²/2 + Z²/2                                   (report, eq. eq-geometrie-2d)
    r   = ∂X(H³ ∂XP) + D ∂Z(H³ ∂ZP) − ∂X((1 − θ) H)          (report, eq. eq-reynolds-theta-2d)
    φ   = H³P + θ − √((H³P)² + θ²)                        (see "Why H³P" below)
    loss = mean(r²) + FB_WEIGHT mean(φ²) + INLET_WEIGHT mean((θ(X_IN, Z) − θ_in(Z))²)

Conditions built into the network (they hold exactly, no loss term):
    - symmetry Z → −Z: the network sees Z² and not Z, so P and θ are even in Z
      and ∂P/∂Z = 0 on the centre line Z = 0;
    - P = (1 + sX)² (1 − sX) (1 − sZ²) · softplus(N_P)², with sX, sZ = X, Z scaled
      to [−1, 1] → P ≥ 0, P = 0 on the four sides, dP/dX = 0 at the inlet;
    - θ = sigmoid(N_θ) → 0 ≤ θ ≤ 1.
Why H³P and not P in φ: H > 0, so (H³P ≥ 0, θ ≥ 0, H³P θ = 0) is the same
condition as with P. But the oil moved by pressure is H³ ∇P, and upstream H³ is
large (≈ 12 at X = −2). With P in φ, a tiny pressure upstream costs only ≈ P² in
the loss, yet it can push a lot of oil sideways around the contact. First runs
with P in φ (D = 1, H_oil = 1.1, seed 0) did exactly that: P max ≈ 0.002 with
FB_WEIGHT = 1, and with FB_WEIGHT = 100 or 1000 no pressure at all in the
contact, only a small bump near X ≈ −2.2. A bigger FB_WEIGHT made it worse.

No condition on θ is needed on the sides Z = ±Z_MAX: the oil is only carried
along X (no Couette term along Z).

Inlet: an oil layer of thickness H_oil, the SAME for every Z (assumption, to
confirm with the tutor): θ_in(Z) = 1 − H_oil / H(X_IN, Z).

Check without a reference solution: no oil leaves through the sides (P ≈ 0
there), so the flow rate summed over Z must be the same at every X:
    Q(X) = ∫ [(1 − θ) H − H³ ∂XP] dZ  =  2 Z_MAX H_oil.
"""

import copy
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn

DTYPE = torch.float64
SEED = 0
FB_WEIGHT = 1.0
INLET_WEIGHT = 10.0
SQRT_EPSILON = 1e-20
LEARNING_RATE = 1e-3
N_EPOCHS = 25000          # same as the 1D starved PINN (no 2D study yet)
PRINT_EVERY = 1000
# Saved PINN result (seed 0), made by experiments/run_starved_pinn_2d.py
SAVED_RESULTS = Path(__file__).resolve().parents[2] / "results" / "starved_pinn_2d.npz"

# ---------------------------------------------------------------------------
# 1. The problem
# ---------------------------------------------------------------------------
D = 1.0                   # ratio of the radii Rx/Rz (D = 1: circular contact)
H_OIL = 1.1
X_IN = -3.0               # 1D meniscus for H_oil = 1.1: Xa ≈ −1.13
X_OUT = 1.5               # 1D pressure end: Xb ≈ 0.45
Z_MAX = 1.0               # pressure needs H < H_oil, i.e. |Z| < 0.45 at most
N_X = 91                  # collocation grid N_X × N_Z, spacing 0.05 in X and Z
N_Z = 41

PointColumn = torch.Tensor     # column of X (or Z) values, shape (n_points, 1)
ColumnValues = torch.Tensor    # matching values, shape (n_points, 1)


@dataclass
class SamplePoints2D:
    """Points of the plane, as two separate columns (shape (n_points, 1) each).
    Separate columns make ∂/∂X and ∂/∂Z two simple autograd calls."""
    X: PointColumn
    Z: PointColumn


def film_thickness(X: PointColumn, Z: PointColumn) -> ColumnValues:
    """H(X, Z) = 1 + X²/2 + Z²/2."""
    return 1.0 + 0.5 * X**2 + 0.5 * Z**2


def inlet_void_fraction(Z: PointColumn) -> ColumnValues:
    """θ_in(Z) = 1 − H_oil / H(X_IN, Z): only the oil layer H_oil comes in."""
    return 1.0 - H_OIL / film_thickness(torch.full_like(Z, X_IN), Z)


def make_sample_points(n_x: int = N_X, n_z: int = N_Z) -> SamplePoints2D:
    """Regular n_x × n_z grid on [X_IN, X_OUT] × [−Z_MAX, Z_MAX], with requires_grad."""
    X_grid, Z_grid = torch.meshgrid(torch.linspace(X_IN, X_OUT, n_x, dtype=DTYPE),
                                    torch.linspace(-Z_MAX, Z_MAX, n_z, dtype=DTYPE),
                                    indexing="ij")
    return SamplePoints2D(X=X_grid.reshape(-1, 1).requires_grad_(True),
                          Z=Z_grid.reshape(-1, 1).requires_grad_(True))


def make_inlet_points(n_z: int = N_Z) -> SamplePoints2D:
    """n_z points on the inlet line X = X_IN."""
    Z = torch.linspace(-Z_MAX, Z_MAX, n_z, dtype=DTYPE).reshape(-1, 1)
    return SamplePoints2D(X=torch.full_like(Z, X_IN), Z=Z)


# ---------------------------------------------------------------------------
# 2. The network
# ---------------------------------------------------------------------------
class PressureAndVoidFractionNetwork2D(nn.Module):
    """(X, Z) -> (P, θ). Inputs: sX in [−1, 1] and 2 sZ² − 1 in [−1, 1] (even in Z),
    two outputs N_P and N_θ, then the built-in conditions of the module docstring.
    Distance function: product of the 1D factors (Sukumar & Srivastava,
    arXiv:2104.08426)."""

    def __init__(self, hidden_width: int = 30, n_hidden_layers: int = 3) -> None:
        super().__init__()
        layers: list[nn.Module] = [nn.Linear(2, hidden_width), nn.Tanh()]
        for _ in range(n_hidden_layers - 1):
            layers += [nn.Linear(hidden_width, hidden_width), nn.Tanh()]
        layers.append(nn.Linear(hidden_width, 2))
        self.layers = nn.Sequential(*layers).to(DTYPE)

    def forward(self, X: PointColumn, Z: PointColumn) -> tuple[ColumnValues, ColumnValues]:
        X_scaled = (2.0 * X - (X_IN + X_OUT)) / (X_OUT - X_IN)     # in [−1, 1]
        Z_scaled_squared = (Z / Z_MAX) ** 2                          # in [0, 1]
        outputs = self.layers(torch.cat([X_scaled, 2.0 * Z_scaled_squared - 1.0], dim=1))
        distance = (1.0 + X_scaled) ** 2 * (1.0 - X_scaled) * (1.0 - Z_scaled_squared)
        P = distance * nn.functional.softplus(outputs[:, :1]) ** 2
        theta = torch.sigmoid(outputs[:, 1:])
        return P, theta


# ---------------------------------------------------------------------------
# 3. The residuals
# ---------------------------------------------------------------------------
def _derivative(values: ColumnValues, points: PointColumn) -> ColumnValues:
    """d(values)/d(points) at each point, kept in the graph (for the loss)."""
    return torch.autograd.grad(values, points, torch.ones_like(values), create_graph=True)[0]


def residuals(network: nn.Module, points: SamplePoints2D) -> tuple[ColumnValues, ColumnValues]:
    """Returns (r, φ), both of shape (n_points, 1).
    r = ∂X(H³ ∂XP) + D ∂Z(H³ ∂ZP) − ∂X((1 − θ) H)
    φ = H³P + θ − √((H³P)² + θ² + SQRT_EPSILON)
    """
    X, Z = points.X, points.Z
    P, theta = network(X, Z)
    H = film_thickness(X, Z)
    flow_x = _derivative(H**3 * _derivative(P, X), X)
    flow_z = _derivative(H**3 * _derivative(P, Z), Z)
    transport = _derivative((1.0 - theta) * H, X)
    r = flow_x + D * flow_z - transport
    H3P = H**3 * P
    phi = H3P + theta - torch.sqrt(H3P**2 + theta**2 + SQRT_EPSILON)
    return r, phi


# ---------------------------------------------------------------------------
# 4. The loss
# ---------------------------------------------------------------------------
def pinn_loss(network: nn.Module, points: SamplePoints2D, inlet: SamplePoints2D) -> torch.Tensor:
    """Returns a SCALAR: mean(r²) + FB_WEIGHT mean(φ²) + INLET_WEIGHT mean((θ_inlet − θ_in)²)."""
    r, phi = residuals(network, points)
    theta_inlet = network(inlet.X, inlet.Z)[1]
    return (torch.mean(r**2) + FB_WEIGHT * torch.mean(phi**2)
            + INLET_WEIGHT * torch.mean((theta_inlet - inlet_void_fraction(inlet.Z))**2))


# ---------------------------------------------------------------------------
# 5. The warm start
# ---------------------------------------------------------------------------
def warm_start(network: nn.Module, points: SamplePoints2D, n_epochs: int = 2000) -> None:
    """Fit θ to θ₀ = max(1 − H_oil/H, 0) and P to 0 (supervised, Adam, lr = 1e-3).
    Same idea as in 1D: "oil simply carried along", no reference solution used."""
    X, Z = points.X.detach(), points.Z.detach()
    optimizer = torch.optim.Adam(network.parameters(), lr=1e-3)
    theta_target = torch.clamp(1.0 - H_OIL / film_thickness(X, Z), min=0.0)
    for _ in range(n_epochs):
        optimizer.zero_grad()
        P, theta = network(X, Z)
        loss = torch.mean((theta - theta_target)**2) + torch.mean(P**2)
        loss.backward()
        optimizer.step()


# ---------------------------------------------------------------------------
# 6. The training loop
# ---------------------------------------------------------------------------
def train(network: nn.Module, points: SamplePoints2D, inlet: SamplePoints2D,
          n_epochs: int = N_EPOCHS) -> list[float]:
    """Adam at the fixed rate LEARNING_RATE; at the end the network gets back the
    weights with the lowest loss (as in 1D). Returns the loss history."""
    loss_history = []
    optimizer = torch.optim.Adam(network.parameters(), lr=LEARNING_RATE)
    best_loss = float("inf")
    best_weights = copy.deepcopy(network.state_dict())
    for epoch in range(1, n_epochs + 1):
        optimizer.zero_grad()
        loss = pinn_loss(network, points, inlet)
        loss.backward()
        if loss.item() < best_loss:       # weights BEFORE the step
            best_loss = loss.item()
            best_weights = copy.deepcopy(network.state_dict())
        optimizer.step()
        loss_history.append(loss.item())
        if epoch % PRINT_EVERY == 0:
            print(f"Epoch {epoch}, loss = {loss.item():.3e}, best so far = {best_loss:.3e}", flush=True)
    network.load_state_dict(best_weights)
    return loss_history


# ---------------------------------------------------------------------------
# 7. The results on a grid, and the flow-rate check
# ---------------------------------------------------------------------------
@dataclass
class Solution2D:
    """P, θ and ∂P/∂X on the grid X × Z (numpy, shape (len(X), len(Z)))."""
    X: np.ndarray
    Z: np.ndarray
    P: np.ndarray
    theta: np.ndarray
    dPdX: np.ndarray


def evaluate_on_grid(network: nn.Module, X: np.ndarray, Z: np.ndarray) -> Solution2D:
    """Network outputs on the grid X × Z (indexing "ij": first index = X)."""
    X_grid, Z_grid = np.meshgrid(X, Z, indexing="ij")
    X_column = torch.as_tensor(X_grid.reshape(-1, 1), dtype=DTYPE).requires_grad_(True)
    Z_column = torch.as_tensor(Z_grid.reshape(-1, 1), dtype=DTYPE)
    P, theta = network(X_column, Z_column)
    dPdX = torch.autograd.grad(P, X_column, torch.ones_like(P))[0]
    shape = X_grid.shape
    return Solution2D(X=X, Z=Z, P=P.detach().numpy().reshape(shape),
                      theta=theta.detach().numpy().reshape(shape),
                      dPdX=dPdX.numpy().reshape(shape))


def flow_rate_along_x(solution: Solution2D) -> np.ndarray:
    """Q(X) = ∫ [(1 − θ) H − H³ ∂XP] dZ (trapezoid rule), one value per X.
    Should equal 2 Z_MAX H_oil everywhere (see the module docstring)."""
    X_grid, Z_grid = np.meshgrid(solution.X, solution.Z, indexing="ij")
    H = 1.0 + 0.5 * X_grid**2 + 0.5 * Z_grid**2
    flux = (1.0 - solution.theta) * H - H**3 * solution.dPdX
    return np.trapezoid(flux, solution.Z, axis=1)


def load(solution: Solution2D) -> float:
    """W = ∫∫ P dX dZ (trapezoid rule)."""
    return float(np.trapezoid(np.trapezoid(solution.P, solution.Z, axis=1), solution.X))


def solve(seed: int = SEED, n_epochs: int = N_EPOCHS) -> tuple[nn.Module, list[float]]:
    """Warm start + training with one seed. Returns (network, loss history)."""
    torch.manual_seed(seed)
    network = PressureAndVoidFractionNetwork2D()
    points = make_sample_points()
    warm_start(network, points)
    loss_history = train(network, points, make_inlet_points(), n_epochs)
    return network, loss_history


def main() -> None:
    print(f"seed = {SEED}, dtype = {DTYPE}, D = {D}, H_oil = {H_OIL}, "
          f"domain = [{X_IN}, {X_OUT}] × [−{Z_MAX}, {Z_MAX}], grid {N_X} × {N_Z}")
    network, _ = solve()
    solution = evaluate_on_grid(network, np.linspace(X_IN, X_OUT, 451), np.linspace(-Z_MAX, Z_MAX, 201))
    Q = flow_rate_along_x(solution)
    print(f"P max = {solution.P.max():.4f}, W = {load(solution):.4f}")
    print(f"Flow rate: expected {2 * Z_MAX * H_OIL:.4f}, min {Q.min():.4f}, max {Q.max():.4f}")


if __name__ == "__main__":
    main()
