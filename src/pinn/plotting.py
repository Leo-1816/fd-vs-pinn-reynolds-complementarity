"""Plotting functions for the PINNs. The scripts in figures/ call them, then
show the figure with plt.show() (no image file is saved)."""

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn

# Validated categorical palette (slots 1 and 2), axes and grid in neutral grey.
COLOR_EXACT = "#2a78d6"
COLOR_NETWORK = "#eb6834"
COLOR_THIRD = "#00b894"          # categorical slot 3 (aqua), used when 3 series are needed
SEED_COLORS = [COLOR_EXACT, COLOR_NETWORK, COLOR_THIRD]
COLOR_TEXT_SECONDARY = "#5f5e5a"
COLOR_GRID = "#e4e3dd"


def style_axes(axes: plt.Axes) -> None:
    axes.grid(True, color=COLOR_GRID, linewidth=0.8)
    axes.set_axisbelow(True)
    for side in ("top", "right"):
        axes.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        axes.spines[side].set_color(COLOR_TEXT_SECONDARY)
    axes.tick_params(colors=COLOR_TEXT_SECONDARY)


def plot_network_vs_exact_solution(
    network: nn.Module,
    exact_solution,
    x_points: torch.Tensor,
    y_points: torch.Tensor,
    x_min: float,
    x_max: float,
    title: str,
    network_label: str,
    points_label: str,
    n_plot_points: int = 401,
) -> plt.Figure:
    """Top: network vs exact solution + points (x_points, y_points).
    Bottom: absolute error on a log scale.

    The points are passed explicitly: for a PINN they are the collocation
    points (network values), for a supervised fit they are the training data."""
    x_plot = torch.linspace(x_min, x_max, n_plot_points, dtype=x_points.dtype).reshape(-1, 1)
    with torch.no_grad():
        y_network = network(x_plot)
    y_exact = exact_solution(x_plot)
    absolute_error = (y_network - y_exact).abs()
    print(f"Max error on [{x_min}, {x_max}]: {absolute_error.max().item():.3e}")

    x_plot_np = x_plot.squeeze().numpy()
    figure, (axes_solution, axes_error) = plt.subplots(
        2, 1, figsize=(7, 6), sharex=True, gridspec_kw={"height_ratios": [2, 1]}
    )

    axes_solution.plot(
        x_plot_np, y_exact.squeeze().numpy(),
        color=COLOR_EXACT, linewidth=2, label="exact solution",
    )
    axes_solution.plot(
        x_plot_np, y_network.squeeze().numpy(),
        color=COLOR_NETWORK, linewidth=2, linestyle="--", label=network_label,
    )
    axes_solution.plot(
        x_points.detach().squeeze().numpy(), y_points.detach().squeeze().numpy(),
        linestyle="none", marker="o", markersize=4, markerfacecolor="white",
        markeredgecolor=COLOR_NETWORK, label=points_label,
    )
    axes_solution.set_ylabel("y")
    axes_solution.set_title(title, loc="left")
    axes_solution.legend(frameon=False)
    style_axes(axes_solution)

    axes_error.semilogy(x_plot_np, absolute_error.squeeze().numpy(), color=COLOR_NETWORK, linewidth=2)
    axes_error.set_xlabel("x")
    axes_error.set_ylabel("|y(x; w, b) - y exact|")
    axes_error.set_title(
        f"Absolute error (max = {absolute_error.max().item():.1e})",
        loc="left", fontsize="medium", color=COLOR_TEXT_SECONDARY,
    )
    style_axes(axes_error)

    figure.tight_layout()
    return figure


def plot_pinn_vs_fd_pressure(X, P_fd, P_pinn, title: str, subtitle: str) -> plt.Figure:
    """Top: FD vs PINN pressure. Bottom: absolute gap on a log scale.

    X, P_fd, P_pinn: numpy arrays of the same shape (n,)."""
    figure, (axes_pressure, axes_gap) = plt.subplots(
        2, 1, figsize=(7, 6), sharex=True, gridspec_kw={"height_ratios": [2, 1]}
    )

    axes_pressure.plot(X, P_fd, color=COLOR_EXACT, linewidth=2, label="FD")
    axes_pressure.plot(X, P_pinn, color=COLOR_NETWORK, linewidth=2, linestyle="--",
                       label="PINN : P(X; w, b)")
    axes_pressure.set_ylabel("P")
    axes_pressure.set_title(title, loc="left")
    axes_pressure.legend(frameon=False)
    style_axes(axes_pressure)

    axes_gap.semilogy(X, abs(P_pinn - P_fd), color=COLOR_NETWORK, linewidth=2)
    axes_gap.set_xlabel("X")
    axes_gap.set_ylabel("|P PINN − P FD|")
    axes_gap.set_title(subtitle, loc="left", fontsize="medium", color=COLOR_TEXT_SECONDARY)
    style_axes(axes_gap)

    figure.tight_layout()
    return figure


def plot_starved_comparison(
    X, P_exact, theta_exact, P_fd, theta_fd, pinn_results, seeds, title: str
) -> plt.Figure:
    """Starved case. Top: pressure. Bottom: void fraction.
    Analytical (solid), FD (dashed), PINN for each seed (thin lines).

    X and all fields: numpy arrays of shape (n,). pinn_results: list of (P, θ), one per seed.
    """
    figure, (axes_P, axes_theta) = plt.subplots(2, 1, figsize=(7, 6.5), sharex=True)
    pinn_styles = ["-", "--", ":"]

    for axes, exact, fd, index, label in (
        (axes_P, P_exact, P_fd, 0, "P"),
        (axes_theta, theta_exact, theta_fd, 1, "θ (void fraction)"),
    ):
        axes.plot(X, exact, color=COLOR_EXACT, linewidth=3, alpha=0.5, label="analytical")
        axes.plot(X, fd, color=COLOR_TEXT_SECONDARY, linewidth=1.5, linestyle="--", label="FD")
        for (fields, seed, style) in zip(pinn_results, seeds, pinn_styles):
            axes.plot(X, fields[index], color=COLOR_NETWORK, linewidth=1.2, linestyle=style,
                      label=f"PINN, seed {seed}")
        axes.set_ylabel(label)
        style_axes(axes)

    axes_P.set_title(title, loc="left")
    axes_P.legend(frameon=False, fontsize="small")
    axes_theta.set_xlabel("X")
    figure.tight_layout()
    return figure


def plot_loss_vs_epochs(loss_histories, seeds, title: str,
                        lr_switch_epoch: int | None = None) -> plt.Figure:
    """Loss at each epoch vs epoch (log scale), one colour per seed.

    loss_histories: array of shape (n_seeds, n_epochs).
    lr_switch_epoch: if given, a dashed vertical line where the learning rate changes.
    """
    figure, axes = plt.subplots(figsize=(7, 4))
    for loss, seed, color in zip(loss_histories, seeds, SEED_COLORS):
        epochs = np.arange(1, len(loss) + 1)
        axes.plot(epochs, loss, color=color, linewidth=0.8, label=f"seed {seed}")
    axes.set_yscale("log")
    axes.set_xlim(0, loss_histories.shape[1])
    axes.set_xlabel("epoch (after the warm start)")
    axes.set_ylabel("loss")
    axes.set_title(title, loc="left")
    if lr_switch_epoch is not None:
        _mark_lr_switch(axes, lr_switch_epoch)
    axes.legend(frameon=False, fontsize="small")
    style_axes(axes)
    figure.tight_layout()
    return figure


def plot_errors_vs_epochs(epochs, error_P, error_theta, error_W, seeds, n_epochs: int,
                          title: str, lr_switch_epoch: int | None = None) -> plt.Figure:
    """Errors against the analytical solution vs epoch (log scale), one colour per
    seed, three panels on top of each other: P, θ (away from Xa), W.

    epochs: shape (n_checks,). error_P, error_theta, error_W: shape (n_seeds, n_checks).
    n_epochs: length of the training, so that the x axis matches the loss figure.
    lr_switch_epoch: if given, a dashed vertical line where the learning rate changes.
    """
    figure, all_axes = plt.subplots(3, 1, figsize=(7, 7.4), sharex=True)
    panels = [
        (error_P, "max error on P"),
        (error_theta, "max error on θ\n(away from $X_a$)"),
        (100 * np.asarray(error_W), "error on W (%)"),
    ]
    for axes, (errors, label) in zip(all_axes, panels):
        for error, seed, color in zip(errors, seeds, SEED_COLORS):
            axes.plot(epochs, error, color=color, linewidth=1.0, label=f"seed {seed}")
        axes.set_yscale("log")
        axes.set_ylabel(label)
        if lr_switch_epoch is not None:
            _mark_lr_switch(axes, lr_switch_epoch)
        style_axes(axes)
    all_axes[-1].set_xlim(0, n_epochs)
    all_axes[-1].set_xlabel("epoch (after the warm start)")
    all_axes[0].set_title(title, loc="left")
    all_axes[0].legend(frameon=False, fontsize="small")
    figure.tight_layout()
    return figure


def _mark_lr_switch(axes: plt.Axes, epoch: int) -> None:
    """Dashed grey vertical line at the epoch where the learning rate changes."""
    axes.axvline(epoch, color=COLOR_TEXT_SECONDARY, linestyle="--", linewidth=0.8,
                 label="learning rate change")


def plot_timing(fd_solve: float, epoch_total: float, pinn_training: float, n_epochs: int,
                epoch_forward: float, epoch_derivatives: float,
                epoch_backward_and_step: float) -> plt.Figure:
    """Left: FD solve vs PINN (one epoch, full training), log scale.
    Right: what one PINN epoch is made of. All times in seconds."""
    figure, (axes_total, axes_epoch) = plt.subplots(1, 2, figsize=(9, 3.6),
                                                    gridspec_kw={"width_ratios": [1.2, 1]})

    labels = ["FD: full solve", "PINN: one epoch", f"PINN: full training\n({n_epochs} epochs)"]
    values = [fd_solve, epoch_total, pinn_training]
    colors = [COLOR_EXACT, COLOR_NETWORK, COLOR_NETWORK]
    bars = axes_total.barh(labels, values, color=colors)
    axes_total.set_xscale("log")
    axes_total.invert_yaxis()
    axes_total.bar_label(bars, labels=[_format_seconds(v) for v in values], padding=4,
                         color=COLOR_TEXT_SECONDARY)
    axes_total.set_xlim(right=max(values) * 30)
    axes_total.set_xlabel("time (s, log scale)")
    axes_total.set_title("Time to get the solution", loc="left")
    style_axes(axes_total)

    parts = ["forward pass", "autograd\nderivatives", "backward pass\n+ Adam step"]
    shares = [epoch_forward, epoch_derivatives, epoch_backward_and_step]
    bars = axes_epoch.barh(parts, [1e3 * s for s in shares], color=COLOR_NETWORK)
    axes_epoch.invert_yaxis()
    axes_epoch.bar_label(bars, labels=[f"{100 * s / epoch_total:.0f} %" for s in shares],
                         padding=4, color=COLOR_TEXT_SECONDARY)
    axes_epoch.set_xlim(right=1.3e3 * max(shares))
    axes_epoch.set_xlabel("time per epoch (ms)")
    axes_epoch.set_title("Inside one PINN epoch", loc="left")
    style_axes(axes_epoch)

    figure.tight_layout()
    return figure


def _format_seconds(seconds: float) -> str:
    return f"{1e3 * seconds:.1f} ms" if seconds < 1.0 else f"{seconds:.0f} s"


def plot_2d_starved_solution(X, Z, P, theta, flow_rate, expected_flow_rate: float,
                             title: str) -> plt.Figure:
    """2D starved case. Top: maps of P and θ over the plane (X, Z). Black line
    on the P map: P = 1 % of P max. Black line on the θ map: θ = 0.01 (inside:
    full film). Bottom left: cut along the centre line Z = 0 (P on the left
    axis, θ on the right axis). Bottom right: flow rate Q(X) summed over Z,
    against its expected constant value.

    X: shape (n_x,), Z: shape (n_z,), P and θ: shape (n_x, n_z), flow_rate: shape (n_x,).
    """
    figure, axes = plt.subplots(2, 2, figsize=(10, 7))
    (axes_P, axes_theta), (axes_cut, axes_Q) = axes
    for ax, field, label, colormap, contour_field, level, contour_label in (
        (axes_P, P, "P", "viridis", P, 0.01 * P.max(), "black line: P = 1 % of P max"),
        (axes_theta, theta, "θ (void fraction)", "cividis", theta, 0.01, "black line: θ = 0.01"),
    ):
        image = ax.pcolormesh(X, Z, field.T, shading="auto", cmap=colormap)
        ax.contour(X, Z, contour_field.T, levels=[level], colors="black", linewidths=1)
        figure.colorbar(image, ax=ax, label=label)
        ax.set_xlabel("X")
        ax.set_ylabel("Z")
        ax.set_aspect("equal")
        ax.set_title(f"{label}  ({contour_label})", loc="left", fontsize="medium")

    centre = int(np.argmin(np.abs(Z)))
    axes_cut.plot(X, P[:, centre], color=COLOR_EXACT)
    axes_cut.set_ylabel("P", color=COLOR_EXACT)
    axes_cut.set_xlabel("X")
    axes_cut.set_title("Centre line Z = 0", loc="left")
    style_axes(axes_cut)
    axes_cut_theta = axes_cut.twinx()
    axes_cut_theta.plot(X, theta[:, centre], color=COLOR_NETWORK)
    axes_cut_theta.set_ylabel("θ", color=COLOR_NETWORK)
    axes_cut_theta.spines["top"].set_visible(False)
    axes_cut_theta.tick_params(colors=COLOR_TEXT_SECONDARY)

    axes_Q.plot(X, flow_rate, color=COLOR_NETWORK, label="PINN")
    axes_Q.axhline(expected_flow_rate, color=COLOR_TEXT_SECONDARY, linestyle="--",
                   label=f"expected = {expected_flow_rate:.3f}")
    axes_Q.set_xlabel("X")
    axes_Q.set_ylabel("Q(X)")
    axes_Q.set_title("Flow rate summed over Z", loc="left")
    axes_Q.legend(frameon=False, fontsize="small")
    style_axes(axes_Q)

    figure.suptitle(title, x=0.01, ha="left")
    figure.tight_layout()
    return figure
