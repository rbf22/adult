"""Visualization utilities for Bayesian optimization campaigns.

Provides plotting functions for:
- Convergence curves (best value vs iteration)
- Pareto fronts for multi-objective optimization
- Acquisition landscape heatmaps (1D/2D)
- Parameter importance bar charts
- Measurement scatter plots

All functions return matplotlib Figure objects and can optionally save to file.
Falls back gracefully when matplotlib is not installed (returns dict data instead).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np


def _get_plt():
    """Get matplotlib pyplot, or None if not installed."""
    try:
        import matplotlib
        matplotlib.use("Agg", force=False)
        import matplotlib.pyplot as plt
        return plt
    except ImportError:
        return None


def plot_convergence(
    best_values: list[float],
    title: str = "Convergence",
    xlabel: str = "Iteration",
    ylabel: str = "Best Value",
    save_path: str | Path | None = None,
    figsize: tuple[float, float] = (8, 5),
) -> Any:
    """Plot convergence curve (best value vs iteration).

    Args:
        best_values: List of best values per iteration.
        title: Plot title.
        xlabel: X-axis label.
        ylabel: Y-axis label.
        save_path: If provided, save figure to this path.
        figsize: Figure size.

    Returns:
        matplotlib Figure if matplotlib available, else dict with data.
    """
    data = {
        "type": "convergence",
        "iterations": list(range(len(best_values))),
        "best_values": best_values,
        "title": title,
    }

    plt = _get_plt()
    if plt is None:
        return data

    fig, ax = plt.subplots(figsize=figsize)
    ax.plot(range(len(best_values)), best_values, "b-o", markersize=4, linewidth=1.5)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


def plot_convergence_from_campaign(
    campaign,
    save_path: str | Path | None = None,
    figsize: tuple[float, float] = (8, 5),
) -> Any:
    """Plot convergence curve from a Campaign object.

    Extracts best-value history from the campaign's measurements.

    Args:
        campaign: Campaign object with measurements.
        save_path: If provided, save figure to this path.
        figsize: Figure size.

    Returns:
        matplotlib Figure if matplotlib available, else dict with data.
    """
    from axiom.models.targets import TargetMode

    target_config = campaign.config.objective.target
    if isinstance(target_config, list):
        target_config = target_config[0]

    # TargetConfig -> NumericalTarget for transform method
    if hasattr(target_config, "to_numerical"):
        target = target_config.to_numerical()
    else:
        target = target_config

    best_values = []
    best = None

    for m in campaign.state.measurements:
        val = m.targets.get(target.name)
        if val is None:
            best_values.append(best if best is not None else 0.0)
            continue

        transformed = target.transform(val)
        if best is None:
            best = transformed
        elif target.mode == TargetMode.MAX:
            best = max(best, transformed)
        else:
            best = min(best, transformed)
        best_values.append(best)

    return plot_convergence(
        best_values,
        title=f"Convergence: {campaign.config.name}",
        ylabel=f"Best {target.name}",
        save_path=save_path,
        figsize=figsize,
    )


def plot_pareto_front(
    points: np.ndarray | list[list[float]],
    target_names: list[str] | None = None,
    pareto_mask: np.ndarray | None = None,
    title: str = "Pareto Front",
    save_path: str | Path | None = None,
    figsize: tuple[float, float] = (8, 6),
) -> Any:
    """Plot Pareto front for 2D or 3D multi-objective optimization.

    Args:
        points: Array of shape (n_points, n_targets).
        target_names: Names for each target axis.
        pareto_mask: Boolean mask indicating which points are on the Pareto front.
            If None, all points are plotted as non-dominated.
        title: Plot title.
        save_path: If provided, save figure to this path.
        figsize: Figure size.

    Returns:
        matplotlib Figure if matplotlib available, else dict with data.
    """
    points = np.asarray(points)
    if points.ndim == 1:
        points = points.reshape(-1, 1)

    n_targets = points.shape[1]
    if target_names is None:
        target_names = [f"Target {i+1}" for i in range(n_targets)]

    if pareto_mask is None:
        from axiom.engine.pareto import non_dominated_set
        pareto_mask = non_dominated_set(points)

    data = {
        "type": "pareto",
        "points": points.tolist(),
        "pareto_mask": pareto_mask.tolist(),
        "target_names": target_names,
        "title": title,
    }

    plt = _get_plt()
    if plt is None:
        return data

    if n_targets == 2:
        fig, ax = plt.subplots(figsize=figsize)
        dominated = ~pareto_mask
        ax.scatter(
            points[dominated, 0], points[dominated, 1],
            c="gray", alpha=0.4, label="Dominated", s=30,
        )
        ax.scatter(
            points[pareto_mask, 0], points[pareto_mask, 1],
            c="red", s=60, label="Pareto Front", zorder=5,
        )
        ax.set_xlabel(target_names[0])
        ax.set_ylabel(target_names[1])
        ax.set_title(title)
        ax.legend()
        ax.grid(True, alpha=0.3)
    elif n_targets == 3:
        fig = plt.figure(figsize=figsize)
        ax = fig.add_subplot(111, projection="3d")
        dominated = ~pareto_mask
        ax.scatter(
            points[dominated, 0], points[dominated, 1], points[dominated, 2],
            c="gray", alpha=0.4, label="Dominated", s=20,
        )
        ax.scatter(
            points[pareto_mask, 0], points[pareto_mask, 1], points[pareto_mask, 2],
            c="red", s=40, label="Pareto Front", zorder=5,
        )
        ax.set_xlabel(target_names[0])
        ax.set_ylabel(target_names[1])
        ax.set_zlabel(target_names[2])
        ax.set_title(title)
        ax.legend()
    else:
        # Parallel coordinates for >3 targets
        fig, ax = plt.subplots(figsize=figsize)
        for i, point in enumerate(points):
            color = "red" if pareto_mask[i] else "gray"
            alpha = 0.8 if pareto_mask[i] else 0.3
            ax.plot(range(n_targets), point, c=color, alpha=alpha, linewidth=1.5)
        ax.set_xticks(range(n_targets))
        ax.set_xticklabels(target_names, rotation=45, ha="right")
        ax.set_ylabel("Objective Value")
        ax.set_title(title)
        ax.grid(True, alpha=0.3)

    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


def plot_acquisition_landscape(
    surrogate,
    bounds: list[tuple[float, float]],
    acquisition: str = "ei",
    best_value: float | None = None,
    exploration_weight: float = 0.1,
    param_names: list[str] | None = None,
    n_grid: int = 50,
    title: str = "Acquisition Landscape",
    save_path: str | Path | None = None,
    figsize: tuple[float, float] = (8, 6),
) -> Any:
    """Plot acquisition function landscape for 1D or 2D continuous spaces.

    Args:
        surrogate: Fitted surrogate model.
        bounds: List of (lower, upper) for each dimension.
        acquisition: Acquisition function name ('ei', 'ucb', 'poi', 'pi').
        best_value: Best value found so far.
        exploration_weight: Exploration weight for UCB.
        param_names: Names for each dimension.
        n_grid: Grid resolution.
        title: Plot title.
        save_path: If provided, save figure to this path.
        figsize: Figure size.

    Returns:
        matplotlib Figure if matplotlib available, else dict with data.
    """
    n_dims = len(bounds)
    if param_names is None:
        param_names = [f"x{i}" for i in range(n_dims)]

    from axiom.engine.acquisition import acquisition_values

    # Build grid
    if n_dims == 1:
        x_grid = np.linspace(bounds[0][0], bounds[0][1], n_grid)
        x_2d = x_grid.reshape(-1, 1)
        mean, std = surrogate.predict(x_2d)
        acq = acquisition_values(mean, std, acquisition, best_value or 0.0, exploration_weight)

        data = {
            "type": "acquisition_1d",
            "x": x_grid.tolist(),
            "mean": mean.tolist(),
            "std": std.tolist(),
            "acquisition": acq.tolist(),
            "title": title,
        }

        plt = _get_plt()
        if plt is None:
            return data

        fig, axes = plt.subplots(2, 1, figsize=figsize, sharex=True)
        axes[0].plot(x_grid, mean, "b-", label="Mean")
        axes[0].fill_between(
            x_grid, mean - std, mean + std, alpha=0.2, color="blue", label="±1σ"
        )
        axes[0].set_ylabel("Prediction")
        axes[0].set_title(title)
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)

        axes[1].plot(x_grid, acq, "r-", linewidth=1.5)
        axes[1].set_xlabel(param_names[0])
        axes[1].set_ylabel(f"Acquisition ({acquisition})")
        axes[1].grid(True, alpha=0.3)

    elif n_dims == 2:
        x0 = np.linspace(bounds[0][0], bounds[0][1], n_grid)
        x1 = np.linspace(bounds[1][0], bounds[1][1], n_grid)
        X0, X1 = np.meshgrid(x0, x1)
        x_2d = np.column_stack([X0.ravel(), X1.ravel()])
        mean, std = surrogate.predict(x_2d)
        acq = acquisition_values(mean, std, acquisition, best_value or 0.0, exploration_weight)

        data = {
            "type": "acquisition_2d",
            "x0": x0.tolist(),
            "x1": x1.tolist(),
            "mean": mean.reshape(n_grid, n_grid).tolist(),
            "acquisition": acq.reshape(n_grid, n_grid).tolist(),
            "title": title,
        }

        plt = _get_plt()
        if plt is None:
            return data

        fig, axes = plt.subplots(1, 2, figsize=figsize)

        # Mean heatmap
        im0 = axes[0].contourf(X0, X1, mean.reshape(n_grid, n_grid), levels=20, cmap="viridis")
        axes[0].set_xlabel(param_names[0])
        axes[0].set_ylabel(param_names[1])
        axes[0].set_title("Surrogate Mean")
        fig.colorbar(im0, ax=axes[0])

        # Acquisition heatmap
        im1 = axes[1].contourf(X0, X1, acq.reshape(n_grid, n_grid), levels=20, cmap="plasma")
        axes[1].set_xlabel(param_names[0])
        axes[1].set_ylabel(param_names[1])
        axes[1].set_title(f"Acquisition ({acquisition})")
        fig.colorbar(im1, ax=axes[1])

    else:
        return {"error": "Acquisition landscape plot only supports 1D or 2D spaces"}

    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


def plot_feature_importance(
    importance: dict[str, np.ndarray],
    top_k: int = 15,
    title: str = "Feature Importance",
    save_path: str | Path | None = None,
    figsize: tuple[float, float] = (8, 6),
) -> Any:
    """Plot feature importance as a horizontal bar chart.

    Args:
        importance: Dict from compute_feature_importance.
        top_k: Number of top features to show.
        title: Plot title.
        save_path: If provided, save figure to this path.
        figsize: Figure size.

    Returns:
        matplotlib Figure if matplotlib available, else dict with data.
    """
    # Handle multi-target (dict of arrays)
    if any(isinstance(v, np.ndarray) and v.ndim > 0 for v in importance.values()):
        # Multi-target: plot grouped bars
        target_names = list(importance.keys())
        n_targets = len(target_names)
        n_features = len(importance[target_names[0]])
        feature_names = [f"x{i}" for i in range(n_features)]

        data = {
            "type": "feature_importance_multi",
            "target_names": target_names,
            "feature_names": feature_names,
            "values": {k: v.tolist() for k, v in importance.items()},
            "title": title,
        }

        plt = _get_plt()
        if plt is None:
            return data

        fig, ax = plt.subplots(figsize=figsize)
        x = np.arange(n_features)
        width = 0.8 / n_targets
        for i, name in enumerate(target_names):
            ax.barh(x + i * width, importance[name], height=width, label=name)
        ax.set_yticks(x + width * (n_targets - 1) / 2)
        ax.set_yticklabels(feature_names)
        ax.set_xlabel("Importance")
        ax.set_title(title)
        ax.legend()
        ax.invert_yaxis()
    else:
        # Single target: simple bar chart
        names = list(importance.keys())
        values = [float(importance[n]) for n in names]
        sorted_idx = np.argsort(values)[::-1][:top_k]
        names = [names[i] for i in sorted_idx]
        values = [values[i] for i in sorted_idx]

        data = {
            "type": "feature_importance",
            "names": names,
            "values": values,
            "title": title,
        }

        plt = _get_plt()
        if plt is None:
            return data

        fig, ax = plt.subplots(figsize=figsize)
        ax.barh(range(len(names)), values, color="steelblue")
        ax.set_yticks(range(len(names)))
        ax.set_yticklabels(names)
        ax.set_xlabel("Importance")
        ax.set_title(title)
        ax.invert_yaxis()
        ax.grid(True, alpha=0.3, axis="x")

    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


def plot_measurements(
    campaign,
    target_name: str | None = None,
    param_name: str | None = None,
    save_path: str | Path | None = None,
    figsize: tuple[float, float] = (8, 5),
) -> Any:
    """Plot measurements as scatter (parameter value vs target value).

    Args:
        campaign: Campaign object with measurements.
        target_name: Target to plot on y-axis. Defaults to first target.
        param_name: Parameter to plot on x-axis. Defaults to first parameter.
        save_path: If provided, save figure to this path.
        figsize: Figure size.

    Returns:
        matplotlib Figure if matplotlib available, else dict with data.
    """
    if target_name is None:
        target = campaign.config.objective.target
        if isinstance(target, list):
            target = target[0]
        target_name = target.name

    if param_name is None:
        param_name = campaign.config.search_space.parameters[0].name

    params = []
    values = []
    for m in campaign.state.measurements:
        if param_name in m.params and target_name in m.targets:
            params.append(float(m.params[param_name]))
            values.append(float(m.targets[target_name]))

    data = {
        "type": "measurements_scatter",
        "param_name": param_name,
        "target_name": target_name,
        "params": params,
        "values": values,
    }

    plt = _get_plt()
    if plt is None:
        return data

    fig, ax = plt.subplots(figsize=figsize)
    ax.scatter(params, values, c="steelblue", s=50, alpha=0.7, edgecolors="navy")
    ax.set_xlabel(param_name)
    ax.set_ylabel(target_name)
    ax.set_title(f"Measurements: {campaign.config.name}")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig
