"""Gaussian Process Bayesian Optimization (single-variable demo).

Goal:
- Show a clean, reproducible Bayesian optimization loop.
- Keep the script beginner friendly while still practical.

Usage:
    python 贝叶斯优化_GP.py --iters 25 --seed 42
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import norm
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel, ConstantKernel


Array = np.ndarray


@dataclass
class BOResult:
    X: Array
    y: Array
    best_x: float
    best_y: float


def objective(x: Array) -> Array:
    """A non-convex black-box objective to minimize."""
    x = np.asarray(x)
    return np.sin(3.0 * x) + 0.2 * x**2 - 0.7 * np.cos(5.0 * x)


def expected_improvement(mu: Array, sigma: Array, y_best: float, xi: float = 0.01) -> Array:
    sigma = np.maximum(sigma, 1e-12)
    z = (y_best - mu - xi) / sigma
    ei = (y_best - mu - xi) * norm.cdf(z) + sigma * norm.pdf(z)
    return np.maximum(ei, 0.0)


def bayesian_optimization(
    bounds: Tuple[float, float],
    n_init: int,
    n_iter: int,
    seed: int,
) -> BOResult:
    rng = np.random.default_rng(seed)
    low, high = bounds

    X = rng.uniform(low, high, size=(n_init, 1))
    y = objective(X).ravel()

    kernel = ConstantKernel(1.0, (1e-3, 1e3)) * Matern(length_scale=1.0, nu=2.5) + WhiteKernel(noise_level=1e-6)
    gp = GaussianProcessRegressor(kernel=kernel, normalize_y=True, random_state=seed)

    for _ in range(n_iter):
        gp.fit(X, y)

        grid = np.linspace(low, high, 2500).reshape(-1, 1)
        mu, std = gp.predict(grid, return_std=True)
        y_best = float(np.min(y))
        ei = expected_improvement(mu, std, y_best)

        x_next = grid[int(np.argmax(ei))]
        y_next = float(objective(x_next.reshape(1, 1)).ravel()[0])

        X = np.vstack([X, x_next.reshape(1, 1)])
        y = np.append(y, y_next)

    best_idx = int(np.argmin(y))
    return BOResult(X=X, y=y, best_x=float(X[best_idx, 0]), best_y=float(y[best_idx]))


def plot_bo(result: BOResult, bounds: Tuple[float, float], outdir: Path) -> None:
    low, high = bounds
    grid = np.linspace(low, high, 1000).reshape(-1, 1)
    y_true = objective(grid)

    plt.figure(figsize=(8.5, 4.8))
    plt.plot(grid, y_true, label="Objective", linewidth=1.8)
    plt.scatter(result.X, result.y, s=22, alpha=0.75, label="Samples")
    plt.scatter([result.best_x], [result.best_y], s=60, marker="*", label="Best", zorder=5)
    plt.xlabel("x")
    plt.ylabel("f(x)")
    plt.title("Bayesian Optimization with GP")
    plt.grid(alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(outdir / "bo_samples.png", dpi=180)



def main() -> None:
    parser = argparse.ArgumentParser(description="1D GP Bayesian Optimization demo")
    parser.add_argument("--low", type=float, default=-2.5)
    parser.add_argument("--high", type=float, default=2.5)
    parser.add_argument("--init", type=int, default=5)
    parser.add_argument("--iters", type=int, default=25)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--outdir", type=str, default="outputs_bo_gp")
    args = parser.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    result = bayesian_optimization(
        bounds=(args.low, args.high),
        n_init=args.init,
        n_iter=args.iters,
        seed=args.seed,
    )

    plot_bo(result, (args.low, args.high), outdir)

    print("Best x:", result.best_x)
    print("Best f(x):", result.best_y)
    print("Saved figure:", (outdir / "bo_samples.png").resolve())


if __name__ == "__main__":
    main()
