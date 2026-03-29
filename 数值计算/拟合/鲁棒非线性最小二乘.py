"""Robust nonlinear least squares fitting demo.

Compares ordinary least squares and robust losses in SciPy:
- linear (ordinary LS)
- soft_l1 (robust)
- huber (robust)

Usage:
    python 鲁棒非线性最小二乘.py --seed 42
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Dict

import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import least_squares


Array = np.ndarray


@dataclass
class FitResult:
    params: Array
    rmse: float



def model(x: Array, p: Array) -> Array:
    a, b, c = p
    return a * np.exp(b * x) + c



def residuals(p: Array, x: Array, y: Array) -> Array:
    return model(x, p) - y



def make_data(seed: int = 42) -> tuple[Array, Array, Array]:
    rng = np.random.default_rng(seed)
    x = np.linspace(0.0, 4.0, 70)

    p_true = np.array([2.3, 0.85, 0.4])
    y_clean = model(x, p_true)
    y = y_clean + rng.normal(scale=0.22, size=x.shape)

    idx = rng.choice(len(x), size=8, replace=False)
    y[idx] += rng.normal(loc=2.8, scale=0.8, size=idx.shape[0])

    return x, y, y_clean



def fit_all(x: Array, y: Array) -> Dict[str, FitResult]:
    init = np.array([1.0, 0.5, 0.0])

    out: Dict[str, FitResult] = {}
    for loss_name in ["linear", "soft_l1", "huber"]:
        res = least_squares(
            residuals,
            x0=init,
            args=(x, y),
            loss=loss_name,
            f_scale=0.5,
            max_nfev=4000,
        )
        pred = model(x, res.x)
        rmse = float(np.sqrt(np.mean((pred - y) ** 2)))
        out[loss_name] = FitResult(params=res.x.copy(), rmse=rmse)

    return out



def main() -> None:
    parser = argparse.ArgumentParser(description="Robust nonlinear least squares demo")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--outdir", type=str, default="outputs_robust_lsq")
    args = parser.parse_args()

    x, y, y_clean = make_data(seed=args.seed)
    results = fit_all(x, y)

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    x_dense = np.linspace(np.min(x), np.max(x), 300)
    plt.figure(figsize=(8.0, 4.8))
    plt.scatter(x, y, s=20, alpha=0.65, label="observed with outliers")
    plt.plot(x_dense, model(x_dense, np.array([2.3, 0.85, 0.4])), linewidth=1.7, label="ground truth")

    for name, r in results.items():
        plt.plot(x_dense, model(x_dense, r.params), linewidth=1.6, label=f"{name} (rmse={r.rmse:.3f})")

    plt.xlabel("x")
    plt.ylabel("y")
    plt.title("Nonlinear least squares: ordinary vs robust losses")
    plt.grid(alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(outdir / "robust_nonlinear_fit.png", dpi=180)

    for name, r in results.items():
        print(f"{name:8s} params={np.round(r.params, 4)}, rmse={r.rmse:.4f}")
    print("Saved to:", outdir.resolve())


if __name__ == "__main__":
    main()
