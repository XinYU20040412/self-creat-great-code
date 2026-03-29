"""Gaussian Mixture Model clustering via EM (from scratch).

This implementation is intentionally explicit so beginners can reproduce the
math and coding details of EM for GMM.

Usage:
    python 高斯混合_EM.py --k 3 --iters 120 --seed 42
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import List

import matplotlib.pyplot as plt
import numpy as np


Array = np.ndarray


@dataclass
class GMMResult:
    weights: Array
    means: Array
    covs: Array
    responsibilities: Array
    loglik_history: List[float]



def make_demo_data(seed: int = 42) -> Array:
    rng = np.random.default_rng(seed)
    x1 = rng.multivariate_normal([0.0, 0.0], [[0.25, 0.08], [0.08, 0.18]], size=220)
    x2 = rng.multivariate_normal([2.8, 3.2], [[0.30, -0.05], [-0.05, 0.20]], size=240)
    x3 = rng.multivariate_normal([-2.6, 2.7], [[0.35, 0.06], [0.06, 0.35]], size=240)
    return np.vstack([x1, x2, x3])



def gaussian_pdf(X: Array, mean: Array, cov: Array) -> Array:
    d = X.shape[1]
    cov_reg = cov + 1e-8 * np.eye(d)
    inv_cov = np.linalg.inv(cov_reg)
    det_cov = np.linalg.det(cov_reg)

    diff = X - mean
    exponent = -0.5 * np.sum((diff @ inv_cov) * diff, axis=1)
    norm_const = np.sqrt(((2.0 * np.pi) ** d) * det_cov)
    return np.exp(exponent) / (norm_const + 1e-15)



def fit_gmm_em(X: Array, k: int, max_iters: int, tol: float, seed: int) -> GMMResult:
    n, d = X.shape
    rng = np.random.default_rng(seed)

    idx = rng.choice(n, size=k, replace=False)
    means = X[idx].copy()
    covs = np.array([np.cov(X.T) + 1e-6 * np.eye(d) for _ in range(k)])
    weights = np.full(k, 1.0 / k)

    resp = np.zeros((n, k), dtype=float)
    loglik_history: List[float] = []

    for _ in range(max_iters):
        for j in range(k):
            resp[:, j] = weights[j] * gaussian_pdf(X, means[j], covs[j])

        row_sum = np.sum(resp, axis=1, keepdims=True) + 1e-15
        resp = resp / row_sum

        loglik = float(np.sum(np.log(row_sum)))
        loglik_history.append(loglik)

        nk = np.sum(resp, axis=0) + 1e-12
        weights = nk / n

        for j in range(k):
            means[j] = np.sum(resp[:, [j]] * X, axis=0) / nk[j]
            diff = X - means[j]
            covs[j] = (resp[:, [j]] * diff).T @ diff / nk[j]
            covs[j] += 1e-6 * np.eye(d)

        if len(loglik_history) > 1 and abs(loglik_history[-1] - loglik_history[-2]) < tol:
            break

    return GMMResult(weights=weights, means=means, covs=covs, responsibilities=resp, loglik_history=loglik_history)



def plot_result(X: Array, result: GMMResult, outdir: Path) -> None:
    labels = np.argmax(result.responsibilities, axis=1)

    plt.figure(figsize=(6.4, 5.6))
    for c in np.unique(labels):
        pts = X[labels == c]
        plt.scatter(pts[:, 0], pts[:, 1], s=14, alpha=0.6, label=f"cluster {int(c)}")

    plt.scatter(result.means[:, 0], result.means[:, 1], marker="X", s=120, c="black", label="means")
    plt.title("GMM-EM clustering (from scratch)")
    plt.xlabel("x1")
    plt.ylabel("x2")
    plt.grid(alpha=0.2)
    plt.legend()
    plt.tight_layout()
    plt.savefig(outdir / "gmm_em_clusters.png", dpi=180)

    plt.figure(figsize=(6.4, 4.2))
    plt.plot(result.loglik_history, linewidth=1.7)
    plt.title("EM log-likelihood")
    plt.xlabel("iteration")
    plt.ylabel("log-likelihood")
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(outdir / "gmm_em_loglik.png", dpi=180)



def main() -> None:
    parser = argparse.ArgumentParser(description="GMM EM from scratch")
    parser.add_argument("--k", type=int, default=3)
    parser.add_argument("--iters", type=int, default=120)
    parser.add_argument("--tol", type=float, default=1e-5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--outdir", type=str, default="outputs_gmm_em")
    args = parser.parse_args()

    X = make_demo_data(seed=args.seed)

    result = fit_gmm_em(
        X=X,
        k=args.k,
        max_iters=args.iters,
        tol=args.tol,
        seed=args.seed,
    )

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    plot_result(X, result, outdir)

    print("Final weights:", np.round(result.weights, 4))
    print("Final means:\n", np.round(result.means, 4))
    print("Saved to:", outdir.resolve())


if __name__ == "__main__":
    main()
