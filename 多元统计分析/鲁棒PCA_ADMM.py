"""Robust PCA via Inexact ALM / ADMM.

Problem:
    minimize ||L||_* + lambda * ||S||_1
    subject to M = L + S

This script includes a synthetic demo to verify decomposition quality.

Usage:
    python 鲁棒PCA_ADMM.py --m 80 --n 60 --rank 4 --sparsity 0.08
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

import matplotlib.pyplot as plt
import numpy as np


Array = np.ndarray


@dataclass
class RPCAResult:
    L: Array
    S: Array
    errors: List[float]



def soft_threshold(X: Array, tau: float) -> Array:
    return np.sign(X) * np.maximum(np.abs(X) - tau, 0.0)



def svd_threshold(X: Array, tau: float) -> Array:
    U, s, Vt = np.linalg.svd(X, full_matrices=False)
    s_shrink = np.maximum(s - tau, 0.0)
    return (U * s_shrink) @ Vt



def robust_pca(
    M: Array,
    lamb: float | None = None,
    mu: float | None = None,
    rho: float = 1.5,
    max_iters: int = 500,
    tol: float = 1e-7,
) -> RPCAResult:
    m, n = M.shape
    if lamb is None:
        lamb = 1.0 / np.sqrt(max(m, n))

    norm2 = np.linalg.norm(M, 2)
    norm_inf = np.linalg.norm(M.ravel(), np.inf) / lamb
    dual_norm = max(norm2, norm_inf)
    Y = M / (dual_norm + 1e-15)

    if mu is None:
        mu = 1.25 / (norm2 + 1e-15)

    L = np.zeros_like(M)
    S = np.zeros_like(M)
    errors: List[float] = []

    m_norm = np.linalg.norm(M, "fro") + 1e-15

    for _ in range(max_iters):
        L = svd_threshold(M - S + Y / mu, 1.0 / mu)
        S = soft_threshold(M - L + Y / mu, lamb / mu)

        residual = M - L - S
        err = np.linalg.norm(residual, "fro") / m_norm
        errors.append(float(err))

        if err < tol:
            break

        Y = Y + mu * residual
        mu = mu * rho

    return RPCAResult(L=L, S=S, errors=errors)



def make_synthetic(m: int, n: int, rank: int, sparsity: float, seed: int) -> Tuple[Array, Array, Array]:
    rng = np.random.default_rng(seed)

    U = rng.normal(size=(m, rank))
    V = rng.normal(size=(rank, n))
    L0 = U @ V

    S0 = np.zeros((m, n))
    mask = rng.random((m, n)) < sparsity
    S0[mask] = rng.normal(loc=0.0, scale=8.0, size=np.sum(mask))

    M = L0 + S0
    return M, L0, S0



def main() -> None:
    parser = argparse.ArgumentParser(description="Robust PCA ADMM demo")
    parser.add_argument("--m", type=int, default=80)
    parser.add_argument("--n", type=int, default=60)
    parser.add_argument("--rank", type=int, default=4)
    parser.add_argument("--sparsity", type=float, default=0.08)
    parser.add_argument("--iters", type=int, default=500)
    parser.add_argument("--tol", type=float, default=1e-7)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--outdir", type=str, default="outputs_rpca")
    args = parser.parse_args()

    M, L0, S0 = make_synthetic(args.m, args.n, args.rank, args.sparsity, args.seed)
    result = robust_pca(M, max_iters=args.iters, tol=args.tol)

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    rel_L = np.linalg.norm(result.L - L0, "fro") / (np.linalg.norm(L0, "fro") + 1e-15)
    rel_S = np.linalg.norm(result.S - S0, "fro") / (np.linalg.norm(S0, "fro") + 1e-15)

    plt.figure(figsize=(6.4, 4.0))
    plt.plot(result.errors, linewidth=1.7)
    plt.yscale("log")
    plt.xlabel("iteration")
    plt.ylabel("relative residual (log)")
    plt.title("RPCA ADMM convergence")
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(outdir / "rpca_convergence.png", dpi=180)

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
    axes[0].imshow(M, cmap="viridis", aspect="auto")
    axes[0].set_title("Observed M")
    axes[1].imshow(result.L, cmap="viridis", aspect="auto")
    axes[1].set_title("Recovered L")
    axes[2].imshow(result.S, cmap="viridis", aspect="auto")
    axes[2].set_title("Recovered S")
    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])
    plt.tight_layout()
    plt.savefig(outdir / "rpca_decomposition.png", dpi=180)

    print("Relative error L:", rel_L)
    print("Relative error S:", rel_S)
    print("Saved to:", outdir.resolve())


if __name__ == "__main__":
    main()
