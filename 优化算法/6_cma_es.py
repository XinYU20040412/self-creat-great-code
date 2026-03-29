"""CMA-ES optimizer demo.

This script implements a compact but practical CMA-ES optimizer for
continuous black-box optimization.

Usage examples:
    python 6_cma_es.py --func rastrigin --dim 10 --iters 300
    python 6_cma_es.py --func ackley --dim 20 --seed 7
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np


Array = np.ndarray


def sphere(x: Array) -> float:
    return float(np.sum(x * x))


def rastrigin(x: Array) -> float:
    n = x.size
    return float(10.0 * n + np.sum(x * x - 10.0 * np.cos(2.0 * np.pi * x)))


def ackley(x: Array) -> float:
    n = x.size
    s1 = np.sum(x * x) / n
    s2 = np.sum(np.cos(2.0 * np.pi * x)) / n
    return float(-20.0 * np.exp(-0.2 * np.sqrt(s1)) - np.exp(s2) + 20.0 + np.e)


BENCHMARKS: Dict[str, Callable[[Array], float]] = {
    "sphere": sphere,
    "rastrigin": rastrigin,
    "ackley": ackley,
}


@dataclass
class CMAESResult:
    best_x: Array
    best_f: float
    history_best: List[float]


def _default_bounds(dim: int, func_name: str) -> Tuple[Array, Array]:
    if func_name == "sphere":
        lo, hi = -5.0, 5.0
    elif func_name == "rastrigin":
        lo, hi = -5.12, 5.12
    else:
        lo, hi = -32.0, 32.0
    return np.full(dim, lo, dtype=float), np.full(dim, hi, dtype=float)


def cma_es_optimize(
    objective: Callable[[Array], float],
    dim: int,
    lower: Array,
    upper: Array,
    sigma0: float = 0.3,
    population_size: int | None = None,
    max_iters: int = 300,
    seed: int = 42,
) -> CMAESResult:
    rng = np.random.default_rng(seed)

    n = dim
    lam = population_size if population_size is not None else 4 + int(3 * np.log(n))
    mu = lam // 2

    weights = np.log(mu + 0.5) - np.log(np.arange(1, mu + 1))
    weights = weights / np.sum(weights)
    mueff = 1.0 / np.sum(weights**2)

    cc = (4.0 + mueff / n) / (n + 4.0 + 2.0 * mueff / n)
    cs = (mueff + 2.0) / (n + mueff + 5.0)
    c1 = 2.0 / ((n + 1.3) ** 2 + mueff)
    cmu = min(
        1.0 - c1,
        2.0 * (mueff - 2.0 + 1.0 / mueff) / ((n + 2.0) ** 2 + mueff),
    )
    damps = 1.0 + 2.0 * max(0.0, np.sqrt((mueff - 1.0) / (n + 1.0)) - 1.0) + cs

    mean = rng.uniform(lower, upper)
    sigma = sigma0 * np.mean(upper - lower)

    C = np.eye(n)
    B = np.eye(n)
    D = np.ones(n)
    invsqrtC = np.eye(n)

    pc = np.zeros(n)
    ps = np.zeros(n)
    chi_n = np.sqrt(n) * (1.0 - 1.0 / (4.0 * n) + 1.0 / (21.0 * n**2))

    best_x = mean.copy()
    best_f = objective(best_x)
    history_best: List[float] = [best_f]

    eigeneval = 0
    for gen in range(1, max_iters + 1):
        arz = rng.normal(size=(lam, n))
        BD = B * D
        ary = arz @ BD.T
        arx = mean + sigma * ary
        arx = np.clip(arx, lower, upper)

        fitness = np.array([objective(x) for x in arx], dtype=float)
        idx = np.argsort(fitness)

        if fitness[idx[0]] < best_f:
            best_f = float(fitness[idx[0]])
            best_x = arx[idx[0]].copy()

        mean_old = mean.copy()
        mean = np.dot(weights, arx[idx[:mu]])
        y_k = ary[idx[:mu]]
        y_w = np.dot(weights, y_k)

        diff = (mean - mean_old) / sigma
        ps = (1.0 - cs) * ps + np.sqrt(cs * (2.0 - cs) * mueff) * (invsqrtC @ diff)

        norm_ps = np.linalg.norm(ps)
        hsig = int(norm_ps / np.sqrt(1.0 - (1.0 - cs) ** (2.0 * gen)) < (1.4 + 2.0 / (n + 1.0)) * chi_n)
        pc = (1.0 - cc) * pc + hsig * np.sqrt(cc * (2.0 - cc) * mueff) * diff

        rank_mu = np.zeros((n, n))
        for w, y in zip(weights, y_k):
            rank_mu += w * np.outer(y, y)

        C = (
            (1.0 - c1 - cmu + (1 - hsig) * c1 * cc * (2.0 - cc)) * C
            + c1 * np.outer(pc, pc)
            + cmu * rank_mu
        )

        sigma *= np.exp((cs / damps) * (norm_ps / chi_n - 1.0))

        if gen - eigeneval > max(1, int(1.0 / (10.0 * (c1 + cmu) * n))):
            eigeneval = gen
            C = np.triu(C) + np.triu(C, 1).T
            eigvals, B = np.linalg.eigh(C)
            eigvals = np.maximum(eigvals, 1e-20)
            D = np.sqrt(eigvals)
            invsqrtC = B @ np.diag(1.0 / D) @ B.T

        history_best.append(best_f)

    return CMAESResult(best_x=best_x, best_f=best_f, history_best=history_best)


def main() -> None:
    parser = argparse.ArgumentParser(description="CMA-ES optimizer demo")
    parser.add_argument("--func", choices=sorted(BENCHMARKS.keys()), default="rastrigin")
    parser.add_argument("--dim", type=int, default=10)
    parser.add_argument("--iters", type=int, default=300)
    parser.add_argument("--sigma0", type=float, default=0.3)
    parser.add_argument("--pop", type=int, default=0, help="0 means auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--outdir", type=str, default="outputs_cmaes")
    args = parser.parse_args()

    objective = BENCHMARKS[args.func]
    lower, upper = _default_bounds(args.dim, args.func)

    result = cma_es_optimize(
        objective=objective,
        dim=args.dim,
        lower=lower,
        upper=upper,
        sigma0=args.sigma0,
        population_size=args.pop if args.pop > 0 else None,
        max_iters=args.iters,
        seed=args.seed,
    )

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    info = {
        "function": args.func,
        "dim": args.dim,
        "iters": args.iters,
        "seed": args.seed,
        "best_f": result.best_f,
        "best_x": result.best_x.tolist(),
    }
    (outdir / "cmaes_result.json").write_text(json.dumps(info, indent=2), encoding="utf-8")

    plt.figure(figsize=(8, 4.5))
    plt.plot(result.history_best, linewidth=1.8)
    plt.yscale("log")
    plt.xlabel("Generation")
    plt.ylabel("Best objective (log scale)")
    plt.title(f"CMA-ES on {args.func}")
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(outdir / "cmaes_convergence.png", dpi=180)

    print("Best objective:", result.best_f)
    print("Best x:", result.best_x)
    print("Saved to:", outdir.resolve())


if __name__ == "__main__":
    main()
