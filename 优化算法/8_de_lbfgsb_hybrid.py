"""Hybrid optimization: Differential Evolution + L-BFGS-B refinement.

This script is a practical template:
1) Use Differential Evolution for global exploration.
2) Use L-BFGS-B from SciPy for local fast refinement.

Usage:
    python 8_de_lbfgsb_hybrid.py --func ackley --dim 20 --gens 250
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import minimize


Array = np.ndarray


def sphere(x: Array) -> float:
    return float(np.sum(x * x))


def rosenbrock(x: Array) -> float:
    return float(np.sum(100.0 * (x[1:] - x[:-1] ** 2) ** 2 + (1.0 - x[:-1]) ** 2))


def rastrigin(x: Array) -> float:
    n = x.size
    return float(10.0 * n + np.sum(x * x - 10.0 * np.cos(2.0 * np.pi * x)))


def ackley(x: Array) -> float:
    n = x.size
    s1 = np.sum(x * x) / n
    s2 = np.sum(np.cos(2.0 * np.pi * x)) / n
    return float(-20.0 * np.exp(-0.2 * np.sqrt(s1)) - np.exp(s2) + 20.0 + np.e)


FUNCTIONS: Dict[str, Callable[[Array], float]] = {
    "sphere": sphere,
    "rosenbrock": rosenbrock,
    "rastrigin": rastrigin,
    "ackley": ackley,
}


@dataclass
class HybridResult:
    de_best_x: Array
    de_best_f: float
    final_x: Array
    final_f: float
    history: List[float]


def bounds_for(func_name: str, dim: int) -> Tuple[Array, Array]:
    if func_name == "sphere":
        low, high = -5.0, 5.0
    elif func_name == "rosenbrock":
        low, high = -3.0, 3.0
    elif func_name == "rastrigin":
        low, high = -5.12, 5.12
    else:
        low, high = -32.0, 32.0
    return np.full(dim, low, dtype=float), np.full(dim, high, dtype=float)


def differential_evolution(
    objective: Callable[[Array], float],
    lower: Array,
    upper: Array,
    pop_size: int,
    generations: int,
    F: float,
    CR: float,
    seed: int,
) -> Tuple[Array, float, List[float]]:
    rng = np.random.default_rng(seed)
    dim = lower.size

    pop = rng.uniform(lower, upper, size=(pop_size, dim))
    fitness = np.array([objective(x) for x in pop], dtype=float)

    best_idx = int(np.argmin(fitness))
    best_x = pop[best_idx].copy()
    best_f = float(fitness[best_idx])
    history = [best_f]

    for _ in range(generations):
        for i in range(pop_size):
            candidates = [j for j in range(pop_size) if j != i]
            r1, r2, r3 = rng.choice(candidates, size=3, replace=False)

            mutant = pop[r1] + F * (pop[r2] - pop[r3])
            mutant = np.clip(mutant, lower, upper)

            trial = pop[i].copy()
            j_rand = int(rng.integers(0, dim))
            for j in range(dim):
                if rng.random() < CR or j == j_rand:
                    trial[j] = mutant[j]

            trial_f = objective(trial)
            if trial_f <= fitness[i]:
                pop[i] = trial
                fitness[i] = trial_f

        gen_best_idx = int(np.argmin(fitness))
        if fitness[gen_best_idx] < best_f:
            best_f = float(fitness[gen_best_idx])
            best_x = pop[gen_best_idx].copy()
        history.append(best_f)

    return best_x, best_f, history


def hybrid_optimize(
    objective: Callable[[Array], float],
    lower: Array,
    upper: Array,
    pop_size: int,
    generations: int,
    F: float,
    CR: float,
    seed: int,
) -> HybridResult:
    de_best_x, de_best_f, history = differential_evolution(
        objective=objective,
        lower=lower,
        upper=upper,
        pop_size=pop_size,
        generations=generations,
        F=F,
        CR=CR,
        seed=seed,
    )

    bounds = list(zip(lower.tolist(), upper.tolist()))
    local = minimize(
        objective,
        x0=de_best_x,
        method="L-BFGS-B",
        bounds=bounds,
        options={"maxiter": 500, "ftol": 1e-12},
    )

    final_x = local.x.copy()
    final_f = float(local.fun)

    return HybridResult(
        de_best_x=de_best_x,
        de_best_f=de_best_f,
        final_x=final_x,
        final_f=final_f,
        history=history,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="DE + L-BFGS-B hybrid optimizer")
    parser.add_argument("--func", choices=sorted(FUNCTIONS.keys()), default="ackley")
    parser.add_argument("--dim", type=int, default=10)
    parser.add_argument("--pop", type=int, default=80)
    parser.add_argument("--gens", type=int, default=220)
    parser.add_argument("--F", type=float, default=0.8)
    parser.add_argument("--CR", type=float, default=0.9)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--outdir", type=str, default="outputs_de_lbfgsb")
    args = parser.parse_args()

    objective = FUNCTIONS[args.func]
    lower, upper = bounds_for(args.func, args.dim)

    result = hybrid_optimize(
        objective=objective,
        lower=lower,
        upper=upper,
        pop_size=args.pop,
        generations=args.gens,
        F=args.F,
        CR=args.CR,
        seed=args.seed,
    )

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    metrics = {
        "function": args.func,
        "dim": args.dim,
        "de_best_f": result.de_best_f,
        "final_best_f": result.final_f,
        "de_best_x": result.de_best_x.tolist(),
        "final_best_x": result.final_x.tolist(),
    }
    (outdir / "hybrid_result.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    plt.figure(figsize=(8, 4.5))
    plt.plot(result.history, linewidth=1.8)
    plt.yscale("log")
    plt.xlabel("Generation")
    plt.ylabel("Best objective (DE stage)")
    plt.title(f"DE stage convergence ({args.func})")
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(outdir / "de_convergence.png", dpi=180)

    print("DE best f:", result.de_best_f)
    print("Final best f after L-BFGS-B:", result.final_f)
    print("Saved to:", outdir.resolve())


if __name__ == "__main__":
    main()
