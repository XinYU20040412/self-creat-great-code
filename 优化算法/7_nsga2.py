"""NSGA-II demo for continuous multi-objective optimization.

Implemented features:
- Fast non-dominated sorting
- Crowding distance
- Binary tournament selection
- SBX crossover + polynomial mutation

Default problem is ZDT1 (minimization, Pareto front known).

Usage:
    python 7_nsga2.py --generations 200 --pop 120
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path
from typing import List, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np


Array = np.ndarray


@dataclass
class NSGA2Result:
    population: Array
    objectives: Array
    fronts: List[List[int]]


def zdt1(x: Array) -> Tuple[float, float]:
    f1 = x[0]
    g = 1.0 + 9.0 * np.sum(x[1:]) / (x.size - 1)
    f2 = g * (1.0 - np.sqrt(f1 / g))
    return float(f1), float(f2)


def dominates(a: Sequence[float], b: Sequence[float]) -> bool:
    return all(x <= y for x, y in zip(a, b)) and any(x < y for x, y in zip(a, b))


def fast_non_dominated_sort(objs: Array) -> List[List[int]]:
    n = len(objs)
    S = [[] for _ in range(n)]
    dom_count = np.zeros(n, dtype=int)
    fronts: List[List[int]] = [[]]

    for p in range(n):
        for q in range(n):
            if p == q:
                continue
            if dominates(objs[p], objs[q]):
                S[p].append(q)
            elif dominates(objs[q], objs[p]):
                dom_count[p] += 1
        if dom_count[p] == 0:
            fronts[0].append(p)

    i = 0
    while i < len(fronts) and fronts[i]:
        next_front: List[int] = []
        for p in fronts[i]:
            for q in S[p]:
                dom_count[q] -= 1
                if dom_count[q] == 0:
                    next_front.append(q)
        i += 1
        if next_front:
            fronts.append(next_front)

    return fronts


def crowding_distance(front: List[int], objs: Array) -> Array:
    if not front:
        return np.array([], dtype=float)
    m = objs.shape[1]
    dist = np.zeros(len(front), dtype=float)
    front_objs = objs[front]

    for obj_idx in range(m):
        order = np.argsort(front_objs[:, obj_idx])
        dist[order[0]] = np.inf
        dist[order[-1]] = np.inf

        fmin = front_objs[order[0], obj_idx]
        fmax = front_objs[order[-1], obj_idx]
        if fmax - fmin < 1e-14:
            continue

        for k in range(1, len(front) - 1):
            prev_val = front_objs[order[k - 1], obj_idx]
            next_val = front_objs[order[k + 1], obj_idx]
            dist[order[k]] += (next_val - prev_val) / (fmax - fmin)

    return dist


def sbx_crossover(p1: Array, p2: Array, eta: float, rng: np.random.Generator) -> Tuple[Array, Array]:
    n = p1.size
    c1 = p1.copy()
    c2 = p2.copy()

    for i in range(n):
        u = rng.random()
        if u <= 0.5:
            beta = (2.0 * u) ** (1.0 / (eta + 1.0))
        else:
            beta = (1.0 / (2.0 * (1.0 - u))) ** (1.0 / (eta + 1.0))

        c1[i] = 0.5 * ((1 + beta) * p1[i] + (1 - beta) * p2[i])
        c2[i] = 0.5 * ((1 - beta) * p1[i] + (1 + beta) * p2[i])

    return np.clip(c1, 0.0, 1.0), np.clip(c2, 0.0, 1.0)


def polynomial_mutation(x: Array, eta: float, p_mut: float, rng: np.random.Generator) -> Array:
    y = x.copy()
    n = y.size
    for i in range(n):
        if rng.random() > p_mut:
            continue
        u = rng.random()
        if u < 0.5:
            delta = (2.0 * u) ** (1.0 / (eta + 1.0)) - 1.0
        else:
            delta = 1.0 - (2.0 * (1.0 - u)) ** (1.0 / (eta + 1.0))
        y[i] = np.clip(y[i] + delta, 0.0, 1.0)
    return y


def evaluate_population(pop: Array) -> Array:
    return np.array([zdt1(x) for x in pop], dtype=float)


def rank_and_crowding(objs: Array) -> Tuple[Array, Array, List[List[int]]]:
    fronts = fast_non_dominated_sort(objs)
    rank = np.full(len(objs), fill_value=np.inf)
    crowd = np.zeros(len(objs), dtype=float)

    for i, front in enumerate(fronts):
        rank[front] = i
        cd = crowding_distance(front, objs)
        for idx_in_front, idx in enumerate(front):
            crowd[idx] = cd[idx_in_front]

    return rank, crowd, fronts


def tournament_select(rank: Array, crowd: Array, rng: np.random.Generator) -> int:
    i, j = rng.integers(0, len(rank), size=2)
    if rank[i] < rank[j]:
        return int(i)
    if rank[j] < rank[i]:
        return int(j)
    if crowd[i] > crowd[j]:
        return int(i)
    if crowd[j] > crowd[i]:
        return int(j)
    return int(i if rng.random() < 0.5 else j)


def run_nsga2(
    n_var: int,
    pop_size: int,
    generations: int,
    eta_c: float,
    eta_m: float,
    p_c: float,
    seed: int,
) -> NSGA2Result:
    rng = np.random.default_rng(seed)

    pop = rng.random((pop_size, n_var))
    objs = evaluate_population(pop)

    for _ in range(generations):
        rank, crowd, _ = rank_and_crowding(objs)

        offspring = []
        while len(offspring) < pop_size:
            p1 = pop[tournament_select(rank, crowd, rng)]
            p2 = pop[tournament_select(rank, crowd, rng)]

            if rng.random() < p_c:
                c1, c2 = sbx_crossover(p1, p2, eta=eta_c, rng=rng)
            else:
                c1, c2 = p1.copy(), p2.copy()

            p_mut = 1.0 / n_var
            c1 = polynomial_mutation(c1, eta=eta_m, p_mut=p_mut, rng=rng)
            c2 = polynomial_mutation(c2, eta=eta_m, p_mut=p_mut, rng=rng)
            offspring.extend([c1, c2])

        offspring = np.array(offspring[:pop_size], dtype=float)
        off_objs = evaluate_population(offspring)

        combined = np.vstack([pop, offspring])
        combined_objs = np.vstack([objs, off_objs])

        fronts = fast_non_dominated_sort(combined_objs)

        new_pop = []
        for front in fronts:
            if len(new_pop) + len(front) <= pop_size:
                new_pop.extend(front)
            else:
                cd = crowding_distance(front, combined_objs)
                order = np.argsort(-cd)
                remain = pop_size - len(new_pop)
                new_pop.extend([front[i] for i in order[:remain]])
                break

        pop = combined[new_pop]
        objs = combined_objs[new_pop]

    final_fronts = fast_non_dominated_sort(objs)
    return NSGA2Result(population=pop, objectives=objs, fronts=final_fronts)


def main() -> None:
    parser = argparse.ArgumentParser(description="NSGA-II for ZDT1")
    parser.add_argument("--n_var", type=int, default=30)
    parser.add_argument("--pop", type=int, default=120)
    parser.add_argument("--generations", type=int, default=200)
    parser.add_argument("--eta_c", type=float, default=15.0)
    parser.add_argument("--eta_m", type=float, default=20.0)
    parser.add_argument("--p_c", type=float, default=0.9)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--outdir", type=str, default="outputs_nsga2")
    args = parser.parse_args()

    result = run_nsga2(
        n_var=args.n_var,
        pop_size=args.pop,
        generations=args.generations,
        eta_c=args.eta_c,
        eta_m=args.eta_m,
        p_c=args.p_c,
        seed=args.seed,
    )

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    csv_path = outdir / "pareto_points.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["f1", "f2"])
        for i in result.fronts[0]:
            writer.writerow(result.objectives[i].tolist())

    plt.figure(figsize=(6.2, 5.0))
    plt.scatter(result.objectives[:, 0], result.objectives[:, 1], s=18, alpha=0.45, label="Population")
    front0 = np.array([result.objectives[i] for i in result.fronts[0]])
    plt.scatter(front0[:, 0], front0[:, 1], s=24, alpha=0.9, label="Front 1")
    plt.xlabel("f1")
    plt.ylabel("f2")
    plt.title("NSGA-II on ZDT1")
    plt.legend()
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(outdir / "nsga2_pareto.png", dpi=180)

    print("First front size:", len(result.fronts[0]))
    print("Saved pareto points:", csv_path.resolve())


if __name__ == "__main__":
    main()
