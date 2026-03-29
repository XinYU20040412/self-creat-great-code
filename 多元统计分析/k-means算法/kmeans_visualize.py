#!/usr/bin/env python3
"""K-means iterative visualization script.

Features:
1) Built-in datasets (iris, blobs, moons)
2) K-means from scratch with trace recording
3) Export frames, GIF, final figure, inertia curve and optional PPTX

Examples:
    python kmeans_visualize.py --dataset iris --n_clusters 3
    python kmeans_visualize.py --dataset blobs --n_clusters 4 --seed 7
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import List, Tuple

import imageio
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn import datasets
from sklearn.datasets import make_moons
from sklearn.decomposition import PCA


def default_output_dir() -> Path:
    return Path(__file__).resolve().parent / "outputs_kmeans"


def load_dataset(name: str, seed: int) -> Tuple[np.ndarray, List[str], str]:
    if name == "iris":
        data = datasets.load_iris()
        X = data.data
        feature_names = list(data.feature_names)
        desc = "iris"
    elif name == "blobs":
        X, _ = datasets.make_blobs(
            n_samples=320,
            centers=4,
            cluster_std=0.65,
            random_state=seed,
        )
        feature_names = ["x", "y"]
        desc = "blobs"
    elif name == "moons":
        X, _ = make_moons(n_samples=320, noise=0.08, random_state=seed)
        feature_names = ["x", "y"]
        desc = "moons"
    else:
        raise ValueError(f"Unknown dataset: {name}")
    return X.astype(float), feature_names, desc


def save_csv(X: np.ndarray, feature_names: List[str], path: Path) -> None:
    if len(feature_names) != X.shape[1]:
        feature_names = [f"f{i + 1}" for i in range(X.shape[1])]
    pd.DataFrame(X, columns=feature_names).to_csv(path, index=False)


def kmeans_trace(
    X: np.ndarray,
    n_clusters: int,
    max_iter: int,
    tol: float,
    seed: int,
) -> Tuple[List[Tuple[np.ndarray, np.ndarray]], List[float]]:
    """Run K-means and keep all intermediate states for visualization."""
    rng = np.random.default_rng(seed)
    n_samples = X.shape[0]

    init_idx = rng.choice(n_samples, n_clusters, replace=False)
    centers = X[init_idx].copy()

    history: List[Tuple[np.ndarray, np.ndarray]] = []
    inertia_hist: List[float] = []

    for _ in range(max_iter):
        dists = np.linalg.norm(X[:, None, :] - centers[None, :, :], axis=2)
        labels = np.argmin(dists, axis=1)
        inertia = float(np.sum((X - centers[labels]) ** 2))

        history.append((centers.copy(), labels.copy()))
        inertia_hist.append(inertia)

        new_centers = np.zeros_like(centers)
        for k in range(n_clusters):
            members = X[labels == k]
            if members.size == 0:
                new_centers[k] = X[rng.integers(0, n_samples)]
            else:
                new_centers[k] = np.mean(members, axis=0)

        if np.linalg.norm(new_centers - centers) <= tol:
            centers = new_centers
            dists = np.linalg.norm(X[:, None, :] - centers[None, :, :], axis=2)
            labels = np.argmin(dists, axis=1)
            inertia = float(np.sum((X - centers[labels]) ** 2))
            history.append((centers.copy(), labels.copy()))
            inertia_hist.append(inertia)
            break

        centers = new_centers

    return history, inertia_hist


def plot_iteration(
    X2d: np.ndarray,
    centers2d: np.ndarray,
    labels: np.ndarray,
    outpath: Path,
    title: str,
) -> None:
    plt.figure(figsize=(6.2, 6.2))
    n_clusters = centers2d.shape[0]
    colors = plt.cm.tab10(np.arange(n_clusters))

    for k in range(n_clusters):
        pts = X2d[labels == k]
        plt.scatter(pts[:, 0], pts[:, 1], s=20, color=colors[k], alpha=0.62)
        plt.scatter(
            centers2d[k, 0],
            centers2d[k, 1],
            marker="X",
            s=220,
            color=colors[k],
            edgecolor="black",
            linewidth=0.8,
        )

    plt.title(title)
    plt.xlabel("component 1")
    plt.ylabel("component 2")
    plt.grid(alpha=0.2)
    plt.tight_layout()
    plt.savefig(outpath, dpi=180)
    plt.close()


def make_gif(frame_paths: List[Path], gif_path: Path, fps: int) -> None:
    images = [imageio.v2.imread(str(p)) for p in frame_paths]
    imageio.mimsave(str(gif_path), images, fps=fps)


def build_pptx(title: str, image_paths: List[Path], out_pptx: Path) -> None:
    try:
        from pptx import Presentation
        from pptx.util import Inches
    except Exception:
        print("python-pptx is not installed. Skip pptx generation.")
        return

    prs = Presentation()
    slide = prs.slides.add_slide(prs.slide_layouts[0])
    slide.shapes.title.text = title

    for img in image_paths:
        slide = prs.slides.add_slide(prs.slide_layouts[5])
        slide.shapes.add_picture(str(img), Inches(0.8), Inches(0.9), width=Inches(8.5))

    prs.save(str(out_pptx))


def main() -> None:
    parser = argparse.ArgumentParser(description="K-means trace visualizer")
    parser.add_argument("--dataset", choices=["iris", "blobs", "moons"], default="iris")
    parser.add_argument("--n_clusters", type=int, default=3)
    parser.add_argument("--max_iter", type=int, default=50)
    parser.add_argument("--tol", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fps", type=int, default=2)
    parser.add_argument("--target", type=str, default=str(default_output_dir()))
    parser.add_argument("--save_pptx", action="store_true")
    args = parser.parse_args()

    target = Path(args.target)
    target.mkdir(parents=True, exist_ok=True)

    X, feature_names, desc = load_dataset(args.dataset, args.seed)
    save_csv(X, feature_names, target / f"data_{desc}.csv")

    if X.shape[1] > 2:
        X2d = PCA(n_components=2, random_state=args.seed).fit_transform(X)
    else:
        X2d = X.copy()

    history, inertia_hist = kmeans_trace(
        X2d,
        n_clusters=args.n_clusters,
        max_iter=args.max_iter,
        tol=args.tol,
        seed=args.seed,
    )

    frame_paths: List[Path] = []
    for i, (centers, labels) in enumerate(history):
        frame = target / f"frame_{i:03d}.png"
        plot_iteration(X2d, centers, labels, frame, title=f"Iter {i}")
        frame_paths.append(frame)

    gif_path = target / "kmeans_animation.gif"
    make_gif(frame_paths, gif_path, fps=args.fps)

    final_png = target / "kmeans_final.png"
    if frame_paths:
        shutil.copy(frame_paths[-1], final_png)

    plt.figure(figsize=(7.0, 4.0))
    plt.plot(inertia_hist, marker="o", linewidth=1.4)
    plt.title("K-means inertia per iteration")
    plt.xlabel("iteration")
    plt.ylabel("inertia")
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(target / "kmeans_inertia.png", dpi=180)
    plt.close()

    result_info = {
        "dataset": desc,
        "n_clusters": args.n_clusters,
        "seed": args.seed,
        "iterations_recorded": len(history),
        "final_inertia": inertia_hist[-1] if inertia_hist else None,
    }
    (target / "kmeans_summary.json").write_text(json.dumps(result_info, indent=2), encoding="utf-8")

    if args.save_pptx:
        build_pptx(
            title=f"K-means Demo - {desc}",
            image_paths=[final_png, target / "kmeans_inertia.png"],
            out_pptx=target / "kmeans_result.pptx",
        )

    print("Done. Outputs saved to", target.resolve())


if __name__ == "__main__":
    main()
