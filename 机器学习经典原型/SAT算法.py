"""Segment-thickening rectangle intersection via SAT.

This module keeps the original public function names while improving:
1) input robustness
2) numerical stability
3) code readability and reusability

Backwards-compatible functions:
    - compute_rectangle_vertices(...)
    - rectangles_intersect(p1, p2)
"""

from __future__ import annotations

from typing import Sequence, Tuple

import numpy as np


Array = np.ndarray
Point = Sequence[float]
Segment = Sequence[Point]


def _shrink_ratio(mode: int) -> float:
    """Return shrink ratio based on the original calibration constants."""
    if mode == 0:
        return (341.0 - 27.5) / (341.0 - 55.0)
    return (220.0 - 27.5) / (220.0 - 55.0)


def compute_rectangle_vertices(
    x1_: float,
    y1_: float,
    x2_: float,
    y2_: float,
    i: int,
    width: float = 0.3,
) -> Array:
    """Build a thin rectangle around a segment with configurable shrink ratio.

    The rectangle centerline is shrunk using the same formulas as the old code.
    """
    start = np.array([x1_, y1_], dtype=float)
    end = np.array([x2_, y2_], dtype=float)
    k = _shrink_ratio(i)

    p1 = end - k * (end - start)
    p2 = start + k * (end - start)
    direction = p2 - p1
    length = np.linalg.norm(direction)

    if length < 1e-12:
        # Degenerate segment fallback: use a tiny axis-aligned square.
        half = width / 2.0
        x, y = p1
        return np.array(
            [
                [x - half, y + half],
                [x + half, y + half],
                [x + half, y - half],
                [x - half, y - half],
            ],
            dtype=float,
        )

    normal = np.array([-direction[1], direction[0]], dtype=float) / length
    offset = (width / 2.0) * normal

    vertices = np.array(
        [
            p1 + offset,
            p2 + offset,
            p2 - offset,
            p1 - offset,
        ],
        dtype=float,
    )
    return vertices


def get_polygon_edges(vertices: Array) -> list[Tuple[Array, Array]]:
    return [(vertices[i], vertices[(i + 1) % len(vertices)]) for i in range(len(vertices))]


def project_polygon(vertices: Array, axis: Array) -> Tuple[float, float]:
    projections = vertices @ axis
    return float(np.min(projections)), float(np.max(projections))


def overlap_on_projection(min1: float, max1: float, min2: float, max2: float, eps: float = 1e-12) -> bool:
    return (max1 + eps >= min2) and (max2 + eps >= min1)


def polygons_intersect_sat(poly_a: Array, poly_b: Array) -> bool:
    """Check polygon intersection using the Separating Axis Theorem."""
    edges = get_polygon_edges(poly_a) + get_polygon_edges(poly_b)

    for p_start, p_end in edges:
        edge = p_end - p_start
        axis = np.array([-edge[1], edge[0]], dtype=float)
        norm = np.linalg.norm(axis)
        if norm < 1e-12:
            continue
        axis = axis / norm

        min1, max1 = project_polygon(poly_a, axis)
        min2, max2 = project_polygon(poly_b, axis)
        if not overlap_on_projection(min1, max1, min2, max2):
            return False
    return True


def rectangles_intersect(
    p1: Segment,
    p2: Segment,
    width: float = 0.3,
    mode1: int = 0,
    mode2: int = 0,
) -> bool:
    """Backward-compatible API to test two thickened segments intersection."""
    v1 = compute_rectangle_vertices(p1[0][0], p1[0][1], p1[1][0], p1[1][1], mode1, width=width)
    v2 = compute_rectangle_vertices(p2[0][0], p2[0][1], p2[1][0], p2[1][1], mode2, width=width)
    return polygons_intersect_sat(v1, v2)


if __name__ == "__main__":
    seg1 = [(1.0, 1.0), (2.0, 2.0)]
    seg2 = [(1.5, 1.5), (2.5, 2.5)]
    print("Intersect:", rectangles_intersect(seg1, seg2))
