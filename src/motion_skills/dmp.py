"""Fit and roll out DMP segments, in mm and rotation matrices.

movement_primitives' DMP (Pastor 2009) doesn't scale its forcing term by goal - start, so `scale`
multiplies the forcing weights, start and end per axis: the same as resizing the demo.
"""

from __future__ import annotations

import numpy as np
import pytransform3d.rotations as pr
from movement_primitives.dmp import DMP, CartesianDMP

from .kinematics import matrix_to_ov, ov_to_matrix

DT = 0.01


def _pq(p_mm: np.ndarray, r: np.ndarray) -> np.ndarray:
    return np.concatenate([p_mm / 1000.0, pr.quaternion_from_matrix(r)])


def _row(p_mm, r) -> list[float]:
    return [float(v) for v in p_mm] + list(matrix_to_ov(r))


def row_pose(row) -> tuple[np.ndarray, np.ndarray]:
    return np.array(row[:3], dtype=float), ov_to_matrix(*row[3:])


def fit_position(t: np.ndarray, p_mm: np.ndarray, orientation_ov, n_weights: int) -> dict:
    dmp = DMP(n_dims=3, execution_time=float(t[-1]), dt=DT, n_weights_per_dim=n_weights)
    dmp.imitate(t, p_mm)
    return {"type": "position", "dt": DT, "n_weights": n_weights, "duration_s": float(t[-1]),
            "weights": dmp.forcing_term.weights_.tolist(), "start": p_mm[0].tolist(),
            "end": p_mm[-1].tolist(), "orientation": list(orientation_ov)}


def fit_cartesian(t: np.ndarray, p_mm: np.ndarray, r: list[np.ndarray], n_weights: int) -> dict:
    y = np.array([_pq(p, ri) for p, ri in zip(p_mm, r)])
    for i in range(1, len(y)):  # q and -q are the same turn: keep them continuous
        if y[i, 3:] @ y[i - 1, 3:] < 0:
            y[i, 3:] *= -1
    dmp = CartesianDMP(execution_time=float(t[-1]), dt=DT, n_weights_per_dim=n_weights)
    dmp.imitate(t, y)
    return {"type": "cartesian", "dt": DT, "n_weights": n_weights, "duration_s": float(t[-1]),
            "weights": {"pos": dmp.forcing_term_pos.weights_.tolist(),
                        "rot": dmp.forcing_term_rot.weights_.tolist()},
            "start": _row(p_mm[0], r[0]), "end": _row(p_mm[-1], r[-1])}


def rollout(fit: dict, start=None, end=None, scale=(1.0, 1.0, 1.0), duration_s: float | None = None):
    """The segment's path at DT: (p (n, 3) mm, [n rotation matrices]).

    position: start/end are xyz (mm) or None for the fit's own; `scale` multiplies the weights per
    axis and the fit's own start/end (a given start or end is used as is).
    cartesian: start/end are (p_mm, R) or None; scale must be 1.
    """
    T = float(duration_s or fit["duration_s"])
    if fit["type"] == "position":
        s = np.asarray(scale, dtype=float)
        dmp = DMP(n_dims=3, execution_time=fit["duration_s"], dt=DT, n_weights_per_dim=int(fit["n_weights"]))
        dmp.forcing_term.weights_ = np.array(fit["weights"]) * s[:, None]
        dmp.execution_time_ = T  # the setter rebuilds the forcing term and keeps the weights
        y0 = np.asarray(start, float) if start is not None else np.array(fit["start"]) * s
        g = np.asarray(end, float) if end is not None else np.array(fit["end"]) * s
        dmp.configure(start_y=y0, goal_y=g)
        _, y = dmp.open_loop()
        r = ov_to_matrix(*fit["orientation"])
        return y, [r] * len(y)
    if tuple(scale) != (1.0, 1.0, 1.0):
        raise ValueError("cartesian segments don't scale")
    dmp = CartesianDMP(execution_time=fit["duration_s"], dt=DT, n_weights_per_dim=int(fit["n_weights"]))
    dmp.forcing_term_pos.weights_ = np.array(fit["weights"]["pos"])
    dmp.forcing_term_rot.weights_ = np.array(fit["weights"]["rot"])
    dmp.execution_time_ = T
    a = start if start is not None else row_pose(fit["start"])
    b = end if end is not None else row_pose(fit["end"])
    y0, g = _pq(*a), _pq(*b)
    if y0[3:] @ g[3:] < 0:
        g[3:] *= -1
    # Near 180 deg apart, g and -g are the same turn but the DMP rolls out differently: one sign
    # follows the demo, the other whips the tool around. Keep the smoother one.
    goals = [g] if y0[3:] @ g[3:] > 0.05 else [g, np.concatenate([g[:3], -g[3:]])]
    best = None
    for gi in goals:
        dmp.configure(start_y=y0, goal_y=gi)
        _, y = dmp.open_loop()
        dots = np.abs(np.sum(y[1:, 3:] * y[:-1, 3:], axis=1)) / (
            np.linalg.norm(y[1:, 3:], axis=1) * np.linalg.norm(y[:-1, 3:], axis=1))
        worst = float(np.arccos(np.clip(dots, -1.0, 1.0)).max()) if len(dots) else 0.0
        if best is None or worst < best[0]:
            best = (worst, y)
    y = best[1]
    return y[:, :3] * 1000.0, [pr.matrix_from_quaternion(q / np.linalg.norm(q)) for q in y[:, 3:]]


def path_length(p: np.ndarray) -> float:
    return float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum())


def resample(p: np.ndarray, r: list[np.ndarray], factor: float):
    """The same path played `factor` times slower, at DT."""
    if factor <= 0:
        raise ValueError(f"factor must be positive, got {factor}")
    n = len(p)
    src = np.arange(n) * DT
    grid = np.arange(0.0, src[-1] * factor + 1e-9, DT) / factor
    if grid[-1] < src[-1] - 1e-9:
        grid = np.append(grid, src[-1])
    q = np.column_stack([np.interp(grid, src, p[:, k]) for k in range(3)])
    qs = [pr.quaternion_from_matrix(ri) for ri in r]
    out = []
    for g in grid:
        i = int(min(max(np.searchsorted(src, g, side="right") - 1, 0), max(n - 2, 0)))
        if n == 1:
            out.append(r[0])
            continue
        w = float(np.clip((g - src[i]) / DT, 0.0, 1.0))
        out.append(pr.matrix_from_quaternion(pr.quaternion_slerp(qs[i], qs[i + 1], w, shortest_path=True)))
    return q, out
