"""Visual goals: choose the detected object the goal is on, and where on it."""

from __future__ import annotations

import numpy as np

FRONT_LAYER_MM = 10.0


class GoalError(ValueError):
    pass


def parse_pcd(data: bytes) -> np.ndarray:
    """A PCD file's x, y, z as an (N, 3) float array (units as stored: Viam uses metres)."""
    head, _, body = data.partition(b"DATA ")
    fmt, _, body = body.partition(b"\n")
    fields = dict(line.split(" ", 1) for line in head.decode().splitlines() if " " in line)
    names = fields["FIELDS"].split()
    n = int(fields["POINTS"])
    if any(c != "1" for c in fields.get("COUNT", "1").split()):
        raise GoalError("PCD fields with COUNT > 1 aren't supported")
    if fmt.strip() == b"ascii":
        rows = np.atleast_2d(np.loadtxt(body.decode().splitlines(), ndmin=2)) if n else np.zeros((0, len(names)))
        pts = rows[:, [names.index(a) for a in "xyz"]].astype(float)
        return pts[np.isfinite(pts).all(axis=1)]
    if fmt.strip() != b"binary":
        raise GoalError(f"unsupported PCD data format {fmt.strip().decode()!r}")
    kinds = {"F": "f", "U": "u", "I": "i"}
    types = fields["TYPE"].split()
    if any(t not in kinds for t in types):
        raise GoalError(f"unsupported PCD TYPE {' '.join(types)!r}")
    dt = np.dtype([(nm, f"<{kinds[t]}{sz}") for nm, sz, t in zip(names, fields["SIZE"].split(), types)])
    if len(body) < n * dt.itemsize:
        raise GoalError(f"PCD body has {len(body)} bytes; {n} points need {n * dt.itemsize}")
    rec = np.frombuffer(body[: n * dt.itemsize], dtype=dt)
    pts = np.column_stack([rec["x"], rec["y"], rec["z"]]).astype(float)
    return pts[np.isfinite(pts).all(axis=1)]


def centre(points: np.ndarray, front: np.ndarray | None = None, layer_mm: float = FRONT_LAYER_MM) -> np.ndarray:
    """The object's position: with `front` (a unit axis, same frame as points), the mean of the points
    within layer_mm of its front-most extent (98th percentile, so stray points don't set it);
    otherwise the mean of all points."""
    if front is None:
        return points.mean(axis=0)
    d = points @ front
    return points[d >= np.percentile(d, 98) - layer_mm].mean(axis=0)


def pick(objects: list[tuple[str, np.ndarray]], label: str, near: np.ndarray, within_mm: float,
         front: np.ndarray | None = None, offset: np.ndarray | None = None):
    """objects: (label, points (N, 3) mm) in one frame. Returns (centre, distance from near) of the
    object labelled `label` whose centre is closest to near, within within_mm. `offset` is a vector (mm,
    same frame) added to every centre: a calibration for the estimator's bias, e.g. a curved bar's visible
    front layer sits proud of its axis and the camera sees its top."""
    shift = 0.0 if offset is None else offset
    found = [(float(np.linalg.norm(c - near)), c) for c in
             (centre(pts, front) + shift for lab, pts in objects if lab == label and len(pts))]
    best = min(found, key=lambda x: x[0]) if found else None
    if not found or not best[0] <= within_mm:
        seen = f"; closest {best[0]:.0f} mm" if found else ""
        raise GoalError(f"no {label} within {within_mm:g} mm of {np.round(near, 1).tolist()}{seen}")
    return best[1], best[0]
