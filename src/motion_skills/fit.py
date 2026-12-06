"""Fit a skill from a recording: pure functions, no Viam.

A recording is a list of samples, dicts with t (s), x y z (mm), o_x o_y o_z theta (orientation
vector, degrees) in the arm's base frame, and phase (int, stepped by the recorder's marks)."""

from __future__ import annotations

import numpy as np
import pytransform3d.rotations as pr

from .dmp import DT
from .kinematics import matrix_to_ov, ov_to_matrix

STILL_MM = 0.5
STILL_DEG = 0.5
STILL_HALF_WINDOW_S = 0.1


class FitError(ValueError):
    pass


def rows(p, r, goal):
    """Base-frame poses -> pose rows in the goal frame."""
    rg, pg = goal
    return [list(map(float, rg.T @ (pi - pg))) + list(matrix_to_ov(rg.T @ ri)) for pi, ri in zip(p, r)]


def _p(s) -> np.ndarray:
    return np.array([s["x"], s["y"], s["z"]], dtype=float)


def _r(s) -> np.ndarray:
    return ov_to_matrix(s["o_x"], s["o_y"], s["o_z"], s["theta"])


def still(samples: list[dict]) -> list[bool]:
    """Per sample: the flange moved less than STILL_MM and turned less than STILL_DEG between the samples
    STILL_HALF_WINDOW_S either side (clamped to the recording)."""
    t = np.array([s["t"] for s in samples])
    out = []
    for i, ti in enumerate(t):
        a = int(np.searchsorted(t, ti - STILL_HALF_WINDOW_S))
        b = min(int(np.searchsorted(t, ti + STILL_HALF_WINDOW_S, side="right")) - 1, len(t) - 1)
        moved = np.linalg.norm(_p(samples[b]) - _p(samples[a]))
        turn = np.degrees(pr.axis_angle_from_matrix(_r(samples[a]).T @ _r(samples[b]))[3])
        out.append(bool(moved < STILL_MM and turn < STILL_DEG))
    return out


def split(samples: list[dict], n_motion: int) -> list[list[dict]]:
    """Group by phase (in order), check the count, trim still samples from the start of the first and the
    end of the last phase."""
    phases: list[list[dict]] = []
    for s in sorted(samples, key=lambda s: s["t"]):
        if not phases or phases[-1][-1]["phase"] != s["phase"]:
            phases.append([])
        phases[-1].append(s)
    if len(phases) != n_motion:
        raise FitError(f"the recording has {len(phases)} phases but the layout has {n_motion} motion segments")
    first, last = still(phases[0]), still(phases[-1])
    i0 = next((i for i, st in enumerate(first) if not st), len(first))
    i1 = len(last) - next((i for i, st in enumerate(reversed(last)) if not st), len(last))
    for k, st in ((0, first), (len(phases) - 1, last)):
        if all(st):
            raise FitError(f"phase {k} has no motion")
    phases[-1] = phases[-1][: min(i1 + 1, len(phases[-1]))]  # end first: with one phase both are the same list
    phases[0] = phases[0][max(i0 - 1, 0):]  # keep the last still sample: the motion starts from it
    for k, ph in enumerate(phases):
        if len(ph) < 2:
            raise FitError(f"phase {k} has fewer than 2 samples")
    return phases


def resample(samples: list[dict]):
    """One phase at DT from 0 s: (t, p (n, 3) mm, [n rotation matrices]). Linear position, slerp rotation.
    A timestamp not after the previous one is dropped. The input must be sorted by t (as `split` returns it)."""
    keep = [samples[0]]
    for s in samples[1:]:
        if s["t"] > keep[-1]["t"]:
            keep.append(s)
    if len(keep) < 2:
        raise FitError("a phase has fewer than 2 distinct timestamps")
    src = np.array([s["t"] for s in keep]) - keep[0]["t"]
    pts = np.array([_p(s) for s in keep])
    grid = np.arange(0.0, src[-1] + 1e-9, DT)
    p = np.column_stack([np.interp(grid, src, pts[:, k]) for k in range(3)])
    qs = [pr.quaternion_from_matrix(_r(s)) for s in keep]
    r = []
    for g in grid:
        i = int(min(max(np.searchsorted(src, g, side="right") - 1, 0), len(src) - 2))
        w = float(np.clip((g - src[i]) / (src[i + 1] - src[i]), 0.0, 1.0))
        r.append(pr.matrix_from_quaternion(pr.quaternion_slerp(qs[i], qs[i + 1], w, shortest_path=True)))
    return grid, p, r
