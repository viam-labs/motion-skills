"""Fit a skill from a recording: pure functions, no Viam.

A recording is a list of samples, dicts with t (s), x y z (mm), o_x o_y o_z theta (orientation
vector, degrees) in the arm's base frame, and phase (int, stepped by the recorder's marks)."""

from __future__ import annotations

import copy

import numpy as np
import pytransform3d.rotations as pr

from .dmp import DT, fit_cartesian, fit_position, rollout
from .kinematics import matrix_to_ov, ov_to_matrix
from .skill import from_dict

STILL_MM = 0.5
STILL_DEG = 0.5
STILL_HALF_WINDOW_S = 0.1

# Reading keys the recorder adds while a goal is set: the goal's pose in the arm's base frame.
GOAL_KEYS = ("goal_x", "goal_y", "goal_z", "goal_o_x", "goal_o_y", "goal_o_z", "goal_theta")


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


SYNC_SLACK_S = 1.0


def check_synced(samples: list[dict], end_t: float) -> None:
    """end_t: the sequence's end, in the samples' time base (s)."""
    if not samples:
        raise FitError("the sequence's data hasn't synced yet (no samples)")
    gap = end_t - max(s["t"] for s in samples)
    if gap > SYNC_SLACK_S:
        raise FitError(f"the sequence's data hasn't synced yet (last sample {gap:.1f} s before the end)")


def _err_mm(fit: dict, p: np.ndarray) -> float:
    y, _ = rollout(fit)
    u = np.linspace(0, 1, len(p))
    yi = np.column_stack([np.interp(u, np.linspace(0, 1, len(y)), y[:, k]) for k in range(3)])
    return round(float(np.linalg.norm(yi - p, axis=1).max()), 2)


def fit_skill(like: dict, samples: list[dict], goal, params: dict, name: str, sequence: str):
    """like: the layout skill as its JSON dict. goal: the demonstration goal's (R, p), base frame.
    Returns (skill dict, per-segment report)."""
    for k, v in params.items():
        if k not in like.get("params", {}):
            raise FitError(f"unknown param {k!r} (the layout has {', '.join(like.get('params', {})) or 'none'})")
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not np.isfinite(v):
            raise FitError(f"param {k!r} must be a finite number, got {v!r}")
    motion = [s for s in like["segments"] if s["kind"] != "gripper"]
    try:
        phases = iter(split(samples, len(motion)))
    except FitError as e:
        raise FitError(f"{e} ({', '.join(s['name'] for s in motion)})") from None
    rg, pg = goal
    segs, report = [], []
    for ls in like["segments"]:
        seg = copy.deepcopy(ls)
        if ls["kind"] == "gripper":
            segs.append(seg)
            continue
        ph = next(phases)
        try:
            t, p, r = resample(ph)
        except FitError as e:
            raise FitError(f"{ls['name']}: {e}") from None
        press = float((ls.get("contact") or {}).get("press_mm", 0.0))
        entry = {"name": ls["name"], "kind": ls["kind"], "samples": len(ph)}
        if ls["kind"] == "replay":
            if not press:  # a pressed replay keeps like's analytic descent (the spec, Fitting step 6)
                seg["poses"] = rows(p, r, goal)
        elif ls.get("frame", "goal") == "world":
            # the fit's start and end are the recorded ones; plan pins both ends at play time
            seg["fit"] = fit_cartesian(t, p, r, int(ls["fit"]["n_weights"]))
            entry["fit_error_mm"] = _err_mm(seg["fit"], p)  # rollout handles cartesian fits and returns mm
        else:
            if ls["fit"]["type"] != "position":
                raise FitError(f"{ls['name']}: a goal-frame dmp must be a position fit")
            pgf = (p - pg) @ rg  # rg.T @ (p - pg), row-wise
            ov = matrix_to_ov(rg.T @ r[len(r) // 2])
            if press:  # contact tilts the recorded tool: like's pressed z (incl. press_mm) and orientation hold
                pgf[:, 2] = ls["fit"]["start"][2]
                ov = ls["fit"]["orientation"]
            seg["fit"] = fit_position(t, pgf, ov, int(ls["fit"]["n_weights"]))
            entry["fit_error_mm"] = _err_mm(seg["fit"], pgf)
        segs.append(seg)
        report.append(entry)
    skill = {"format": like["format"], "name": name, "goal": copy.deepcopy(like.get("goal", {})),
             "params": {k: {**v, "demo": float(params.get(k, v["demo"]))} for k, v in like.get("params", {}).items()},
             "segments": segs, "demo": {"sequence": sequence, "like": like["name"]}}
    from_dict(skill)  # raises SkillError when the result isn't a valid skill
    return skill, report
