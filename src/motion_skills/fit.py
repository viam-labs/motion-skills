"""Fit a skill from a recording: pure functions, no Viam.

A recording is a list of samples, dicts with t (s), x y z (mm), o_x o_y o_z theta (orientation
vector, degrees) in the arm's base frame, and phase (int, stepped by the recorder's marks)."""

from __future__ import annotations

import copy
from dataclasses import dataclass, field

import numpy as np
import pytransform3d.rotations as pr

from .dmp import DT, fit_cartesian, fit_position, path_length, rollout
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


def split(samples: list[dict], n_motion: int, use: list[list[int]] | None = None) -> list[list[dict]]:
    """Group by phase (in order), check the count, trim still samples from the start of the first and the
    end of the last phase. use: per motion segment, the phase indices it is fit from (concatenated in order;
    unlisted phases are dropped) instead of one phase each."""
    phases: list[list[dict]] = []
    for s in sorted(samples, key=lambda s: s["t"]):
        if not phases or phases[-1][-1]["phase"] != s["phase"]:
            phases.append([])
        phases[-1].append(s)
    if use is None:
        if len(phases) != n_motion:
            raise FitError(f"the recording has {len(phases)} phases but the layout has {n_motion} motion segments")
    else:
        use = [[int(i) for i in u] for u in use]  # an exported layout has whole floats
        for i in (i for u in use for i in u):
            if i >= len(phases):
                raise FitError(f"phase {i} is out of range: the recording has {len(phases)} phases")
        phases = [[x for i in u for x in phases[i]] for u in use]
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
    if len(grid) < 2:
        raise FitError("phase shorter than DT")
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


@dataclass
class Demo:
    samples: list[dict]
    goal: tuple  # (R, p) of the goal in the arm's base frame
    params: dict = field(default_factory=dict)
    sequence: str = ""
    first: dict = field(default_factory=dict)  # the first reading (props: prop_<name>_x/y/z)


@dataclass
class Part:
    """One demonstration's contribution to one motion segment."""
    samples: int
    rows: np.ndarray | None = None  # replay: goal-frame pose rows (n, 7)
    fit: dict | None = None  # dmp: this demonstration's fit
    path: np.ndarray | None = None  # goal-frame dmp: the normalised goal-frame positions, for the spread
    fit_error_mm: float | None = None


def quat_mean(qs) -> np.ndarray:
    """Normalised mean of unit quaternions (w, x, y, z), each flipped to the first one's hemisphere."""
    q0 = np.asarray(qs[0], float)
    a = np.array([q if np.dot(q, q0) >= 0 else -np.asarray(q) for q in map(np.asarray, qs)], float)
    m = a.mean(axis=0)
    return m / np.linalg.norm(m)


def ov_mean(ovs) -> list[float]:
    if len(ovs) == 1:
        return list(ovs[0])
    q = quat_mean([pr.quaternion_from_matrix(ov_to_matrix(*o)) for o in ovs])
    return list(matrix_to_ov(pr.matrix_from_quaternion(q)))


def stretch_rows(rows_: np.ndarray, n: int) -> np.ndarray:
    """Pose rows (m, 7) resampled to n rows over the same normalised time: linear position, slerp rotation."""
    rows_ = np.asarray(rows_, float)
    m = len(rows_)
    if m == n:
        return rows_.copy()
    src, dst = np.linspace(0, 1, m), np.linspace(0, 1, n)
    pos = np.column_stack([np.interp(dst, src, rows_[:, k]) for k in range(3)])
    qs = [pr.quaternion_from_matrix(ov_to_matrix(*r[3:])) for r in rows_]
    ovs = []
    for u in dst:
        i = int(min(max(np.searchsorted(src, u, side="right") - 1, 0), m - 2))
        w = float(np.clip((u - src[i]) / (src[i + 1] - src[i]), 0.0, 1.0))
        ovs.append(matrix_to_ov(pr.matrix_from_quaternion(pr.quaternion_slerp(qs[i], qs[i + 1], w, shortest_path=True))))
    return np.column_stack([pos, np.array(ovs)])


def mean_rows(stack: list[np.ndarray]) -> np.ndarray:
    if len(stack) == 1:
        return np.asarray(stack[0], float).copy()
    pos = np.mean([s[:, :3] for s in stack], axis=0)
    ovs = [ov_mean([s[i, 3:] for s in stack]) for i in range(len(stack[0]))]
    return np.column_stack([pos, np.array(ovs)])


def mean_fit(fits: list[dict]) -> dict:
    """Average DMP fits of one segment: weights, duration and positions arithmetically, orientations by
    quaternion mean. Weights average because the forcing term is linear in the path and normalised by
    duration (see the spec, Pipeline step 4)."""
    f = copy.deepcopy(fits[0])
    if len(fits) == 1:
        return f
    f["duration_s"] = float(np.mean([x["duration_s"] for x in fits]))
    if f["type"] == "position":
        for k in ("weights", "start", "end"):
            f[k] = np.mean([x[k] for x in fits], axis=0).tolist()
        f["orientation"] = ov_mean([x["orientation"] for x in fits])
    else:
        for k in ("pos", "rot"):
            f["weights"][k] = np.mean([x["weights"][k] for x in fits], axis=0).tolist()
        for k in ("start", "end"):
            f[k] = np.mean([x[k][:3] for x in fits], axis=0).tolist() + ov_mean([x[k][3:] for x in fits])
    return f


def path_err(a: np.ndarray, b: np.ndarray) -> float:
    """Symmetric nearest-point distance between two paths (mm)."""
    d = np.linalg.norm(np.asarray(a)[:, None] - np.asarray(b)[None], axis=2)
    return float(max(d.min(1).max(), d.min(0).max()))


def _check_params(like: dict, params: dict) -> None:
    for k, v in params.items():
        if k not in like.get("params", {}):
            raise FitError(f"unknown param {k!r} (the layout has {', '.join(like.get('params', {})) or 'none'})")
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not np.isfinite(v):
            raise FitError(f"param {k!r} must be a finite number, got {v!r}")
        lo, hi = like["params"][k]["min"], like["params"][k]["max"]
        if not lo <= v <= hi:
            raise FitError(f"param {k!r} = {v} is outside {lo}..{hi}")


def _normalise(ls: dict, like: dict, params: dict, pgf: np.ndarray, t: np.ndarray):
    """A scaled segment drawn at the demonstration's params -> drawn at like's demo params (the inverse of the
    planner's _scale, which plays at param / demo), about the goal origin. keep_speed: the duration scales by
    the path-length ratio, as the planner sets it."""
    scale = ls.get("scale") or {}
    if not scale:
        return pgf, t
    out = pgf.copy()
    for axis, pname in scale.items():
        demo_v = float(like["params"][pname]["demo"])
        out[:, "xyz".index(axis)] *= demo_v / float(params.get(pname, demo_v))
    if ls.get("keep_speed"):
        l0, l1 = path_length(pgf), path_length(out)
        if l0 > 0:
            t = t * (l1 / l0)
    return out, t


def prepare(like: dict, demo: Demo) -> dict[str, Part]:
    """One demonstration -> {segment name: Part}, for every motion segment of like."""
    _check_params(like, demo.params)
    motion = [s for s in like["segments"] if s["kind"] != "gripper"]
    via = None
    if like.get("via"):
        keys = [f"prop_{like['via']['prop']}_{a}" for a in "xyz"]
        if any(k not in demo.first for k in keys):
            raise FitError(f"the recording has no {keys[0][:-1]}x/y/z (the skill's via prop)")
        xyz = [demo.first[k] for k in keys]
        if not all(isinstance(v, (int, float)) and not isinstance(v, bool) and np.isfinite(v) for v in xyz):
            raise FitError(f"{keys[0][:-1]}x/y/z (the skill's via prop) must be finite numbers, not {xyz}")
        via = (demo.goal[0], np.array(xyz, float))
    use = [s["phases"] for s in motion] if all(s.get("phases") is not None for s in motion) else None
    try:
        phases = iter(split(demo.samples, len(motion), use))
    except FitError as e:
        raise FitError(f"{e} ({', '.join(s['name'] for s in motion)})") from None
    parts = {}
    for ls in motion:
        ph = next(phases)
        try:
            t, p, r = resample(ph)
        except FitError as e:
            raise FitError(f"{ls['name']}: {e}") from None
        press = float((ls.get("contact") or {}).get("press_mm", 0.0))
        rg, pg = via if ls.get("frame") == "via" else demo.goal
        part = Part(samples=len(ph))
        if ls["kind"] == "replay":
            if not press:  # a pressed replay keeps like's analytic descent
                part.rows = np.array(rows(p, r, demo.goal))
        elif ls.get("frame", "goal") == "world":
            part.fit = fit_cartesian(t, p, r, int(ls["fit"]["n_weights"]))
            part.fit_error_mm = _err_mm(part.fit, p)
        else:
            if ls["fit"]["type"] != "position":
                raise FitError(f"{ls['name']}: a goal- or via-frame dmp must be a position fit")
            pgf = (p - pg) @ rg  # rg.T @ (p - pg), row-wise
            ov = matrix_to_ov(rg.T @ r[len(r) // 2])
            if press:  # contact tilts the recorded tool: like's pressed z (incl. press_mm) and orientation hold
                pgf[:, 2] = ls["fit"]["start"][2]
                ov = ls["fit"]["orientation"]
            pgf, t = _normalise(ls, like, demo.params, pgf, t)
            part.fit = fit_position(t, pgf, ov, int(ls["fit"]["n_weights"]))
            part.path = pgf
            part.fit_error_mm = _err_mm(part.fit, pgf)
        parts[ls["name"]] = part
    return parts


def combine(like: dict, demos: list[dict[str, Part]], name: str, sequences: list[str]):
    """Average prepared demonstrations into one skill. Returns (skill dict, per-segment report)."""
    if not demos:
        raise FitError("no demonstrations")
    segs, report = [], []
    for ls in like["segments"]:
        seg = copy.deepcopy(ls)
        if ls["kind"] == "gripper":
            segs.append(seg)
            continue
        parts = [d[ls["name"]] for d in demos]
        entry = {"name": ls["name"], "kind": ls["kind"], "samples": [p.samples for p in parts]}
        if ls["kind"] == "replay":
            if parts[0].rows is not None:
                n = int(round(np.mean([len(p.rows) for p in parts])))
                stack = [stretch_rows(p.rows, n) for p in parts]
                avg = mean_rows(stack)
                seg["poses"] = avg.tolist()
                entry["spread_mm"] = round(max(path_err(avg[:, :3], p.rows[:, :3]) for p in parts), 2)
        else:
            seg["fit"] = mean_fit([p.fit for p in parts])
            entry["fit_error_mm"] = [p.fit_error_mm for p in parts]
            if parts[0].path is not None:
                y, _ = rollout(seg["fit"])
                entry["spread_mm"] = round(max(path_err(y, p.path) for p in parts), 2)
        segs.append(seg)
        report.append(entry)
    skill = {"format": like["format"], "name": name, "goal": copy.deepcopy(like.get("goal", {})),
             "params": copy.deepcopy(like.get("params", {})), "segments": segs,
             "demo": {"sequences": list(sequences), "like": like["name"]}}
    if like.get("via"):
        skill["via"] = copy.deepcopy(like["via"])
    from_dict(skill)  # raises SkillError when the result isn't a valid skill
    return skill, report


def fit_demos(like: dict, demos: list[Demo], name: str):
    return combine(like, [prepare(like, d) for d in demos], name, [d.sequence for d in demos])


def fit_skill(like: dict, samples: list[dict], goal, params: dict, name: str, sequence: str):
    """M2's one-recording fit: fit_demos with one demonstration."""
    first = min(samples, key=lambda s: s["t"], default={})
    return fit_demos(like, [Demo(samples, goal, params, sequence, first)], name)
