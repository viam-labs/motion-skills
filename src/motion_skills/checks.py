"""Pre-move checks on one arm segment's joint path. Each returns the first failure as
{"check", "segment", "t_s", "detail"}, or None."""

from __future__ import annotations

import numpy as np

from .dmp import DT
from .kinematics import Chain, Scene, angle_between_deg

REACH_MM, REACH_DEG = 1.0, 0.5
CONTINUITY_MM = 1.0


def fail(check: str, segment: str, i: int, detail: str) -> dict:
    return {"check": check, "segment": segment, "t_s": round(i * DT, 3), "detail": detail}


def ik_path(chain: Chain, p: np.ndarray, r: list[np.ndarray], seed: np.ndarray):
    """IK at every point, seeded from the last. Returns (q (n, dof), first reach failure or None)."""
    qs, failure, q = [], None, seed.copy()
    for i, (pi, ri) in enumerate(zip(p, r)):
        q, _ = chain.ik(ri, pi, q)
        r_fk, p_fk = chain.fk(q)
        mm, deg = float(np.linalg.norm(p_fk - pi)), angle_between_deg(ri, r_fk)
        if failure is None and (mm > REACH_MM or deg > REACH_DEG):
            failure = (i, f"IK misses by {mm:.1f} mm, {deg:.2f} deg")
        qs.append(q.copy())
    return np.array(qs), failure


def limits_failure(segment: str, chain: Chain, q: np.ndarray) -> dict | None:
    for i, qi in enumerate(q):
        for j, (joint, v) in enumerate(zip(chain.joints, qi)):
            if not joint.lo <= v <= joint.hi:
                return fail("limits", segment, i, f"{joint.name} at {np.degrees(v):.1f} deg")
    return None


def flip_failures(segment: str, q: np.ndarray, q_prev: np.ndarray, max_step_deg: float) -> dict | None:
    steps = np.degrees(np.abs(np.diff(np.vstack([q_prev, q]), axis=0))).max(axis=1)
    i = int(np.argmax(steps))
    if steps[i] > max_step_deg:
        return fail("flip", segment, i, f"a joint jumps {steps[i]:.1f} deg in {DT * 1000:.0f} ms")
    return None


def peak_speed_deg_s(q: np.ndarray, q_prev: np.ndarray) -> float:
    return float(np.degrees(np.abs(np.diff(np.vstack([q_prev, q]), axis=0))).max() / DT)


def _samples(q: np.ndarray) -> list[int]:
    """No more than 100 indices into the path, plus the last."""
    return list(np.unique(np.linspace(0, len(q) - 1, min(len(q), 100)).astype(int))) + [len(q) - 1]


def self_collision_failure(segment: str, chain: Chain, q: np.ndarray, scene: Scene) -> dict | None:
    """Overlap between non-neighbouring bodies of the arm."""
    for i in _samples(q):
        gap, pair = scene.self_clearance(chain, q[i])
        if gap < 0:
            return fail("self_collision", segment, i, f"{pair} overlap by {-gap:.1f} mm")
    return None


def clearance_failure(segment: str, chain: Chain, q: np.ndarray, scene: Scene, skip: tuple[str, ...],
                      min_mm: float) -> tuple[dict | None, float]:
    """Sampled at no more than 100 points plus the last. Returns (failure, closest mm)."""
    closest = np.inf
    for i in _samples(q):
        for name, c in scene.clearances(chain, q[i], skip).items():
            closest = min(closest, c)
            if c < min_mm:
                return fail("clearance", segment, i, f"{c:.1f} mm from {name} (minimum {min_mm:g})"), closest
    return None, closest
