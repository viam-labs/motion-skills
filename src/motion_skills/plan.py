"""Place a skill's segments in the arm's base frame, solve IK, retime, check. Pure: no Viam."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import checks
from .dmp import DT, path_length, resample, rollout, row_pose
from .kinematics import Chain, Scene
from .skill import Segment, Skill, SkillError

Pose = tuple[np.ndarray, np.ndarray]  # (R, p mm), as Chain.fk returns


@dataclass
class Limits:
    max_joint_deg_s: float = 60.0
    min_clearance_mm: float = 10.0
    flip_step_deg: float = 5.0


@dataclass
class Step:
    kind: str  # "arm" | "gripper"
    name: str
    action: str | None = None
    p: np.ndarray | None = None  # (n, 3) mm, base frame
    r: list | None = None
    contact: bool = False
    seg: Segment | None = None
    duration_s: float = 0.0
    q: np.ndarray | None = None  # (n, dof) radians, after plan()


@dataclass
class Plan:
    steps: list[Step]
    failed: list[dict] = field(default_factory=list)
    retimed: dict[str, float] = field(default_factory=dict)
    closest_mm: float = float("inf")
    fallback: str | None = None  # the segment whose taught path a joint-space move replaced

    @property
    def ok(self) -> bool:
        return not self.failed

    @property
    def duration_s(self) -> float:
        return sum(s.duration_s for s in self.steps if s.kind == "arm")

    def summary(self) -> dict:
        failed = {f["check"] for f in self.failed}
        names = ("reach", "limits", "flip", "speed", "continuity", "clearance")
        checks_ = {c: {"ok": c not in failed} for c in names}
        if np.isfinite(self.closest_mm):
            checks_["clearance"]["closest_mm"] = round(self.closest_mm, 1)
        return {"ok": self.ok, "duration_s": round(self.duration_s, 2), "checks": checks_, "failed": self.failed,
                "fallback": self.fallback,
                "retimed": {k: round(v, 2) for k, v in self.retimed.items()},
                "closest_mm": None if not np.isfinite(self.closest_mm) else round(self.closest_mm, 1)}


def _to_base(goal: Pose, p: np.ndarray, r: list[np.ndarray]):
    rg, pg = goal
    return p @ rg.T + pg, [rg @ ri for ri in r]


def _scale(seg: Segment, params: dict[str, float], skill: Skill) -> np.ndarray:
    s = np.ones(3)
    for axis, name in seg.scale.items():
        s["xyz".index(axis)] = params[name] / skill.params[name].demo
    return s


def _goal_path(seg: Segment, skill: Skill, params: dict, start_goal: np.ndarray | None, factor: float = 1.0):
    """The segment's path in the goal frame, before the press. start_goal: pinned start (unpressed)."""
    up = np.array([0.0, 0.0, seg.press_mm])
    if seg.kind == "replay":
        rows = [row_pose(x) for x in seg.poses]
        p = np.array([x[0] for x in rows]) - up
        r = [x[1] for x in rows]
        return resample(p, r, factor) if factor != 1.0 else (p, r)
    s = _scale(seg, params, skill)
    duration = seg.fit["duration_s"]
    if seg.keep_speed:
        demo, _ = rollout(seg.fit)
        scaled, _ = rollout(seg.fit, scale=s)
        duration *= path_length(scaled) / path_length(demo)
    p, r = rollout(seg.fit, start=start_goal, scale=s, duration_s=duration * factor)
    return p - up, r


def _start_in_goal(seg: Segment, skill: Skill, params: dict) -> Pose:
    """Where a goal-frame segment starts on its own (pressed), in the goal frame."""
    if seg.kind == "replay":
        r, p = row_pose(seg.poses[0])[1], row_pose(seg.poses[0])[0]
    else:
        s = _scale(seg, params, skill)
        start = seg.fit["start"]
        if seg.fit["type"] == "position":
            p, r = np.array(start[:3]) * s, row_pose([0, 0, 0] + seg.fit["orientation"])[1]
        else:
            p, r = row_pose(start)
    return r, p - [0.0, 0.0, seg.press_mm]


def place(skill: Skill, params: dict, goal: Pose, current: Pose, factors: dict | None = None,
          via: Pose | None = None) -> list[Step]:
    """Every segment's path in the base frame. goal and via are (R, p) in the base frame; current is the
    arm's (R, p) now. Each segment sits in its own frame's pose (via-frame segments in via). factors:
    segment name -> retime factor."""
    factors = factors or {}
    if skill.via is not None:
        if via is None:
            raise SkillError(f"{skill.name} needs a via ({skill.via['prop']})")
        via = (goal[0], via[1])  # via frame = the goal's rotation at the via position; the request's rotation is ignored
    steps: list[Step] = []
    prev = current  # (R, p) base frame
    segs = skill.segments
    for i, seg in enumerate(segs):
        k = factors.get(seg.name, 1.0)
        if seg.kind == "gripper":
            steps.append(Step("gripper", seg.name, action=seg.action, seg=seg))
            continue
        if seg.frame == "world":  # dmp from where the arm is to where the next segment starts
            nf = goal if segs[i + 1].frame == "goal" else via
            r_n, p_n = _start_in_goal(segs[i + 1], skill, params)
            end = (nf[0] @ p_n + nf[1], nf[0] @ r_n)
            p, r = rollout(seg.fit, start=(prev[1], prev[0]), end=end, duration_s=seg.fit["duration_s"] * k)
        else:
            frame = goal if seg.frame == "goal" else via
            rg, pg = frame
            pinned = None
            if seg.kind == "dmp" and not (i > 0 and segs[i - 1].kind == "dmp" and segs[i - 1].frame == "world"):
                pinned = rg.T @ (prev[1] - pg) + [0.0, 0.0, seg.press_mm]  # previous end, unpressed
            if seg.kind == "dmp" and seg.fit["type"] == "cartesian" and pinned is not None:
                pinned = (pinned, rg.T @ prev[0])
            p, r = _goal_path(seg, skill, params, pinned, k)
            p, r = _to_base(frame, p, r)
        steps.append(Step("arm", seg.name, p=p, r=r, contact=seg.contact is not None, seg=seg,
                          duration_s=(len(p) - 1) * DT))
        prev = (r[-1], p[-1])
    return steps


def _joint_move(chain: Chain, st: Step, q0: np.ndarray, q1: np.ndarray, max_deg_s: float) -> None:
    """Replace the step's path with a min-jerk straight line in joint space from q0 to q1."""
    largest = np.degrees(np.abs(q1 - q0).max())
    duration = max(1.0, 1.02 * 1.875 * largest / max_deg_s)  # 1.875: min-jerk peak over mean speed
    t = np.linspace(0.0, 1.0, int(np.ceil(duration / DT)) + 1)
    st.q = q0 + np.outer(t**3 * (10.0 - 15.0 * t + 6.0 * t**2), q1 - q0)
    frames = [chain.fk(q) for q in st.q]
    st.r, st.p = [r for r, _ in frames], np.array([p for _, p in frames])
    st.duration_s = (len(t) - 1) * DT


def _reaches(chain: Chain, q: np.ndarray, steps: list[Step]) -> bool:
    """Coarse pre-screen: can the arm follow the steps from q? IK on every 25th pose and each step's last."""
    for st in steps:
        for i in [*range(0, len(st.p), 25), len(st.p) - 1]:
            q, _ = chain.ik(st.r[i], st.p[i], q, iters=60)
            if np.linalg.norm(chain.fk(q)[1] - st.p[i]) > checks.REACH_MM or not chain.in_limits(q):
                return False
    return True


def plan(chain: Chain, q0: np.ndarray, skill: Skill, params: dict, goal: Pose, scene: Scene,
         goal_owner: str | None, limits: Limits, via: Pose | None = None) -> Plan:
    """The taught plan. If it fails and a segment opts in to "fallback", that segment becomes a joint-space
    move to the first arm pose (smallest move first) whose whole plan passes."""
    args = (chain, q0, skill, params, goal, scene, goal_owner, limits, via)
    taught = _attempt(*args)
    k = next((i for i, st in enumerate(taught.steps) if st.seg.fallback), None)
    if taught.ok or k is None:
        return taught
    later = [st for st in taught.steps[k + 1:] if st.kind == "arm"]
    for q in chain.ik_all(later[0].r[0], later[0].p[0], q0):
        if not _reaches(chain, q, later):
            continue
        out = _attempt(*args, joint=q)
        if not out.ok:
            continue
        try:
            collides = any(checks.self_collision_failure(st.name, chain, st.q, scene, line=bool(st.seg.fallback))
                           for st in out.steps if st.kind == "arm")
        except ValueError:  # this arm's shapes can't be checked against each other: don't swing it
            return taught
        if not collides:
            out.fallback = taught.steps[k].name
            return out
    return taught


def _attempt(chain: Chain, q0: np.ndarray, skill: Skill, params: dict, goal: Pose, scene: Scene,
             goal_owner: str | None, limits: Limits, via: Pose | None, joint: np.ndarray | None = None) -> Plan:
    """One plan, retimed. joint: arm pose the fallback segment moves to in joint space instead of its taught path."""
    current = chain.fk(q0)
    factors: dict[str, float] = {}
    for _ in range(4):  # retime rounds: one or two settle in practice
        applied = dict(factors)
        steps = place(skill, params, goal, current, factors, via)
        if joint is not None:
            st = next(st for st in steps if st.seg.fallback)
            _joint_move(chain, st, q0, joint, limits.max_joint_deg_s)
        out, changed = _solve(chain, q0, steps, scene, goal_owner, limits, factors)
        if not changed:
            break
    if changed:  # the joint paths were solved at older factors: don't report them as ok
        out.failed.append(checks.fail("speed", "", 0, "retiming to max_joint_deg_s didn't settle"))
    out.retimed = {k: v for k, v in applied.items() if v > 1.0}
    return out


def _solve(chain, q0, steps, scene, goal_owner, limits, factors) -> tuple[Plan, bool]:
    plan_ = Plan(steps)
    seen: set[str] = set()
    q_prev, end_prev = q0, chain.fk(q0)[1]
    changed = False
    fallback = any(st.q is not None for st in steps)  # it has a joint move

    def add(f):
        nonlocal bad
        if f:
            bad = bad or f["check"] in ("reach", "limits", "flip")
            if f["check"] not in seen:
                seen.add(f["check"])
                plan_.failed.append(f)

    for st in steps:
        if st.kind != "arm":
            continue
        bad = False
        solved = st.q is not None  # a joint move: nothing to solve, join up or retime
        if st.seg.kind == "replay" and np.linalg.norm(st.p[0] - end_prev) > checks.CONTINUITY_MM:
            add(checks.fail("continuity", st.name, 0,
                            f"starts {np.linalg.norm(st.p[0] - end_prev):.1f} mm from the previous end"))
        if not solved:
            st.q, reach = checks.ik_path(chain, st.p, st.r, q_prev)
            if reach:
                add(checks.fail("reach", st.name, *reach))
        add(checks.limits_failure(st.name, chain, st.q))
        add(checks.flip_failures(st.name, st.q, q_prev, limits.flip_step_deg))
        peak = checks.peak_speed_deg_s(st.q, st.q[0])  # in-segment only; the boundary step is the flip check's
        if peak > limits.max_joint_deg_s * 1.001 and not bad and not solved:
            factors[st.name] = factors.get(st.name, 1.0) * peak / limits.max_joint_deg_s * 1.02
            changed = True
        exempt = (goal_owner,) if (st.contact and goal_owner) else ()
        # on a fallback plan the arm's pose was never demonstrated: only the tool may touch the goal's owner
        skip, tool_only = ((), exempt) if fallback else (exempt, ())
        f, closest = checks.clearance_failure(st.name, chain, st.q, scene, skip, limits.min_clearance_mm,
                                              line=solved, tool_only=tool_only)
        add(f)
        plan_.closest_mm = min(plan_.closest_mm, closest)
        q_prev, end_prev = st.q[-1], st.p[-1]
    return plan_, changed
