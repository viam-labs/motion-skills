# tests/test_plan.py
import copy
import json
from pathlib import Path

import numpy as np
import pytest
import pytransform3d.rotations as pr

from motion_skills import checks
from motion_skills.checks import clearance_failure, ik_path, self_collision_failure

from motion_skills.dmp import DT, fit_cartesian, fit_position
from motion_skills.kinematics import Box, CapsuleObstacle, Chain, Scene, angle_between_deg, matrix_to_ov, rot_z
from motion_skills.plan import Limits, place, plan
from motion_skills.skill import from_dict

UR5E = json.loads((Path(__file__).parent / "fixtures" / "ur5e_kinematics.json").read_text())
CHAIN = Chain(UR5E)
READY = np.radians([-180.0, -90.0, 90.0, -90.0, -90.0, 0.0])
R_DOWN = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]])
DOWN_OV = list(matrix_to_ov(R_DOWN))
GOAL = (np.eye(3), np.array([300.0, -180.0, 250.0]))  # the wipe example's table corner, in front of READY
W200 = {"w_mm": 200.0}


def wipe_skill(press=15.0):
    """approach (world, cartesian) -> press (replay) -> 200 mm sweep along x (position dmp)."""
    _, p0 = CHAIN.fk(READY)
    hover = GOAL[1] + [0, 0, 140.0]
    n = 300
    u = np.linspace(0, 1, n)
    s = 10 * u**3 - 15 * u**4 + 6 * u**5  # min-jerk: at rest at both ends
    r0, _ = CHAIN.fk(READY)
    q0, q1 = pr.quaternion_from_matrix(r0), pr.quaternion_from_matrix(R_DOWN)
    rots = [pr.matrix_from_quaternion(pr.quaternion_slerp(q0, q1, si, shortest_path=True)) for si in s]
    approach = fit_cartesian(np.arange(n) * DT, p0 + np.outer(s, hover - p0), rots, 25)
    press_rows = [[0, 0, 140 - 50 * si] + DOWN_OV for si in np.linspace(0, 1, 50)]
    m = 200
    sweep = np.column_stack([200 * (0.5 - 0.5 * np.cos(np.pi * np.linspace(0, 1, m))), np.zeros(m), np.full(m, 90.0)])
    wipe = fit_position(np.arange(m) * DT, sweep, DOWN_OV, 30)
    return from_dict({
        "format": 1, "name": "w", "goal": {},
        "params": {"w_mm": {"min": 100, "max": 400, "demo": 200}},
        "segments": [
            {"name": "approach", "kind": "dmp", "frame": "world", "fit": approach},
            {"name": "press", "kind": "replay", "frame": "goal", "contact": {"press_mm": press}, "poses": press_rows},
            {"name": "wipe", "kind": "dmp", "frame": "goal", "contact": {"press_mm": press},
             "scale": {"x": "w_mm"}, "keep_speed": True, "fit": wipe},
            {"name": "release", "kind": "gripper", "action": "open"},
        ],
        "demo": {},
    })


def test_place_chains_segments_and_applies_press():
    sk = wipe_skill()
    steps = place(sk, {"w_mm": 300.0}, GOAL, CHAIN.fk(READY))
    arm = [s for s in steps if s.kind == "arm"]
    assert [s.name for s in arm] == ["approach", "press", "wipe"]
    # approach starts at the current pose and ends at the pressed press start
    assert np.allclose(arm[0].p[0], CHAIN.fk(READY)[1], atol=1.0)
    assert np.allclose(arm[0].p[-1], GOAL[1] + [0, 0, 140 - 15], atol=2.0)
    # the wipe runs at the pressed height, 300 mm long, from the press end
    assert np.allclose(arm[2].p[:, 2], GOAL[1][2] + 90 - 15, atol=0.5)
    assert np.isclose(np.ptp(arm[2].p[:, 0]), 300.0, rtol=0.02)
    assert np.allclose(arm[2].p[0], arm[1].p[-1], atol=0.5)
    # keep_speed: 1.5x the path, 1.5x the time
    assert abs(len(arm[2].p) - 1.5 * 200) <= 3
    assert steps[-1].kind == "gripper" and steps[-1].action == "open"


def test_rotated_goal_places_in_goal_frame():
    rg, pg = rot_z(np.radians(140.0)), GOAL[1]
    approach, press, wipe = [s for s in place(wipe_skill(), {"w_mm": 300.0}, (rg, pg), CHAIN.fk(READY)) if s.kind == "arm"]
    assert np.allclose(approach.p[-1], pg + [0, 0, 125], atol=0.5)
    assert np.allclose(wipe.p[0], press.p[-1], atol=0.5)
    assert np.isclose(np.ptp((wipe.p - pg) @ rg[:, 0]), 300.0, rtol=0.02)
    assert np.allclose(wipe.p[:, 2], pg[2] + 75, atol=0.5)
    for r in wipe.r:
        assert angle_between_deg(r, rg @ R_DOWN) < 0.5


def test_plan_passes_with_contact_exemption_and_fails_without():
    sk = wipe_skill()
    table = Box("table/top", GOAL[1] + [-100, -300, -200], GOAL[1] + [500, 300, 0])
    scene = Scene([table], gripper_length_mm=20.0, gripper_radius_mm=50.0, skip_links=("base_link", "shoulder_link"))
    ok = plan(CHAIN, READY, sk, W200, GOAL, scene, "table", Limits())
    assert ok.ok, ok.failed
    no_owner = plan(CHAIN, READY, sk, W200, GOAL, scene, None, Limits())
    assert not no_owner.ok and {f["check"] for f in no_owner.failed} == {"clearance"}


def test_speed_retimes_instead_of_failing():
    sk = wipe_skill()
    p = plan(CHAIN, READY, sk, W200, GOAL, Scene([]), None, Limits(max_joint_deg_s=20.0))
    assert p.ok
    assert p.retimed and all(f > 1.0 for f in p.retimed.values())
    for st in p.steps:
        if st.kind == "arm":
            assert np.degrees(np.abs(np.diff(st.q, axis=0)).max()) / DT <= 20.0 * 1.001


def test_failures_reach_limits_flip_continuity():
    sk = wipe_skill()
    far = (np.eye(3), np.array([2500.0, 0.0, 250.0]))
    assert "reach" in {f["check"] for f in plan(CHAIN, READY, sk, W200, far, Scene([]), None, Limits()).failed}

    # a replay after a replay that starts 30 mm from where the first ended (as drawer move_in -> pull)
    d = copy.deepcopy(sk)
    nudge = copy.deepcopy(d.segments[1])
    nudge.name = "nudge"
    last = nudge.poses[-1]
    nudge.poses = [[30.0, 0.0, last[2]] + last[3:]] * 5
    d.segments.insert(2, nudge)
    assert "continuity" in {f["check"] for f in plan(CHAIN, READY, d, W200, GOAL, Scene([]), None, Limits()).failed}

    tight = copy.deepcopy(CHAIN)
    tight.joints[0].lo, tight.joints[0].hi = READY[0] - 0.01, READY[0] + 0.01
    assert "limits" in {f["check"] for f in plan(tight, READY, sk, W200, GOAL, Scene([]), None, Limits()).failed}


def test_capsule_obstacle_too_close():
    sk = wipe_skill()
    bar = CapsuleObstacle("bar/b", GOAL[1] + [100, -50, 200], GOAL[1] + [100, 50, 200], 10.0)
    p = plan(CHAIN, READY, sk, W200, GOAL, Scene([], capsules=[bar], gripper_length_mm=20, gripper_radius_mm=50), None, Limits())
    assert not p.ok and p.failed[0]["check"] == "clearance" and "bar/b" in p.failed[0]["detail"]


from motion_skills.checks import flip_failures


def test_flip_check():
    q = np.zeros((5, 6))
    q[3, 2] = np.radians(10)
    f = flip_failures("s", q, np.zeros(6), 5.0)
    assert f and f["check"] == "flip" and abs(f["t_s"] - 3 * DT) < 1e-9
    assert flip_failures("s", np.zeros((5, 6)), np.zeros(6), 5.0) is None


XARM6 = Chain.from_file(Path(__file__).parent / "fixtures" / "xarm6_kinematics.json")
START = np.radians([2.4614, -1.8401, -19.7135, 1.8472, -67.8467, 271.5265])
WIPE_PATCH = json.loads((Path(__file__).parent.parent / "skills" / "wipe_patch.json").read_text())
PATCH_GOAL = (np.eye(3), np.array([250.0, -180.0, 200.0]))


def patch_plan(fallback=True, w_mm=200.0, goal=PATCH_GOAL, deg_s=60.0, obstacles=(), wipe=True):
    """skills/wipe_patch.json on the xArm6, over a table on a pedestal at PATCH_GOAL."""
    d = copy.deepcopy(WIPE_PATCH)
    if not fallback:  # the shipped file opts in
        del next(s for s in d["segments"] if s["name"] == "approach")["fallback"]
    if not wipe:
        d["segments"] = [s for s in d["segments"] if s["name"] != "wipe"]
        next(s for s in d["segments"] if s["name"] == "approach")["fit"]["duration_s"] = 0.2
        press = next(s for s in d["segments"] if s["name"] == "press")
        press["poses"] = press["poses"][:5]
    g = PATCH_GOAL[1]
    scene = Scene([Box("table/top", g + [-50, -50, -30], g + [450, 410, 0]),
                   Box("table/pedestal", g + [100, 80, -250], g + [300, 280, -30]), *obstacles],
                  skip_links=("base", "base_top", "lower_forearm"),
                  tool_capsules=[(np.array([0.0, 0.0, 30.0]), np.array([0.0, 0.0, 45.0]), 30.0)])
    return plan(XARM6, START, from_dict(d), {"w_mm": w_mm, "h_mm": 200.0}, goal, scene, "table", Limits(deg_s, 2.0))


@pytest.fixture(scope="module")
def taught():
    return patch_plan(fallback=False)


@pytest.fixture(scope="module")
def swung():
    return patch_plan()


def arm_steps(p):
    return [s for s in p.steps if s.kind == "arm"]


def test_taught_approach_fails_and_without_the_key_nothing_replaces_it(taught):
    assert not taught.ok
    assert {(f["check"], f["segment"]) for f in taught.failed} == {("flip", "approach"), ("limits", "approach")}
    assert taught.summary()["fallback"] is None


def test_fallback_replaces_a_failing_approach_with_a_joint_move(swung):
    assert swung.ok, swung.failed
    assert swung.summary()["fallback"] == "approach"
    approach = arm_steps(swung)[0]
    assert approach.name == "approach" and np.array_equal(approach.q[0], START)
    q = np.vstack([s.q for s in arm_steps(swung)])
    assert np.degrees(np.abs(np.diff(q, axis=0))).max() <= Limits().flip_step_deg
    for st in arm_steps(swung):
        assert np.degrees(np.abs(np.diff(st.q, axis=0))).max() / DT <= 60.0 * 1.001
    assert len(approach.p) == len(approach.r) == len(approach.q)
    assert np.isclose(approach.duration_s, (len(approach.q) - 1) * DT)
    for qi, pi, ri in zip(approach.q, approach.p, approach.r):
        r_fk, p_fk = XARM6.fk(qi)
        assert np.allclose(pi, p_fk) and np.allclose(ri, r_fk)


def test_fallback_tries_the_next_arm_pose():
    p = patch_plan(w_mm=300.0)  # the nearest arm pose runs out of reach mid-wipe
    assert p.ok, p.failed
    assert arm_steps(p)[0].q[-1][4] > 0


def test_fallback_move_is_timed_to_the_speed_limit(swung):
    slow = patch_plan(deg_s=20.0)
    assert slow.ok, slow.failed
    assert np.isclose(arm_steps(slow)[0].duration_s, 3 * arm_steps(swung)[0].duration_s, rtol=0.02)


def test_fallback_returns_the_taught_failures_when_no_arm_pose_passes():
    far = (np.eye(3), np.array([2500.0, -180.0, 200.0]))
    p = patch_plan(goal=far, wipe=False)  # IK on unreachable poses is slow, so a short skill: no wipe, few poses
    assert not p.ok and p.fallback is None
    assert p.failed == patch_plan(fallback=False, goal=far, wipe=False).failed


def test_fallback_move_is_checked_against_obstacles(swung):
    """A post on the nearest passing move's flange path: the other arm pose is used instead."""
    approach = arm_steps(swung)[0]
    mid = approach.p[len(approach.p) // 2]
    p = patch_plan(obstacles=[Box("post/box", mid - 20, mid + 20)])
    assert p.ok and p.fallback == "approach", p.failed
    assert not np.allclose(arm_steps(p)[0].q[-1], approach.q[-1], atol=0.01)


def test_fallback_rejects_a_self_colliding_pose(monkeypatch, taught):
    monkeypatch.setattr(Scene, "self_clearance", lambda *_: (-1.0, "a and b"))
    assert self_collision_failure("s", XARM6, START[None], Scene([]))["check"] == "self_collision"
    p = patch_plan()
    assert not p.ok and p.failed == taught.failed and p.fallback is None


def test_fallback_key_changes_nothing_when_the_taught_plan_passes():
    sk = wipe_skill()
    opted = copy.deepcopy(sk)
    opted.segments[0].fallback = "joint"
    a = plan(CHAIN, READY, sk, W200, GOAL, Scene([]), None, Limits())
    b = plan(CHAIN, READY, opted, W200, GOAL, Scene([]), None, Limits())
    assert a.ok and b.fallback is None and a.summary() == b.summary()
    for x, y in zip(arm_steps(a), arm_steps(b)):
        assert np.array_equal(x.q, y.q) and np.array_equal(x.p, y.p) and np.array_equal(x.r, y.r)


def test_fallback_contact_exempts_only_the_tool():
    """A table and start where the joint move used to pass with upper_arm_link 8.8 mm inside the table."""
    table = Box("table/top", np.array([-50.0, -50.0, -30.0]), np.array([450.0, 410.0, 0.0]),
                r=rot_z(-np.pi / 2), p=np.array([-260.0736669, -155.2424226, 250.3186163]))
    floor = Box("floor", np.array([-5000.0, -5000.0, -100.0]), np.array([5000.0, 5000.0, -1.0]))
    scene = Scene([table, floor], gripper_length_mm=20, gripper_radius_mm=50, skip_links=("base_link", "shoulder_link"))
    q0 = np.radians([-186.4837235, -93.088202, 61.06583, -93.3221866, -102.3932644, 47.5984619])
    sk = from_dict(copy.deepcopy(WIPE_PATCH))
    p = plan(CHAIN, q0, sk, {"w_mm": 200.0, "h_mm": 200.0}, (table.r, table.p), scene, "table", Limits())
    if p.ok:  # no link but the tool may come within min_clearance_mm of the table, contact or not
        far_tool = [(np.array([0.0, 0.0, -1e6]), np.array([0.0, 0.0, -1e6]), 1.0)]
        links = Scene([table], skip_links=scene.skip_links, tool_capsules=far_tool)
        assert min(links.clearances(CHAIN, q)["table/top"] for st in arm_steps(p) for q in st.q[::5]) >= 10.0


def test_fallback_checks_self_collision_past_the_approach(monkeypatch, swung):
    approach, press, wipe = arm_steps(swung)
    before = np.vstack([approach.p, press.p])
    only_wipe = np.array([x for x in wipe.p if np.linalg.norm(before - x, axis=1).min() > 50])
    assert len(only_wipe)

    def overlap_in_wipe(_, chain, q):
        near = np.linalg.norm(only_wipe - chain.fk(q)[1], axis=1).min() < 5
        return (-1.0, "a and b") if near else (1.0, "a and b")

    monkeypatch.setattr(Scene, "self_clearance", overlap_in_wipe)
    p = patch_plan()
    assert not p.ok and p.fallback is None


def test_fallback_returns_the_taught_failures_when_self_collision_cant_be_checked(monkeypatch, taught):
    def uncheckable(*_):
        raise ValueError("no two bodies to compare")

    monkeypatch.setattr(Scene, "self_clearance", uncheckable)
    p = patch_plan()
    assert not p.ok and p.failed == taught.failed and p.fallback is None


def test_joint_move_is_checked_once_per_degree(monkeypatch, swung):
    """Every check of the joint move sees poses no more than 1 deg apart."""
    move = arm_steps(swung)[0].q
    q = move[0] + np.linspace(0, 1, 50)[:, None] * (move[-1] - move[0])  # many degrees between points
    seen = []
    monkeypatch.setattr(Scene, "self_clearance", lambda _, chain, qi: seen.append(qi) or (1.0, ""))
    monkeypatch.setattr(Scene, "clearances", lambda _, chain, qi, skip=(), tool_only=(): seen.append(qi) or {})
    for check in (lambda: self_collision_failure("s", XARM6, q, Scene([]), line=True),
                  lambda: clearance_failure("s", XARM6, q, Scene([]), (), 2.0, line=True)):
        seen.clear()
        check()
        assert np.degrees(np.abs(np.diff(seen, axis=0)).max()) <= 1.0 + 1e-9
        assert np.allclose(seen[0], q[0]) and np.allclose(seen[-1], q[-1])


def test_only_the_joint_move_is_checked_densely(monkeypatch):
    used = []
    for name in ("clearance_failure", "self_collision_failure"):
        real = getattr(checks, name)

        def spy(segment, *a, _name=name, _real=real, line=False, **k):
            used.append((_name, segment, line))
            return _real(segment, *a, line=line, **k)

        monkeypatch.setattr(checks, name, spy)
    assert patch_plan().ok
    assert {(n, s) for n, s, line in used if line} == {("clearance_failure", "approach"), ("self_collision_failure", "approach")}


def test_ik_path_stops_trying_hard_after_the_first_miss(monkeypatch):
    r, p = CHAIN.fk(READY)
    pts = np.array([p, [2500.0, 0.0, 0.0], p, p])
    used = []
    real = Chain.ik
    monkeypatch.setattr(Chain, "ik", lambda self, *a, iters=200: used.append(iters) or real(self, *a, iters=iters))
    q, failure = ik_path(CHAIN, pts, [r] * 4, READY)
    assert failure[0] == 1 and len(q) == 4
    assert used == [200, 200, 60, 60]
