import copy
import json
from pathlib import Path

import numpy as np
import pytest

from motion_skills.kinematics import (
    Box,
    CapsuleObstacle,
    Chain,
    Scene,
    angle_between_deg,
    ov_to_matrix,
    rot_y,
    rot_z,
    segment_distance,
)

UR5E = json.loads((Path(__file__).parent / "fixtures" / "ur5e_kinematics.json").read_text())
HOME = np.radians([-90.0, -90.0, 90.0, -90.0, -90.0, 0.0])
READY = np.radians([-180.0, -90.0, 90.0, -90.0, -90.0, 0.0])  # as in test_plan


def test_chain_from_dict_round_trips_ik():
    chain = Chain(UR5E)
    r, p = chain.fk(HOME)
    q, ok = chain.ik(r, p + [10.0, 0.0, 0.0], HOME)
    assert ok
    assert np.allclose(chain.fk(q)[1], p + [10.0, 0.0, 0.0], atol=0.05)


def test_segment_distance():
    z = np.zeros(3)
    assert segment_distance(z, np.array([1.0, 0, 0]), np.array([0.5, 1.0, 0]), np.array([0.5, 2.0, 0])) == 1.0
    # parallel, offset
    assert np.isclose(segment_distance(z, np.array([1.0, 0, 0]), np.array([0, 0, 2.0]), np.array([1.0, 0, 2.0])), 2.0)
    # crossing
    assert np.isclose(segment_distance(np.array([-1.0, 0, 0]), np.array([1.0, 0, 0]), np.array([0, -1.0, 0]), np.array([0, 1.0, 0])), 0.0)
    # point-like segment
    assert np.isclose(segment_distance(z, z, np.array([3.0, 4.0, 0]), np.array([3.0, 4.0, 0])), 5.0)


def test_scene_capsule_and_box_clearances_and_skip():
    chain = Chain(UR5E)
    _, p = chain.fk(HOME)
    below = p - [0.0, 0.0, 300.0]
    scene = Scene(
        boxes=[Box("table/top", below - [50, 50, 10], below + [50, 50, 0])],
        capsules=[CapsuleObstacle("cab/bar", p + [0, -80, 260], p + [0, 80, 260], 7.5)],
        gripper_length_mm=100.0,
        gripper_radius_mm=20.0,
        skip_links=("base_link", "shoulder_link"),
    )
    c = scene.clearances(chain, HOME)
    assert set(c) == {"table/top", "cab/bar"}
    assert all(np.isfinite(v) for v in c.values())
    # skipping by component skips every geometry of it
    assert set(scene.clearances(chain, HOME, skip=("cab",))) == {"table/top"}
    assert set(scene.clearances(chain, HOME, skip=("table/top",))) == {"cab/bar"}


def test_capsule_clearance_value_along_tool_axis():
    chain = Chain(UR5E)
    r, p = chain.fk(HOME)
    axis, perp = r[:, 2], r[:, 0]
    tip = p + axis * 100.0
    mid = tip + axis * 40.0
    scene = Scene(
        boxes=[],
        capsules=[CapsuleObstacle("cab/bar", mid - perp * 50, mid + perp * 50, 7.5)],
        gripper_length_mm=100.0,
        gripper_radius_mm=20.0,
        skip_links=tuple(link.name for link in chain.links),
    )
    assert np.isclose(scene.clearances(chain, HOME)["cab/bar"], 40.0 - 20.0 - 7.5, atol=1e-6)


def test_tool_capsules_replace_the_single_gripper_capsule():
    chain = Chain(UR5E)
    r, p = chain.fk(HOME)
    beside = Box("cab/side", np.array([30.0, -50, 0]), np.array([130.0, 50, 100]), r, p)  # 30 mm off the z axis
    skip = tuple(link.name for link in chain.links)
    fat = Scene([beside], skip_links=skip)  # default 50 mm radius capsule
    assert fat.clearances(chain, HOME)["cab/side"] < 0
    thin = Scene([beside], skip_links=skip, tool_capsules=[(np.zeros(3), np.array([0, 0, 100.0]), 5.0)])
    assert np.isclose(thin.clearances(chain, HOME)["cab/side"], 25.0, atol=1e-6)


def _ref_box_distance(a, b, box, samples=24):
    best = np.inf
    for t in np.linspace(0.0, 1.0, samples):
        x = box.r.T @ (a + t * (b - a) - box.p)
        best = min(best, float(np.linalg.norm(np.maximum(np.maximum(box.lo - x, 0.0), x - box.hi))))
    return best


def _ref_clearances(scene, chain, q, skip=()):
    """The per-pair loop implementation that Scene.clearances replaced."""
    from motion_skills.kinematics import axis_angle
    frames = chain.frames(q)
    caps, starts = [], [(np.eye(3), np.zeros(3))]
    for i, (r, p) in enumerate(frames[:-1]):
        starts.append((r @ axis_angle(chain.joints[i].axis, q[i]), p))
    for (r, p), link in zip(starts, chain.links):
        if link.capsule is not None and link.name not in scene.skip_links:
            caps.append((p + r @ link.capsule.a, p + r @ link.capsule.b, link.capsule.r))
    r_ee, p_ee = frames[-1]
    caps += [(p_ee + r_ee @ a, p_ee + r_ee @ b, rad) for a, b, rad in scene.tool_capsules]
    out = {}
    for box in scene.boxes:
        if box.name not in skip:
            out[box.name] = min(_ref_box_distance(a, b, box) - rad for a, b, rad in caps)
    for cap in scene.capsules:
        if cap.name not in skip:
            out[cap.name] = min(segment_distance(a, b, cap.a, cap.b) - rad - cap.r for a, b, rad in caps)
    return out


def test_vectorised_clearances_match_the_loop_reference_on_random_scenes():
    rng = np.random.default_rng(7)
    chain = Chain(json.loads((Path(__file__).parent / "fixtures" / "ur5e_kinematics.json").read_text()))
    for _ in range(4):
        boxes = [Box(f"c/b{k}", -rng.uniform(5, 100, 3), rng.uniform(5, 100, 3),
                     rot_z(rng.uniform(-3, 3)) @ rot_y(rng.uniform(-1, 1)), rng.uniform(-500, 700, 3)) for k in range(12)]
        caps = [CapsuleObstacle(f"c/p{k}", rng.uniform(-500, 700, 3), rng.uniform(-500, 700, 3), 10.0) for k in range(6)]
        caps.append(CapsuleObstacle("c/point", np.array([400.0, 0, 300]), np.array([400.0, 0, 300]), 5.0))
        tool = [(rng.uniform(-30, 30, 3), rng.uniform(-30, 30, 3) + [0, 0, 100], 15.0) for _ in range(5)]
        tool.append((np.array([0, 0, 50.0]),) * 2 + (8.0,))  # a sphere
        scene = Scene(boxes, caps, tool_capsules=tool)
        for _ in range(15):
            q = rng.uniform(-np.pi, np.pi, 6)
            got, want = scene.clearances(chain, q), _ref_clearances(scene, chain, q)
            assert list(got) == list(want)
            assert np.allclose(list(got.values()), list(want.values()), atol=1e-6, rtol=0)


XARM6 = Chain.from_file(Path(__file__).parent / "fixtures" / "xarm6_kinematics.json")
START = np.radians([2.4614, -1.8401, -19.7135, 1.8472, -67.8467, 271.5265])
TARGET = (ov_to_matrix(0, 0, -1, 90), np.array([250.0, -180.0, 325.0]))  # flange pointing down


def test_ik_all_finds_every_distinct_pose_nearest_first():
    sols = XARM6.ik_all(*TARGET, START)
    assert len(sols) >= 2
    for q in sols:
        r, p = XARM6.fk(q)
        assert XARM6.in_limits(q)
        assert np.linalg.norm(p - TARGET[1]) < 0.1
        assert angle_between_deg(r, TARGET[0]) < 0.01
    moves = [np.abs(q - START).max() for q in sols]
    assert moves == sorted(moves)
    assert all(np.abs(a - b).max() >= 0.01 for i, a in enumerate(sols) for b in sols[i + 1 :])
    assert min(q[4] for q in sols) < 0 < max(q[4] for q in sols)  # both wrist configurations
    assert np.array_equal(sols, XARM6.ik_all(*TARGET, START))
    for q in sols:  # no joint could be a whole turn closer to START and still be in limits
        for turn in 2 * np.pi * np.vstack([np.eye(6), -np.eye(6)]):
            assert not XARM6.in_limits(q + turn) or np.abs(q + turn - START).sum() >= np.abs(q - START).sum()


def test_ik_all_respects_tight_limits():
    tight = copy.deepcopy(XARM6)
    tight.joints[5].lo, tight.joints[5].hi = np.radians([-90.0, 90.0])
    # START has joint 6 at 271 deg; from the same pose a turn back, inside the tight limits
    sols = tight.ik_all(*TARGET, START - [0, 0, 0, 0, 0, 2 * np.pi])
    assert sols
    assert all(tight.in_limits(q) for q in sols)
    assert all(np.linalg.norm(tight.fk(q)[1] - TARGET[1]) < 0.1 for q in sols)


def test_ik_all_out_of_reach_is_empty():
    assert XARM6.ik_all(TARGET[0], np.array([2500.0, 0, 325]), START) == []


def test_self_clearance_is_positive_in_ordinary_poses():
    assert Scene([]).self_clearance(XARM6, START)[0] > 0
    assert Scene([]).self_clearance(Chain(UR5E), READY)[0] > 0  # base and upper arm sit ~5 mm apart


def test_self_clearance_is_negative_when_folded_onto_itself():
    q = np.zeros(6)
    q[2] = XARM6.joints[2].hi  # elbow folded as far as it goes
    gap, pair = Scene([]).self_clearance(XARM6, q)
    assert gap < 0
    assert pair == "base_top and lower_forearm"


FAR_TOOL = [(np.array([0.0, 0.0, 1e6]), np.array([0.0, 0.0, 1e6]), 1.0)]


def only_capsules(*keep):
    chain = copy.deepcopy(XARM6)
    for link in chain.links:
        if link.name not in keep:
            link.capsule = None
    return chain


def test_self_clearance_neighbours_are_by_position_in_the_arm():
    """upper_forearm has no capsule, which must not make upper_arm and lower_forearm neighbours."""
    q = np.zeros(6)
    q[2] = XARM6.joints[2].hi
    gap, pair = Scene([], tool_capsules=FAR_TOOL).self_clearance(only_capsules("upper_arm", "lower_forearm"), q)
    assert pair == "upper_arm and lower_forearm" and gap < 0


def test_self_clearance_raises_when_nothing_can_be_compared():
    for chain in (only_capsules(), only_capsules("gripper_mount")):
        with pytest.raises(ValueError, match="no two bodies"):
            Scene([]).self_clearance(chain, START)
