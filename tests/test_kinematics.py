import json
from pathlib import Path

import numpy as np

from motion_skills.kinematics import Box, CapsuleObstacle, Chain, Scene, segment_distance

UR5E = json.loads((Path(__file__).parent / "fixtures" / "ur5e_kinematics.json").read_text())
HOME = np.radians([-90.0, -90.0, 90.0, -90.0, -90.0, 0.0])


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
