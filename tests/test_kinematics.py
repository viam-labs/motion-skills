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
    axis_angle,
    box_gaps,
    matrix_to_ov,
    orientation_matrix,
    ov_to_matrix,
    rot_y,
    rot_z,
    rotation_error,
    segment_distance,
    segments_as_boxes,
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
    frames = chain.frames(q)
    caps, starts = [], [(np.eye(3), np.zeros(3))]
    for i, (r, p) in enumerate(frames[:-1]):
        starts.append((r @ axis_angle(chain.joints[i].axis, q[i]), p))
    for (r, p), link in zip(starts, chain.links):
        if link.name not in scene.skip_links:
            caps += [(p + r @ c.a, p + r @ c.b, c.r) for c in link.capsules]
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
    assert pair == "base_top and wrist_link"
    assert np.isclose(gap, -35.54, atol=0.01)


FAR_TOOL = [(np.array([0.0, 0.0, 1e6]), np.array([0.0, 0.0, 1e6]), 1.0)]


def only_capsules(*keep):
    chain = copy.deepcopy(XARM6)
    for link in chain.links:
        if link.name not in keep:
            link.capsules = []
        link.boxes = []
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


def test_self_clearance_sees_a_collision_only_a_box_link_has():
    q = np.radians([-8.0, 111, -43, -137, -23, 261])
    gap, pair = Scene([]).self_clearance(XARM6, q)
    assert pair == "base_top and wrist_link" and -25 < gap < -10
    skipping = Scene([], skip_links=("base", "base_top", "wrist_link"))
    assert skipping.self_clearance(XARM6, q) == (gap, pair)  # skip_links is for obstacles only


def test_self_clearance_tool_is_the_wrists_neighbour():
    """gripper_mount is a 1 mm placeholder. A wide tool overlaps the wrist it is bolted to, which is not a collision."""
    wide = Scene([], tool_capsules=[(np.zeros(3), np.array([0.0, 0.0, 60.0]), 50.0)])
    gap, pair = wide.self_clearance(XARM6, START)
    assert gap > 0 and pair != "wrist_link and tool"


def test_self_clearance_tool_stays_past_wrist_links_that_cannot_be_checked():
    spec = copy.deepcopy(UR5E)
    for link in spec["links"]:
        if link["id"] in ("wrist_1_link", "wrist_2_link", "ee_link"):
            link["geometry"] = {"type": "mesh"}
    q = np.radians([38.0, 83.0, 16.0, 157.0, 114.0, -179.0])  # the tool is inside the forearm
    gap, pair = Scene([], gripper_radius_mm=50.0).self_clearance(Chain(spec), q)
    assert pair == "forearm_link and tool" and gap < 0


def test_self_clearance_unchanged_without_box_links():
    gap, pair = Scene([]).self_clearance(Chain(UR5E), READY)
    assert np.isclose(gap, 5.0, atol=1e-9) and pair == "base_link and upper_arm_link"


def test_self_clearance_never_pairs_one_body_or_neighbours():
    """The Lite6 has links of several shapes, and several links in one group."""
    chain = Chain.from_file(ARMS / "lite6.json")
    group = {link.name: link.group for link in chain.links}
    group["tool"] = 1 + max(link.group for link in chain.links if link.boxes or any(c.r > 1 for c in link.capsules))
    lo, hi = [j.lo for j in chain.joints], [j.hi for j in chain.joints]
    for q in np.random.default_rng(3).uniform(lo, hi, (50, chain.dof)):
        for scene in (Scene([]), Scene([], tool_capsules=FAR_TOOL)):
            first, second = scene.self_clearance(chain, q)[1].split(" and ")
            assert group[second] - group[first] > 1


ARMS = Path(__file__).parent / "fixtures" / "arms"
RDK = json.loads((ARMS / "rdk_reference.json").read_text())


@pytest.mark.parametrize("arm", sorted(RDK))
def test_arm_files_match_rdk(arm):
    chain = XARM6 if arm == "xarm6" else Chain.from_file(ARMS / f"{arm}.json")
    assert chain.dof == len(RDK[arm][0]["q_rad"])
    for row in RDK[arm]:
        q = np.array(row["q_rad"])
        r, p = chain.fk(q)
        assert np.allclose(p, row["p_mm"], atol=1e-6) and np.allclose(r, row["r"], atol=1e-9)
        seen = {}
        for link, (rl, pl) in zip(chain.links, chain.frames(q)):
            r0 = rl @ link.rotation.T  # shapes sit in the frame before the link's own offset
            p0 = pl - r0 @ link.translation
            for c in [(k.a + k.b) / 2 for k in link.capsules] + [b.c for b in link.boxes]:
                seen[link.name] = p0 + r0 @ c
        assert seen.keys() == row["shape_centres_mm"].keys()
        assert all(np.allclose(seen[k], v, atol=1e-6) for k, v in row["shape_centres_mm"].items())


def test_orientation_formats():
    want = rot_z(0.3) @ rot_y(-0.4) @ axis_angle(np.array([1.0, 0, 0]), 0.5)
    ov = matrix_to_ov(want)
    turn = rotation_error(want, np.eye(3))
    angle = np.linalg.norm(turn)
    w, (x, y, z) = np.cos(angle / 2), np.sin(angle / 2) * turn / angle
    xyz = dict(zip("xyz", ov[:3]))
    for kind, value in (
        ("ov_degrees", {**xyz, "th": ov[3]}),
        ("ov_radians", {**xyz, "th": np.radians(ov[3])}),
        ("euler_angles", {"roll": 0.5, "pitch": -0.4, "yaw": 0.3}),
        ("axis_angles", {**dict(zip("xyz", turn / angle)), "th": angle}),
        ("quaternion", {"w": w, "x": x, "y": y, "z": z}),
        ("quaternion", {"w": -w, "x": -x, "y": -y, "z": -z}),
    ):
        assert np.allclose(orientation_matrix({"type": kind, "value": value}), want, atol=1e-9), kind
    assert np.allclose(orientation_matrix(None), np.eye(3)) and np.allclose(orientation_matrix({"type": ""}), np.eye(3))
    with pytest.raises(ValueError, match="orientation"):
        orientation_matrix({"type": "nope", "value": {}})


LINK = {"id": "l", "parent": "world", "translation": {"x": 0, "y": 0, "z": 0}}


def test_shapes_as_rdk_rewrites_them():
    """RDK writes every size field, and capital X Y Z, so a shape's type decides, not which fields are there."""
    zero = {"type": "quaternion", "value": {"W": 1, "X": 0, "Y": 0, "Z": 0}}
    at = {"translation": {"X": 9, "Y": 0, "Z": 0}, "orientation": zero, "Label": "s"}
    box = {"type": "box", "x": 2, "y": 4, "z": 6, "r": 0, "l": 0, **at}
    capsule = {"type": "capsule", "x": 0, "y": 0, "z": 0, "r": 1, "l": 4, **at}
    link = Chain({"links": [{**LINK, "geometry": box, "geometries": [capsule]}]}).links[0]  # a link can hold several
    assert np.allclose(link.boxes[0].h, [1, 2, 3]) and np.allclose(link.boxes[0].c, [9, 0, 0])
    assert np.allclose(link.capsules[0].a, [9, 0, -1]) and np.allclose(link.capsules[0].b, [9, 0, 1])
    assert (len(link.boxes), len(link.capsules), link.unchecked) == (1, 1, False)
    rod = Chain._link({**LINK, "geometry": {"type": "cylinder", "r": 5, "l": 40}})  # flat ends: use the box around it
    assert np.allclose(rod.boxes[0].h, [5, 5, 20]) and not rod.capsules


def test_unusable_shapes_are_flagged():
    for bad in ({"type": "mesh"}, {"x": 10, "y": 0, "z": 10}):
        link = Chain._link({**LINK, "geometry": bad})
        assert link.unchecked and not link.boxes and not link.capsules
    assert not Chain._link(LINK).unchecked  # no shape given: nothing to flag


def test_files_that_cannot_be_fully_read_are_refused():
    good = json.loads((ARMS / "lite6.json").read_text())
    for change, message in (
        (lambda d: d["joints"][0].update(type="prismatic"), "prismatic"),
        (lambda d: d["joints"][5].update(mimic={"joint": "waist"}), "mimic"),
        (lambda d: d["links"].append({**LINK, "id": "extra", "parent": "wrist_link"}), "more than one"),
        (lambda d: d["links"][-1].update(parent="nowhere"), "not connected"),
        (lambda d: d["links"].pop(), "ends in a joint"),
        (lambda d: d.update(kinematic_param_type="DH"), "DH"),
    ):
        bad = copy.deepcopy(good)
        change(bad)
        with pytest.raises(ValueError, match=message):
            Chain(bad)


def test_links_without_a_joint_between_them_are_one_body():
    lite6 = Chain.from_file(ARMS / "lite6.json")
    group = {link.name: link.group for link in lite6.links}
    assert group["lower_forearm"] == group["lower_forearm_filler"] == group["wrist_link"] - 1


@pytest.mark.parametrize(
    "change, message",
    [
        (lambda d: d.update(output_frames=["wrist_link"]), "output_frames"),
        (lambda d: d.update(output_frames=["gripper_mount", "wrist_link"]), "output_frames"),
        (lambda d: d["links"][2].pop("id"), "id"),
        (lambda d: d["joints"][2].pop("id"), "id"),
        (lambda d: d["joints"][2].update(id=3), "id"),
        (lambda d: d["joints"][2].update(parent=["upper_arm"]), "parent"),
        (lambda d: d["joints"][2].pop("axis"), "elbow.*zero axis"),
        (lambda d: d["joints"][2]["axis"].update(y="1"), "elbow.*finite number"),
        (lambda d: d["joints"][2].update(min=float("-inf")), "elbow.*finite number"),
        (lambda d: d["links"][2]["translation"].update(x=float("nan")), "upper_arm.*finite number"),
        (lambda d: d["links"][2].update(translation=[0, 0, 0]), "link upper_arm"),
        (lambda d: d["links"][2]["geometry"].update(r=True), "upper_arm.*finite number"),
        (lambda d: d["joints"][5].update(mimic={}), "mimic"),
    ],
)
def test_bad_values_are_refused_by_name(change, message):
    spec = json.loads((ARMS / "lite6.json").read_text())
    change(spec)
    with pytest.raises(ValueError, match=message):
        Chain(spec)


def test_nulls_and_missing_limits_read_as_zero_and_the_last_link_may_be_named():
    """As RDK (Go) reads them."""
    spec = json.loads((ARMS / "lite6.json").read_text())
    spec["output_frames"] = [spec["links"][-1]["id"]]
    spec["joints"][0].update(min=None)
    del spec["joints"][0]["max"]
    spec["links"][0]["translation"] = {"x": None, "y": None, "z": None}
    chain = Chain(spec)
    assert chain.joints[0].lo == chain.joints[0].hi == 0
    assert np.isfinite(chain.fk(np.zeros(6))[1]).all()


def test_box_rotation_follows_the_shape_orientation():
    (box,) = next(link for link in XARM6.links if link.name == "upper_forearm").boxes
    s = np.sqrt(0.5)  # ov (s, 0, -s): the box's z axis points down and forward
    assert np.allclose(box.r, [[-s, 0, s], [0, 1, 0], [-s, 0, -s]], atol=1e-9)


def test_xarm6_box_links():
    links = {link.name: link for link in XARM6.links}
    assert np.allclose(links["wrist_link"].boxes[0].h, [75, 50, 62.5])
    assert np.allclose(links["upper_forearm"].boxes[0].h, [40, 90, 125])
    assert not links["lower_forearm"].boxes and not any(link.unchecked for link in XARM6.links)


def test_box_gaps_known_values():
    eye, h = np.eye(3)[None], np.full((1, 3), 10.0)
    at = lambda *c: box_gaps(np.zeros((1, 3)), eye, h, np.array([c], float), eye, h)[0]
    assert np.isclose(at(50, 0, 0), 30)                      # face to face
    assert np.isclose(at(30, 30, 0), 10 * np.sqrt(2))        # edge to edge
    assert np.isclose(at(30, 30, 30), 10 * np.sqrt(3))       # corner to corner
    assert np.isclose(at(15, 0, 0), -5)                      # overlap
    turned = rot_z(np.pi / 4)[None]
    assert np.isclose(box_gaps(np.zeros((1, 3)), eye, h, np.array([[50.0, 0, 0]]), turned, h)[0], 40 - 10 * np.sqrt(2))


def test_box_gaps_never_exceed_a_real_distance_between_the_boxes():
    rng = np.random.default_rng(0)
    n = 300
    rot = lambda: np.array([rot_z(a) @ rot_y(b) @ rot_z(c) for a, b, c in rng.uniform(-3, 3, (n, 3))])
    ca, cb = np.zeros((n, 3)), rng.uniform(-300, 300, (n, 3))
    ra, rb, ha, hb = rot(), rot(), rng.uniform(5, 120, (n, 3)), rng.uniform(5, 120, (n, 3))
    hb[::2, :2] = 0  # half of them are segments
    gap = box_gaps(ca, ra, ha, cb, rb, hb)
    ua, ub = rng.uniform(-1, 1, (2, n, 4000, 3))
    for u in (ua, ub):
        u[:, ::2] = np.sign(u[:, ::2])  # corners too
    pa = np.einsum("nij,nkj->nki", ra, ua * ha[:, None]) + ca[:, None]
    pb = np.einsum("nij,nkj->nki", rb, ub * hb[:, None]) + cb[:, None]
    assert (gap <= np.linalg.norm(pa - pb, axis=2).min(axis=1) + 1e-6).all()
    assert (gap > 0).any() and (gap < 0).any()


def test_box_gaps_of_a_segment_beside_a_box():
    c, r, h = segments_as_boxes(np.array([[50.0, 0, -100]]), np.array([[50.0, 0, 100]]))
    assert np.isclose(box_gaps(c, r, h, np.zeros((1, 3)), np.eye(3)[None], np.full((1, 3), 10.0))[0], 40)


def test_segments_as_boxes():
    a, b = np.array([[0.0, 0, 0], [5, 5, 5]]), np.array([[0.0, 100, 0], [5, 5, 5]])  # the second has no length
    c, r, h = segments_as_boxes(a, b)
    assert np.allclose(c, [[0, 50, 0], [5, 5, 5]]) and np.allclose(h, [[0, 0, 50], [0, 0, 0]])
    assert np.allclose(r[0][:, 2], [0, 1, 0]) and np.allclose(r @ r.transpose(0, 2, 1), np.eye(3))


SMALL_TOOL = [(np.array([0.0, 0.0, 20.0]), np.array([0.0, 0.0, 150.0]), 20.0)]


def wrist_corner():
    """The wrist box's +x +y +z corner in the base frame, at START."""
    _, c, r, h = next(b for b in Scene([])._arm_shapes(XARM6, START, ())[1] if b[0] == "wrist_link")
    assert np.allclose(c, [274.89, 10.42, 297.64], atol=0.01)
    return c + r @ h


def test_box_link_touching_an_obstacle_is_seen():
    at = wrist_corner()
    boxes = [Box("post/box", at - 8, at + 8)]
    for skip, want in ((("base", "base_top"), -8.0), (("base", "base_top", "wrist_link"), 8.4067)):
        s = Scene(boxes, skip_links=skip, tool_capsules=SMALL_TOOL)
        assert np.isclose(s.clearances(XARM6, START)["post/box"], want, atol=1e-3)
    s = Scene(boxes, skip_links=("base", "base_top"), tool_capsules=SMALL_TOOL)
    assert s.clearances(XARM6, START, tool_only=("post",))["post/box"] < 0  # only the tool is let off
    assert s.clearances(XARM6, START, skip=("post",)) == {}


def test_long_pole_through_a_box_link_is_seen():
    at = wrist_corner() - [0, 0, 5]
    for shift in np.linspace(0, 217, 8):  # 5 m sampled 24 times is a point every 217 mm
        pole = CapsuleObstacle("pole", at + [0, -2500 + shift, 0], at + [0, 2500 + shift, 0], 1.0)
        assert Scene([], [pole], skip_links=("base", "base_top"), tool_capsules=SMALL_TOOL).clearances(XARM6, START)["pole"] < 0


def upper_keys(v):
    if isinstance(v, dict):
        return {k.upper(): upper_keys(x) for k, x in v.items()}
    return [upper_keys(x) for x in v] if isinstance(v, list) else v


@pytest.mark.parametrize("path", [ARMS / "lite6.json", ARMS.parent / "xarm6_kinematics.json"], ids=["lite6", "xarm6"])
def test_keys_are_read_without_regard_to_case(path):
    """As RDK (Go) reads them."""
    spec = json.loads(path.read_text())
    spec["output_frames"] = [spec["links"][-1]["id"]]
    want, got = Chain(spec), Chain(upper_keys(spec))
    assert repr((got.links, got.joints)) == repr((want.links, want.joints))


@pytest.mark.parametrize("change", [lambda x: x.pop("parent"), lambda x: x.update(parent=""), lambda x: x.update(parent=None)],
                         ids=["missing", "empty", "null"])
def test_no_parent_means_world(change):
    spec = json.loads((ARMS / "lite6.json").read_text())
    change(next(x for x in spec["links"] if x["parent"] == "world"))
    assert Chain(spec).dof == 6
    change(spec["links"][-1])  # a second item on world
    with pytest.raises(ValueError, match="more than one"):
        Chain(spec)


def test_clearances_of_a_turned_offset_box_and_a_capsule_from_a_box_link():
    _, c, r, h = next(b for b in Scene([])._arm_shapes(XARM6, START, ())[1] if b[0] == "wrist_link")
    # a box off the wrist box's +x face, in a frame turned 90 degrees about its z and set well away from it
    box = Box("near/box", np.array([-210.0, -25, -10]), np.array([-190.0, -5, 10]),
              r @ rot_z(np.pi / 2), c + r @ [100.0, 200, 0])
    assert h[0] == 75  # so the box's near face, at x = 100 + 5 = 105 in the wrist box's frame, is 30 mm off
    # and a 5 mm capsule lying 40 mm off its +z face
    z = h[2] + 40.0
    pole = CapsuleObstacle("near/pole", c + r @ [0.0, -20, z], c + r @ [0.0, 20, z], 5.0)
    skip = tuple(link.name for link in XARM6.links if link.name != "wrist_link")
    got = Scene([box], [pole], skip_links=skip).clearances(XARM6, START, tool_only=("near",))
    assert np.isclose(got["near/box"], 30) and np.isclose(got["near/pole"], 35)
