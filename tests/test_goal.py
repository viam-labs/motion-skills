import numpy as np
import pytest

from motion_skills.goal import GoalError, centre, parse_pcd, pick


def test_picks_the_nearest_with_the_label():
    objs = [("handle", np.array([[0.0, 0, 390]])), ("handle", np.array([[0.0, 0, 210]])), ("mug", np.array([[0.0, 0, 385]]))]
    c, dist = pick(objs, "handle", np.array([0.0, 0, 380]), 100.0)
    assert np.allclose(c, [0, 0, 390]) and np.isclose(dist, 10.0)


def test_none_within_range():
    with pytest.raises(GoalError, match="no handle within 100 mm"):
        pick([("handle", np.array([[0.0, 0, 600]]))], "handle", np.zeros(3), 100.0)


def test_none_with_the_label():
    with pytest.raises(GoalError, match="no handle"):
        pick([("mug", np.zeros((1, 3)))], "handle", np.zeros(3), 100.0)


def face_and_bar():
    """A drawer face at x=0 (many points) and a bar 38-42 mm in front of it (few)."""
    rng = np.random.default_rng(0)
    face = np.column_stack([np.zeros(2000), rng.uniform(-60, 60, 2000), rng.uniform(-60, 60, 2000)])
    bar = np.column_stack([rng.uniform(38, 42, 200), rng.uniform(-40, 40, 200), rng.uniform(-3, 3, 200)])
    return np.vstack([face, bar])


def test_front_layer_finds_the_bar():
    c = centre(face_and_bar(), front=np.array([1.0, 0, 0]))
    assert abs(c[0] - 40) < 2 and abs(c[1]) < 5 and abs(c[2]) < 2
    assert centre(face_and_bar())[0] < 10  # the plain mean sits on the face


def test_pick_uses_the_front_layer():
    pts = face_and_bar() + [0, 0, 390]
    c, dist = pick([("handle", pts)], "handle", np.array([40.0, 0, 390]), 20.0, front=np.array([1.0, 0, 0]))
    assert dist < 5


def test_parse_pcd_ascii_and_binary():
    pts = np.array([[0.1, 0.2, 0.3], [-0.5, 0.0, 1.25]], dtype=np.float32)
    head = "VERSION .7\nFIELDS x y z\nSIZE 4 4 4\nTYPE F F F\nCOUNT 1 1 1\nWIDTH 2\nHEIGHT 1\nVIEWPOINT 0 0 0 1 0 0 0\nPOINTS 2\n"
    ascii_ = (head + "DATA ascii\n" + "\n".join(" ".join(f"{v:g}" for v in r) for r in pts) + "\n").encode()
    binary = (head + "DATA binary\n").encode() + pts.astype("<f4").tobytes()
    assert np.allclose(parse_pcd(ascii_), pts) and np.allclose(parse_pcd(binary), pts)
    rgb = (head.replace("FIELDS x y z", "FIELDS x y z rgb").replace("SIZE 4 4 4", "SIZE 4 4 4 4")
           .replace("TYPE F F F", "TYPE F F F I").replace("COUNT 1 1 1", "COUNT 1 1 1 1") + "DATA binary\n").encode()
    rec = np.zeros(2, dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("rgb", "<i4")])
    rec["x"], rec["y"], rec["z"] = pts.T
    assert np.allclose(parse_pcd(rgb + rec.tobytes()), pts)
    empty = (head.replace("POINTS 2", "POINTS 0") + "DATA binary\n").encode()
    assert parse_pcd(empty).shape == (0, 3)


def test_parse_pcd_drops_non_finite_rows():
    head = "FIELDS x y z\nSIZE 4 4 4\nTYPE F F F\nCOUNT 1 1 1\nPOINTS 2\nDATA binary\n"
    pts = np.array([[1, 2, 3], [np.nan, 0, 0]], dtype="<f4")
    assert np.allclose(parse_pcd(head.encode() + pts.tobytes()), [[1, 2, 3]])


def test_parse_pcd_rejects_bad_input():
    head = "FIELDS x y z\nSIZE 4 4 4\nTYPE F F F\nCOUNT 1 1 1\nPOINTS 2\nDATA binary\n"
    with pytest.raises(GoalError, match="body has 12 bytes; 2 points need 24"):
        parse_pcd(head.encode() + bytes(12))
    with pytest.raises(GoalError, match="COUNT > 1"):
        parse_pcd(head.replace("COUNT 1 1 1", "COUNT 1 1 2").encode() + bytes(24))
    with pytest.raises(GoalError, match="TYPE"):
        parse_pcd(head.replace("TYPE F F F", "TYPE F F X").encode() + bytes(24))


def test_inset_moves_the_centre_back_along_front():
    pts = np.array([[40.0, 0, 390]])
    front = np.array([1.0, 0, 0])
    c, dist = pick([("handle", pts)], "handle", np.array([35.0, 0, 390]), 20.0, front=front, inset_mm=5.0)
    assert np.allclose(c, [35, 0, 390]) and np.isclose(dist, 0.0)


def test_inset_needs_front():
    with pytest.raises(GoalError, match="inset"):
        pick([("handle", np.zeros((1, 3)))], "handle", np.zeros(3), 20.0, inset_mm=5.0)
