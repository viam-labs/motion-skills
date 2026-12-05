import numpy as np

from motion_skills.dmp import DT, fit_cartesian, fit_position, path_length, resample, rollout
from motion_skills.kinematics import rot_y


def min_jerk(n):
    s = np.linspace(0, 1, n)
    return 10 * s**3 - 15 * s**4 + 6 * s**5


def zigzag(w=200.0, h=200.0, n=800):
    s = min_jerk(n)  # demos start and end at rest, as a DMP does
    x = w * (0.5 - 0.5 * np.cos(4 * np.pi * s))
    y = h * s
    return np.arange(n) * DT, np.column_stack([x, y, np.full(n, 90.0)])


def test_position_fit_reproduces_the_demo():
    t, p = zigzag()
    fit = fit_position(t, p, orientation_ov=[0, 0, -1, 0], n_weights=50)
    q, r = rollout(fit)
    assert np.abs(q - p).max() < 5.0
    assert len(r) == len(q) and np.allclose(r[0][:, 2], [0, 0, -1], atol=1e-6)


def test_scale_stretches_an_axis_and_keeps_z():
    t, p = zigzag()
    fit = fit_position(t, p, orientation_ov=[0, 0, -1, 0], n_weights=50)
    q1, _ = rollout(fit)
    q2, _ = rollout(fit, scale=(2.0, 1.0, 1.0))
    assert np.isclose(np.ptp(q2[:, 0]), 2 * np.ptp(q1[:, 0]), rtol=0.02)
    assert np.allclose(q2[:, 2], 90.0, atol=0.5)


def test_duration_changes_timing_not_path():
    t, p = zigzag()
    fit = fit_position(t, p, orientation_ov=[0, 0, -1, 0], n_weights=50)
    q1, _ = rollout(fit)
    q2, _ = rollout(fit, duration_s=2 * fit["duration_s"])
    assert abs(len(q2) - 2 * len(q1)) <= 2
    assert np.isclose(path_length(q2), path_length(q1), rtol=0.01)


def test_cartesian_fit_and_new_goal():
    n = 200
    s = min_jerk(n)
    p = np.column_stack([300 * s, np.zeros(n), 400 + 80 * np.sin(np.pi * s)])
    r = [rot_y(np.pi / 2 * si) for si in s]
    fit = fit_cartesian(np.arange(n) * DT, p, r, n_weights=25)
    q, rr = rollout(fit)
    assert np.abs(q - p).max() < 5.0
    goal = (np.array([300.0, 100.0, 400.0]), rot_y(np.pi / 2))
    q, rr = rollout(fit, start=(p[0], r[0]), end=goal)
    assert np.linalg.norm(q[-1] - goal[0]) < 2.0


def test_cartesian_half_turn_rolls_out_smoothly():
    """Start and goal 180 deg apart (the wipe approach: READY's flange vs tool-down): q and -q are
    the same turn, and the wrong sign whips the tool around."""
    import pytransform3d.rotations as pr

    n = 300
    s = min_jerk(n)
    r0, r1 = np.eye(3), rot_y(np.pi) @ np.eye(3)
    q0, q1 = pr.quaternion_from_matrix(r0), pr.quaternion_from_matrix(r1)
    r = [pr.matrix_from_quaternion(pr.quaternion_slerp(q0, q1, si, shortest_path=True)) for si in s]
    p = np.column_stack([100 * s, np.zeros(n), np.zeros(n)])
    fit = fit_cartesian(np.arange(n) * DT, p, r, n_weights=25)
    _, rr = rollout(fit)
    steps = [np.degrees(np.arccos(np.clip((np.trace(a.T @ b) - 1) / 2, -1, 1))) for a, b in zip(rr, rr[1:])]
    assert max(steps) < 3.0
    demo_angle = [np.degrees(np.arccos(np.clip((np.trace(r0.T @ x) - 1) / 2, -1, 1))) for x in r]
    got_angle = [np.degrees(np.arccos(np.clip((np.trace(r0.T @ x) - 1) / 2, -1, 1))) for x in rr]
    assert np.abs(np.array(demo_angle) - np.array(got_angle)).max() < 10.0


def test_resample_stretches_time():
    p = np.column_stack([np.linspace(0, 100, 11), np.zeros(11), np.zeros(11)])
    r = [np.eye(3)] * 11
    p2, r2 = resample(p, r, 2.0)
    assert len(p2) == 21 and np.allclose(p2[-1], p[-1]) and np.allclose(p2[1], [5, 0, 0])


def test_resample_keeps_the_endpoint_for_fractional_factors():
    p = np.column_stack([np.linspace(0, 100, 11), np.zeros(11), np.zeros(11)])
    p2, _ = resample(p, [np.eye(3)] * 11, 1.37)
    assert np.allclose(p2[-1], p[-1])
