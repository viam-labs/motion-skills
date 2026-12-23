import json

import numpy as np
import pytest
import pytransform3d.rotations as pr

from motion_skills.dmp import DT
from motion_skills.fit import FitError, check_synced, fit_skill, resample, rows, split, still
from motion_skills.skill import from_dict
from tests.demos import ROOT, npz, samples


def sample(t, x, phase, y=0.0, z=0.0, theta=0.0):
    return {"t": t, "x": x, "y": y, "z": z, "o_x": 0.0, "o_y": 0.0, "o_z": 1.0, "theta": theta, "phase": phase}


def recording(phases):
    """phases: [(n_still_before, n_moving, n_still_after)], one 50 Hz phase each, moving 2 mm/sample in x."""
    out, t, x = [], 0.0, 0.0
    for k, (a, m, b) in enumerate(phases):
        for i in range(a + m + b):
            if a <= i < a + m:
                x += 2.0
            out.append(sample(round(t, 4), x, k))
            t += 0.02
    return out


def test_rows_puts_poses_in_the_goal_frame():
    turn = np.array([[0.0, -1, 0], [1, 0, 0], [0, 0, 1]])
    out = rows(np.array([[10.0, 0, 0]]), [turn], (turn, np.array([10.0, -5, 0])))
    assert np.allclose(out[0][:3], [5.0, 0, 0])  # (10,0,0)-(10,-5,0) = (0,5,0), turned back: (5,0,0)
    assert np.allclose(out[0][3:6], [0, 0, 1]) and abs(out[0][6]) < 1e-9


def test_still_needs_both_no_travel_and_no_turn():
    rec = [sample(i * 0.02, 0.0, 0, theta=i * 1.0) for i in range(30)]  # turning in place, 50 deg/s
    assert not any(still(rec))
    rec = [sample(i * 0.02, i * 2.0, 0) for i in range(30)]  # translating without turning
    assert not any(still(rec))
    rec = [sample(i * 0.02, 0.0, 0) for i in range(30)]
    assert all(still(rec))


def test_split_groups_by_phase_and_trims_only_the_ends():
    phases = split(recording([(10, 20, 5), (3, 20, 3), (5, 20, 10)]), 3)
    assert [len(p) for p in phases] == [31, 26, 30]
    # one still sample, then the first sample the window sees moving (the still window looks 0.1 s ahead,
    # so x has not changed yet there)
    assert still(phases[0])[0] and not still(phases[0])[1]


def test_split_one_phase_trims_both_ends():
    phases = split(recording([(10, 20, 10)]), 1)
    assert [len(p) for p in phases] == [31]  # one still sample, the 20 moving, 10 trailing


def test_split_rejects_a_first_or_last_phase_that_never_moves():
    with pytest.raises(FitError, match="phase 1 has no motion"):
        split(recording([(0, 20, 0), (20, 0, 0)]), 2)
    with pytest.raises(FitError, match="phase 0 has no motion"):
        split(recording([(20, 0, 0), (0, 20, 0)]), 2)


def test_split_count_mismatch_names_both_counts():
    with pytest.raises(FitError, match="2 phases.*3 motion segments"):
        split(recording([(0, 20, 0), (0, 20, 0)]), 3)


def test_split_rejects_a_phase_with_one_sample():
    rec = recording([(0, 20, 0)]) + [sample(0.5, 50.0, 1)] + [dict(s, t=s["t"] + 0.6, phase=2) for s in recording([(0, 20, 0)])]
    with pytest.raises(FitError, match="fewer than 2 samples"):
        split(rec, 3)


def test_resample_is_uniform_and_keeps_the_duration():
    rec = [sample(t, t * 100.0, 0) for t in (0.0, 0.021, 0.039, 0.06, 0.06, 0.081, 0.1)]  # jitter + a repeat
    t, p, r = resample(rec)
    assert np.allclose(np.diff(t), DT) and np.isclose(t[-1], 0.1, atol=DT)
    assert np.allclose(p[:, 0], t * 100.0, atol=1e-6)
    assert len(r) == len(t)


def angle_between(a, b):
    return np.degrees(pr.axis_angle_from_matrix(a.T @ b)[3])


def test_resample_rotation_follows_the_timestamps():
    rec = [sample(t, 0.0, 0, theta=900.0 * t) for t in (0, 0.03, 0.05, 0.1)]
    t, p, r = resample(rec)
    for k in range(len(t)):
        assert abs(angle_between(r[0], r[k]) - 9.0 * k) < 1e-6


def test_resample_slerps_the_short_way_across_the_theta_wrap():
    rec = [sample(0.0, 0.0, 0, theta=170.0), sample(2 * DT, 0.0, 0, theta=-170.0)]
    t, p, r = resample(rec)
    assert abs(angle_between(r[0], r[len(r) // 2]) - 10.0) < 1e-6


def test_check_synced():
    check_synced([sample(9.5, 0, 0)], 10.0)
    with pytest.raises(FitError, match="no samples"):
        check_synced([], 10.0)
    with pytest.raises(FitError, match="3.0 s before the end"):
        check_synced([sample(7.0, 0, 0)], 10.0)


def test_fit_skill_params_validated():
    like = {"segments": [], "params": {"w_mm": {"demo": 1}}}
    for params, msg in (({"x": 1}, "'x'"), ({"w_mm": True}, "finite"), ({"w_mm": float("nan")}, "finite"), ({"w_mm": "1"}, "finite")):
        with pytest.raises(FitError, match=msg):
            fit_skill(like, [], None, params, "n", "s")


def test_fit_keeps_the_layouts_joint_fallback():
    rec = npz("wipe")
    goal = (np.eye(3), np.load(ROOT / "tests" / "fixtures" / "reference_paths.npz")["wipe/goal_p"])
    like = json.loads((ROOT / "skills" / "wipe_patch.json").read_text())
    next(s for s in like["segments"] if s["name"] == "approach")["fallback"] = "joint"
    skill, _ = fit_skill(like, samples(rec), goal, {"w_mm": 200, "h_mm": 200}, "w", "seq")
    assert from_dict(skill).segments[1].fallback == "joint"
