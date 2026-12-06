import numpy as np
import pytest

from motion_skills.dmp import DT
from motion_skills.fit import FitError, resample, rows, split, still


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
    assert len(phases) == 3
    assert len(phases[1]) == 26  # the middle phase keeps its still samples
    assert phases[0][0]["x"] > 0 or len(phases[0]) < 35  # leading still trimmed
    assert len(phases[2]) < 35  # trailing still trimmed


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
