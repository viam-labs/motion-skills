# tests/test_converted.py
import dataclasses
import json
from pathlib import Path

import numpy as np
import pytest

from motion_skills.kinematics import Chain
from motion_skills.plan import _goal_path, place
from motion_skills.skill import load

ROOT = Path(__file__).resolve().parents[1]
REF = np.load(ROOT / "tests" / "fixtures" / "reference_paths.npz")
CHAIN = Chain(json.loads((ROOT / "tests" / "fixtures" / "ur5e_kinematics.json").read_text()))
READY = np.radians([-180.0, -90.0, 90.0, -90.0, -90.0, 0.0])
DRAWERS = sorted({k.rsplit("/", 1)[0] for k in REF if k.startswith("drawer/") and k.count("/") == 3})
PATCHES = sorted({k.split("/")[1] for k in REF if k.startswith("wipe/") and "x" in k.split("/")[1]})


assert len(DRAWERS) == 9 and len(PATCHES) == 6, (DRAWERS, PATCHES)


def by_name(steps):
    return {s.name: s for s in steps if s.kind == "arm"}


@pytest.mark.parametrize("key", DRAWERS)
def test_drawer_matches_the_example(key):
    skill = load(ROOT / "skills" / "drawer_open.json")
    goal = (REF[f"{key}/goal_R"], REF[f"{key}/goal_p"])
    # the example rolls out from the recorded reach start (1.6 mm off FK(READY)): start there too
    start = (REF["drawer/reach_start_R"], REF["drawer/reach_start_p"])
    steps = by_name(place(skill, {}, goal, start))
    for ph in ("reach", "move_in", "pull", "retreat"):
        ref = REF[f"{key}/{ph}"]
        assert steps[ph].p.shape == ref.shape, ph
        assert np.abs(steps[ph].p - ref).max() < 1.0, ph
    # and from FK(READY), as the examples place it: the reach differs by the 1.6 mm start offset
    steps = by_name(place(skill, {}, goal, CHAIN.fk(READY)))
    for ph in ("reach", "move_in", "pull", "retreat"):
        assert np.abs(steps[ph].p - REF[f"{key}/{ph}"]).max() < (2.0 if ph == "reach" else 1.0), ph


@pytest.mark.parametrize("patch", PATCHES)
def test_wipe_matches_the_example(patch):
    w, h = map(float, patch.split("x"))
    skill = load(ROOT / "skills" / "wipe_patch.json")
    goal = (np.eye(3), REF["wipe/goal_p"])
    steps = place(skill, {"w_mm": w, "h_mm": h}, goal, CHAIN.fk(READY))
    arm = by_name(steps)
    assert np.abs(arm["press"].p - REF[f"wipe/{patch}/press"]).max() < 1.0
    ref = REF[f"wipe/{patch}/wipe"]
    # keep_speed's duration is within 2% of the example's analytic one
    assert abs(arm["wipe"].duration_s - float(REF[f"wipe/{patch}/duration_s"])) / float(REF[f"wipe/{patch}/duration_s"]) < 0.02
    # the wipe starts where the press ended
    assert np.linalg.norm(arm["wipe"].p[0] - arm["press"].p[-1]) < 0.5
    # as a path, from the example's own start (the recorded start x scale, up to 1.5 mm from the
    # press end) and at the example's duration: point by point
    seg = dataclasses.replace(next(s for s in skill.segments if s.name == "wipe"), keep_speed=False)
    sc = np.array([w / 200.0, h / 200.0, 1.0])
    p, _ = _goal_path(seg, skill, {"w_mm": w, "h_mm": h}, np.array(seg.fit["start"]) * sc,
                      float(REF[f"wipe/{patch}/duration_s"]) / seg.fit["duration_s"])
    assert np.abs((p + goal[1]) - ref).max() < 1.0
    # place()'s own wipe path (keep_speed, own duration) against the reference on normalised time
    u, v = np.linspace(0, 1, len(arm["wipe"].p)), np.linspace(0, 1, len(ref))
    resampled = np.stack([np.interp(v, u, arm["wipe"].p[:, i]) for i in range(3)], axis=1)
    assert np.abs(resampled - ref).max() < 2.0
    # the approach is a DMP fitted to the example's analytic min-jerk approach
    a, aR = REF[f"wipe/{patch}/approach"], REF[f"wipe/{patch}/approach_R"]
    assert len(arm["approach"].p) == len(a)
    assert np.linalg.norm(arm["approach"].p[-1] - a[-1]) < 1.0
    assert np.abs(arm["approach"].p - a).max() < 3.0
    ang = [np.degrees(np.arccos(np.clip((np.trace(x.T @ y) - 1) / 2, -1, 1))) for x, y in zip(arm["approach"].r, aR)]
    assert max(ang) < 5.0  # follows the example's turn (it's 180 deg: see dmp.rollout)
