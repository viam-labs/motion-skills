# tests/test_skill.py
import copy

import pytest

from motion_skills.skill import SkillError, from_dict, resolve_params

POS_FIT = {"type": "position", "dt": 0.01, "n_weights": 2, "duration_s": 1.0,
           "weights": [[0, 0], [0, 0], [0, 0]], "start": [0, 0, 90], "end": [0, 200, 90],
           "orientation": [0, 0, -1, 0]}
CART_FIT = {"type": "cartesian", "dt": 0.01, "n_weights": 2, "duration_s": 1.0,
            "weights": {"pos": [[0, 0]] * 3, "rot": [[0, 0]] * 3},
            "start": [0, 0, 0, 0, 0, 1, 0], "end": [0, 0, 0, 0, 0, 1, 0]}
POSE = [0, 0, 140, 0, 0, -1, 0]

BASE = {
    "format": 1, "name": "wipe_patch", "goal": {"frame_hint": "table"},
    "params": {"w_mm": {"min": 100, "max": 400, "demo": 200}},
    "segments": [
        {"name": "grab", "kind": "gripper", "action": "grab"},
        {"name": "approach", "kind": "dmp", "frame": "world", "fit": CART_FIT},
        {"name": "press", "kind": "replay", "frame": "goal", "contact": {"press_mm": 15},
         "poses": [POSE, [0, 0, 90, 0, 0, -1, 0]]},
        {"name": "wipe", "kind": "dmp", "frame": "goal", "contact": {"press_mm": 15},
         "scale": {"x": "w_mm"}, "keep_speed": True, "fit": POS_FIT},
        {"name": "release", "kind": "gripper", "action": "open"},
    ],
    "demo": {},
}


def bad(mutate):
    d = copy.deepcopy(BASE)
    mutate(d)
    return d


def test_valid_skill_loads():
    s = from_dict(BASE)
    assert [seg.name for seg in s.segments] == ["grab", "approach", "press", "wipe", "release"]
    assert s.segments[3].press_mm == 15
    assert s.segments[2].is_arm and not s.segments[0].is_arm
    assert s.needs_gripper


@pytest.mark.parametrize("mutate, message", [
    (lambda d: d.update(format=2), "format"),
    (lambda d: d["segments"][1].update(kind="spline"), "kind"),
    (lambda d: d["segments"][3].pop("fit"), "fit"),
    (lambda d: d["segments"].insert(2, {"name": "g", "kind": "gripper", "action": "grab"}), "followed by an arm segment"),
    (lambda d: d["segments"][1].update(scale={"x": "w_mm"}), "position"),
    (lambda d: d["segments"][3].update(scale={"x": "nope"}), "param"),
    (lambda d: d["segments"][3].update(contact={"press_mm": 10}), "press_mm"),
    (lambda d: d["segments"][2].update(frame="world"), "replay"),
    (lambda d: d["segments"][0].update(action="squeeze"), "action"),
])
def test_invalid_skills_are_rejected(mutate, message):
    with pytest.raises(SkillError, match=message):
        from_dict(bad(mutate))


def test_params_default_to_demo_and_are_range_checked():
    s = from_dict(BASE)
    assert resolve_params(s, {}) == {"w_mm": 200}
    assert resolve_params(s, {"w_mm": 300}) == {"w_mm": 300}
    with pytest.raises(SkillError, match="w_mm"):
        resolve_params(s, {"w_mm": 500})
    with pytest.raises(SkillError, match="unknown"):
        resolve_params(s, {"h_mm": 100})
