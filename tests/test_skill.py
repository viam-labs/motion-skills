# tests/test_skill.py
import copy

import pytest

from motion_skills.skill import SkillError, from_dict, load, resolve_params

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
    (lambda d: d["segments"].insert(2, {"name": "g", "kind": "gripper", "action": "grab"}), "followed by a goal-frame arm"),
    (lambda d: d["segments"].insert(2, copy.deepcopy(d["segments"][1])), "followed by a goal-frame arm"),
    (lambda d: d["segments"][1].update(scale={"x": "w_mm"}), "position"),
    (lambda d: d["segments"][3].update(scale={"x": "nope"}), "param"),
    (lambda d: d["segments"][3].update(contact={"press_mm": 10}), "press_mm"),
    (lambda d: (d["segments"][1].update(frame="goal"), d["segments"][2].update(frame="world")), "replay"),
    (lambda d: d["segments"][0].update(action="squeeze"), "action"),
    (lambda d: d["segments"][3].update(frame="spline"), "frame"),
    (lambda d: d["segments"][2].update(poses=[[0, 0, 1]]), "rows of 7"),
    (lambda d: d["segments"][3]["fit"].update(type="spline"), "fit type"),
    (lambda d: d["segments"][3].update(scale={"w": "w_mm"}), "axis"),
    (lambda d: d.update(segments=[d["segments"][0]]), "arm segment"),
    (lambda d: d["params"]["w_mm"].update(demo=500), "w_mm"),
    (lambda d: d["params"]["w_mm"].update(min=-100, max=100, demo=0), "w_mm"),
    (lambda d: d["params"]["w_mm"].pop("max"), "w_mm"),
    (lambda d: d["segments"][1].update(fit=POS_FIT), "must be cartesian"),
    (lambda d: d.pop("name"), "name"),
    (lambda d: d["segments"][0].pop("name"), "name"),
])
def test_invalid_skills_are_rejected(mutate, message):
    with pytest.raises(SkillError, match=message):
        from_dict(bad(mutate))


def test_first_motion_world_dmp_can_opt_in_to_a_joint_fallback():
    assert from_dict(BASE).segments[1].fallback is None
    s = from_dict(bad(lambda d: d["segments"][1].update(fallback="joint")))
    assert s.segments[1].fallback == "joint"  # BASE's gripper grab comes first and doesn't count


@pytest.mark.parametrize("value", ["cartesian", True, ""])
def test_fallback_only_takes_joint(value):
    with pytest.raises(SkillError, match='fallback must be "joint"'):
        from_dict(bad(lambda d: d["segments"][1].update(fallback=value)))


@pytest.mark.parametrize("mutate", [
    lambda d: (d["segments"].pop(1), d["segments"][1].update(fallback="joint")),  # replay
    lambda d: (d["segments"].pop(1), d["segments"].pop(1), d["segments"][1].update(fallback="joint")),  # goal dmp
    lambda d: d["segments"][0].update(fallback="joint"),  # gripper
    lambda d: (d["segments"][1].update(fallback="joint"),  # world dmp after another motion
               d["segments"].insert(1, copy.deepcopy(d["segments"][2]))),
])
def test_fallback_needs_the_first_motion_to_be_a_world_dmp(mutate):
    with pytest.raises(SkillError, match="fallback needs a world-frame dmp that is the skill's first motion"):
        from_dict(bad(mutate))


def test_params_default_to_demo_and_are_range_checked():
    s = from_dict(BASE)
    assert resolve_params(s, {}) == {"w_mm": 200}
    assert resolve_params(s, {"w_mm": 300}) == {"w_mm": 300}
    with pytest.raises(SkillError, match="w_mm"):
        resolve_params(s, {"w_mm": 500})
    with pytest.raises(SkillError, match="unknown"):
        resolve_params(s, {"h_mm": 100})


def test_load_bad_json_names_the_path(tmp_path):
    f = tmp_path / "bad.json"
    f.write_text("{nope")
    with pytest.raises(SkillError, match="bad.json"):
        load(f)
    with pytest.raises(SkillError, match="missing.json"):
        load(tmp_path / "missing.json")


def test_other_primitives_are_rejected():
    for prim in ("promp", "nope"):
        def put(d, prim=prim):
            [s for s in d["segments"] if s["name"] == "wipe"][0]["fit"] = {**POS_FIT, "primitive": prim}
        with pytest.raises(SkillError, match=f"wipe: fit primitive must be dmp, got '{prim}'"):
            from_dict(bad(put))


@pytest.mark.parametrize("phases", [[1.5], [float("nan")], [float("inf")], [True], [-1], [-1.0], ["1"]])
def test_phases_must_be_whole_non_negative_numbers(phases):
    with pytest.raises(SkillError, match="phases"):
        from_dict(bad(lambda d: [s.update(phases=phases) for s in d["segments"] if s["kind"] != "gripper"]))


@pytest.mark.parametrize("phases", [[4, 2], [2, 2]])
def test_phases_must_be_strictly_increasing(phases):
    with pytest.raises(SkillError, match="strictly increasing"):
        from_dict(bad(lambda d: [s.update(phases=phases) for s in d["segments"] if s["kind"] != "gripper"]))
