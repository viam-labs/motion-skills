import asyncio
import json
from pathlib import Path

import numpy as np
import pytest
from viam.utils import dict_to_struct, struct_to_dict

from motion_skills import dataset
from motion_skills.dmp import rollout
from motion_skills.fit import Demo, FitError, fit_demos, fit_skill
from motion_skills.kinematics import Chain, Scene
from motion_skills.plan import Limits, place, plan
from motion_skills.skill import SkillError, from_dict

ROOT = Path(__file__).resolve().parents[1]
PICK = ROOT / "tests" / "fixtures" / "pick_two.parquet"
LIKE_PATH = ROOT / "skills" / "pick_place.json"
XARM = Chain(json.loads((ROOT / "tests" / "fixtures" / "xarm6_kinematics.json").read_text()))


def like():
    return json.loads(LIKE_PATH.read_text())


def demos():
    ds, skipped = dataset.load(PICK)
    assert not skipped
    return ds


def via_of(d):
    return d.goal[0], np.array([d.first[f"prop_block_{a}"] for a in "xyz"])


def fitted():
    return from_dict(fit_demos(like(), demos(), "pp")[0])


def seg(s, name):
    return next(x for x in s.segments if x.name == name)


POS = {"type": "position", "n_weights": 5, "duration_s": 1.0, "dt": 0.01, "start": [0, 0, 0], "end": [1, 0, 0],
       "weights": [[0.0] * 5] * 3, "orientation": [0, 0, 1, 0]}
BASE = {"format": 1, "name": "v", "goal": {}, "params": {}}


def test_skill_via_validation():
    dmp = {"name": "a", "kind": "dmp", "frame": "via", "fit": POS}
    with pytest.raises(SkillError, match="via"):
        from_dict({**BASE, "segments": [dmp]})
    assert from_dict({**BASE, "via": {"prop": "block"}, "segments": [dmp]}).via == {"prop": "block"}
    g = {"name": "b", "kind": "dmp", "frame": "goal", "fit": POS}
    with pytest.raises(SkillError, match="phases"):
        from_dict({**BASE, "segments": [{**g, "phases": [1]}, {**g, "name": "c"}]})
    # out of range at fit time
    bad = like()
    bad["segments"][0]["phases"] = [99]
    with pytest.raises(FitError, match="phase 99"):
        fit_demos(bad, demos(), "x")


def test_fit_needs_the_via_prop():
    d = demos()[0]
    no_prop = Demo(d.samples, d.goal, d.params, d.sequence)  # no first reading
    with pytest.raises(FitError, match="prop_block"):
        fit_demos(like(), [no_prop, no_prop], "x")


def test_fit_pick_layout():
    s = fitted()
    arm = [x for x in s.segments if x.is_arm]
    assert len(arm) == 6
    d = seg(s, "descend").fit
    assert np.linalg.norm(np.array(d["end"][:3]) - [0, 0, 161.3]) < 10
    lo = seg(s, "lower").fit
    assert np.linalg.norm(np.array(lo["end"][:3]) - [0, 0, 185.4]) < 10


def _start(d):
    i = next(i for i, x in enumerate(d.samples) if x["phase"] == 1)
    return d.samples[i]


def test_place_uses_via_frame():
    s = fitted()
    d = demos()[0]
    goal, via = d.goal, via_of(d)
    cur = (np.eye(3), np.zeros(3))
    a = {x.name: x for x in place(s, {}, goal, cur, via=via) if x.kind == "arm"}
    via2 = (via[0], via[1] + [50.0, 0, 0])
    b = {x.name: x for x in place(s, {}, goal, cur, via=via2) if x.kind == "arm"}
    for n in ("descend", "lift"):
        assert np.allclose(b[n].p - a[n].p, [50, 0, 0], atol=1e-6), n
    assert np.allclose(b["lower"].p, a["lower"].p, atol=1e-6)


def test_via_frame_uses_the_goal_rotation():
    from motion_skills.kinematics import rot_z
    s = fitted()
    d = demos()[0]
    rg = rot_z(np.radians(30))
    vp = np.array([450.0, 20.0, 120.0])
    steps = place(s, {}, (rg, d.goal[1]), (np.eye(3), np.zeros(3)), via=(np.eye(3), vp))
    desc = next(x for x in steps if x.name == "descend")
    end = np.array(seg(s, "descend").fit["end"][:3])
    assert abs(end[2] - 161.3) < 10
    assert np.linalg.norm(desc.p[-1] - (rg @ end + vp)) < 1.0
    # the request's own rotation is ignored: the whole placement is the same
    ref = place(s, {}, (rg, d.goal[1]), (np.eye(3), np.zeros(3)), via=(rg, vp))
    for a, b in zip(steps, ref):
        if a.kind == "arm":
            assert np.allclose(a.p, b.p, atol=1e-6), a.name
    assert np.linalg.norm(desc.p[0] - ref[1].p[0]) < 1e-6


def test_via_skill_without_via_raises_skill_error():
    s = fitted()
    with pytest.raises(SkillError, match="via"):
        place(s, {}, demos()[0].goal, (np.eye(3), np.zeros(3)))


def _joints(rows, d):
    r = next(r for _, r in rows if r["phase"] == 1)
    return np.radians([r[f"j{i}"] for i in range(6)])


def test_plan_pick_ok():
    s = fitted()
    d = demos()[0]
    rows = dataset.load_rows(PICK)[d.sequence]
    q0 = _joints(rows, d)
    p = plan(XARM, q0, s, {}, d.goal, Scene([]), None, Limits(), via=via_of(d))
    assert p.ok, p.failed


class FakeState:
    async def chain(self):
        return XARM

    async def joints(self):
        return np.zeros(6)

    async def goal_pose(self, goal):
        return (np.eye(3), np.array([400.0, 0, 100.0])), None

    async def owner(self, frame, obstacles):
        return None

    async def obstacles(self, names, floor_z_mm):
        return Scene([])

    async def tool_capsules(self, gripper_name):
        return []


def service():
    from motion_skills.service import Runner
    from tests.test_playback import FakeArm, FakeGripper
    r = Runner(skills={"pick_place": str(LIKE_PATH), "drawer_open": str(ROOT / "skills" / "drawer_open.json")},
               state=FakeState(), arm=FakeArm(), gripper=FakeGripper([0.02]), config={"tool": {"length_mm": 20, "radius_mm": 50}})
    return r, {"pose": {"x": 0, "y": 0, "z": 0}, "frame": "world"}


def test_service_via_required():
    r, goal = service()
    for cmd in ("plan", "run"):
        out = asyncio.run(r.do({cmd: {"skill": "pick_place", "goal": goal}}))
        assert out["ok"] is False and "via" in out["error"]
        out = asyncio.run(r.do({cmd: {"skill": "drawer_open", "goal": goal, "via": goal}}))
        assert out["ok"] is False and "via" in out["error"]
    assert r.arm.calls == []


@pytest.mark.parametrize("via", [
    {}, {"frame": "world"}, None, "world", {"pose": [0, 0, 0]},
    {"pose": {"x": float("nan"), "y": 0, "z": 0}}, {"pose": {"x": 0, "y": float("inf"), "z": 0}},
    {"pose": {"x": "400", "y": 0, "z": 0}}, {"pose": {"x": 0, "y": 0, "z": True}}])
def test_malformed_via_is_an_error_result(via):
    r, goal = service()
    for cmd in ("plan", "run"):
        out = asyncio.run(r.do({cmd: {"skill": "pick_place", "goal": goal, "via": via}}))
        assert out["ok"] is False and "via must" in out["error"], out
    assert r.arm.calls == []


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), None, True, "450"])
def test_fit_rejects_a_bad_via_prop(bad):
    d = demos()[0]
    d.first = {**d.first, "prop_block_y": bad}
    with pytest.raises(FitError, match="prop_block"):
        fit_demos(like(), [d], "x")


def test_fit_skill_takes_the_via_from_the_earliest_sample():
    d = demos()[0]
    rows = dataset.load_rows(PICK)[d.sequence]
    samples = [{**r, "phase": int(r["phase"]), "t": ts - rows[0][0]} for ts, r in rows]
    samples[1:] = [{**s, "prop_block_x": float("nan")} for s in samples[1:]]  # only the earliest counts
    skill, _ = fit_skill(like(), samples[::-1], d.goal, {}, "pp", d.sequence)
    assert skill["via"] == {"prop": "block"}


def test_null_phases_are_absent():
    d = demos()[0]
    null, absent = like(), like()
    for s in null["segments"]:
        if s["kind"] != "gripper":
            s["phases"] = None
    for s in absent["segments"]:
        s.pop("phases", None)

    def outcome(layout):
        try:
            return "ok", fit_demos(layout, [d], "x")[1]
        except FitError as e:
            return "error", str(e)

    assert outcome(null) == outcome(absent)


@pytest.mark.parametrize("path", sorted((ROOT / "skills").glob("*.json")), ids=lambda p: p.stem)
def test_exported_skill_reloads(path):
    """`export` returns through a protobuf Struct, which turns every number into a float."""
    exported = json.loads(json.dumps(struct_to_dict(dict_to_struct(json.loads(path.read_text())))))
    skill = from_dict(exported)
    assert all(type(i) is int for s in skill.segments for i in s.phases or [])
    for s in skill.segments:
        if s.kind == "dmp":
            rollout(s.fit)  # loading isn't enough: a plan rolls every fit out
    if path.stem == "pick_place":
        assert from_dict(fit_demos(exported, demos(), "pp")[0]).via == {"prop": "block"}
