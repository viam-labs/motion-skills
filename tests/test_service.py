# tests/test_service.py
import asyncio
import json
from pathlib import Path

import numpy as np
import pytest

from motion_skills.kinematics import Box, Chain, Scene
from motion_skills.cloud import Recording
from motion_skills.service import DmpSkills, Runner
from motion_skills import service as svc_mod
from motion_skills.skill import from_dict, load

ROOT = Path(__file__).resolve().parents[1]
UR5E = json.loads((ROOT / "tests" / "fixtures" / "ur5e_kinematics.json").read_text())
READY = np.radians([-180.0, -90.0, 90.0, -90.0, -90.0, 0.0])
REF = np.load(ROOT / "tests" / "fixtures" / "reference_paths.npz")


class FakeState:
    """What service.MachineState provides, in the base frame."""

    def __init__(self, scene=None, objects=(), tool=()):
        self.scene, self.objects, self.tool = scene or Scene([]), list(objects), list(tool)

    async def chain(self):
        return Chain(UR5E)

    async def joints(self):
        return READY.copy()

    async def goal_pose(self, goal):  # (R, p) base frame, owner
        return (np.eye(3), REF["wipe/goal_p"]), goal.get("frame")

    async def owner(self, frame, obstacles):
        return None if frame == "world" else frame

    async def frame_rotation(self, frame):
        return np.eye(3)

    async def obstacles(self, names, floor_z_mm):
        return self.scene

    async def vision_objects(self, vision, camera):
        return self.objects

    async def tool_capsules(self, gripper_name):
        return self.tool


from tests.test_playback import FakeArm, FakeGripper  # noqa: E402


def runner(state=None, gripper=None, gripper_name=None, skills_dir=None, reader=None, **config):
    cfg = {"min_clearance_mm": 10, "tool": {"length_mm": 20, "radius_mm": 50},
           "playback": {"waypoint_ms": 20, "max_joint_deg_s": 60}, "vision": ["finder"], "gripper": gripper_name, **config}
    cfg = {k: v for k, v in cfg.items() if v is not None}
    return Runner(
        skills={"wipe_patch": str(ROOT / "skills" / "wipe_patch.json")},
        state=state or FakeState(), arm=FakeArm(), gripper=gripper or FakeGripper([0.02]),
        config=cfg, skills_dir=skills_dir, reader=reader,
    )


GOAL = {"pose": {"x": 0, "y": 0, "z": 0, "o_z": 1}, "frame": "table"}


async def test_skills_lists_params():
    out = await runner().do({"skills": {}})
    assert out["wipe_patch"]["params"]["w_mm"]["max"] == 400


async def test_plan_never_moves():
    r = runner()
    out = await r.do({"plan": {"skill": "wipe_patch", "goal": GOAL, "params": {"w_mm": 300}}})
    assert out["ok"], out
    assert r.arm.calls == [] and r.gripper.calls == []


async def test_wipe_patch_plan_and_export_carry_the_fallback():
    r = runner()
    out = await r.do({"plan": {"skill": "wipe_patch", "goal": GOAL, "params": {}}})
    assert out["ok"] and out["fallback"] is None, out  # the taught plan passes on the UR5e
    assert from_dict(await r.do({"export": "wipe_patch"})).segments[1].fallback == "joint"


def test_only_wipe_patch_opts_in_to_the_fallback():
    opted = {p.stem: [s.name for s in load(p).segments if s.fallback] for p in (ROOT / "skills").glob("*.json")}
    assert {k: v for k, v in opted.items() if v} == {"wipe_patch": ["approach"]}


async def test_plan_names_links_it_cannot_check(monkeypatch):
    req = {"plan": {"skill": "wipe_patch", "goal": GOAL}}
    assert (await runner().do(req))["unchecked_links"] == []
    spec = json.loads(json.dumps(UR5E))
    for x in spec["links"]:
        if x["id"] in ("forearm_link", "upper_arm_link"):
            x["geometry"] = {"type": "mesh"}

    async def chain(self):
        return Chain(spec)

    monkeypatch.setattr(FakeState, "chain", chain)
    assert (await runner().do(req))["unchecked_links"] == ["upper_arm_link", "forearm_link"]


async def test_run_plays_in_order():
    r = runner()
    out = await r.do({"run": {"skill": "wipe_patch", "goal": GOAL, "params": {"w_mm": 300}}})
    assert out["ok"], out
    assert r.gripper.calls == ["grab", "open"]
    assert [m["segments"] for m in out["moves"]] == [["approach", "press", "wipe"]]


async def test_dmp_run_reports_plan_ms():
    out = await runner().do({"run": {"skill": "wipe_patch", "goal": GOAL, "params": {"w_mm": 300}}})
    assert out["ok"], out
    assert out["plan_ms"] >= 0 and "moves" in out


async def test_run_refuses_on_a_failed_check():
    table = Box("table/top", REF["wipe/goal_p"] + [-100, -300, -200], REF["wipe/goal_p"] + [500, 300, 0])
    r = runner(FakeState(Scene([table], gripper_length_mm=20, gripper_radius_mm=50)))
    out = await r.do({"run": {"skill": "wipe_patch", "goal": {**GOAL, "frame": "world"}, "params": {}}})
    assert not out["ok"] and out["failed"][0]["check"] == "clearance"
    assert r.arm.calls == [] and r.gripper.calls == []


def moved_by(deg):
    """A state whose second joint reading has the wrist off by deg: the arm moved while planning."""
    state = FakeState()
    reads = iter([READY, READY + np.radians([0.0, 0.0, 0.0, -0.3, deg, 0.0])])

    async def joints():
        return next(reads).copy()

    state.joints = joints
    return state


@pytest.mark.parametrize("deg", [1.1, -1.1])
async def test_run_refuses_when_the_arm_moved_while_planning(deg):
    r = runner(moved_by(deg))
    out = await r.do({"run": {"skill": "wipe_patch", "goal": GOAL, "params": {}}})
    assert not out["ok"] and "moved while planning" in out["error"] and "1.1 deg" in out["error"], out
    assert r.arm.calls == [] and r.gripper.calls == []


async def test_run_moves_when_the_joints_are_within_a_degree():
    r = runner(moved_by(0.9))
    out = await r.do({"run": {"skill": "wipe_patch", "goal": GOAL, "params": {}}})
    assert out["ok"], out
    assert r.gripper.calls == ["grab", "open"]


async def test_bad_params_rejected():
    out = await runner().do({"plan": {"skill": "wipe_patch", "goal": GOAL, "params": {"w_mm": 900}}})
    assert not out["ok"] and "w_mm" in out["error"]


async def test_second_run_rejected_and_stop_cancels():
    r = runner()
    slow = asyncio.Event()

    async def blocked(*a, **k):
        await slow.wait()

    r.arm.move_through_joint_positions = blocked
    first = asyncio.create_task(r.do({"run": {"skill": "wipe_patch", "goal": GOAL, "params": {}}}))
    await asyncio.sleep(0.5)  # planning finishes, playback blocks
    second = await r.do({"run": {"skill": "wipe_patch", "goal": GOAL, "params": {}}})
    assert "in progress" in second["error"]
    await r.do({"stop": {}})
    out = await first
    assert not out["ok"] and "stopped" in out["error"]
    assert ("stop",) in r.arm.calls


async def test_visual_goal_uses_the_found_object():
    p = REF["wipe/goal_p"]
    state = FakeState(objects=[("handle", np.array([p + [5.0, 0, 0]])), ("handle", np.array([p + [0, 0, 300.0]]))])

    async def goal_pose(goal):  # near is given in the table frame, which the fake puts at the base origin
        q = goal["pose"]
        return (np.eye(3), np.array([q["x"], q["y"], q["z"]])), goal.get("frame")

    state.goal_pose = goal_pose
    r = runner(state)
    out = await r.do({"plan": {"skill": "wipe_patch", "params": {},
                               "goal": {"vision": "finder", "camera": "cam", "label": "handle", "frame": "table",
                                        "near": {"x": p[0], "y": p[1], "z": p[2]}, "within_mm": 50, "front": "+x"}}})
    assert out["goal"]["source"] == "vision" and set(out["goal"]["pose"]) == set("xyz") and abs(out["goal"]["distance_mm"] - 5.0) < 1e-6


async def test_visual_goal_bad_front_rejected():
    out = await runner().do({"plan": {"skill": "wipe_patch", "params": {},
                                      "goal": {"vision": "finder", "camera": "c", "label": "x", "frame": "table",
                                               "near": {}, "front": "up"}}})
    assert not out["ok"] and "front" in out["error"]


# --- MachineState with a fake parent connection

from types import SimpleNamespace

from viam.proto.common import Geometry, GeometriesInFrame, KinematicsFileFormat, Mesh, PoseInFrame, Pose, RectangularPrism, Sphere, Vector3

from motion_skills import service as svc_mod
from motion_skills.skill import SkillError


class FakeParent:
    """Every frame is the base frame shifted 100 mm along x."""

    def __init__(self, geometries):
        self.geometries = geometries
        self.resource_names = [SimpleNamespace(name="cab", type="component")]

    async def refresh(self):
        pass

    def get_component(self, name):
        geoms = self.geometries

        class Comp:
            async def get_geometries(self):
                return geoms

        return Comp()

    async def transform_pose(self, query, destination):
        p = query.pose
        return PoseInFrame(reference_frame=destination,
                           pose=Pose(x=p.x + 100, y=p.y, z=p.z, o_x=p.o_x, o_y=p.o_y, o_z=p.o_z, theta=p.theta))


def state_with(monkeypatch, geometries):
    monkeypatch.setattr(svc_mod, "MODULE", SimpleNamespace(parent=FakeParent(geometries)))
    return svc_mod.MachineState(arm=None, arm_name="arm")


async def test_obstacles_box_in_base_frame(monkeypatch):
    box = Geometry(center=Pose(z=50, o_z=1), box=RectangularPrism(dims_mm=Vector3(x=200, y=100, z=20)), label="top")
    scene = await state_with(monkeypatch, [box]).obstacles(["cab"], None)
    b = scene.boxes[0]
    assert b.name == "cab/top" and np.allclose(b.p, [100, 0, 50]) and np.allclose(b.hi, [100, 50, 10])


async def test_mesh_obstacle_rejected(monkeypatch):
    mesh = Geometry(center=Pose(o_z=1), mesh=Mesh(content_type="ply", mesh=b""), label="hull")
    with pytest.raises(SkillError, match="mesh"):
        await state_with(monkeypatch, [mesh]).obstacles(["cab"], None)


async def test_unreadable_kinematics_are_a_skill_error():
    spec = json.loads((ROOT / "tests" / "fixtures" / "arms" / "lite6.json").read_text())
    spec["joints"][0]["type"] = "prismatic"

    class Arm:
        async def get_kinematics(self):
            return KinematicsFileFormat.KINEMATICS_FILE_FORMAT_SVA, json.dumps(spec).encode()

    with pytest.raises(SkillError, match="prismatic"):
        await svc_mod.MachineState(arm=Arm(), arm_name="arm").chain()


async def test_vision_objects_converted_from_camera_frame(monkeypatch):
    st = state_with(monkeypatch, [])
    pcd = (b"VERSION .7\nFIELDS x y z\nSIZE 4 4 4\nTYPE F F F\nCOUNT 1 1 1\nWIDTH 1\nHEIGHT 1\n"
           b"VIEWPOINT 0 0 0 1 0 0 0\nPOINTS 1\nDATA ascii\n0 0 0.01\n")  # metres, camera frame
    obj = SimpleNamespace(point_cloud=pcd, geometries=GeometriesInFrame(reference_frame="cam", geometries=[
        Geometry(center=Pose(z=10, o_z=1), box=RectangularPrism(dims_mm=Vector3(x=1, y=1, z=1)), label="handle")]))

    class FakeVision:
        async def get_object_point_clouds(self, camera):
            return [obj]

    monkeypatch.setattr(svc_mod.VisionClient, "from_robot", staticmethod(lambda robot, name: FakeVision()))
    [(label, pts)] = await st.vision_objects("finder", "cam")
    assert label == "handle" and np.allclose(pts, [[100, 0, 10]])  # mm, base frame


async def test_visual_goal_unknown_vision_rejected():
    out = await runner().do({"plan": {"skill": "wipe_patch", "params": {},
                                      "goal": {"vision": "other", "camera": "c", "label": "x", "frame": "table", "near": {}}}})
    assert not out["ok"] and "other" in out["error"]


# --- review fixes

def _cfg(**extra):
    from viam.proto.app.robot import ComponentConfig
    from viam.utils import dict_to_struct

    attrs = {"arm": "arm", "tool": {"length_mm": 20, "radius_mm": 50}, **extra}
    return ComponentConfig(name="skills", api="rdk:service:generic", model="viam-labs:motion-skills:dmp",
                           attributes=dict_to_struct(attrs))


async def test_new_builds_the_runner():
    from viam.proto.common import ResourceName
    from viam.resource.registry import Registry

    arm = FakeArm()
    creator = Registry.lookup_resource_creator(svc_mod.Generic.API, svc_mod.DmpSkills.MODEL)
    res = creator(_cfg(skills={"wipe_patch": str(ROOT / "skills" / "wipe_patch.json")}),
                  {ResourceName(namespace="rdk", type="component", subtype="arm", name="arm"): arm})
    assert "wipe_patch" in await res.do_command({"skills": {}})


async def test_close_cancels_a_run_and_stops_the_arm():
    r = runner()
    slow = asyncio.Event()

    async def blocked(*a, **k):
        await slow.wait()

    r.arm.move_through_joint_positions = blocked
    first = asyncio.create_task(r.do({"run": {"skill": "wipe_patch", "goal": GOAL, "params": {}}}))
    await asyncio.sleep(0.5)
    res = svc_mod.DmpSkills("skills")
    res.runner = r
    r.arm.calls.clear()
    await res.close()
    out = await first
    assert "stopped" in out["error"] and ("stop",) in r.arm.calls


async def test_close_survives_a_failing_stop():
    r = runner()
    slow = asyncio.Event()

    async def blocked(*a, **k):
        await slow.wait()

    async def bad_stop(**kw):
        raise RuntimeError("arm gone")

    r.arm.move_through_joint_positions = blocked
    first = asyncio.create_task(r.do({"run": {"skill": "wipe_patch", "goal": GOAL, "params": {}}}))
    await asyncio.sleep(0.5)
    r.arm.stop = bad_stop
    res = svc_mod.DmpSkills("skills")
    res.runner = r
    await res.close()
    out = await first
    assert "stopped" in out["error"]


async def test_ordinary_errors_come_back_as_results():
    class Boom(FakeState):
        async def goal_pose(self, goal):
            raise RuntimeError("frame table not found")

    out = await runner(Boom()).do({"plan": {"skill": "wipe_patch", "goal": GOAL, "params": {}}})
    assert not out["ok"] and "RuntimeError: frame table not found" in out["error"]


async def test_goal_not_found_has_the_failed_shape():
    out = await runner(FakeState(objects=[])).do({"plan": {"skill": "wipe_patch", "params": {},
        "goal": {"vision": "finder", "camera": "c", "label": "x", "frame": "table", "near": {}}}})
    assert not out["ok"] and out["failed"][0]["check"] == "goal" and out["failed"][0]["detail"] == out["error"]


async def test_request_shape_validated():
    out = await runner().do({"plan": {"goal": GOAL}})
    assert "needs a skill" in out["error"]
    out = await runner().do({"plan": {"skill": "wipe_patch", "goal": {"frame": "table"}}})
    assert "pose or a vision" in out["error"]


def test_validate_config_types():
    for extra, msg in (({"skills": []}, "skills must be"), ({"playback": 3}, "playback must be"),
                       ({"min_clearance_mm": "x"}, "min_clearance_mm must be a number"),
                       ({"vision": "finder"}, "vision must be a list of strings")):
        with pytest.raises(ValueError, match=msg):
            svc_mod.DmpSkills.validate_config(_cfg(**extra))
    with pytest.raises(ValueError, match="tool.length_mm must be a number"):
        svc_mod.DmpSkills.validate_config(_cfg(tool={"length_mm": "a", "radius_mm": 1}))


def test_validate_config_grab_settle_s():
    svc_mod.DmpSkills.validate_config(_cfg(playback={"grab_settle_s": 0.2}))
    for bad in (-0.1, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="playback.grab_settle_s"):
            svc_mod.DmpSkills.validate_config(_cfg(playback={"grab_settle_s": bad}))


# --- the tool's shape

TOOL_CAP = (np.zeros(3), np.array([0, 0, 100.0]), 5.0)


async def test_config_tool_is_a_single_capsule():
    state = FakeState(tool=[TOOL_CAP])
    out = await runner(state).do({"plan": {"skill": "wipe_patch", "goal": GOAL, "params": {}}})
    assert out["ok"], out
    assert out["tool"] == "config capsule" and state.scene.tool_capsules == []


async def test_gripper_geometries_become_the_tool_shape():
    state = FakeState(tool=[TOOL_CAP, TOOL_CAP])
    out = await runner(state, tool=None, gripper_name="grip").do(
        {"plan": {"skill": "wipe_patch", "goal": GOAL, "params": {}}})
    assert out["ok"], out
    assert out["tool"] == "gripper geometries (2 capsules)" and state.scene.tool_capsules == [TOOL_CAP, TOOL_CAP]


async def test_no_tool_shape_is_an_error():
    for name in ("grip", None):
        out = await runner(FakeState(), tool=None, gripper_name=name).do(
            {"plan": {"skill": "wipe_patch", "goal": GOAL, "params": {}}})
        assert not out["ok"] and "no tool shape" in out["error"] and "set tool" in out["error"]


async def test_machine_state_tool_capsules_move_into_the_flange_frame(monkeypatch):
    sphere = Geometry(center=Pose(z=-150, o_z=1), sphere=Sphere(radius_mm=5))

    class FakeGripper_:
        async def get_geometries(self):
            return [sphere]

    st = state_with(monkeypatch, [])
    monkeypatch.setattr(svc_mod.Gripper, "from_robot", staticmethod(lambda robot, name: FakeGripper_()))
    [(a, b, r)] = await st.tool_capsules("grip")
    assert np.allclose(a, [100, 0, -150]) and np.allclose(b, a) and r == 5  # fake parent shifts x by 100


async def test_tool_capsules_apply_the_gripper_frame_rotation(monkeypatch):
    class FakeGripper_:
        async def get_geometries(self):
            return [Geometry(center=Pose(x=10, o_z=1), sphere=Sphere(radius_mm=5))]

    st = state_with(monkeypatch, [])

    async def rotated(query, destination):  # the gripper frame is the flange's, turned 90 deg about z, 100 mm out on x
        return PoseInFrame(reference_frame=destination, pose=Pose(x=100, o_z=1, theta=90))

    monkeypatch.setattr(svc_mod.MODULE.parent, "transform_pose", rotated)
    monkeypatch.setattr(svc_mod.Gripper, "from_robot", staticmethod(lambda robot, name: FakeGripper_()))
    [(a, b, r)] = await st.tool_capsules("grip")
    assert np.allclose(a, [100, 10, 0]) and np.allclose(b, a) and r == 5  # local +x lands on flange +y


def test_validate_config_tool_is_optional_but_checked():
    from viam.proto.app.robot import ComponentConfig
    from viam.utils import dict_to_struct

    ok = ComponentConfig(name="s", attributes=dict_to_struct({"arm": "arm"}))
    svc_mod.DmpSkills.validate_config(ok)
    with pytest.raises(ValueError, match="tool needs length_mm and radius_mm"):
        svc_mod.DmpSkills.validate_config(_cfg(tool={"length_mm": 1}))


async def test_visual_goal_offset_is_passed_through():
    p = REF["wipe/goal_p"]
    state = FakeState(objects=[("handle", np.array([p + [8.0, 0, 0]]))])

    async def goal_pose(goal):
        q = goal["pose"]
        return (np.eye(3), np.array([q["x"], q["y"], q["z"]])), goal.get("frame")

    state.goal_pose = goal_pose
    goal = {"vision": "finder", "camera": "cam", "label": "handle", "frame": "table",
            "near": {"x": p[0], "y": p[1], "z": p[2]}, "within_mm": 50, "front": "+x", "offset": {"x": -8}}
    out = await runner(state).do({"plan": {"skill": "wipe_patch", "params": {}, "goal": goal}})
    assert abs(out["goal"]["distance_mm"]) < 1e-6 and np.isclose(out["goal"]["pose"]["x"], p[0], atol=0.1)


async def test_visual_goal_offset_turns_with_the_goal_frame():
    p = REF["wipe/goal_p"]
    turn = np.array([[0.0, -1, 0], [1, 0, 0], [0, 0, 1]])  # the goal frame's x is base y
    state = FakeState(objects=[("handle", np.array([p + [0, 8.0, 0]]))])

    async def frame_rotation(frame):
        return turn

    state.frame_rotation = frame_rotation
    goal = {"vision": "finder", "camera": "cam", "label": "handle", "frame": "table",
            "near": {}, "within_mm": 50, "offset": {"x": -8}}
    out = await runner(state).do({"plan": {"skill": "wipe_patch", "params": {}, "goal": goal}})
    assert abs(out["goal"]["distance_mm"]) < 1e-6


@pytest.mark.parametrize("bad", [{"w": 1}, {"z": "a"}, {"x": float("nan")}, [1, 2, 3]])
async def test_bad_visual_goal_offset_comes_back_as_a_result(bad):
    out = await runner(FakeState(objects=[])).do({"find": {"goal": {**VISION, "offset": bad}}})
    assert not out["ok"] and "goal offset" in out["error"]


# --- find

VISION = {"vision": "finder", "camera": "cam", "label": "handle", "frame": "table", "near": {}, "within_mm": 50}


async def test_find_reports_the_centre_in_the_goal_frame_and_never_moves():
    p0 = np.array([500.0, 0, 300])
    rz90 = np.array([[0.0, -1, 0], [1, 0, 0], [0, 0, 1]])
    state = FakeState(objects=[("handle", np.array([p0 + [5.0, 0, 0]]))])

    async def goal_pose(goal):  # the table frame: rotated 90 degrees about z, origin p0 in the base frame
        return (rz90, p0), goal.get("frame")

    state.goal_pose = goal_pose
    r = runner(state)
    out = await r.do({"find": {"goal": VISION}})
    assert out["ok"], out
    assert out["goal"]["source"] == "vision" and np.isclose(out["goal"]["distance_mm"], 5.0)
    assert np.allclose([out["goal"]["pose"][k] for k in "xyz"], p0 + [5, 0, 0])  # base frame
    assert np.allclose([out["in_frame"][k] for k in "xyz"], [0, -5, 0])  # R.T @ (centre - p)
    assert r.arm.calls == [] and r.gripper.calls == []


async def test_find_errors_come_back_as_results():
    out = await runner(FakeState(objects=[])).do({"find": {"goal": VISION}})
    assert not out["ok"] and out["failed"][0]["check"] == "goal" and out["failed"][0]["detail"] == out["error"]
    out = await runner().do({"find": {"goal": GOAL}})
    assert not out["ok"] and out["error"] == "find needs a vision goal"


class FakeReader:
    def __init__(self, extra_s=0.0):
        from tests.demos import samples
        self.samples = samples(np.load(ROOT / "tests" / "fixtures" / "recorded_wipe.npz"))
        self.end_s = self.samples[-1]["t"] + extra_s

    async def read(self, sequence_id, recorder):
        return Recording(start_s=0.0, end_s=self.end_s, samples=self.samples)


FIT = {"skill": "wipe_rec", "like": "wipe_patch", "sequence": "seq", "goal": GOAL, "params": {"w_mm": 200, "h_mm": 200}}


def fitter(tmp_path, reader="default", **kw):
    return runner(skills_dir=tmp_path, reader=FakeReader() if reader == "default" else reader, recorder="recorder", **kw)


async def test_fit_writes_a_skill_that_plans(tmp_path):
    r = fitter(tmp_path)
    out = await r.do({"fit": FIT})
    assert out["ok"] and len(out["segments"]) == 3, out
    assert (tmp_path / "wipe_rec.json").exists()
    out = await r.do({"plan": {"skill": "wipe_rec", "goal": GOAL, "params": {"w_mm": 200, "h_mm": 200}}})
    assert out["ok"], out


async def test_fitted_skills_reload_with_source(tmp_path):
    await fitter(tmp_path).do({"fit": FIT})
    out = await fitter(tmp_path).do({"skills": {}})
    assert out["wipe_rec"]["source"] == "fitted" and out["wipe_patch"]["source"] == "config"


async def test_fit_name_clashes(tmp_path):
    r = fitter(tmp_path)
    assert "configured skill" in (await r.do({"fit": {**FIT, "skill": "wipe_patch"}}))["error"]
    assert (await r.do({"fit": FIT}))["ok"]
    assert "exists" in (await r.do({"fit": FIT}))["error"]
    assert (await r.do({"fit": {**FIT, "overwrite": True}}))["ok"]


async def test_fit_waits_for_sync(tmp_path):
    out = await fitter(tmp_path, FakeReader(extra_s=5)).do({"fit": FIT})
    assert not out["ok"] and "hasn't synced yet" in out["error"]


async def test_bad_fitted_file_is_skipped(tmp_path):
    (tmp_path / "bad.json").write_text("{nope")
    assert "wipe_patch" in await fitter(tmp_path).do({"skills": {}})


async def test_export(tmp_path):
    r = fitter(tmp_path)
    await r.do({"fit": FIT})
    assert await r.do({"export": "wipe_rec"}) == json.loads((tmp_path / "wipe_rec.json").read_text())
    assert not (await r.do({"export": "nope"}))["ok"]


@pytest.mark.parametrize("req,reader,msg", [
    ({"goal": {"vision": "finder", "camera": "c", "label": "x"}}, "default", "fit takes a pose goal"),
    ({"skill": "../x"}, "default", "skill name must match"),
    ({"like": "missing"}, "default", "unknown like"),
    ({}, None, "module data directory"),
    ({"sequence": None}, "default", "fit needs a sequence"),
    ({"sequence": 3}, "default", "fit needs a sequence"),
])
async def test_fit_errors_come_back_as_results(tmp_path, req, reader, msg):
    out = await fitter(tmp_path, reader).do({"fit": {**FIT, **req}})
    assert out["ok"] is False and msg in out["error"]


async def test_fit_needs_a_sequence_when_missing(tmp_path):
    req = {k: v for k, v in FIT.items() if k != "sequence"}
    assert "fit needs a sequence" in (await fitter(tmp_path).do({"fit": req}))["error"]


async def test_fit_needs_recorder(tmp_path):
    r = runner(skills_dir=tmp_path, reader=FakeReader())
    assert "fit needs recorder" in (await r.do({"fit": FIT}))["error"]


async def test_export_bad_argument_is_a_result(tmp_path):
    assert (await fitter(tmp_path).do({"export": ["x"]}))["ok"] is False


async def test_fitted_file_with_wrong_name_is_skipped(tmp_path):
    raw = json.loads((ROOT / "skills" / "wipe_patch.json").read_text())
    (tmp_path / "other.json").write_text(json.dumps({**raw, "name": "something"}))
    assert "other" not in await fitter(tmp_path).do({"skills": {}})


async def test_fitted_file_clashing_with_configured_skill_is_skipped(tmp_path):
    raw = json.loads((ROOT / "skills" / "wipe_patch.json").read_text())
    (tmp_path / "wipe_patch.json").write_text(json.dumps(raw))
    r = fitter(tmp_path)
    assert (await r.do({"skills": {}}))["wipe_patch"]["source"] == "config"


def test_validate_config_recorder():
    from viam.proto.app.robot import ComponentConfig

    def cfg(**a):
        c = ComponentConfig()
        c.attributes.update({"arm": "arm", **a})
        return c

    assert DmpSkills.validate_config(cfg(recorder="recorder"))[0] == ["arm"]
    with pytest.raises(ValueError):
        DmpSkills.validate_config(cfg(recorder=3))


def test_builtin_skill_names():
    for name in ("drawer_open", "wipe_patch", "pick_place"):
        cfg = _cfg(skills={"mine": name}, gripper="gripper")
        assert "gripper" in svc_mod.DmpSkills.validate_config(cfg)[0]
        assert svc_mod.skill_path(name) == ROOT / "skills" / f"{name}.json"
    with pytest.raises(ValueError, match="no_such.*drawer_open, pick_place, wipe_patch"):
        svc_mod.DmpSkills.validate_config(_cfg(skills={"mine": "no_such"}))
    for path in ("./no_such", "no_such.json", "/x/no_such"):  # still paths
        assert svc_mod.skill_path(path) == Path(path)
    with pytest.raises(ValueError, match="mine must be a path or a built-in name"):
        svc_mod.DmpSkills.validate_config(_cfg(skills={"mine": 3}))


async def test_runner_loads_a_builtin_by_name():
    r = Runner({"mine": "wipe_patch"}, FakeState(), FakeArm(), None, {})
    assert (await r.do({"skills": {}}))["mine"]["source"] == "config"
    assert (await r.do({"export": "mine"}))["name"] == "wipe_patch"
