# tests/test_recorder.py
from types import SimpleNamespace

import numpy as np
import pytest
from viam.proto.common import Pose, PoseInFrame

from motion_skills import recorder as recmod
from motion_skills import service
from motion_skills.dataset import load
from motion_skills.fit import GOAL_KEYS
from motion_skills.kinematics import ov_to_matrix
from motion_skills.recorder import Marks, reading
from tests.demos import npz, samples, write_tabular


class Arm:
    async def get_end_position(self):
        return SimpleNamespace(x=1.0, y=2.0, z=3.0, o_x=0.0, o_y=0.0, o_z=1.0, theta=90.0)

    async def get_joint_positions(self):
        return SimpleNamespace(values=[0.0, -90.0, 90.0, -90.0, -90.0, 0.0])


class Gripper:
    async def is_holding_something(self):
        return SimpleNamespace(is_holding_something=False, meta={"jaw": 0.25})


async def test_reading_is_flat_scalars():
    out = await reading(Arm(), Gripper(), 2)
    assert out == {"x": 1.0, "y": 2.0, "z": 3.0, "o_x": 0.0, "o_y": 0.0, "o_z": 1.0, "theta": 90.0,
                   "j0": 0.0, "j1": -90.0, "j2": 90.0, "j3": -90.0, "j4": -90.0, "j5": 0.0, "jaw": 0.25, "phase": 2}


async def test_reading_without_a_gripper_has_no_jaw():
    assert "jaw" not in await reading(Arm(), None, 0)


def test_mark_and_reset():
    m = Marks()
    assert m.do({"mark": True}) == {"phase": 1}
    assert m.do({"mark": True}) == {"phase": 2}
    assert m.do({"reset": True}) == {"phase": 0}
    assert "error" in m.do({"other": 1})


def _cfg(**attrs):
    from viam.proto.app.robot import ComponentConfig
    from viam.utils import dict_to_struct

    return ComponentConfig(name="recorder", api="rdk:component:sensor", model="viam-labs:motion-skills:recorder",
                           attributes=dict_to_struct(attrs))


def test_new_twice_shares_the_mark_counter():
    from viam.components.arm import Arm

    from motion_skills.recorder import Recorder

    deps = {Arm.get_resource_name("arm"): object()}
    first = Recorder.new(_cfg(arm="arm"), deps)
    first.marks.do({"mark": True})
    assert Recorder.new(_cfg(arm="arm"), deps).marks.phase == 1
    first.marks.do({"reset": True})


def test_validate_config():
    import pytest

    from motion_skills.recorder import Recorder

    with pytest.raises(ValueError, match="arm is required"):
        Recorder.validate_config(_cfg())
    assert list(Recorder.validate_config(_cfg(arm="arm", gripper="gripper"))[0]) == ["arm", "gripper"]
    assert list(Recorder.validate_config(_cfg(arm="arm"))[0]) == ["arm"]


class Parent:
    """transform_pose: the arm's base sits 100 mm along world x; frames other than world are unknown."""
    def __init__(self):
        self.calls = []

    async def transform_pose(self, pif, dest, *a, **k):
        self.calls.append((pif.reference_frame, dest))
        if pif.reference_frame not in ("world", "cabinet"):
            raise ValueError(f"frame {pif.reference_frame} not found")
        p = pif.pose
        return PoseInFrame(reference_frame=dest, pose=Pose(x=p.x - 100, y=p.y, z=p.z, o_x=p.o_x, o_y=p.o_y,
                                                           o_z=p.o_z, theta=p.theta))


@pytest.fixture
def parent(monkeypatch):
    p = Parent()
    monkeypatch.setattr(service, "MODULE", SimpleNamespace(parent=p))
    recmod._MARKS.clear()
    return p


def make_recorder():
    from viam.components.arm import Arm as VArm  # the file's own fake Arm shadows viam's

    from motion_skills.recorder import Recorder
    return Recorder.new(_cfg(arm="arm"), {VArm.get_resource_name("arm"): Arm()})


async def test_goal_resolves_to_the_arm_base_and_shows_in_readings(parent):
    r = make_recorder()
    out = await r.do_command({"goal": {"pose": {"x": 300, "y": 10, "z": 50, "o_z": 1}, "frame": "cabinet"},
                              "params": {"w_mm": 300}})
    assert "error" not in out
    assert parent.calls == [("cabinet", "arm_origin")]
    reading = await r.get_readings()
    assert [reading[k] for k in GOAL_KEYS[:3]] == [200.0, 10.0, 50.0]
    assert reading["param_w_mm"] == 300.0


async def test_goal_survives_reconfigure_and_clears_on_reset(parent):
    r = make_recorder()
    await r.do_command({"goal": {"pose": {"x": 1}, "frame": "world"}})
    assert "goal_x" in await make_recorder().get_readings()  # rebuilt through new(): same Marks
    await r.do_command({"reset": True})
    reading = await r.get_readings()
    assert not any(k.startswith(("goal_", "param_")) for k in reading)


async def test_unknown_frame_and_bad_params_are_error_results(parent):
    r = make_recorder()
    assert "error" in await r.do_command({"goal": {"pose": {"x": 1}, "frame": "nowhere"}})
    assert "error" in await r.do_command({"params": {"w_mm": "wide"}})


async def test_recorded_readings_load_as_a_demo_with_that_goal(parent, tmp_path):
    r = make_recorder()
    await r.do_command({"goal": {"pose": {"x": 300, "y": 10, "z": 50, "o_z": 1}, "frame": "cabinet"},
                        "params": {"w_mm": 300}})
    got = await r.get_readings()
    extra = {k: v for k, v in got.items() if k.startswith(("goal_", "param_"))}
    path = write_tabular(tmp_path / "t.parquet", [("s1", samples(npz("drawer")), extra)])
    demos, skipped = load(path)
    assert skipped == []
    assert np.allclose(demos[0].goal[1], [200, 10, 50]) and demos[0].params == {"w_mm": 300.0}


async def test_tilted_goal_orientation_round_trips(parent, tmp_path):
    r = make_recorder()
    await r.do_command({"goal": {"pose": {"x": 1, "o_x": 1, "o_y": 0, "o_z": 0, "theta": 30}, "frame": "cabinet"}})
    extra = {k: v for k, v in (await r.get_readings()).items() if k.startswith("goal_")}
    path = write_tabular(tmp_path / "t.parquet", [("s1", samples(npz("drawer")), extra)])
    demos, _ = load(path)
    assert np.allclose(demos[0].goal[0], ov_to_matrix(1, 0, 0, 30), atol=1e-6)


async def test_goal_with_mark_or_reset_is_an_error_and_changes_nothing(parent):
    r = make_recorder()
    for c in ({"mark": True}, {"reset": True}):
        assert "separately" in (await r.do_command({"goal": {"pose": {"x": 1}}, **c}))["error"]
    assert r.marks.goal is None and r.marks.phase == 0


async def test_bad_goal_shapes_and_non_finite_poses_are_errors(parent):
    r = make_recorder()
    for g in ("cabinet", {"frame": "world"}, {"pose": 3}):
        assert "pose goal" in (await r.do_command({"goal": g}))["error"]
    out = await r.do_command({"goal": {"pose": {"x": float("nan")}}})
    assert "finite" in out["error"] and r.marks.goal is None
    assert "ValueError" in (await r.do_command({"params": {"w": "x"}}))["error"]


class World:
    """get_prop_pose like the mujoco-sim world's: metres in, so the recorder must give mm."""
    def __init__(self, poses, fail=None):
        self.poses, self.fail = poses, fail

    async def do_command(self, command):
        assert command["command"] == "get_prop_pose"
        name = command["prop"]
        if name == self.fail:
            raise RuntimeError(f"no prop {name}")
        return {"prop": name, "pose": {"position": self.poses[name], "orientation_wxyz": [1, 0, 0, 0]}}


PROPS = {"block": "pickscene/block", "pad": "pickscene/pad"}
POSES = {"pickscene/block": [0.4, -0.1, 0.02], "pickscene/pad": [0.35, 0.2, 0.0]}


async def test_props_add_mm_columns():
    plain = await reading(Arm(), Gripper(), 1)
    out = await reading(Arm(), Gripper(), 1, world=World(POSES), props=PROPS)
    assert (out["prop_block_x"], out["prop_block_y"], out["prop_block_z"]) == (400.0, -100.0, 20.0)
    assert out["prop_pad_y"] == 200.0
    assert plain.items() <= out.items()


async def test_no_props_reading_unchanged():
    assert set(await reading(Arm(), Gripper(), 1, world=World(POSES))) == set(await reading(Arm(), Gripper(), 1))


async def test_prop_read_failure_fails_the_reading():
    with pytest.raises(RuntimeError):
        await reading(Arm(), Gripper(), 1, world=World(POSES, fail="pickscene/pad"), props=PROPS)


def test_validate_props():
    from motion_skills.recorder import Recorder

    deps, _ = Recorder.validate_config(_cfg(arm="arm", props={"world": "world", "poses": PROPS}))
    assert list(deps) == ["arm", "world"]
    for bad in ({"poses": PROPS}, {"world": "world", "poses": {}}, {"world": "world", "poses": {"Block-1": "b"}}):
        with pytest.raises(ValueError):
            Recorder.validate_config(_cfg(arm="arm", props=bad))


class BaseParent:
    """The arm's base sits at `base` in world. Anything else resolves to itself."""
    def __init__(self, base=None):
        self.base, self.reads, self.fail = base or Pose(o_z=1), 0, False

    async def transform_pose(self, pif, dest, *a, **k):
        if dest == "world":
            self.reads += 1
            if self.fail:
                raise RuntimeError("frame system unavailable")
            assert pif.reference_frame == "arm_origin"
            return PoseInFrame(reference_frame=dest, pose=self.base)
        return PoseInFrame(reference_frame=dest, pose=pif.pose)


def props_recorder(monkeypatch, base=None):
    from viam.components.arm import Arm as VArm
    from viam.components.generic import Generic

    from motion_skills.recorder import Recorder
    parent = BaseParent(base)
    monkeypatch.setattr(service, "MODULE", SimpleNamespace(parent=parent))
    recmod._MARKS.clear()
    cfg = _cfg(arm="arm", props={"world": "world", "poses": PROPS})
    deps = {VArm.get_resource_name("arm"): Arm(), Generic.get_resource_name("world"): World(POSES)}
    return Recorder.new(cfg, deps), parent, lambda: Recorder.new(cfg, deps)


def prop_columns(out):
    return [out[f"prop_{n}_{a}"] for n in ("block", "pad") for a in "xyz"]


async def test_props_are_in_the_arm_base_frame(monkeypatch):
    r, _, _ = props_recorder(monkeypatch, Pose(x=100, y=50, z=400, o_z=1, theta=90))  # base x = world y
    assert np.allclose(prop_columns(await r.get_readings()), [-150, -300, -380, 150, -250, -400])


async def test_props_with_the_base_at_the_origin_are_the_world_values(monkeypatch):
    r, _, _ = props_recorder(monkeypatch)
    plain = await reading(Arm(), None, 0, world=World(POSES), props=PROPS)
    assert prop_columns(await r.get_readings()) == prop_columns(plain)


async def test_base_is_read_once_until_reset_goal_or_reconfigure(monkeypatch):
    r, parent, rebuild = props_recorder(monkeypatch)
    for _ in range(3):
        await r.get_readings()
    assert parent.reads == 1
    await r.do_command({"reset": True})
    await r.get_readings()
    assert parent.reads == 2
    await r.do_command({"goal": {"pose": {"x": 1}}})
    await r.get_readings()
    assert parent.reads == 3
    await rebuild().get_readings()
    assert parent.reads == 4


async def test_failed_base_read_fails_the_reading(monkeypatch):
    r, parent, _ = props_recorder(monkeypatch)
    parent.fail = True
    with pytest.raises(RuntimeError, match="frame system"):
        await r.get_readings()
    parent.fail = False
    assert "prop_block_x" in await r.get_readings()  # a failure is not cached


async def test_recorder_reads_props_from_its_world(monkeypatch):
    r, _, _ = props_recorder(monkeypatch)
    assert (await r.get_readings())["prop_block_x"] == 400.0


async def test_props_readings_still_load_as_a_demo(parent, tmp_path):
    r = make_recorder()
    await r.do_command({"goal": {"pose": {"x": 300, "y": 10, "z": 50, "o_z": 1}, "frame": "cabinet"},
                        "params": {"w_mm": 300}})
    extra = {k: v for k, v in (await r.get_readings()).items() if k.startswith(("goal_", "param_"))}
    props = {k: v for k, v in (await reading(Arm(), None, 0, world=World(POSES), props=PROPS)).items()
             if k.startswith("prop_")}
    assert props
    got = []
    for name, e in (("plain", extra), ("props", {**extra, **props})):
        demos, skipped = load(write_tabular(tmp_path / f"{name}.parquet", [("s1", samples(npz("drawer")), e)]))
        assert skipped == []
        got.append(demos[0])
    assert np.allclose(got[0].goal[1], got[1].goal[1]) and np.allclose(got[0].goal[0], got[1].goal[0])
    assert got[0].params == got[1].params


async def test_short_prop_position_fails_the_reading():
    short = {**POSES, "pickscene/pad": [0.35, 0.2]}
    with pytest.raises(ValueError):
        await reading(Arm(), Gripper(), 1, world=World(short), props=PROPS)
