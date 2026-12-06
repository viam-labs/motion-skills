# tests/test_recorder.py
from types import SimpleNamespace

from motion_skills.recorder import Marks, reading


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
