# tests/test_playback.py
import asyncio
from types import SimpleNamespace

import numpy as np
import pytest

from motion_skills.plan import Plan, Step
from motion_skills.playback import PlaybackError, moves, play, waypoints_deg


class FakeArm:
    def __init__(self):
        self.calls = []

    async def move_through_joint_positions(self, positions, **kw):
        self.calls.append(("move", [list(p.values) for p in positions]))

    async def get_end_position(self, **kw):
        return SimpleNamespace(x=0.0, y=0.0, z=0.0)

    async def stop(self, **kw):
        self.calls.append(("stop",))


class FakeGripper:
    def __init__(self, jaws, holding=True):
        self.jaws, self.holding, self.calls = list(jaws), holding, []

    async def grab(self, **kw):
        self.calls.append("grab")
        return self.holding

    async def open(self, **kw):
        self.calls.append("open")

    async def is_moving(self):
        return False

    async def is_holding_something(self, **kw):
        jaw = self.jaws.pop(0) if len(self.jaws) > 1 else self.jaws[0]
        return SimpleNamespace(is_holding_something=self.holding, meta={"jaw": jaw, "open": 0.0, "closed": 0.02})


def arm_step(name, n, start=0.0):
    q = np.tile(np.radians(np.linspace(start, start + 10, n))[:, None], (1, 6))
    return Step("arm", name, p=np.zeros((n, 3)), r=[np.eye(3)] * n, q=q, duration_s=(n - 1) * 0.01)


def test_waypoints_every_waypoint_ms_plus_last():
    q = np.radians(np.tile(np.arange(11.0)[:, None], (1, 6)))
    w = waypoints_deg(q, waypoint_ms=20)
    assert [round(x[0]) for x in w] == [2, 4, 6, 8, 10]


def test_moves_group_consecutive_arm_steps():
    p = Plan([arm_step("a", 11), arm_step("b", 11, 10), Step("gripper", "g", action="grab"), arm_step("c", 11, 20)])
    groups = moves(p.steps)
    assert [[s.name for s in g] for g in groups] == [["a", "b"], ["g"], ["c"]]


async def test_play_orders_calls_and_settles():
    arm, grip = FakeArm(), FakeGripper([0.01, 0.015, 0.0199, 0.0199, 0.0199, 0.0199])
    p = Plan([arm_step("a", 11), Step("gripper", "g", action="grab"), arm_step("b", 11, 10)])
    out = await play(p, arm, grip, waypoint_ms=20)
    assert [c[0] for c in arm.calls] == ["move", "move"]
    assert grip.calls == ["grab"]
    assert [m["segments"] for m in out["moves"]] == [["a"], ["b"]]
    assert out["warnings"] == []


async def test_grab_not_holding_warns():
    grip = FakeGripper([0.02], holding=False)
    out = await play(Plan([Step("gripper", "g", action="grab")]), FakeArm(), grip, waypoint_ms=20)
    assert out["warnings"] and "not holding" in out["warnings"][0]


async def test_settle_times_out():
    jaws = [0.0, 0.01] * 20  # oscillates, never settles
    with pytest.raises(PlaybackError, match="g: TimeoutError"):
        await play(Plan([Step("gripper", "g", action="open")]), FakeArm(), FakeGripper(jaws), waypoint_ms=20, settle_timeout_s=0.3)


def test_waypoints_end_exactly_on_last_row_when_final_step_is_tiny():
    deg = np.tile(np.arange(11.0)[:, None], (1, 6))
    deg[-1] += 0.01  # then a final step well under the 0.05 dedupe tolerance
    deg = np.vstack([deg, deg[-1] + 0.01])
    q = np.radians(deg)
    w = waypoints_deg(q, waypoint_ms=20)
    assert w[-1] == np.degrees(q[-1]).round(4).tolist()
    assert np.abs(np.array(w[-1]) - np.array(w[-2])).max() > 0.05


async def test_settle_when_is_moving_unimplemented():
    class NoMoving(FakeGripper):
        async def is_moving(self):
            raise NotImplementedError

    grip = NoMoving([0.0199])
    await play(Plan([Step("gripper", "g", action="open")]), FakeArm(), grip, waypoint_ms=20)
    assert grip.calls == ["open"]


async def test_grab_settle(monkeypatch):
    log = []
    real = asyncio.sleep

    async def fake_sleep(s):
        log.append(("sleep", s))
        await real(0)

    class Grip(FakeGripper):
        async def grab(self, **kw):
            log.append(("grab",))
            return await super().grab()

        async def open(self, **kw):
            log.append(("open",))

    monkeypatch.setattr(asyncio, "sleep", fake_sleep)
    p = Plan([Step("gripper", "g", action="grab"), Step("gripper", "o", action="open")])
    await play(p, FakeArm(), Grip([0.0199]), waypoint_ms=20, grab_settle_s=0.2)
    assert log[0] == ("sleep", 0.2) and log[1] == ("grab",)
    assert log[log.index(("open",)) - 1] != ("sleep", 0.2)
