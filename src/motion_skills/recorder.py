# src/motion_skills/recorder.py
"""The recorder sensor: one flat reading per capture, the pose, joints, jaw and the mark counter."""

from __future__ import annotations

import asyncio
from typing import Any, ClassVar, Mapping, Sequence

import numpy as np
from viam.components.arm import Arm
from viam.components.gripper import Gripper
from viam.components.sensor import Sensor
from viam.proto.app.robot import ComponentConfig
from viam.proto.common import ResourceName
from viam.resource.base import ResourceBase
from viam.resource.easy_resource import EasyResource
from viam.resource.types import Model, ModelFamily
from viam.utils import SensorReading, struct_to_dict

from .fit import GOAL_KEYS
from .kinematics import matrix_to_ov


async def reading(arm, gripper, phase: int, extra=None) -> dict:
    calls = [arm.get_end_position(), arm.get_joint_positions()] + ([gripper.is_holding_something()] if gripper else [])
    pose, joints, *held = await asyncio.gather(*calls)
    out = {k: float(getattr(pose, k)) for k in ("x", "y", "z", "o_x", "o_y", "o_z", "theta")}
    out.update({f"j{i}": float(v) for i, v in enumerate(joints.values)})
    if held and "jaw" in (held[0].meta or {}):
        out["jaw"] = float(held[0].meta["jaw"])
    out["phase"] = phase
    out.update(extra or {})
    return out


class Marks:
    def __init__(self):
        self.phase = 0
        self.goal: list[float] | None = None  # pose in the arm's base frame: x y z o_x o_y o_z theta
        self.params: dict[str, float] = {}

    def do(self, command: Mapping[str, Any]) -> dict:
        if "mark" in command:
            self.phase += 1
        elif "reset" in command:
            self.phase, self.goal, self.params = 0, None, {}
        else:
            return {"error": f"unknown command {sorted(command)}: use mark, reset, goal or params"}
        return {"phase": self.phase}

    def extra(self) -> dict:
        out = dict(zip(GOAL_KEYS, self.goal)) if self.goal is not None else {}
        out.update({f"param_{k}": v for k, v in self.params.items()})
        return out


# The SDK rebuilds the resource through new() on every reconfigure; keep the counter across that.
_MARKS: dict[str, Marks] = {}


class Recorder(Sensor, EasyResource):
    MODEL: ClassVar[Model] = Model(ModelFamily("viam-labs", "motion-skills"), "recorder")

    @classmethod
    def new(cls, config: ComponentConfig, dependencies: Mapping[ResourceName, ResourceBase]):
        self = super().new(config, dependencies)
        self.marks = _MARKS.setdefault(config.name, Marks())
        self.reconfigure(config, dependencies)
        return self

    @classmethod
    def validate_config(cls, config: ComponentConfig) -> tuple[Sequence[str], Sequence[str]]:
        a = struct_to_dict(config.attributes)
        if not a.get("arm"):
            raise ValueError("arm is required")
        return [a["arm"]] + ([a["gripper"]] if a.get("gripper") else []), []

    def reconfigure(self, config: ComponentConfig, dependencies: Mapping[ResourceName, ResourceBase]) -> None:
        a = struct_to_dict(config.attributes)
        deps = {r.name: res for r, res in dependencies.items()}
        self.arm_name = a["arm"]
        self.arm: Arm = deps[a["arm"]]
        self.gripper: Gripper | None = deps.get(a.get("gripper", ""))

    async def get_readings(self, *, extra=None, timeout=None, **kwargs) -> Mapping[str, SensorReading]:
        return await reading(self.arm, self.gripper, self.marks.phase, self.marks.extra())

    async def do_command(self, command: Mapping[str, Any], *, timeout=None, **kwargs) -> Mapping[str, Any]:
        if "goal" in command or "params" in command:
            if "mark" in command or "reset" in command:
                return {"error": "send mark/reset separately from goal/params"}
            try:
                return await self._set(command)
            except Exception as e:  # a bad frame or value comes back as a result, like the service's errors
                return {"error": f"{type(e).__name__}: {e}"}
        return self.marks.do(command)

    async def _set(self, command: Mapping[str, Any]) -> dict:
        params = command.get("params")
        if params is not None:
            if not isinstance(params, Mapping) or not all(
                    isinstance(v, (int, float)) and not isinstance(v, bool) and np.isfinite(v) for v in params.values()):
                raise ValueError(f"params must map names to finite numbers, got {params!r}")
        if "goal" in command:
            # Send goal and reset sequentially: a reset that lands while the goal resolves is overwritten.
            from . import service  # at call time: main.py sets service.MODULE after import

            g = command["goal"]
            if not isinstance(g, Mapping) or not isinstance(g.get("pose"), Mapping):
                raise ValueError('the recorder takes a pose goal: {"pose": {...}, "frame": optional}')
            (rg, pg), _ = await service.MachineState(self.arm, self.arm_name).goal_pose(g)
            goal = [*map(float, pg), *map(float, matrix_to_ov(rg))]
            if not np.isfinite(goal).all():
                raise ValueError("goal pose must be finite numbers")
            self.marks.goal = goal
        if params is not None:
            self.marks.params = {k: float(v) for k, v in params.items()}
        return {"phase": self.marks.phase, **self.marks.extra()}
