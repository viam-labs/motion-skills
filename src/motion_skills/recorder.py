# src/motion_skills/recorder.py
"""The recorder sensor: one flat reading per capture, the pose, joints, jaw and the mark counter."""

from __future__ import annotations

import asyncio
from typing import Any, ClassVar, Mapping, Sequence

from viam.components.arm import Arm
from viam.components.gripper import Gripper
from viam.components.sensor import Sensor
from viam.proto.app.robot import ComponentConfig
from viam.proto.common import ResourceName
from viam.resource.base import ResourceBase
from viam.resource.easy_resource import EasyResource
from viam.resource.types import Model, ModelFamily
from viam.utils import SensorReading, struct_to_dict


async def reading(arm, gripper, phase: int) -> dict:
    calls = [arm.get_end_position(), arm.get_joint_positions()] + ([gripper.is_holding_something()] if gripper else [])
    pose, joints, *held = await asyncio.gather(*calls)
    out = {k: float(getattr(pose, k)) for k in ("x", "y", "z", "o_x", "o_y", "o_z", "theta")}
    out.update({f"j{i}": float(v) for i, v in enumerate(joints.values)})
    if held and "jaw" in (held[0].meta or {}):
        out["jaw"] = float(held[0].meta["jaw"])
    out["phase"] = phase
    return out


class Marks:
    def __init__(self):
        self.phase = 0

    def do(self, command: Mapping[str, Any]) -> dict:
        if "mark" in command:
            self.phase += 1
        elif "reset" in command:
            self.phase = 0
        else:
            return {"error": f"unknown command {sorted(command)}: use mark or reset"}
        return {"phase": self.phase}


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
        self.arm: Arm = deps[a["arm"]]
        self.gripper: Gripper | None = deps.get(a.get("gripper", ""))

    async def get_readings(self, *, extra=None, timeout=None, **kwargs) -> Mapping[str, SensorReading]:
        return await reading(self.arm, self.gripper, self.marks.phase)

    async def do_command(self, command: Mapping[str, Any], *, timeout=None, **kwargs) -> Mapping[str, Any]:
        return self.marks.do(command)
