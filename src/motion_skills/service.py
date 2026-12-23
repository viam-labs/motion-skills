"""viam-labs:motion-skills:dmp: run DMP skills on an arm. See docs/dmp.md for the DoCommand API."""

from __future__ import annotations

import asyncio
import json
import math
import os
import re
import time
from pathlib import Path
from typing import Any, ClassVar, Mapping, Sequence

import numpy as np
from viam.components.arm import Arm
from viam.components.gripper import Gripper
from viam.logging import getLogger
from viam.proto.app.robot import ComponentConfig
from viam.proto.common import KinematicsFileFormat, Pose, PoseInFrame, ResourceName
from viam.resource.base import ResourceBase
from viam.resource.easy_resource import EasyResource
from viam.resource.types import Model, ModelFamily
from viam.services.generic import Generic
from viam.services.vision import VisionClient
from viam.utils import struct_to_dict

from . import goal as goal_mod
from .cloud import SequenceReader
from .fit import FitError, check_synced, fit_skill
from .kinematics import Box, CapsuleObstacle, Chain, Scene, ov_to_matrix
from .plan import Limits, plan
from .playback import PlaybackError, play
from .skill import SkillError, describe, from_dict, load, resolve_params
from .tool import capsules_from_geometries

LOGGER = getLogger(__name__)
BUILTIN = Path(__file__).resolve().parents[2] / "skills"  # the module runs from its own checkout
MODULE = None  # set by main.py: the running Module, for its parent connection


def _pose_rp(p: Pose):
    return ov_to_matrix(p.o_x, p.o_y, p.o_z, p.theta), np.array([p.x, p.y, p.z])


class MachineState:
    """Machine state in the arm's base frame, through the module's parent connection."""

    def __init__(self, arm: Arm, arm_name: str):
        self.arm, self.arm_name = arm, arm_name

    @property
    def parent(self):
        if MODULE is None or MODULE.parent is None:
            raise RuntimeError("the module has no parent connection yet")
        return MODULE.parent

    async def base_pose(self):
        """World -> base: (R, p) of the base in world."""
        t = await self.parent.transform_pose(PoseInFrame(reference_frame=f"{self.arm_name}_origin", pose=Pose(o_z=1)), "world")
        return _pose_rp(t.pose)

    async def _to_base(self, frame: str, pose: Pose):
        t = await self.parent.transform_pose(PoseInFrame(reference_frame=frame, pose=pose), f"{self.arm_name}_origin")
        return _pose_rp(t.pose)

    async def chain(self) -> Chain:
        reply = await self.arm.get_kinematics()  # (format, data) or (format, data, meshes)
        fmt, data = reply[0], reply[1]
        if fmt == KinematicsFileFormat.KINEMATICS_FILE_FORMAT_URDF:
            raise SkillError("URDF kinematics not supported yet")
        try:
            return Chain(json.loads(data))
        except ValueError as e:
            raise SkillError(f"can't read this arm's kinematics: {e}") from e

    async def joints(self) -> np.ndarray:
        return np.radians(list((await self.arm.get_joint_positions()).values))

    async def goal_pose(self, goal: dict):
        p = goal["pose"]
        pose = Pose(x=p.get("x", 0), y=p.get("y", 0), z=p.get("z", 0), o_x=p.get("o_x", 0), o_y=p.get("o_y", 0),
                    o_z=p.get("o_z", 1), theta=p.get("theta", 0))
        frame = goal.get("frame", "world")
        return await self._to_base(frame, pose), (None if frame == "world" else frame)

    async def frame_rotation(self, frame: str) -> np.ndarray:
        return (await self._to_base(frame, Pose(o_z=1)))[0]

    async def owner(self, frame: str, obstacles: Sequence[str]) -> str | None:
        """The obstacle component a goal frame belongs to: itself, or the nearest ancestor that is one."""
        parents = {p.frame.reference_frame: p.frame.pose_in_observer_frame.reference_frame
                   for p in await self.parent.get_frame_system_config()}
        while frame and frame != "world":
            if frame in obstacles:
                return frame
            frame = parents.get(frame)
        return None

    async def obstacles(self, names: Sequence[str], floor_z_mm: float | None) -> Scene:
        boxes, caps = [], []
        await self.parent.refresh()
        for name in names:
            found = [r for r in self.parent.resource_names if r.name == name]
            if not found:
                raise SkillError(f"obstacle {name} not found")
            comp = self.parent.get_component(found[0]) if found[0].type == "component" else self.parent.get_service(found[0])
            for g in await comp.get_geometries():
                r, p = await self._to_base(name, g.center)
                label = f"{name}/{g.label or 'geometry'}"
                which = g.WhichOneof("geometry_type")
                if which == "box":
                    half = np.array([g.box.dims_mm.x, g.box.dims_mm.y, g.box.dims_mm.z]) / 2.0
                    boxes.append(Box(label, -half, half, r, p))
                elif which == "capsule":
                    half = max(g.capsule.length_mm / 2.0 - g.capsule.radius_mm, 0.0)
                    caps.append(CapsuleObstacle(label, p - r[:, 2] * half, p + r[:, 2] * half, g.capsule.radius_mm))
                else:
                    raise SkillError(f"{label}: {which} obstacles aren't supported (boxes and capsules only)")
        if floor_z_mm is not None:
            rb, pb = await self.base_pose()  # base in world: world z -> base frame
            big = 5000.0
            # a floor box in world, expressed in the base frame
            boxes.append(Box("floor", np.array([-big, -big, floor_z_mm - 100.0]), np.array([big, big, floor_z_mm]),
                             rb.T, -rb.T @ pb))
        return Scene(boxes, capsules=caps)

    async def tool_capsules(self, gripper_name: str):
        """The gripper's geometries as capsules in the flange frame (the arm's own frame)."""
        caps = capsules_from_geometries(await Gripper.from_robot(self.parent, gripper_name).get_geometries())
        t = await self.parent.transform_pose(PoseInFrame(reference_frame=gripper_name, pose=Pose(o_z=1)), self.arm_name)
        r, p = _pose_rp(t.pose)
        return [(r @ a + p, r @ b + p, rad) for a, b, rad in caps]

    async def vision_objects(self, vision: str, camera: str):
        svc = VisionClient.from_robot(self.parent, vision)
        out = []
        for obj in await svc.get_object_point_clouds(camera):
            r, p = await self._to_base(camera, Pose(o_z=1))  # the points are in the camera's frame
            pts = goal_mod.parse_pcd(obj.point_cloud) * 1000.0  # Viam point clouds are in metres
            label = obj.geometries.geometries[0].label if obj.geometries.geometries else ""
            out.append((label, pts @ r.T + p))
        return out


def skill_path(ref: str, name: str = "skill") -> Path:
    """A config `skills` value: a path, or the bare name of a skill that ships with the module."""
    if not isinstance(ref, str) or not ref:
        raise SkillError(f"skills.{name} must be a path or a built-in name")
    if "/" in ref or ref.endswith(".json"):
        return Path(ref)
    path = BUILTIN / f"{ref}.json"
    if not path.is_file():
        raise SkillError(f"skills.{name}: no built-in skill {ref!r}; have {', '.join(sorted(p.stem for p in BUILTIN.glob('*.json')))}")
    return path


class Runner:
    """Everything but Viam registration: testable with fakes."""

    def __init__(self, skills: Mapping[str, str], state, arm, gripper, config: Mapping[str, Any],
                 skills_dir: Path | None = None, reader=None):
        skills = {name: skill_path(ref, name) for name, ref in skills.items()}
        self.skills = {name: load(path) for name, path in skills.items()}
        self.raw = {name: json.loads(path.read_text()) for name, path in skills.items()}
        self.source = {name: "config" for name in skills}
        self.skills_dir, self.reader = skills_dir, reader
        for f in sorted(skills_dir.glob("*.json")) if skills_dir and skills_dir.is_dir() else []:
            try:
                raw = json.loads(f.read_text())
                skill = load(f)
                if raw.get("name") != f.stem:
                    raise SkillError(f"name {raw.get('name')!r} doesn't match the file name")
                if f.stem in self.skills:
                    raise SkillError("clashes with a configured skill")
            except Exception as e:
                LOGGER.warning("skipping fitted skill %s: %s", f, e)
                continue
            self.skills[f.stem], self.raw[f.stem], self.source[f.stem] = skill, raw, "fitted"
        self.state, self.arm, self.gripper, self.config = state, arm, gripper, config
        self.run_task: asyncio.Task | None = None  # only runs: a plan never replaces it

    def limits(self) -> Limits:
        pb = self.config.get("playback", {})
        return Limits(max_joint_deg_s=float(pb.get("max_joint_deg_s", 60)),
                      min_clearance_mm=float(self.config.get("min_clearance_mm", 10)))

    async def do(self, command: Mapping[str, Any]) -> dict:
        if "skills" in command:
            return {name: {**describe(s), "source": self.source[name]} for name, s in self.skills.items()}
        if "export" in command:
            name = command["export"]
            raw = self.raw.get(name) if isinstance(name, str) else None
            return raw if raw is not None else {"ok": False, "error": f"no skill {name}"}
        if "fit" in command:
            return await self._fit(command["fit"])
        if "stop" in command:
            self.cancel()
            try:
                await self.arm.stop()
            except Exception as e:
                return {"ok": False, "error": f"{type(e).__name__}: {e}"}
            LOGGER.info("stop")
            return {"ok": True}
        if "plan" in command:
            return await self._go(command["plan"], move=False)
        if "find" in command:
            return await self._find(command["find"])
        if "run" in command:
            if self.running:
                return {"ok": False, "error": "a run is in progress"}
            LOGGER.info("run start")
            self.run_task = asyncio.ensure_future(self._go(command["run"], move=True))
            try:
                out = await asyncio.shield(self.run_task)
                LOGGER.info("run finished: %s", "ok" if out.get("ok") else out.get("error", "failed"))
                return out
            except asyncio.CancelledError:
                if not self.run_task.cancelled():
                    raise  # this handler was cancelled, not the run
                return {"ok": False, "error": "stopped"}
        return {"ok": False, "error": f"unknown command {sorted(command)}"}

    @property
    def running(self) -> bool:
        return self.run_task is not None and not self.run_task.done()

    def cancel(self) -> None:
        """Cancel a run: its playback stops the arm on the way out."""
        if self.running:
            self.run_task.cancel()

    async def _goal(self, goal: dict):
        obstacles = self.config.get("obstacles", [])
        if "vision" not in goal:
            if "pose" not in goal:
                raise SkillError("goal needs a pose or a vision object")
            pose, _ = await self.state.goal_pose(goal)
            return pose, await self.state.owner(goal.get("frame", "world"), obstacles), {"source": "pose"}
        if goal["vision"] not in self.config.get("vision", []):
            raise SkillError(f"vision service {goal['vision']} isn't in this service's config")
        frame = goal.get("frame", "world")
        near_pose, _ = await self.state.goal_pose({"pose": {**goal.get("near", {}), "o_z": 1}, "frame": frame})
        rot = await self.state.frame_rotation(frame)
        front = None
        if "front" in goal:  # e.g. "+x": the goal frame's axis pointing out of the object's face
            f = str(goal["front"])
            if len(f) != 2 or f[0] not in "+-" or f[1] not in "xyz":
                raise SkillError(f"goal front must be one of +x -x +y -y +z -z, not {f!r}")
            front = rot[:, "xyz".index(f[1])] * (1.0 if f[0] == "+" else -1.0)
        offset = None
        if "offset" in goal:  # {x, y, z} mm in the goal frame: a calibration for the estimator's bias
            o = goal["offset"]
            if not isinstance(o, Mapping) or set(o) - set("xyz") or not all(
                    isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in o.values()):
                raise SkillError(f"goal offset must be a mapping of x, y, z to finite numbers (mm), not {o!r}")
            offset = rot @ np.array([float(o.get(k, 0)) for k in "xyz"])
        objects = await self.state.vision_objects(goal["vision"], goal["camera"])
        centre, dist = goal_mod.pick(objects, goal["label"], near_pose[1], float(goal.get("within_mm", 100)), front,
                                      offset)
        found = {"source": "vision", "pose": dict(zip("xyz", (round(float(v), 1) for v in centre))), "distance_mm": round(float(dist), 1)}
        return (rot, centre), await self.state.owner(frame, obstacles), found

    async def _find(self, req: Mapping[str, Any]) -> dict:
        """Where a visual goal finds its object, without planning or moving."""
        try:
            goal = req.get("goal", {})
            if "vision" not in goal:
                raise SkillError("find needs a vision goal")
            (_, centre), _, found = await self._goal(goal)
            (r, p), _ = await self.state.goal_pose({"pose": {"x": 0, "y": 0, "z": 0, "o_z": 1}, "frame": goal.get("frame", "world")})
            local = r.T @ (centre - p)
            return {"ok": True, "goal": found, "in_frame": dict(zip("xyz", (round(float(v), 1) for v in local)))}
        except goal_mod.GoalError as e:
            return {"ok": False, "failed": [{"check": "goal", "segment": None, "t_s": 0, "detail": str(e)}], "error": str(e)}
        except SkillError as e:
            return {"ok": False, "error": str(e)}
        except Exception as e:
            return {"ok": False, "error": f"{type(e).__name__}: {e}"}

    async def _fit(self, req: Mapping[str, Any]) -> dict:
        try:
            if self.reader is None or self.skills_dir is None:
                raise FitError("fit needs the module data directory and cloud credentials")
            if not isinstance(req.get("sequence"), str) or not req["sequence"]:
                raise FitError("fit needs a sequence")
            name, like = req.get("skill"), req.get("like")
            if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", name):
                raise FitError(f"skill name must match [A-Za-z0-9_-]{{1,64}}, not {name!r}")
            if like not in self.raw:
                raise FitError(f"unknown like {like!r}; have {sorted(self.raw)}")
            if self.source.get(name) == "config":
                raise FitError(f"{name} is a configured skill")
            if name in self.skills and not req.get("overwrite"):
                raise FitError(f"{name} exists: pass overwrite")
            goal = req.get("goal", {})
            if "pose" not in goal:
                raise FitError("fit takes a pose goal")
            if not self.config.get("recorder"):
                raise FitError("fit needs recorder in the service config")
            rec = await self.reader.read(req.get("sequence"), self.config["recorder"])
            check_synced(rec.samples, rec.end_s - rec.start_s)
            goal, _ = await self.state.goal_pose(goal)
            skill, report = fit_skill(self.raw[like], rec.samples, goal, req.get("params", {}), name, req.get("sequence"))
            self.skills_dir.mkdir(parents=True, exist_ok=True)
            path = self.skills_dir / f"{name}.json"
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(skill, indent=1))
            os.replace(tmp, path)
            self.skills[name], self.raw[name], self.source[name] = from_dict(skill), skill, "fitted"
            return {"ok": True, "skill": name, "path": str(path), "segments": report}
        except (FitError, SkillError) as e:
            return {"ok": False, "error": str(e)}
        except Exception as e:
            return {"ok": False, "error": f"{type(e).__name__}: {e}"}

    async def _go(self, req: Mapping[str, Any], move: bool) -> dict:
        t_start = time.perf_counter()
        try:
            if "skill" not in req:
                raise SkillError(f"plan/run needs a skill (have {sorted(self.skills)})")
            skill = self.skills.get(req["skill"])
            if skill is None:
                raise SkillError(f"unknown skill {req.get('skill')!r}; have {sorted(self.skills)}")
            params = resolve_params(skill, req.get("params", {}))
            goal, owner, found = await self._goal(req.get("goal", {}))
            via = None
            if skill.via is not None:
                if "via" not in req:
                    raise SkillError(f"{skill.name} needs a via ({skill.via['prop']}): pass via {{pose, frame}}")
                pose = req["via"].get("pose") if isinstance(req["via"], Mapping) else None
                if not isinstance(pose, Mapping) or not all(
                        isinstance(n, (int, float)) and not isinstance(n, bool) and math.isfinite(n) for n in pose.values()):
                    raise SkillError(f"via must be {{pose, frame}} with finite numbers in pose, not {req['via']!r}")
                via, _ = await self.state.goal_pose(req["via"])
            elif "via" in req:
                raise SkillError(f"{skill.name} takes no via")
            chain, q0 = await self.state.chain(), await self.state.joints()
            scene = await self.state.obstacles(self.config.get("obstacles", []), self.config.get("floor_z_mm", 0))
            if "tool" in self.config:
                tool = self.config["tool"]
                scene.gripper_length_mm, scene.gripper_radius_mm = float(tool["length_mm"]), float(tool["radius_mm"])
                tool_note = "config capsule"
            else:
                caps = await self.state.tool_capsules(self.config["gripper"]) if self.config.get("gripper") else []
                if not caps:
                    raise SkillError("no tool shape: the gripper serves no geometries; set tool {length_mm, radius_mm}")
                scene.tool_capsules = caps
                tool_note = f"gripper geometries ({len(caps)} capsules)"
            scene.skip_links = tuple(self.config.get("skip_links", ("base_link", "shoulder_link")))
            p = await asyncio.to_thread(plan, chain, q0, skill, params, goal, scene, owner, self.limits(), via)
        except goal_mod.GoalError as e:
            return {"ok": False, "failed": [{"check": "goal", "segment": None, "t_s": 0, "detail": str(e)}], "error": str(e)}
        except SkillError as e:
            return {"ok": False, "error": str(e)}
        except Exception as e:  # ordinary errors come back as results; CancelledError isn't one
            return {"ok": False, "error": f"{type(e).__name__}: {e}"}
        out = {**p.summary(), "goal": found, "tool": tool_note,
               "unchecked_links": [link.name for link in chain.links if link.unchecked]}
        if not move or not p.ok:
            return out
        out["plan_ms"] = round((time.perf_counter() - t_start) * 1000, 2)
        try:  # planning takes seconds: the plan's first move is wrong if the arm has moved meanwhile
            off = np.degrees(np.abs(await self.state.joints() - q0))
        except Exception as e:
            return {**out, "ok": False, "error": f"{type(e).__name__}: {e}"}
        if not off.max() <= 1.0:  # a NaN reading refuses too
            k = int(off.argmax())
            return {**out, "ok": False, "error": f"the arm moved while planning: {chain.joints[k].name} is "
                                                 f"{off[k]:.1f} deg from where the plan starts; run again"}
        try:
            pb = self.config.get("playback", {})
            played = await play(p, self.arm, self.gripper, float(pb.get("waypoint_ms", 20)),
                                grab_settle_s=float(pb.get("grab_settle_s", 0.0)))
        except asyncio.CancelledError:
            await self._safe_stop()
            raise
        except PlaybackError as e:  # any failure mid-run stops the arm; the gripper stays as it is
            await self._safe_stop()
            return {**out, "ok": False, "error": str(e), "segments": e.segments}
        return {**out, **played}

    async def _safe_stop(self) -> None:
        try:
            await self.arm.stop()
        except Exception as e:
            LOGGER.warning("arm stop failed: %s", e)


class DmpSkills(Generic, EasyResource):
    MODEL: ClassVar[Model] = Model(ModelFamily("viam-labs", "motion-skills"), "dmp")

    @classmethod
    def new(cls, config: ComponentConfig, dependencies: Mapping[ResourceName, ResourceBase]):
        self = super().new(config, dependencies)  # only cls(name); the module never calls reconfigure itself
        self.reconfigure(config, dependencies)
        return self

    async def close(self) -> None:
        runner = getattr(self, "runner", None)
        if runner is not None and runner.running:
            runner.cancel()
            try:
                await runner.arm.stop()
            except Exception as e:  # close must not raise, or reconfigure loses the resource
                LOGGER.warning("close: arm stop failed: %s", e)

    @classmethod
    def validate_config(cls, config: ComponentConfig) -> tuple[Sequence[str], Sequence[str]]:
        a = struct_to_dict(config.attributes)
        if not a.get("arm"):
            raise ValueError("arm is required")
        for key in ("skills", "tool", "playback"):
            if not isinstance(a.get(key, {}), dict):
                raise ValueError(f"{key} must be an object")
        if not isinstance(a.get("recorder", ""), str):
            raise ValueError("recorder must be a string")
        for key in ("vision", "obstacles"):
            v = a.get(key, [])
            if not isinstance(v, list) or not all(isinstance(x, str) for x in v):
                raise ValueError(f"{key} must be a list of strings")
        if "tool" in a and not {"length_mm", "radius_mm"} <= set(a["tool"]):
            raise ValueError("tool needs length_mm and radius_mm")
        nums = [("tool." + k, v) for k, v in a.get("tool", {}).items() if k in ("length_mm", "radius_mm")]
        nums += [("playback." + k, v) for k, v in a.get("playback", {}).items() if k in ("waypoint_ms", "max_joint_deg_s", "grab_settle_s")]
        nums += [("min_clearance_mm", a["min_clearance_mm"])] if "min_clearance_mm" in a else []
        for key, v in nums:
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                raise ValueError(f"{key} must be a number")
            if key == "playback.grab_settle_s" and not 0 <= v < math.inf:  # NaN fails both
                raise ValueError(f"{key} must be finite and not negative")
        skills = {name: load(skill_path(ref, name)) for name, ref in a.get("skills", {}).items()}  # fails the config on a bad file
        if any(s.needs_gripper for s in skills.values()) and not a.get("gripper"):
            raise ValueError("a configured skill has gripper segments: gripper is required")
        deps = [a["arm"]] + ([a["gripper"]] if a.get("gripper") else []) + list(a.get("vision", []))
        return deps, []

    def reconfigure(self, config: ComponentConfig, dependencies: Mapping[ResourceName, ResourceBase]) -> None:
        a = struct_to_dict(config.attributes)
        old = getattr(self, "runner", None)
        if old is not None:
            old.cancel()  # a reconfigure mid-run stops the run rather than orphaning it
        deps = {r.name: res for r, res in dependencies.items()}
        arm = deps[a["arm"]]
        gripper = deps.get(a.get("gripper", ""))
        data = os.environ.get("VIAM_MODULE_DATA")
        creds = [os.environ.get(k) for k in ("VIAM_API_KEY", "VIAM_API_KEY_ID", "VIAM_MACHINE_PART_ID", "VIAM_PRIMARY_ORG_ID")]
        self.runner = Runner(a.get("skills", {}), MachineState(arm, a["arm"]), arm, gripper, a,
                             skills_dir=Path(data) / "skills" if data else None,
                             reader=SequenceReader(*creds) if all(creds) else None)

    async def do_command(self, command: Mapping[str, Any], *, timeout: float | None = None, **kwargs) -> Mapping[str, Any]:
        return await self.runner.do(command)
