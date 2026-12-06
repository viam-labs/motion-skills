"""Skill files (format 1): load, validate, resolve params. See the spec's "Skill file" section."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

FORMAT = 1
KINDS = ("dmp", "replay", "gripper")
AXES = ("x", "y", "z")


class SkillError(ValueError):
    pass


@dataclass
class Param:
    min: float
    max: float
    demo: float


@dataclass
class Segment:
    name: str
    kind: str
    frame: str = "goal"
    action: str | None = None  # gripper: grab | open
    fit: dict | None = None  # dmp
    poses: list[list[float]] | None = None  # replay: pose rows
    scale: dict[str, str] = field(default_factory=dict)  # axis -> param
    keep_speed: bool = False
    contact: dict | None = None  # None: not a contact segment

    @property
    def is_arm(self) -> bool:
        return self.kind != "gripper"

    @property
    def press_mm(self) -> float:
        return float((self.contact or {}).get("press_mm", 0.0))


@dataclass
class Skill:
    name: str
    goal: dict
    params: dict[str, Param]
    segments: list[Segment]
    demo: dict

    @property
    def needs_gripper(self) -> bool:
        return any(s.kind == "gripper" for s in self.segments)


def load(path: str | Path) -> Skill:
    try:
        return from_dict(json.loads(Path(path).read_text()))
    except (SkillError, OSError, ValueError) as e:  # ValueError covers JSON decode errors
        raise SkillError(f"{path}: {e}") from None


def from_dict(d: dict) -> Skill:
    if d.get("format") != FORMAT:
        raise SkillError(f"format must be {FORMAT}, got {d.get('format')!r}")
    params = {k: _param(k, v) for k, v in d.get("params", {}).items()}
    segs = [_segment(s) for s in d.get("segments", [])]
    if not any(s.is_arm for s in segs):
        raise SkillError("a skill needs at least one arm segment")
    for i, s in enumerate(segs):
        _check(s, params)
        if s.kind == "dmp" and s.frame == "world":
            if s.fit["type"] != "cartesian":
                raise SkillError(f"{s.name}: a world-frame dmp must be cartesian")
            nxt = segs[i + 1] if i + 1 < len(segs) else None
            if nxt is None or not nxt.is_arm or nxt.frame != "goal":
                raise SkillError(f"{s.name}: a world-frame dmp must be followed by a goal-frame arm segment")
    arm = [s for s in segs if s.is_arm]
    for a, b in zip(arm, arm[1:]):
        if a.press_mm and b.press_mm and a.press_mm != b.press_mm:
            raise SkillError(f"{a.name}, {b.name}: consecutive pressed segments need the same press_mm")
    if "name" not in d:
        raise SkillError("a skill needs a name")
    return Skill(d["name"], d.get("goal", {}), params, segs, d.get("demo", {}))


def _param(k: str, v: dict) -> Param:
    try:
        p = Param(float(v["min"]), float(v["max"]), float(v["demo"]))
    except KeyError as e:
        raise SkillError(f"param {k}: missing {e.args[0]}") from None
    if not p.min <= p.demo <= p.max or p.demo == 0:
        raise SkillError(f"param {k}: need min <= demo <= max and demo != 0")
    return p


def _segment(s: dict) -> Segment:
    if "name" not in s:
        raise SkillError("a segment needs a name")
    if s.get("kind") not in KINDS:
        raise SkillError(f"{s.get('name')}: kind must be one of {KINDS}, got {s.get('kind')!r}")
    return Segment(
        name=s["name"], kind=s["kind"], frame=s.get("frame", "goal"), action=s.get("action"),
        fit=s.get("fit"), poses=s.get("poses"), scale=s.get("scale", {}),
        keep_speed=bool(s.get("keep_speed", False)), contact=s.get("contact"),
    )


def _check(s: Segment, params: dict[str, Param]) -> None:
    if s.frame not in ("goal", "world"):
        raise SkillError(f"{s.name}: frame must be goal or world")
    if s.kind == "gripper":
        if s.action not in ("grab", "open"):
            raise SkillError(f"{s.name}: gripper action must be grab or open")
        return
    if s.kind == "replay":
        if s.frame != "goal":
            raise SkillError(f"{s.name}: a replay segment must be in the goal frame")
        if not s.poses or any(len(p) != 7 for p in s.poses):
            raise SkillError(f"{s.name}: a replay needs poses, rows of 7")
    if s.kind == "dmp":
        if not s.fit:
            raise SkillError(f"{s.name}: a dmp segment needs a fit")
        if s.fit.get("type") not in ("position", "cartesian"):
            raise SkillError(f"{s.name}: fit type must be position or cartesian")
    if s.scale:
        if s.kind != "dmp" or s.fit["type"] != "position":
            raise SkillError(f"{s.name}: scale needs a position-type dmp segment")
        for axis, p in s.scale.items():
            if axis not in AXES:
                raise SkillError(f"{s.name}: scale axis must be x, y or z")
            if p not in params:
                raise SkillError(f"{s.name}: scale names param {p!r}, which the skill doesn't declare")


def resolve_params(skill: Skill, given: dict) -> dict[str, float]:
    unknown = set(given) - set(skill.params)
    if unknown:
        raise SkillError(f"unknown params {sorted(unknown)}; {skill.name} takes {sorted(skill.params)}")
    out = {}
    for k, p in skill.params.items():
        v = float(given.get(k, p.demo))
        if not p.min <= v <= p.max:
            raise SkillError(f"{k} = {v} is outside {p.min}-{p.max}")
        out[k] = v
    return out


def describe(skill: Skill) -> dict:
    """The skill as `{"skills": {}}` lists it."""
    return {
        "goal": skill.goal,
        "params": {k: asdict(p) for k, p in skill.params.items()},
        "segments": [s.name for s in skill.segments],
    }
