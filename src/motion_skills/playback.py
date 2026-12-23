"""Play a Plan: consecutive arm steps as one MoveThroughJointPositions, gripper steps between."""

from __future__ import annotations

import asyncio
import time

import numpy as np
from grpclib import GRPCError, Status
from viam.proto.component.arm import JointPositions

from .dmp import DT
from .plan import Plan, Step

SETTLE_FRACTION = 0.005  # of |closed - open|, in whatever units the gripper meta uses
SETTLE_POLLS = 3
POLL_S = 0.05


def waypoints_deg(q: np.ndarray, waypoint_ms: float) -> list[list[float]]:
    """A point every waypoint_ms (from DT-spaced q; snaps to multiples of 10 ms), the last, repeats dropped."""
    stride = max(1, int(waypoint_ms / (DT * 1000) + 0.5))
    idx = list(range(stride, len(q), stride))
    if not idx or idx[-1] != len(q) - 1:
        idx.append(len(q) - 1)
    out: list[np.ndarray] = []
    for row in np.degrees(q[idx]):
        if not out or np.abs(row - out[-1]).max() > 0.05:
            out.append(row)
    last = np.degrees(q[-1])
    if np.abs(last - out[-1]).max() > 0.05:
        out.append(last)
    else:
        out[-1] = last  # a near-duplicate tail must not displace the true final waypoint
    return [row.round(4).tolist() for row in out]


def moves(steps: list[Step]) -> list[list[Step]]:
    groups: list[list[Step]] = []
    for s in steps:
        if groups and s.kind == "arm" and groups[-1][-1].kind == "arm":
            groups[-1].append(s)
        else:
            groups.append([s])
    return groups


async def settle(gripper, timeout_s: float) -> None:
    """Until is_moving is false and, when the meta has a jaw (the sim), the jaw holds still."""
    deadline = time.monotonic() + timeout_s
    last, still = None, 0
    while time.monotonic() < deadline:
        try:
            moving = await gripper.is_moving()
        except NotImplementedError:
            moving = False  # the jaw check carries the settle
        except GRPCError as e:
            if e.status != Status.UNIMPLEMENTED:
                raise
            moving = False
        meta = (await gripper.is_holding_something()).meta
        jaw = meta.get("jaw")
        if jaw is None:
            if not moving:
                return
        else:
            jaw = float(jaw)
            span = abs(float(meta.get("closed", 0.0)) - float(meta.get("open", 0.0)))
            tol = SETTLE_FRACTION * span if span > 0 else 1e-4  # in the meta's jaw units (metres on the sim)
            still = still + 1 if last is not None and abs(jaw - last) <= tol else 0
            last = jaw
            if not moving and still >= SETTLE_POLLS:
                return
        await asyncio.sleep(POLL_S)
    raise TimeoutError(f"the gripper didn't settle within {timeout_s:g} s")


class PlaybackError(RuntimeError):
    def __init__(self, segments: list[str], cause: Exception):
        super().__init__(f"{', '.join(segments)}: {type(cause).__name__}: {cause}")
        self.segments = segments


async def play(plan: Plan, arm, gripper, waypoint_ms: float, settle_timeout_s: float = 3.0,
               grab_settle_s: float = 0.0) -> dict:
    out: dict = {"moves": [], "warnings": []}
    for group in moves(plan.steps):
        try:
            await _play_group(group, arm, gripper, waypoint_ms, settle_timeout_s, out, grab_settle_s)
        except asyncio.CancelledError:
            raise
        except Exception as e:  # noqa: BLE001 - name the segment that failed
            raise PlaybackError([s.name for s in group], e) from e
    return out


async def _play_group(group, arm, gripper, waypoint_ms, settle_timeout_s, out, grab_settle_s=0.0) -> None:
    first = group[0]
    if first.kind == "gripper":
        if first.action == "grab":
            if grab_settle_s > 0:  # let the arm settle before the jaws close
                await asyncio.sleep(grab_settle_s)
            await gripper.grab()
            await settle(gripper, settle_timeout_s)
            if not (await gripper.is_holding_something()).is_holding_something:
                out["warnings"].append(f"{first.name}: not holding after grab")
        else:
            await gripper.open()
            await settle(gripper, settle_timeout_s)
        return
    q = np.vstack([s.q for s in group])
    t0 = time.monotonic()
    await arm.move_through_joint_positions([JointPositions(values=w) for w in waypoints_deg(q, waypoint_ms)])
    end = await arm.get_end_position()
    err = float(np.linalg.norm(np.array([end.x, end.y, end.z]) - group[-1].p[-1]))
    out["moves"].append({"segments": [s.name for s in group], "duration_s": round(time.monotonic() - t0, 2),
                         "end_error_mm": round(err, 1)})
