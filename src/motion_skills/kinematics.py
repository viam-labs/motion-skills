"""Forward and inverse kinematics for an SVA kinematics file, in Viam's units and conventions.

Everything here is millimetres and Viam orientation vectors, so a pose computed here compares
directly with the arm's GetEndPosition. Joint values are radians internally; the arm API takes
degrees, so convert at the edge.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


# --- rotations -------------------------------------------------------------------------------


def rot_z(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def rot_y(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def axis_angle(axis: np.ndarray, a: float) -> np.ndarray:
    """Rodrigues: rotation of `a` radians about unit `axis`."""
    x, y, z = axis / np.linalg.norm(axis)
    k = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])
    return np.eye(3) + np.sin(a) * k + (1.0 - np.cos(a)) * (k @ k)


def ov_to_matrix(ox: float, oy: float, oz: float, theta_deg: float) -> np.ndarray:
    """Viam orientation vector (degrees) to a rotation matrix.

    Same as RDK's OrientationVector.ToQuat: R = Rz(lon) Ry(lat) Rz(theta), where (ox, oy, oz) is
    the frame's z axis, lat = acos(oz) and lon = atan2(oy, ox) (0 when z is vertical).
    """
    n = np.linalg.norm([ox, oy, oz])
    ox, oy, oz = ox / n, oy / n, oz / n
    lat = np.arccos(np.clip(oz, -1.0, 1.0))
    lon = np.arctan2(oy, ox) if 1.0 - abs(oz) > 1e-4 else 0.0
    return rot_z(lon) @ rot_y(lat) @ rot_z(np.radians(theta_deg))


def _lower_keys(v):
    """RDK matches every JSON key without regard to case. Values, such as ids and types, keep theirs."""
    if isinstance(v, dict):
        return {k.lower(): _lower_keys(x) for k, x in v.items()}
    return [_lower_keys(x) for x in v] if isinstance(v, list) else v


def _number(d: dict, key: str) -> float:
    v = d.get(key)
    if v is None:  # missing or null is zero to RDK
        return 0.0
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
        raise ValueError(f"{key} is {v!r}, not a finite number")
    return float(v)


def _xyz(d: dict | None) -> np.ndarray:
    return np.array([_number(d or {}, k) for k in "xyz"])


def orientation_matrix(o: dict | None) -> np.ndarray:
    """A kinematics file's orientation (`{"type": ..., "value": {...}}`, or none) as a rotation matrix, as RDK reads it."""
    if not o or not o.get("type"):
        return np.eye(3)
    kind, v = o["type"], o.get("value") or {}
    if kind == "euler_angles":  # radians
        yaw, pitch, roll = (_number(v, k) for k in ("yaw", "pitch", "roll"))
        return rot_z(yaw) @ rot_y(pitch) @ axis_angle(np.array([1.0, 0.0, 0.0]), roll)
    if kind == "quaternion":  # any length: only the direction of (w, x, y, z) is used
        axis = _xyz(v)
        n = np.linalg.norm(axis)
        return axis_angle(axis, 2.0 * np.arctan2(n, _number(v, "w"))) if n else np.eye(3)
    if kind not in ("ov_degrees", "ov_radians", "axis_angles"):
        raise ValueError(f"unknown orientation type {kind}")
    axis, th = _xyz(v), _number(v, "th")
    if not axis.any():
        raise ValueError(f"{kind} orientation has a zero axis")
    if kind == "axis_angles":  # radians
        return axis_angle(axis, th)
    return ov_to_matrix(*axis, th if kind == "ov_degrees" else np.degrees(th))


def matrix_to_ov(r: np.ndarray) -> tuple[float, float, float, float]:
    """Rotation matrix to a Viam orientation vector (ox, oy, oz, theta in degrees)."""
    ox, oy, oz = r[:, 2]
    lat = np.arccos(np.clip(oz, -1.0, 1.0))
    lon = np.arctan2(oy, ox) if 1.0 - abs(oz) > 1e-4 else 0.0
    m = rot_y(lat).T @ rot_z(lon).T @ r
    theta = np.degrees(np.arctan2(m[1, 0], m[0, 0]))
    return float(ox), float(oy), float(oz), float(theta)


def rotation_error(r_target: np.ndarray, r: np.ndarray) -> np.ndarray:
    """Rotation vector (radians, world frame) that takes r to r_target."""
    d = r_target @ r.T
    cos = np.clip((np.trace(d) - 1.0) / 2.0, -1.0, 1.0)
    angle = np.arccos(cos)
    if angle < 1e-9:
        return np.zeros(3)
    if np.pi - angle < 1e-6:
        # 180 degrees: axis from the symmetric part
        w, v = np.linalg.eigh((d + d.T) / 2.0)
        return v[:, np.argmax(w)] * angle
    vec = np.array([d[2, 1] - d[1, 2], d[0, 2] - d[2, 0], d[1, 0] - d[0, 1]])
    return vec / (2.0 * np.sin(angle)) * angle


def angle_between_deg(r1: np.ndarray, r2: np.ndarray) -> float:
    return float(np.degrees(np.linalg.norm(rotation_error(r1, r2))))


# --- kinematic chain -------------------------------------------------------------------------


@dataclass
class Capsule:
    """A link's collision capsule in the link frame: two end points (mm) and a radius (mm)."""

    a: np.ndarray
    b: np.ndarray
    r: float


@dataclass
class LinkBox:
    """A link's collision box, in the same frame as Capsule: centre (mm), rotation and half sizes (mm)."""

    c: np.ndarray
    r: np.ndarray
    h: np.ndarray


@dataclass
class Link:
    name: str
    translation: np.ndarray  # mm, in the frame before the link, which its shapes sit in
    rotation: np.ndarray
    group: int = 0  # joints before the link; links with no joint between them share one
    capsules: list[Capsule] = field(default_factory=list)
    boxes: list[LinkBox] = field(default_factory=list)
    unchecked: bool = False  # it has a shape that can't be used


@dataclass
class Joint:
    name: str
    axis: np.ndarray
    lo: float  # radians
    hi: float


class Chain:
    """A serial chain from an SVA kinematics file: links and revolute joints, each the only child of the
    one before, ending in a link. ValueError for a file that can't be fully read."""

    def __init__(self, spec: dict):
        spec = _lower_keys(spec)
        kind = spec.get("kinematic_param_type")
        if kind not in (None, "", "SVA"):
            raise ValueError(f"unsupported kinematic_param_type {kind}, only SVA is supported")
        links, joints = spec.get("links") or [], spec.get("joints") or []
        items = [(x, False) for x in links] + [(x, True) for x in joints]
        for x, _ in items:
            if not (isinstance(x.get("id"), str) and x["id"]):
                raise ValueError(f"a link or joint has no id: {x}")
            if not isinstance(x.get("parent"), (str, type(None))):
                raise ValueError(f"{x['id']}: parent is not a name")
        ids = {x["id"] for x, _ in items}
        if len(ids) != len(items) or "world" in ids:
            raise ValueError("link and joint ids must be unique and not 'world'")
        children: dict = {}  # no parent is world to RDK
        for item, is_joint in items:
            children.setdefault(item.get("parent") or "world", []).append((item, is_joint))
        self.links: list[Link] = []
        self.joints: list[Joint] = []
        cur, seen, is_joint = "world", set(), True
        while cur in children:
            if len(children[cur]) > 1:
                raise ValueError(f"{cur} has more than one child, only serial arms are supported")
            item, is_joint = children[cur][0]
            cur = item["id"]
            seen.add(cur)
            try:
                if is_joint:
                    self.joints.append(self._joint(item))
                else:
                    self.links.append(self._link(item, len(self.joints)))
            except (AttributeError, TypeError, ValueError) as e:  # the first two: a value of the wrong shape
                raise ValueError(f"{'joint' if is_joint else 'link'} {cur}: {e}") from e
        if unreached := ids - seen:
            raise ValueError(f"{', '.join(sorted(unreached))}: not connected to world")
        if is_joint:
            raise ValueError(f"the chain ends in a joint ({cur}), not a link")
        if (out := spec.get("output_frames")) and out != [cur]:  # RDK reports the pose of the frame named here
            raise ValueError(f"output_frames is {out}, only the last link ({cur}) is supported")
        self.dof = len(self.joints)

    @classmethod
    def from_file(cls, path: Path) -> "Chain":
        return cls(json.loads(Path(path).read_text()))

    @staticmethod
    def _joint(item: dict) -> Joint:
        kind = item.get("type", "revolute")
        if kind != "revolute":
            raise ValueError(f"type is {kind}, only revolute joints are supported")
        if item.get("mimic") is not None:
            raise ValueError("mimic joints aren't supported")
        axis = _xyz(item.get("axis"))
        if not axis.any():
            raise ValueError("zero axis")
        return Joint(item["id"], axis, np.radians(_number(item, "min")), np.radians(_number(item, "max")))

    @staticmethod
    def _link(item: dict, group: int = 0) -> Link:
        link = Link(item["id"], _xyz(item.get("translation")), orientation_matrix(item.get("orientation")), group)
        for g in [item.get("geometry"), *(item.get("geometries") or [])]:
            if g is None:
                continue
            x, y, z, r, l = (_number(g, k) for k in "xyzrl")
            # RDK writes every size field, so the type decides, and the fields only when there is none
            kind = g.get("type") or ("box" if x or y or z else "capsule" if l else "sphere")
            center, rot = _xyz(g.get("translation")), orientation_matrix(g.get("orientation"))
            if kind == "cylinder":  # flat ends: use the box around it
                kind, x, y, z = "box", 2 * r, 2 * r, l
            if kind == "box" and min(x, y, z) > 0:
                link.boxes.append(LinkBox(center, rot, np.array([x, y, z]) / 2.0))
            elif kind in ("capsule", "sphere") and r > 0:
                axis = rot[:, 2] * (max(l / 2.0 - r, 0.0) if kind == "capsule" else 0.0)
                link.capsules.append(Capsule(center - axis, center + axis, r))
            else:
                link.unchecked = True
        return link

    def frames(self, q: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
        """World pose (R, p) of each link frame, base first; the last is the end effector."""
        r, p, j = np.eye(3), np.zeros(3), 0
        out = []
        for link in self.links:
            while j < link.group:
                r = r @ axis_angle(self.joints[j].axis, q[j])
                j += 1
            p = p + r @ link.translation
            r = r @ link.rotation
            out.append((r.copy(), p.copy()))
        return out

    def fk(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return self.frames(q)[-1]

    def in_limits(self, q: np.ndarray) -> bool:
        return all(j.lo <= qi <= j.hi for j, qi in zip(self.joints, q))

    def jacobian(self, q: np.ndarray, eps: float = 1e-6) -> np.ndarray:
        """6 x dof: rows are position (mm/rad) then rotation (rad/rad), world frame."""
        r0, p0 = self.fk(q)
        jac = np.zeros((6, self.dof))
        for i in range(self.dof):
            dq = q.copy()
            dq[i] += eps
            r1, p1 = self.fk(dq)
            jac[:3, i] = (p1 - p0) / eps
            jac[3:, i] = rotation_error(r1, r0) / eps
        return jac

    def ik(
        self,
        r_target: np.ndarray,
        p_target: np.ndarray,
        seed: np.ndarray,
        tol_mm: float = 0.01,
        tol_rad: float = 1e-5,
        iters: int = 200,
        damping: float = 1e-2,
    ) -> tuple[np.ndarray, bool]:
        """Damped least squares from `seed`. Seeding with the previous waypoint keeps the arm in
        the same configuration (no elbow or wrist flips) along a path."""
        q = seed.astype(float).copy()
        w = np.array([1.0, 1.0, 1.0, 300.0, 300.0, 300.0])  # weigh 1 rad like 300 mm
        for _ in range(iters):
            r, p = self.fk(q)
            ep = p_target - p
            er = rotation_error(r_target, r)
            if np.linalg.norm(ep) < tol_mm and np.linalg.norm(er) < tol_rad:
                return q, True
            jac = self.jacobian(q) * w[:, None]
            e = np.concatenate([ep, er]) * w
            jjt = jac @ jac.T + (damping**2) * np.eye(6)
            step = jac.T @ np.linalg.solve(jjt, e)
            n = np.linalg.norm(step)
            if n > 0.2:
                step *= 0.2 / n
            q = q + step
        return q, False

    def ik_all(self, r_target: np.ndarray, p_target: np.ndarray, q0: np.ndarray, seeds: int = 24) -> list[np.ndarray]:
        """Every distinct in-limit solution found from q0 and random seeds around it, smallest
        largest-joint move from q0 first. Each joint takes the whole turn nearest q0. q0 must be within limits.
        An empty list means none was found, not that none exists."""
        lo, hi = np.array([j.lo for j in self.joints]), np.array([j.hi for j in self.joints])
        draws = q0 + np.random.default_rng(0).normal(0.0, 1.0, (seeds, self.dof))
        out: list[np.ndarray] = []
        for seed in [q0, *np.clip(draws, lo, hi)]:
            q, ok = self.ik(r_target, p_target, seed)
            # turns from q0, held to the range that stays in limits (empty: the joint has no value in them)
            k_lo, k_hi = np.ceil((lo - q) / (2 * np.pi)), np.floor((hi - q) / (2 * np.pi))
            if not ok or np.any(k_lo > k_hi):
                continue
            q = q + 2 * np.pi * np.clip(np.round((q0 - q) / (2 * np.pi)), k_lo, k_hi)
            if all(np.abs(q - other).max() >= 0.01 for other in out):
                out.append(q)
        return sorted(out, key=lambda q: np.abs(q - q0).max())


# --- collision -------------------------------------------------------------------------------

PLACEHOLDER_MM = 1.0  # a capsule or sphere this thin marks a frame; self_clearance doesn't count it


@dataclass
class Box:
    """An oriented box: `lo`..`hi` (mm) in its own frame, which sits at rotation `r`, origin `p`."""

    name: str
    lo: np.ndarray
    hi: np.ndarray
    r: np.ndarray = field(default_factory=lambda: np.eye(3))
    p: np.ndarray = field(default_factory=lambda: np.zeros(3))


def _segment_box_distances(a: np.ndarray, b: np.ndarray, boxes: list[Box], samples: int = 24) -> np.ndarray:
    """Approximate distance (0 when inside) from each segment a[i]b[i] to each box: shape (boxes, segments)."""
    t = np.linspace(0.0, 1.0, samples)[None, :, None]
    pts = (a[:, None] + t * (b - a)[:, None]).reshape(-1, 3)  # (segments * samples, 3)
    r, p = np.stack([bx.r for bx in boxes]), np.stack([bx.p for bx in boxes])
    lo, hi = np.stack([bx.lo for bx in boxes])[:, None], np.stack([bx.hi for bx in boxes])[:, None]
    x = np.einsum("sj,mjk->msk", pts, r) - np.einsum("mj,mjk->mk", p, r)[:, None]  # box.r.T @ (pt - box.p)
    d = np.maximum(np.maximum(lo - x, 0.0), x - hi)
    return np.linalg.norm(d, axis=2).reshape(len(boxes), len(a), samples).min(axis=2)


def segment_distance(p1: np.ndarray, q1: np.ndarray, p2: np.ndarray, q2: np.ndarray) -> float:
    """Closest distance between segments p1q1 and p2q2 (Ericson, Real-Time Collision Detection 5.1.9)."""
    d1, d2, r = q1 - p1, q2 - p2, p1 - p2
    a, e, f = d1 @ d1, d2 @ d2, d2 @ r
    if a <= 1e-12 and e <= 1e-12:
        return float(np.linalg.norm(r))
    if a <= 1e-12:
        s, t = 0.0, float(np.clip(f / e, 0.0, 1.0))
    else:
        c = d1 @ r
        if e <= 1e-12:
            t, s = 0.0, float(np.clip(-c / a, 0.0, 1.0))
        else:
            b = d1 @ d2
            denom = a * e - b * b
            s = float(np.clip((b * f - c * e) / denom, 0.0, 1.0)) if denom > 1e-12 else 0.0
            t = (b * s + f) / e
            if t < 0.0:
                t, s = 0.0, float(np.clip(-c / a, 0.0, 1.0))
            elif t > 1.0:
                t, s = 1.0, float(np.clip((b - c) / a, 0.0, 1.0))
    return float(np.linalg.norm((p1 + d1 * s) - (p2 + d2 * t)))


def _segment_distances(p1: np.ndarray, q1: np.ndarray, p2: np.ndarray, q2: np.ndarray) -> np.ndarray:
    """segment_distance over broadcast arrays of segments (last axis 3), branch for branch."""
    d1, d2, r = q1 - p1, q2 - p2, p1 - p2
    a, e, f, c, b = (d1 * d1).sum(-1), (d2 * d2).sum(-1), (d2 * r).sum(-1), (d1 * r).sum(-1), (d1 * d2).sum(-1)
    da, de = a <= 1e-12, e <= 1e-12
    with np.errstate(all="ignore"):
        denom = a * e - b * b
        s = np.where(denom > 1e-12, np.clip((b * f - c * e) / denom, 0.0, 1.0), 0.0)
        t = (b * s + f) / e
        s_lo, s_hi = np.clip(-c / a, 0.0, 1.0), np.clip((b - c) / a, 0.0, 1.0)
        lo, hi = t < 0.0, t > 1.0
        s = np.where(lo, s_lo, np.where(hi, s_hi, s))
        t = np.where(lo, 0.0, np.where(hi, 1.0, t))
        s = np.where(de, s_lo, s)  # second segment a point: t = 0
        t = np.where(de, 0.0, t)
        s = np.where(da, 0.0, s)  # first segment a point: s = 0
        t = np.where(da, np.where(de, 0.0, np.clip(f / e, 0.0, 1.0)), t)
    return np.linalg.norm((p1 + d1 * s[..., None]) - (p2 + d2 * t[..., None]), axis=-1)


def box_gaps(
    ca: np.ndarray, ra: np.ndarray, ha: np.ndarray, cb: np.ndarray, rb: np.ndarray, hb: np.ndarray
) -> np.ndarray:
    """Gap (mm) between boxes a[i] and b[i], given as centres (N,3), rotations (N,3,3) and half sizes (N,3),
    which may be 0; negative means they overlap. It is the widest separation along a few axes. Any axis
    gives a lower bound on the distance, so the result is never more than the true distance. It can read
    a few mm low when the boxes are nearly parallel."""
    fa, fb = ra.transpose(0, 2, 1), rb.transpose(0, 2, 1)  # face normals as rows
    # Projecting back and forth closes in on the two nearest points. It is done in the boxes' own frames, on
    # column vectors: there the nearest point of a box is a clamp, and b's frame to a's is m @ u_b + t.
    m = fa @ rb
    mt, t = m.transpose(0, 2, 1), fa @ (cb - ca)[..., None]
    s = -(mt @ t)  # a's centre in b's frame
    ea, eb = ha[..., None], hb[..., None]
    u = s
    for _ in range(20):
        u_b = np.minimum(np.maximum(u, -eb), eb)
        v_a = np.minimum(np.maximum(m @ u_b + t, -ea), ea)
        u = mt @ v_a + s
    x, y = ca + (ra @ v_a)[..., 0], cb + (rb @ u_b)[..., 0]
    edges = np.cross(fa[:, :, None], fb[:, None, :]).reshape(-1, 9, 3)
    axes = np.concatenate([fa, fb, edges, (y - x)[:, None]], axis=1)
    n = np.linalg.norm(axes, axis=2)
    ok = n > 1e-6  # shorter ones have no reliable direction
    axes = axes / np.where(ok, n, 1.0)[..., None]
    reach = lambda r, h: (np.abs(axes @ r) * h[:, None]).sum(axis=2)
    gap = np.abs(np.einsum("nki,ni->nk", axes, cb - ca)) - reach(ra, ha) - reach(rb, hb)
    return np.where(ok, gap, -np.inf).max(axis=1)


def segments_as_boxes(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Segments a[i]b[i], (N,3) each, as boxes (c, r, h) of no width for box_gaps, z along the segment."""
    d = b - a
    length = np.linalg.norm(d, axis=1, keepdims=True)
    z = np.where(length > 1e-12, d / np.where(length > 1e-12, length, 1.0), [0.0, 0.0, 1.0])
    x = np.cross(z, np.where(np.abs(z[:, :1]) < 0.9, [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]))
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    h = np.zeros_like(d, dtype=float)
    h[:, 2] = length[:, 0] / 2.0
    return (a + b) / 2.0, np.stack([x, np.cross(z, x), z], axis=2), h


@dataclass
class CapsuleObstacle:
    """A capsule obstacle: segment a-b (mm, in the arm's base frame) and radius (mm)."""

    name: str
    a: np.ndarray
    b: np.ndarray
    r: float


@dataclass
class Scene:
    """What the arm must not touch, plus the gripper as a capsule hanging off the flange."""

    boxes: list[Box]
    capsules: list[CapsuleObstacle] = field(default_factory=list)
    gripper_length_mm: float = 175.0
    gripper_radius_mm: float = 50.0
    skip_links: tuple[str, ...] = ("base_link",)  # the base sits on the floor by design
    # the tool's capsules (a, b, radius mm) in the flange frame; when set they replace the single gripper capsule
    tool_capsules: list[tuple[np.ndarray, np.ndarray, float]] = field(default_factory=list)

    def _arm_shapes(
        self, chain: Chain, q: np.ndarray, skip_links: tuple[str, ...]
    ) -> tuple[list[tuple[str, np.ndarray, np.ndarray, float]], list[tuple[str, np.ndarray, np.ndarray, np.ndarray]]]:
        """In the base frame: (body, a, b, radius) for every link capsule, then the tool's, and
        (body, centre, rotation, half sizes) for every link box."""
        caps, boxes = [], []
        frames = chain.frames(q)
        for (r, p), link in zip(frames, chain.links):
            if link.name in skip_links:
                continue
            r0 = r @ link.rotation.T  # the shapes sit in the frame before the link's own offset
            p0 = p - r0 @ link.translation
            caps += [(link.name, p0 + r0 @ c.a, p0 + r0 @ c.b, c.r) for c in link.capsules]
            boxes += [(link.name, p0 + r0 @ bx.c, r0 @ bx.r, bx.h) for bx in link.boxes]
        r_ee, p_ee = frames[-1]
        if self.tool_capsules:
            caps += [("tool", p_ee + r_ee @ a, p_ee + r_ee @ b, rad) for a, b, rad in self.tool_capsules]
        else:
            caps.append(("tool", p_ee, p_ee + r_ee[:, 2] * self.gripper_length_mm, self.gripper_radius_mm))
        return caps, boxes

    def self_clearance(self, chain: Chain, q: np.ndarray) -> tuple[float, str]:
        """Smallest surface gap (mm) between non-neighbouring bodies of the arm, and which two.
        Bodies are the links with boxes, or capsules of radius over PLACEHOLDER_MM, `skip_links` included,
        then the whole tool, whatever its radius. Links with no joint between them are one body, and neighbours
        are a joint apart; the tool's neighbour is the last link that is a body or is unchecked. ValueError if no two can be compared."""
        n_tool = len(self.tool_capsules) or 1  # the tool's come last
        caps, boxes = self._arm_shapes(chain, q, ())
        caps = [c for c in caps[:-n_tool] if c[3] > PLACEHOLDER_MM] + caps[-n_tool:]
        names, a, b, rad = zip(*caps)
        group = {link.name: link.group for link in chain.links}
        solid = lambda link: link.boxes or any(c.r > PLACEHOLDER_MM for c in link.capsules)
        # an unchecked link is no body, but it still holds the tool: without it the exempt neighbour moves up the arm
        tool = 1 + max((link.group for link in chain.links if link.unchecked or solid(link)), default=-1)
        body = [group[name] for name in names[:-n_tool]] + [tool] * n_tool + [group[bx[0]] for bx in boxes]
        names += tuple(bx[0] for bx in boxes)  # bodies from len(a) on are boxes
        body = np.array(body)
        i, j = np.nonzero(body[None, :] - body[:, None] > 1)  # each pair once, earlier in the arm first
        if not len(i):
            raise ValueError("self-collision can't be checked: no two bodies to compare")
        a, b, rad = np.array(a), np.array(b), np.array(rad)
        gap = np.empty(len(i))
        boxed = (i >= len(a)) | (j >= len(a))
        ci, cj = i[~boxed], j[~boxed]
        gap[~boxed] = _segment_distances(a[ci], b[ci], a[cj], b[cj]) - rad[ci] - rad[cj]
        if boxed.any():  # a capsule is its segment, a box of no width, less its radius
            c, r, h = (np.concatenate(pair) for pair in zip(segments_as_boxes(a, b), list(zip(*boxes))[1:]))
            rad = np.concatenate([rad, np.zeros(len(boxes))])
            bi, bj = i[boxed], j[boxed]
            gap[boxed] = box_gaps(c[bi], r[bi], h[bi], c[bj], r[bj], h[bj]) - rad[bi] - rad[bj]
        k = int(gap.argmin())
        return float(gap[k]), f"{names[i[k]]} and {names[j[k]]}"

    def clearances(
        self, chain: Chain, q: np.ndarray, skip: tuple[str, ...] = (), tool_only: tuple[str, ...] = ()
    ) -> dict[str, float]:
        """Smallest surface clearance (mm) from each obstacle not in `skip`, over every link capsule and box and
        the gripper. Obstacle names are `component/geometry`; `skip` holds names or component names, as does
        `tool_only`: obstacles the tool is left out for, so only the links are measured."""
        caps, link_boxes = self._arm_shapes(chain, q, self.skip_links)
        caps = [c[1:] for c in caps]
        n_tool = len(self.tool_capsules) or 1  # the tool's come last

        def listed(name: str, names: tuple[str, ...]) -> bool:
            return name in names or name.split("/")[0] in names

        a, b = np.array([c[0] for c in caps]), np.array([c[1] for c in caps])
        rad = np.array([c[2] for c in caps])
        boxes = [bx for bx in self.boxes if not listed(bx.name, skip)]
        obs = [cp for cp in self.capsules if not listed(cp.name, skip)]
        rows = []  # (obstacles, capsules), boxes first
        if boxes:
            rows.append(_segment_box_distances(a, b, boxes) - rad)
        if obs:
            pa, pb = np.array([cp.a for cp in obs], float), np.array([cp.b for cp in obs], float)
            pr = np.array([cp.r for cp in obs])
            rows.append(_segment_distances(a[None], b[None], pa[:, None], pb[:, None]) - rad - pr[:, None])
        if not rows:
            return {}
        d = np.vstack(rows)
        if link_boxes:
            # every obstacle as (centre, rotation, half sizes, radius), in the rows' order
            shapes = [(bx.p + bx.r @ (bx.lo + bx.hi) / 2.0, bx.r, (bx.hi - bx.lo) / 2.0, 0.0) for bx in boxes]
            if obs:
                shapes += zip(*segments_as_boxes(pa, pb), pr)
            c_ob, r_ob, h_ob, rad_ob = map(np.array, zip(*shapes))
            cl, rl, hl = map(np.array, list(zip(*link_boxes))[1:])
            n = len(link_boxes)
            i, j = np.repeat(np.arange(len(shapes)), n), np.tile(np.arange(n), len(shapes))
            gap = box_gaps(cl[j], rl[j], hl[j], c_ob[i], r_ob[i], h_ob[i]).reshape(len(shapes), n)
            d = np.hstack([gap - rad_ob[:, None], d])  # the tool's columns stay last
        names = [ob.name for ob in (*boxes, *obs)]
        for row, name in zip(d, names):
            if listed(name, tool_only):
                row[-n_tool:] = np.inf
        return dict(zip(names, d.min(axis=1).tolist()))
