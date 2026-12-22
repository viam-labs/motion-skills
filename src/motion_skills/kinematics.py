"""Forward and inverse kinematics for an SVA kinematics file, in Viam's units and conventions.

Everything here is millimetres and Viam orientation vectors, so a pose computed here compares
directly with the arm's GetEndPosition. Joint values are radians internally; the arm API takes
degrees, so convert at the edge.
"""

from __future__ import annotations

import json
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
class Link:
    name: str
    translation: np.ndarray  # mm, in the parent joint's frame
    rotation: np.ndarray
    capsule: Capsule | None


@dataclass
class Joint:
    name: str
    axis: np.ndarray
    lo: float  # radians
    hi: float


class Chain:
    """A serial chain from an SVA kinematics file: link, joint, link, joint, ..., link."""

    def __init__(self, spec: dict):
        links = {link["id"]: link for link in spec["links"]}
        joints = {joint["id"]: joint for joint in spec["joints"]}
        # Walk from the link whose parent is world.
        order: list[dict] = []
        cur = next(link for link in spec["links"] if link["parent"] == "world")
        order.append(cur)
        while True:
            j = next((jt for jt in joints.values() if jt["parent"] == cur["id"]), None)
            if j is None:
                break
            order.append(j)
            cur = next(link for link in links.values() if link["parent"] == j["id"])
            order.append(cur)
        self.links: list[Link] = [self._link(item) for item in order[0::2]]
        self.joints: list[Joint] = [
            Joint(
                j["id"],
                np.array([j["axis"]["x"], j["axis"]["y"], j["axis"]["z"]], dtype=float),
                np.radians(j["min"]),
                np.radians(j["max"]),
            )
            for j in order[1::2]
        ]
        self.dof = len(self.joints)

    @classmethod
    def from_file(cls, path: Path) -> "Chain":
        return cls(json.loads(Path(path).read_text()))

    @staticmethod
    def _link(item: dict) -> Link:
        t = item["translation"]
        trans = np.array([t["x"], t["y"], t["z"]], dtype=float)
        rot = np.eye(3)
        o = item.get("orientation")
        if o:
            v = o["value"]
            rot = ov_to_matrix(v["x"], v["y"], v["z"], v.get("th", 0))
        cap = None
        g = item.get("geometry")
        if g and "r" in g:
            gt = g.get("translation", {})
            center = np.array([gt.get("x", 0), gt.get("y", 0), gt.get("z", 0)], dtype=float)
            gr = np.eye(3)
            if "orientation" in g:
                v = g["orientation"]["value"]
                gr = ov_to_matrix(v["x"], v["y"], v["z"], v.get("th", 0))
            half = max(g.get("l", 2 * g["r"]) / 2.0 - g["r"], 0.0)
            axis = gr[:, 2] * half
            cap = Capsule(center - axis, center + axis, float(g["r"]))
        return Link(item["id"], trans, rot, cap)

    def frames(self, q: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
        """World pose (R, p) of each link frame, base first; the last is the end effector."""
        r, p = np.eye(3), np.zeros(3)
        out = []
        for i, link in enumerate(self.links):
            p = p + r @ link.translation
            r = r @ link.rotation
            out.append((r.copy(), p.copy()))
            if i < self.dof:
                r = r @ axis_angle(self.joints[i].axis, q[i])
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

    def _arm_capsules(
        self, chain: Chain, q: np.ndarray, skip_links: tuple[str, ...]
    ) -> list[tuple[str, np.ndarray, np.ndarray, float]]:
        """(body, a, b, radius) in the base frame for every link capsule, then the tool's."""
        frames = chain.frames(q)
        caps: list[tuple[str, np.ndarray, np.ndarray, float]] = []
        starts = [(np.eye(3), np.zeros(3))]
        for i, (r, p) in enumerate(frames[:-1]):
            starts.append((r @ axis_angle(chain.joints[i].axis, q[i]), p))
        for (r, p), link in zip(starts, chain.links):
            if link.capsule is None or link.name in skip_links:
                continue
            c = link.capsule
            caps.append((link.name, p + r @ c.a, p + r @ c.b, c.r))
        r_ee, p_ee = frames[-1]
        if self.tool_capsules:
            caps += [("tool", p_ee + r_ee @ a, p_ee + r_ee @ b, rad) for a, b, rad in self.tool_capsules]
        else:
            caps.append(("tool", p_ee, p_ee + r_ee[:, 2] * self.gripper_length_mm, self.gripper_radius_mm))
        return caps

    def self_clearance(self, chain: Chain, q: np.ndarray) -> tuple[float, str]:
        """Smallest surface gap (mm) between non-neighbouring bodies of the arm, and which two.
        Bodies are the links with capsules, `skip_links` included, then the whole tool. Neighbours are next to
        each other in the chain; the tool's is the last link with a capsule. ValueError if no two can be compared."""
        names, a, b, rad = zip(*self._arm_capsules(chain, q, ()))
        order = {link.name: k for k, link in enumerate(chain.links)}
        tool = 1 + max((k for k, link in enumerate(chain.links) if link.capsule), default=-1)
        n_tool = len(self.tool_capsules) or 1  # the tool's come last
        body = np.array([order[name] for name in names[:-n_tool]] + [tool] * n_tool)
        i, j = np.nonzero(body[None, :] - body[:, None] > 1)  # each pair once, neighbours never
        if not len(i):
            raise ValueError("self-collision can't be checked: no two bodies to compare")
        a, b, rad = np.array(a), np.array(b), np.array(rad)
        gap = _segment_distances(a[i], b[i], a[j], b[j]) - rad[i] - rad[j]
        k = int(gap.argmin())
        return float(gap[k]), f"{names[i[k]]} and {names[j[k]]}"

    def clearances(
        self, chain: Chain, q: np.ndarray, skip: tuple[str, ...] = (), tool_only: tuple[str, ...] = ()
    ) -> dict[str, float]:
        """Smallest surface clearance (mm) from each obstacle not in `skip`, over every link and
        the gripper. Obstacle names are `component/geometry`; `skip` holds names or component names, as does
        `tool_only`: obstacles the tool is left out for, so only the links are measured."""
        caps = [c[1:] for c in self._arm_capsules(chain, q, self.skip_links)]
        n_tool = len(self.tool_capsules) or 1  # the tool's come last

        def listed(name: str, names: tuple[str, ...]) -> bool:
            return name in names or name.split("/")[0] in names

        def closest(d: np.ndarray, obstacles: list) -> None:  # d: (obstacles, capsules)
            for row, ob in zip(d, obstacles):
                if listed(ob.name, tool_only):
                    row[-n_tool:] = np.inf
            out.update(zip((ob.name for ob in obstacles), d.min(axis=1).tolist()))

        a, b = np.array([c[0] for c in caps]), np.array([c[1] for c in caps])
        rad = np.array([c[2] for c in caps])
        out = {}
        boxes = [bx for bx in self.boxes if not listed(bx.name, skip)]
        if boxes:
            closest(_segment_box_distances(a, b, boxes) - rad, boxes)
        obs = [cp for cp in self.capsules if not listed(cp.name, skip)]
        if obs:
            pa, pb = np.array([cp.a for cp in obs], float), np.array([cp.b for cp in obs], float)
            d = _segment_distances(a[None], b[None], pa[:, None], pb[:, None]) - rad - np.array([cp.r for cp in obs])[:, None]
            closest(d, obs)
        return out
