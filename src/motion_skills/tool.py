"""The tool's collision shape: each geometry a gripper serves becomes one enclosing capsule."""

from __future__ import annotations

import numpy as np

from .kinematics import ov_to_matrix
from .skill import SkillError


def _ply_vertices_mm(data: bytes) -> np.ndarray:
    head, sep, body = data.partition(b"end_header")
    lines = head.decode("ascii", "replace").splitlines()
    if not sep or not lines or lines[0].strip() != "ply":
        raise SkillError("mesh isn't a PLY file")
    if not any(ln.split()[:2] == ["format", "ascii"] for ln in lines):
        raise SkillError("only ASCII PLY meshes are supported (binary PLY)")
    n = next((int(ln.split()[2]) for ln in lines if ln.startswith("element vertex")), None)
    if n is None:
        raise SkillError("PLY mesh has no 'element vertex' header")
    rows = body.decode("ascii").splitlines()[1:n + 1]  # [0] is the rest of the end_header line
    return np.array([[float(v) for v in r.split()[:3]] for r in rows]).reshape(-1, 3) * 1000.0  # metres


def _bounds_capsule(lo: np.ndarray, hi: np.ndarray):
    """Enclosing capsule of the box lo..hi (local frame): along its longest axis, radius half the
    diagonal of the other two."""
    dims = hi - lo
    k = int(np.argmax(dims))
    others = np.delete(dims, k)
    axis = np.zeros(3)
    axis[k] = dims[k] / 2.0
    centre = (lo + hi) / 2.0
    return centre - axis, centre + axis, float(np.hypot(*others) / 2.0)


def _mesh_capsule(v: np.ndarray):
    """Tight capsule of the vertices: the longest-bounds axis through the bounds' centre, radius the
    farthest vertex from that line, the segment trimmed so the end caps just reach the vertices."""
    lo, hi = v.min(axis=0), v.max(axis=0)
    k, c = int(np.argmax(hi - lo)), (lo + hi) / 2.0
    t = v[:, k]
    rho = np.linalg.norm(np.delete(v - c, k, axis=1), axis=1)
    r = float(rho.max())
    s = np.sqrt(np.maximum(r * r - rho * rho, 0.0))
    a_t, b_t = (t + s).min(), (t - s).max()
    if a_t > b_t:
        a_t = b_t = (a_t + b_t) / 2.0
    a, b = c.copy(), c.copy()
    a[k], b[k] = a_t, b_t
    return a, b, r


def capsules_from_geometries(geometries) -> list[tuple[np.ndarray, np.ndarray, float]]:
    """viam Geometries to capsules (a, b, radius), mm, in the geometries' own frame."""
    geometries = list(geometries)
    if any(g.label.endswith(":open") for g in geometries):  # the sim serves moving parts open and closed: keep open
        geometries = [g for g in geometries if not g.label.endswith(":closed")]
    out = []
    for g in geometries:
        c = g.center
        o = (c.o_x, c.o_y, c.o_z) if (c.o_x or c.o_y or c.o_z) else (0.0, 0.0, 1.0)  # an unset pose is the identity
        rot, t = ov_to_matrix(*o, c.theta), np.array([c.x, c.y, c.z])
        which = g.WhichOneof("geometry_type")
        if which == "box":
            half = np.array([g.box.dims_mm.x, g.box.dims_mm.y, g.box.dims_mm.z]) / 2.0
            a, b, r = _bounds_capsule(-half, half)
        elif which == "capsule":
            h = max(g.capsule.length_mm / 2.0 - g.capsule.radius_mm, 0.0)
            a, b, r = np.array([0, 0, -h]), np.array([0, 0, h]), g.capsule.radius_mm
        elif which == "sphere":
            a = b = np.zeros(3)
            r = g.sphere.radius_mm
        elif which == "mesh":
            a, b, r = _mesh_capsule(_ply_vertices_mm(g.mesh.mesh))
        else:
            raise SkillError(f"{which} tool geometries aren't supported")
        out.append((rot @ a + t, rot @ b + t, float(r)))
    return out
