import numpy as np
import pytest
from viam.proto.common import Capsule, Geometry, Mesh, Pose, RectangularPrism, Sphere, Vector3

from motion_skills.kinematics import ov_to_matrix, segment_distance
from motion_skills.skill import SkillError
from motion_skills.tool import capsules_from_geometries


def within(cap, pts, tol=1e-6):
    a, b, r = cap
    return all(segment_distance(a, b, p, p) <= r + tol for p in pts)


def test_box_capsule_encloses_every_corner_and_follows_the_pose():
    pose = Pose(x=10, y=20, z=30, o_x=1, o_y=0, o_z=0, theta=30)
    g = Geometry(center=pose, box=RectangularPrism(dims_mm=Vector3(x=20, y=100, z=40)))
    [cap] = capsules_from_geometries([g])
    rot, t = ov_to_matrix(1, 0, 0, 30), np.array([10.0, 20, 30])
    half = np.array([10.0, 50, 20])
    corners = [rot @ (half * [sx, sy, sz]) + t for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]
    assert within(cap, corners)
    assert np.isclose(cap[2], np.hypot(10, 20))
    assert np.isclose(np.linalg.norm(cap[1] - cap[0]), 100.0)  # longest axis is local y
    assert np.isclose(abs(rot[:, 1] @ (cap[1] - cap[0])), 100.0)


def test_capsule_keeps_its_segment_and_sphere_is_a_point():
    caps = capsules_from_geometries([
        Geometry(center=Pose(x=5, o_z=1), capsule=Capsule(radius_mm=10, length_mm=100)),
        Geometry(center=Pose(z=7, o_z=1), sphere=Sphere(radius_mm=4)),
    ])
    (a, b, r), (sa, sb, sr) = caps
    assert np.allclose(a, [5, 0, -40]) and np.allclose(b, [5, 0, 40]) and r == 10
    assert np.allclose(sa, [0, 0, 7]) and np.allclose(sb, sa) and sr == 4


def ply(verts, binary=False):
    head = f"ply\nformat {'binary_little_endian' if binary else 'ascii'} 1.0\nelement vertex {len(verts)}\n" \
           "property float x\nproperty float y\nproperty float z\nelement face 0\nend_header\n"
    return head.encode() + b"".join(b"\0" * 12 for _ in verts) if binary else \
        (head + "".join(f"{x} {y} {z} 1 2 3\n" for x, y, z in verts)).encode()


def test_mesh_capsule_encloses_its_vertices_in_the_geometry_frame():
    verts = [(0.0, 0.0, 0.0), (0.01, 0.0, 0.0), (0.0, 0.02, 0.0), (0.0, 0.0, 0.1), (0.01, 0.02, 0.1)]  # metres
    g = Geometry(center=Pose(x=100, o_z=1), mesh=Mesh(content_type="ply", mesh=ply(verts)))
    [cap] = capsules_from_geometries([g])
    assert within(cap, [np.array(v) * 1000 + [100, 0, 0] for v in verts])
    assert np.allclose((cap[0] + cap[1]) / 2, [105, 10, 50])  # bounds centre


def test_binary_ply_rejected():
    g = Geometry(center=Pose(o_z=1), mesh=Mesh(content_type="ply", mesh=ply([(0, 0, 0)], binary=True)))
    with pytest.raises(SkillError, match="binary"):
        capsules_from_geometries([g])
