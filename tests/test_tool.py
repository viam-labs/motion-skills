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


def test_mesh_capsule_radius_is_the_true_max_distance_from_the_axis():
    # long along z; vertices sit on the +-x and +-y mid-edges, so the bounds' half-diagonal (14.1) overshoots
    verts = [(0.01, 0, -0.1), (-0.01, 0, -0.1), (0, 0.01, 0.1), (0, -0.01, 0.1)]
    pts = [np.array(v) * 1000 for v in verts]
    [cap] = capsules_from_geometries([Geometry(center=Pose(o_z=1), mesh=Mesh(content_type="ply", mesh=ply(verts)))])
    assert np.isclose(cap[2], 10.0) and within(cap, pts)


def test_mesh_capsule_segment_is_trimmed_to_the_vertices():
    verts = [(0, 0, -0.1), (0, 0, 0.1), (0.01, 0, 0), (-0.01, 0, 0), (0, 0.01, 0), (0, -0.01, 0)]
    pts = [np.array(v) * 1000 for v in verts]
    [(a, b, r)] = capsules_from_geometries([Geometry(center=Pose(o_z=1), mesh=Mesh(content_type="ply", mesh=ply(verts)))])
    assert np.isclose(r, 10.0) and within((a, b, r), pts)
    assert np.allclose(sorted([a[2], b[2]]), [-90, 90])  # the caps reach the on-axis tips, not a radius past them


def test_ply_without_vertex_element_and_crlf_headers():
    g = Geometry(center=Pose(o_z=1), mesh=Mesh(content_type="ply", mesh=b"ply\nformat ascii 1.0\nend_header\n"))
    with pytest.raises(SkillError, match="element vertex"):
        capsules_from_geometries([g])
    crlf = ply([(0.0, 0.0, 0.0), (0.0, 0.0, 0.1)]).replace(b"\n", b"\r\n")
    [(a, b, r)] = capsules_from_geometries([Geometry(center=Pose(o_z=1), mesh=Mesh(content_type="ply", mesh=crlf))])
    assert np.isclose(abs(b[2] - a[2]), 100.0)


def test_closed_duplicates_dropped_only_when_open_ones_exist():
    def sph(label, z):
        return Geometry(center=Pose(z=z, o_z=1), sphere=Sphere(radius_mm=1), label=label)

    caps = capsules_from_geometries([sph("base", 1), sph("f:open", 2), sph("f:closed", 3)])
    assert [c[0][2] for c in caps] == [1, 2]
    assert len(capsules_from_geometries([sph("f:closed", 3), sph("g", 4)])) == 2


def test_real_robotiq_2f85_dump_is_enclosed_open_and_tight():
    from pathlib import Path

    from motion_skills.tool import _ply_vertices_mm

    data = (Path(__file__).parent / "fixtures" / "robotiq_2f85_geometries.bin").read_bytes()
    geos, i = [], 0
    while i < len(data):
        n = int.from_bytes(data[i:i + 4], "little")
        g = Geometry()
        g.ParseFromString(data[i + 4:i + 4 + n])
        geos.append(g)
        i += 4 + n
    caps = capsules_from_geometries(geos)
    kept = [g for g in geos if not g.label.endswith(":closed")]
    assert len(caps) == len(kept) < len(geos)
    base = next(c for g, c in zip(kept, caps) if g.label == "base:1")
    assert 42 < base[2] < 43  # was 56.2 from the bounds diagonal
    for g, c in zip(kept, caps):
        if g.mesh.mesh:
            assert within(c, list(_ply_vertices_mm(g.mesh.mesh)))
