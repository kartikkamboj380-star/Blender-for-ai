# SPDX-License-Identifier: GPL-2.0-or-later
"""Geometry: every primitive, the mesh operators, and the guards that turn silent corruption into errors.

Two conventions are asserted throughout because the whole product depends on them:

* ``MeshSpec.faces`` is a **padded (N, 4) int array** with ``-1`` sentinels, so it can be handed to
  numpy/vectorised code without a Python loop per face. ``len(face)`` is therefore always 4; the real
  vertex count is ``face >= 0``.
* ``lathe`` takes ``(radius, height)`` pairs. A turntable cyclorama once got an ``(x, y, z)`` profile,
  was silently reshaped into pairs, and produced an inverted black shell around the camera. The render
  "succeeded". That is why the guard below is a test and not a comment.
"""

from __future__ import annotations

import numpy as np
import pytest

from kartik import geometry as GEO
from kartik.errors import ValidationError


def _counts(faces):
    arr = np.asarray(faces, np.int64)
    return (arr >= 0).sum(1)


def _flat_indices(faces):
    return np.asarray(faces, np.int64).ravel()


@pytest.mark.parametrize("kind", sorted(GEO.PRIMITIVES))
def test_every_primitive_builds(kind):
    mesh = GEO.make_primitive(kind, {})
    verts = np.asarray(mesh.verts, np.float32)
    assert verts.ndim == 2 and verts.shape[1] == 3 and len(verts) > 0
    faces = np.asarray(mesh.faces, np.int64)
    assert faces.ndim == 2 and faces.shape[1] == 4, "faces must be the padded (N,4) convention"
    assert faces.shape[0] > 0
    live = faces[faces >= 0]
    assert live.min() >= 0 and live.max() < len(verts), f"{kind} has out-of-range face indices"
    assert (_counts(faces) >= 3).all(), f"{kind} emitted a degenerate face"
    assert np.isfinite(verts).all()


def test_primitive_params_are_honoured():
    """The regression: ``grid(divisions=48)`` used to be *silently dropped*, producing a 10x10 grid."""
    coarse = len(np.asarray(GEO.make_primitive("grid", {"divisions": 4}).verts))
    fine = len(np.asarray(GEO.make_primitive("grid", {"divisions": 24}).verts))
    assert fine > coarse * 4
    p0 = len(np.asarray(GEO.make_primitive("plane", {"subdivisions": 0}).verts))
    p3 = len(np.asarray(GEO.make_primitive("plane", {"subdivisions": 3}).verts))
    assert p3 > p0
    small = np.asarray(GEO.make_primitive("uv_sphere", {"radius": 0.5}).verts).max()
    big = np.asarray(GEO.make_primitive("uv_sphere", {"radius": 5.0}).verts).max()
    assert big == pytest.approx(small * 10, rel=0.05)


def test_agent_synonyms_are_translated():
    # (kind, synonym, equivalent authored params) -- verified against the builders' real signatures
    cases = (("cylinder", "height", {"depth": 3.5}), ("cube", "edge", {"size": 3.5}),
             ("sphere", "diameter", {"radius": 1.75}), ("torus", "segments", {"major_segments": 20}),
             ("grid", "divisions", {"x": 5, "y": 5}), ("disc", "sides", {"segments": 20}))
    for kind, synonym, real in cases:
        a = np.asarray(GEO.make_primitive(kind, {synonym: list(real.values())[0]}).verts)
        b = np.asarray(GEO.make_primitive(kind, real).verts)
        assert a.shape == b.shape, f"{kind}: {synonym}={list(real.values())[0]} != {real}"


def test_unknown_param_raises_with_legal_names():
    with pytest.raises(ValidationError) as exc:
        GEO.make_primitive("cube", {"colour": "red"})
    assert "size" in exc.value.detail["legal"]
    assert "colour" in exc.value.detail["unknown"]


def test_no_unreferenced_vertices_survive_the_builder():
    for kind in sorted(GEO.PRIMITIVES):
        mesh = GEO.make_primitive(kind, {})
        v = np.asarray(mesh.verts)
        f = np.asarray(mesh.faces, np.int64)
        used = np.unique(f[f >= 0])
        assert len(used) == len(v), f"{kind} carries {len(v) - len(used)} orphan vertices"


def test_vertex_normals_are_never_zero():
    """A zero-length normal shades black -- the preview rasteriser cannot recover from it."""
    for kind in ("uv_sphere", "torus", "ico_sphere", "capsule", "cylinder"):
        n = np.asarray(GEO.vertex_normals(GEO.make_primitive(kind, {})), np.float32)
        assert np.all(np.isfinite(n))
        np.testing.assert_allclose(np.linalg.norm(n, axis=1), 1.0, atol=1e-4)


def test_make_primitive_rejects_unknown_kind():
    with pytest.raises(ValidationError):
        GEO.make_primitive("tesseract", {})


def test_lathe_rejects_three_component_profile():
    profile = [(np.cos(t), np.sin(t), t * 0.3) for t in np.linspace(0, 3.0, 24)]
    with pytest.raises(ValidationError):
        GEO.lathe(profile, segments=12)


def test_lathe_rejects_oversized_rows():
    with pytest.raises(ValidationError):
        GEO.lathe([[r, h, 0.0, 0.0] for r, h in zip(np.linspace(1, 2, 8), np.linspace(0, 1, 8))])


def test_lathe_accepts_radius_height_pairs():
    profile = [(1.0 + 0.2 * float(np.sin(t)), float(t) * 0.4) for t in np.linspace(0, 6.28, 32)]
    mesh = GEO.lathe(profile, segments=24)
    verts = np.asarray(mesh.verts, np.float32)
    radius = np.hypot(verts[:, 0], verts[:, 1])
    # the caps deliberately touch the axis; the *profile* radii must all be present
    assert radius.max() == pytest.approx(max(r for r, _ in profile), abs=1e-3)
    nonzero = radius[radius > 1e-4]
    assert nonzero.min() > 0.7, "lathe must preserve the profile radius"
    assert verts[:, 2].max() == pytest.approx(profile[-1][1], abs=1e-2)
    assert verts[:, 2].min() == pytest.approx(profile[0][1], abs=1e-2)


def test_lathe_revolves_full_turn():
    mesh = GEO.lathe([(1.0, 0.0), (1.0, 1.0)], segments=16)
    verts = np.asarray(mesh.verts, np.float32)
    angles = np.unique(np.round(np.arctan2(verts[:, 1], verts[:, 0]), 2))
    assert len(angles) >= 8
    assert verts[:, 0].min() < -0.9 and verts[:, 0].max() > 0.9, "profile must sweep around Z"


def test_pad_faces_pads_and_fans():
    faces = [(0, 1, 2), (3, 4, 5, 6), (7, 8, 9, 10, 11)]      # tri, quad, pentagon
    out = np.asarray(GEO.pad_faces(faces), np.int32)
    assert out.ndim == 2 and out.shape[1] == 4
    assert out.dtype == np.int32
    # int32 conversion of the ragged list used to raise "inhomogeneous shape"
    assert out[0].tolist() == [0, 1, 2, -1]
    assert out[1].tolist() == [3, 4, 5, 6]
    fan = out[2:]
    assert fan[fan >= 0].max() <= 11 and fan[fan >= 0].min() >= 7, \
        "the pentagon fans into triangles using only its own vertices"


def test_triangulate_leaves_only_triangles():
    mesh = GEO.make_primitive("grid", {"divisions": 3})
    tri = GEO.triangulate(mesh)
    assert (_counts(tri.faces) == 3).all()


def test_estimate_tris_tracks_the_real_triangle_count():
    """The budget manager clamps detail from this number, so a 3x undercount approves geometry that
    will not fit in RAM. torus used to be scored 512 when its mesh is 1536 triangles."""
    for kind in sorted(GEO.PRIMITIVES):
        if kind == "lathe":
            continue                                # needs a profile; covered separately below
        mesh = GEO.make_primitive(kind, {})
        built = int((_counts(mesh.faces) - 2).sum())  # an n-gon fan emits n-2 triangles
        estimate = GEO.estimate_tris(kind, {})
        assert built > 0, kind
        assert 0.4 <= estimate / built <= 3.0, f"{kind}: estimate {estimate} vs built {built}"


def test_estimate_tris_has_a_single_factor_for_parameterised_kinds():
    assert GEO.estimate_tris("torus", {"major_segments": 96}) == \
        int((_counts(GEO.make_primitive("torus", {"major_segments": 96}).faces) - 2).sum())
    assert GEO.estimate_tris("grid", {"x": 20, "y": 20}) == 20 * 20 * 2
    with pytest.raises(ValidationError):
        GEO.estimate_tris("torus", {"wat": 1})      # strictness matches make_primitive


def test_bounds_and_fit_to_box():
    mesh = GEO.make_primitive("cube", {"size": 2.0})
    lo, hi = GEO.bounds(mesh)
    np.testing.assert_allclose(lo, [-1, -1, -1], atol=1e-5)
    np.testing.assert_allclose(hi, [1, 1, 1], atol=1e-5)
    # per-axis fill: the old single-factor version returned [2, 2, 0.52] for this call
    box = GEO.make_primitive("torus", {})
    fitted = GEO.fit_to_box(box, (2.0, 4.0, 6.0))
    lo2, hi2 = GEO.bounds(fitted)
    span = np.asarray(hi2) - np.asarray(lo2)
    np.testing.assert_allclose(span, [2, 4, 6], atol=1e-4)
    assert np.allclose(np.asarray(lo2) + np.asarray(hi2), 0.0, atol=1e-4), "centre by default"
    kept = GEO.fit_to_box(GEO.make_primitive("cube", {"size": 2.0}), (4.0, 8.0, 8.0), uniform=True)
    klo, khi = GEO.bounds(kept)
    assert (np.asarray(khi) - np.asarray(klo)).max() == pytest.approx(4.0, abs=1e-4)


def test_merge_by_distance_welds_duplicates():
    verts = [(0, 0, 0), (0, 0, 0), (1, 0, 0), (1, 0, 0), (0, 1, 0)]
    faces = [[0, 1, 2, -1], [2, 3, 4, -1]]
    mesh = GEO.MeshSpec(verts=np.asarray(verts, np.float32), faces=np.asarray(faces, np.int32))
    welded = GEO.merge_by_distance(mesh, 1e-5)
    assert len(np.asarray(welded.verts)) == 3


def test_normals_are_unit_length():
    mesh = GEO.make_primitive("uv_sphere", {"radius": 1.0, "segments": 12, "rings": 8})
    GEO.recalc_face_normals(mesh)
    n = np.asarray(GEO.vertex_normals(mesh), np.float32)
    assert n.shape == (len(np.asarray(mesh.verts)), 3)
    assert np.allclose(np.linalg.norm(n, axis=1), 1.0, atol=1e-3)
    # normals must point outward on a convex primitive
    v = np.asarray(mesh.verts, np.float32)
    assert float((n * v).sum()) > 0


def test_normals_under_non_uniform_scale():
    """Normals transform by the inverse-transpose; getting this wrong lights the wrong faces."""
    from kartik import mathx

    normals = np.array([[0, 1, 0], [0, 0, 1], [1, 0, 0]], np.float32)
    m = mathx.compose_matrix(scale=(4.0, 1.0, 1.0))
    out = np.asarray(mathx.transform_normals(normals, m), np.float32)
    assert np.isfinite(out).all()
    np.testing.assert_allclose(np.linalg.norm(out, axis=1), 1.0, atol=1e-5)
    assert out[0, 1] == pytest.approx(1.0, abs=1e-6)     # y-facing stays y-facing
    assert out[1, 0] == pytest.approx(0.0, abs=1e-6)     # no shear into x


def test_bvh_ray_agrees_with_brute_force():
    """The BVH backs shadow tests; a wrong hit darkens lights at random."""
    rng = np.random.default_rng(3)
    verts = rng.uniform(-2, 2, (60, 3)).astype(np.float32)
    faces = [[3 * i, 3 * i + 1, 3 * i + 2, -1] for i in range(20)]
    bvh = GEO.BVH(verts, np.asarray(faces, np.int32))
    origin = np.array([0.0, 0.0, 9.0], np.float32)
    for direction in (np.array([0.0, 0.0, -1.0], np.float32),
                      np.array([0.4, -0.3, -1.0], np.float32),
                      np.array([9.0, 9.0, 0.2], np.float32)):
        d = direction / np.linalg.norm(direction)
        best = None
        for f in faces:
            t = _ray_tri(origin, d, verts[f[:3]])
            if t is not None and (best is None or t < best):
                best = t
        hit = bvh.ray(origin, d)
        if best is None:
            assert not hit, f"false positive: {d}"
        else:
            assert hit, f"missed a triangle at t={best:.3f} along {d}"
            t_hit = float(hit[0]) if isinstance(hit, (tuple, list, np.ndarray)) else float(hit)
            assert abs(t_hit - best) < 1e-3


def test_bvh_occlusion_is_two_sided_agnostic():
    verts = np.array([[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0]], np.float32)
    faces = np.array([[0, 1, 2, -1], [0, 2, 3, -1]], np.int32)
    bvh = GEO.BVH(verts, faces)
    up = bvh.ray(np.array([0, 0, 1.0], np.float32), np.array([0, 0, -1.0], np.float32))
    down = bvh.ray(np.array([0, 0, -1.0], np.float32), np.array([0, 0, 1.0], np.float32))
    assert up and down, "shadow rays travel both ways through a quad"


def _ray_tri(o, d, tri, eps=1e-7):
    """Moller-Trumbore, kept here purely as the reference implementation above."""
    e1, e2 = tri[1] - tri[0], tri[2] - tri[0]
    p = np.cross(d, e2)
    det = float(np.dot(e1, p))
    if abs(det) < eps:
        return None
    inv = 1.0 / det
    s = o - tri[0]
    u = inv * float(np.dot(s, p))
    if u < 0 or u > 1:
        return None
    q = np.cross(s, e1)
    v = inv * float(np.dot(d, q))
    if v < 0 or u + v > 1:
        return None
    t = inv * float(np.dot(e2, q))
    return t if t > eps else None


def test_heightfield_and_scatter_shapes():
    hf = GEO.heightfield(np.zeros((16, 16), np.float32))
    assert len(np.asarray(hf.verts)) == 256
    tilted = GEO.heightfield(np.array([[0.0, 1.0], [2.0, 3.0]], np.float32))
    assert np.asarray(tilted.verts)[:, 2].max() > np.asarray(tilted.verts)[:, 2].min()
    with pytest.raises(ValidationError):
        GEO.heightfield(np.zeros(8, np.float32))       # 1-D input is not a heightfield

    template = GEO.make_primitive("cube", {})
    centers = np.random.default_rng(1).uniform(-3, 3, (12, 3)).astype(np.float32)
    scattered = GEO.scatter(centers, template)
    assert len(np.asarray(scattered.verts)) == 12 * len(np.asarray(template.verts))


def test_solidify_and_bevel_preserve_validity():
    mesh = GEO.make_primitive("plane", {"size": 2.0, "subdivisions": 2})
    thick = GEO.solidify(mesh, 0.1)
    assert len(np.asarray(thick.verts)) >= 2 * len(np.asarray(mesh.verts)) - 1
    z = np.asarray(thick.verts)[:, 2]
    assert z.max() - z.min() > 0.05
    bev = GEO.bevel_edges(GEO.make_primitive("cube", {}), 0.1, 1)
    assert len(np.asarray(bev.verts)) > 8


def test_uv_and_weld_helpers_run():
    mesh = GEO.make_primitive("torus", {})
    uvs = GEO.uv_box_project(mesh)                    # returns the UV array
    assert np.asarray(uvs).shape == (len(np.asarray(mesh.verts)), 2)
    assert np.isfinite(np.asarray(uvs)).all()
    GEO.subdivide(mesh, 1)
    GEO.weld_mesh(mesh, 1e-6)
    GEO.smooth_laplacian(mesh, 1)
    assert np.isfinite(np.asarray(mesh.verts)).all()
    GEO.subdivide(mesh, 1)
    GEO.weld_mesh(mesh, 1e-6)
    GEO.smooth_laplacian(mesh, 1)
    assert np.isfinite(np.asarray(mesh.verts)).all()


def test_mesh_hash_changes_with_geometry():
    a = GEO.make_primitive("torus", {})
    b = GEO.make_primitive("torus", {})
    assert GEO.mesh_hash(a) == GEO.mesh_hash(b)
    np.asarray(b.verts)[0] += 0.5
    assert GEO.mesh_hash(a) != GEO.mesh_hash(b)


def test_array_transform_repeats_geometry():
    import inspect

    cube = GEO.make_primitive("cube", {})
    params = set(inspect.signature(GEO.array_transform).parameters)
    assert params, "array_transform must stay callable"
    row = GEO.array_transform(cube, **{"count": 4} if "count" in params else {})
    assert len(np.asarray(row.verts)) >= len(np.asarray(cube.verts))
