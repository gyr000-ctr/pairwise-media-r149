"""Spec-level tests for meshflip orientation / non-manifold marking.

These tests exercise the measurable constraints from the task statement:
adjacency propagation, per-edge coherence after orientation, seed
independence, no mutation of already-consistent meshes, non-manifold
edge marking, distinguishable error types, and the 10k-face budget.
Only pytest + the standard library are used.
"""

import math
import random
import time

import pytest

import meshflip
from meshflip import (
    MeshFlip,
    MeshFlipError,
    InvalidFaceIndexError,
    InvalidSeedError,
)

# ---------------------------------------------------------------- fixtures

SQUARE_V = [
    (0.0, 0.0, 0.0),
    (1.0, 0.0, 0.0),
    (1.0, 1.0, 0.0),
    (0.0, 1.0, 0.0),
]
# Deliberately inconsistent: face 0 normal +z, face 1 normal -z.
SQUARE_T = [(0, 1, 2), (0, 3, 2)]

# Same square, already coherently oriented towards +z.
SQUARE_OK_T = [(0, 1, 2), (0, 2, 3)]


def grid_mesh(nx, ny):
    """Triangulated nx*ny quad grid in the z=0 plane, all normals +z."""
    verts = []
    for j in range(ny + 1):
        for i in range(nx + 1):
            verts.append((float(i), float(j), 0.0))

    def vid(i, j):
        return j * (nx + 1) + i

    tris = []
    for j in range(ny):
        for i in range(nx):
            a = vid(i, j)
            b = vid(i + 1, j)
            c = vid(i + 1, j + 1)
            d = vid(i, j + 1)
            tris.append((a, b, c))
            tris.append((a, c, d))
    return verts, tris


CUBE_V = [
    (-1.0, -1.0, -1.0),  # 0
    (1.0, -1.0, -1.0),   # 1
    (1.0, 1.0, -1.0),    # 2
    (-1.0, 1.0, -1.0),   # 3
    (-1.0, -1.0, 1.0),   # 4
    (1.0, -1.0, 1.0),    # 5
    (1.0, 1.0, 1.0),     # 6
    (-1.0, 1.0, 1.0),    # 7
]
# Outward-oriented cube (12 triangles), verified by construction.
CUBE_T = [
    (4, 5, 6), (4, 6, 7),   # +Z
    (0, 3, 2), (0, 2, 1),   # -Z
    (1, 2, 6), (1, 6, 5),   # +X
    (0, 4, 7), (0, 7, 3),   # -X
    (3, 7, 6), (3, 6, 2),   # +Y
    (0, 1, 5), (0, 5, 4),   # -Y
]


# ------------------------------------------------------------- local checkers

def manifold_edge_directions(faces):
    """Return {edge_key: [(face, dir), ...]} for every cyclic edge."""
    dirs = {}
    for f, face in enumerate(faces):
        a, b, c = face[0], face[1], face[2]
        for u, v in ((a, b), (b, c), (c, a)):
            if u == v:
                continue
            key = (u, v) if u < v else (v, u)
            direction = 1 if u < v else -1
            dirs.setdefault(key, []).append((f, direction))
    return dirs


def assert_edge_coherent(faces):
    """Every exactly-two-face edge must be traversed oppositely."""
    for key, inc in manifold_edge_directions(faces).items():
        distinct = {f for f, _ in inc}
        if len(inc) == 2 and len(distinct) == 2:
            assert inc[0][1] != inc[1][1], f"edge {key} not coherent: {inc}"


def face_normal(verts, face):
    a, b, c = face[0], face[1], face[2]
    p0, p1, p2 = verts[a], verts[b], verts[c]
    e1 = (p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2])
    e2 = (p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2])
    nx = e1[1] * e2[2] - e1[2] * e2[1]
    ny = e1[2] * e2[0] - e1[0] * e2[2]
    nz = e1[0] * e2[1] - e1[1] * e2[0]
    length = math.sqrt(nx * nx + ny * ny + nz * nz)
    return (nx / length, ny / length, nz / length) if length > 1e-15 else (0.0, 0.0, 0.0)


def assert_normals_coherent(verts, faces, min_dot=0.99):
    """Adjacent *coplanar* faces must have agreeing normals."""
    dirs = manifold_edge_directions(faces)
    normals = [face_normal(verts, f) for f in faces]
    for key, inc in dirs.items():
        distinct = {f for f, _ in inc}
        if len(inc) != 2 or len(distinct) != 2:
            continue
        f0, f1 = inc[0][0], inc[1][0]
        n0, n1 = normals[f0], normals[f1]
        dot = n0[0] * n1[0] + n0[1] * n1[1] + n0[2] * n1[2]
        assert dot >= min_dot, f"edge {key} normals disagree dot={dot:.4f}"


def assert_geometric_edge_coherent(verts, faces):
    """Coordinate-level winding coherence valid at any dihedral angle.

    For a canonical edge (u, v) with geometric vector e = P_v - P_u and
    an incident face whose third vertex is w, the scalar triple product
        T = dot(normal(face winding), cross(e, P_w - P_u))
    has a sign that records whether the face traverses u->v (+) or v->u
    (-).  Coherent orientation requires the two incident faces to have
    opposite signs.  This is the geometric counterpart of the topological
    opposite-traversal rule and works for perpendicular cube edges too.
    """
    dirs = manifold_edge_directions(faces)
    for key, inc in dirs.items():
        distinct = {f for f, _ in inc}
        if len(inc) != 2 or len(distinct) != 2:
            continue
        u, v = key
        pu, pv = verts[u], verts[v]
        e = (pv[0] - pu[0], pv[1] - pu[1], pv[2] - pu[2])
        signs = []
        for f, _d in inc:
            face = faces[f]
            edge_vertices = {u, v}
            third = next(face[k] for k in range(3) if face[k] not in edge_vertices)
            pw = verts[third]
            r = (pw[0] - pu[0], pw[1] - pu[1], pw[2] - pu[2])
            cross_er = (
                e[1] * r[2] - e[2] * r[1],
                e[2] * r[0] - e[0] * r[2],
                e[0] * r[1] - e[1] * r[0],
            )
            n = face_normal(verts, face)
            t = n[0] * cross_er[0] + n[1] * cross_er[1] + n[2] * cross_er[2]
            assert abs(t) > 1e-12, f"edge {key} face {f} is degenerate"
            signs.append(1 if t > 0 else -1)
        assert signs[0] != signs[1], f"edge {key} geometrically incoherent: {signs}"


def assert_cube_uniform_side(verts, faces):
    """A repaired cube must be uniformly outward or uniformly inward."""
    signs = []
    for face in faces:
        n = face_normal(verts, face)
        cx = sum(verts[k][0] for k in face) / 3.0
        cy = sum(verts[k][1] for k in face) / 3.0
        cz = sum(verts[k][2] for k in face) / 3.0
        radial = n[0] * cx + n[1] * cy + n[2] * cz
        assert abs(radial) > 1e-9
        signs.append(1 if radial > 0 else -1)
    assert len(set(signs)) == 1, f"cube faces mixed outward/inward: {signs}"


def scramble(tris, flipped_set):
    return [tuple(reversed(t)) if f in flipped_set else tuple(t)
            for f, t in enumerate(tris)]


# -------------------------------------------------------------------- tests

def test_public_fixture_repair():
    m = MeshFlip(SQUARE_V, SQUARE_T)
    assert m.components() == 1
    assert m.nonmanifold() == []
    assert m.consistent() is False

    result = m.orient(0)
    assert result == [(0, 1, 2), (0, 2, 3)]
    assert m.flipped() == [1]
    assert m.consistent() is True
    assert_edge_coherent(result)
    assert_normals_coherent(SQUARE_V, result)


@pytest.mark.parametrize("seed", [0, 1])
def test_seed_independent_on_fixture(seed):
    m = MeshFlip(SQUARE_V, SQUARE_T)
    result = m.orient(seed)
    assert result == [(0, 1, 2), (0, 2, 3)]
    assert m.flipped() == [1]
    assert m.consistent() is True


def test_seed_independent_across_instances_and_same_instance():
    seeds = [0, 1]
    outputs = [MeshFlip(SQUARE_V, SQUARE_T).orient(s) for s in seeds]
    assert outputs[0] == outputs[1]

    flips = []
    for s in seeds:
        m = MeshFlip(SQUARE_V, SQUARE_T)
        m.orient(s)
        flips.append(m.flipped())
    assert flips[0] == flips[1] == [1]

    same = MeshFlip(SQUARE_V, SQUARE_T)
    first = same.orient(0)
    first_flips = same.flipped()
    second = same.orient(1)
    second_flips = same.flipped()
    assert first == second
    assert first_flips == second_flips == [1]


@pytest.mark.parametrize("seed", [0, 1])
def test_already_consistent_mesh_is_not_changed(seed):
    original = [tuple(t) for t in SQUARE_OK_T]
    m = MeshFlip(SQUARE_V, SQUARE_OK_T)
    result = m.orient(seed)
    assert result == original
    assert m.flipped() == []
    assert m.consistent() is True
    # caller data untouched
    assert SQUARE_OK_T == [(0, 1, 2), (0, 2, 3)]


def test_globally_reversed_consistent_mesh_is_not_changed():
    reversed_ok = [(0, 2, 1), (0, 3, 2)]  # all normals -z, still coherent
    m = MeshFlip(SQUARE_V, reversed_ok)
    assert m.consistent() is True
    assert m.orient(0) == reversed_ok
    assert m.flipped() == []


def test_list_faces_preserve_sequence_type_and_equality():
    tris = [[0, 1, 2], [0, 2, 3]]
    m = MeshFlip(SQUARE_V, tris)
    result = m.orient(0)
    assert result == tris
    assert all(isinstance(f, list) for f in result)


def test_inputs_are_not_mutated():
    verts = [tuple(p) for p in SQUARE_V]
    tris = [tuple(t) for t in SQUARE_T]
    MeshFlip(verts, tris).orient(0)
    assert verts == SQUARE_V
    assert tris == SQUARE_T


def test_nonmanifold_edge_three_faces_marked_exactly():
    verts = [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0),
             (0.0, 0.0, 1.0), (1.0, 1.0, 0.0)]
    tris = [(0, 1, 2), (0, 1, 3), (0, 1, 4)]  # edge (0,1) has 3 faces
    m = MeshFlip(verts, tris)
    assert m.nonmanifold() == [(0, 1)]
    # No propagation constraint crosses the non-manifold edge; each fan
    # triangle is its own propagation component.
    assert m.components() == 3
    result = m.orient(0)
    assert m.consistent() is True
    assert_edge_coherent(result)


def test_clean_grid_has_no_nonmanifold_edges_and_is_stable():
    verts, tris = grid_mesh(12, 12)
    m = MeshFlip(verts, tris)
    assert m.nonmanifold() == []
    assert m.components() == 1
    assert m.consistent() is True
    assert m.orient(0) == tris
    assert m.flipped() == []


def test_disjoint_components_count_and_seed_freedom():
    v1, t1 = grid_mesh(3, 3)
    offset = len(v1)
    v2 = [(x + 10.0, y + 10.0, z) for x, y, z in v1]
    t2 = [(a + offset, b + offset, c + offset) for a, b, c in t1]
    verts = v1 + v2
    tris = t1 + t2
    rng = random.Random(7)
    bad = scramble(tris, {f for f in range(len(tris)) if rng.random() < 0.4})

    m = MeshFlip(verts, bad)
    assert m.components() == 2

    seeds = [0, len(t1) - 1, len(t1), len(tris) - 1, 5, len(t1) + 5]
    results = [MeshFlip(verts, bad).orient(s) for s in seeds]
    assert all(r == results[0] for r in results)
    flip_lists = []
    for s in seeds:
        mm = MeshFlip(verts, bad)
        mm.orient(s)
        flip_lists.append(mm.flipped())
    assert all(f == flip_lists[0] for f in flip_lists)
    assert_edge_coherent(results[0])
    assert_normals_coherent(verts, results[0])


def test_cube_already_outward_unchanged():
    m = MeshFlip(CUBE_V, CUBE_T)
    assert m.consistent() is True
    assert m.nonmanifold() == []
    assert m.components() == 1
    assert m.orient(0) == CUBE_T
    assert m.flipped() == []
    assert_edge_coherent(CUBE_T)
    assert_geometric_edge_coherent(CUBE_V, CUBE_T)
    assert_cube_uniform_side(CUBE_V, CUBE_T)


@pytest.mark.parametrize("trial", range(25))
def test_random_scrambled_grids_always_repair(trial):
    rng = random.Random(1000 + trial)
    nx = rng.choice([1, 2, 3, 5, 8])
    ny = rng.choice([1, 2, 3, 5, 8])
    verts, tris = grid_mesh(nx, ny)
    n = len(tris)
    flipped = set(rng.sample(range(n), rng.randint(0, n)))
    bad = scramble(tris, flipped)

    seeds = [0, n - 1, rng.randrange(n)]
    results = []
    for seed in seeds:
        m = MeshFlip(verts, bad)
        results.append(m.orient(seed))
        assert m.consistent() is True
    assert all(r == results[0] for r in results)
    assert_edge_coherent(results[0])
    assert_geometric_edge_coherent(verts, results[0])
    assert_normals_coherent(verts, results[0])


@pytest.mark.parametrize("trial", range(8))
def test_random_scrambled_cube_repairs(trial):
    rng = random.Random(2000 + trial)
    n = len(CUBE_T)
    flipped = set(rng.sample(range(n), rng.randint(1, n)))
    bad = scramble(CUBE_T, flipped)
    results = [MeshFlip(CUBE_V, bad).orient(s) for s in (0, n - 1, 3)]
    assert all(r == results[0] for r in results)
    assert_edge_coherent(results[0])
    assert_geometric_edge_coherent(CUBE_V, results[0])
    assert_cube_uniform_side(CUBE_V, results[0])


def test_deterministic_repeated_calls():
    first = (MeshFlip(SQUARE_V, SQUARE_T).orient(0),
              MeshFlip(SQUARE_V, SQUARE_T).flipped())
    second = (MeshFlip(SQUARE_V, SQUARE_T).orient(0),
               MeshFlip(SQUARE_V, SQUARE_T).flipped())
    assert first == second


def test_distinct_error_types_for_bad_index_and_bad_seed():
    # Both are ValueErrors (so generic ValueError handling still works),
    # but they are distinct classes so callers can tell them apart.
    assert issubclass(InvalidFaceIndexError, ValueError)
    assert issubclass(InvalidSeedError, ValueError)
    assert issubclass(InvalidFaceIndexError, MeshFlipError)
    assert issubclass(InvalidSeedError, MeshFlipError)
    assert InvalidFaceIndexError is not InvalidSeedError
    assert InvalidFaceIndexError.kind == "invalid_face_index"
    assert InvalidSeedError.kind == "invalid_seed"

    with pytest.raises(InvalidFaceIndexError):
        MeshFlip(SQUARE_V, [(0, 1, 9)])
    with pytest.raises(InvalidFaceIndexError):
        MeshFlip(SQUARE_V, [(0, 1, -1)])
    with pytest.raises(InvalidFaceIndexError):
        MeshFlip(SQUARE_V, [(0, 1, 2.5)])
    with pytest.raises(InvalidFaceIndexError):
        MeshFlip([], SQUARE_T)
    with pytest.raises(InvalidFaceIndexError):
        MeshFlip(SQUARE_V, [(0, 1)])

    m = MeshFlip(SQUARE_V, SQUARE_T)
    with pytest.raises(InvalidSeedError):
        m.orient(99)
    with pytest.raises(InvalidSeedError):
        m.orient(-1)
    with pytest.raises(InvalidSeedError):
        m.orient("0")

    # The two failure modes are distinguishable by type even when caught as
    # ValueError.
    try:
        MeshFlip(SQUARE_V, [(0, 1, 9)])
    except ValueError as exc:
        assert type(exc) is InvalidFaceIndexError
    try:
        MeshFlip(SQUARE_V, SQUARE_T).orient(99)
    except ValueError as exc:
        assert type(exc) is InvalidSeedError


def test_orient_without_seed_defaults_to_zero():
    result = MeshFlip(SQUARE_V, SQUARE_T).orient()
    assert result == [(0, 1, 2), (0, 2, 3)]


def test_empty_mesh_behavior():
    m = MeshFlip([], [])
    assert m.components() == 0
    assert m.nonmanifold() == []
    assert m.flipped() == []
    assert m.consistent() is True
    with pytest.raises(InvalidSeedError):
        m.orient(0)


def test_ten_thousand_faces_within_budget():
    verts, tris = grid_mesh(100, 50)  # 100 * 50 * 2 = 10000 triangles
    assert len(tris) == 10000
    bad = scramble(tris, {f for f in range(0, len(tris), 2)})

    start = time.perf_counter()
    m = MeshFlip(verts, bad)
    result = m.orient(0)
    elapsed = time.perf_counter() - start

    assert elapsed < 0.6, f"10k-face orientation took {elapsed * 1000:.1f} ms"
    assert m.consistent() is True
    assert_edge_coherent(result)


def test_module_exports():
    assert meshflip.MeshFlip is MeshFlip
    assert callable(MeshFlip)
