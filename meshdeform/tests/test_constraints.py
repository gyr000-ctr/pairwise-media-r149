"""对题面硬约束的直接验证（解析式、归一、体积、恒等、性能、错误可区分）。"""

import math
import random
import time

import pytest

import meshdeform


def _cube():
    # 单位立方体，8 顶点，12 个外法向三角面
    verts = [(x, y, z) for x in (0.0, 1.0) for y in (0.0, 1.0)
             for z in (0.0, 1.0)]
    tris = [(0, 1, 3), (0, 3, 2), (4, 6, 7), (4, 7, 5),
            (0, 4, 5), (0, 5, 1), (2, 3, 7), (2, 7, 6),
            (0, 2, 6), (0, 6, 4), (1, 5, 7), (1, 7, 3)]
    weights = [[1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, 1.0],
               [1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, 1.0]]
    return verts, tris, weights


def _volume(verts, tris):
    vol = 0.0
    for t in tris:
        a, b, c = verts[t[0]], verts[t[1]], verts[t[2]]
        vol += (a[0] * (b[1] * c[2] - b[2] * c[1])
                - a[1] * (b[0] * c[2] - b[2] * c[0])
                + a[2] * (b[0] * c[1] - b[1] * c[0]))
    return vol / 6.0


def test_analytic_formula_to_1e9():
    """形变后顶点必须等于解析式 C + s·(v + Σw·t - C)，s = (V0/Vq)^(1/3)。"""
    verts, tris, weights = _cube()
    m = meshdeform.MeshDeform(verts, tris, weights)
    poses = [[0.4, 0.0, 0.0], [0.0, 0.3, 0.0]]
    out = m.deform(poses)

    infl = [[(bi, w) for bi, w in zip(range(len(row)), row) if w]
            for row in weights]
    q = []
    for vi, v in enumerate(verts):
        d = [0.0, 0.0, 0.0]
        for bi, w in infl[vi]:
            for k in range(3):
                d[k] += w * poses[bi][k]
        q.append(tuple(v[k] + d[k] for k in range(3)))

    cx = sum(v[0] for v in verts) / len(verts)
    cy = sum(v[1] for v in verts) / len(verts)
    cz = sum(v[2] for v in verts) / len(verts)
    s = (_volume(verts, tris) / _volume(q, tris)) ** (1.0 / 3.0)
    expected = [tuple((cx, cy, cz)[k] + s * (q[i][k] - (cx, cy, cz)[k])
                      for k in range(3)) for i in range(len(q))]
    err = max(abs(a - b) for e, o in zip(expected, out)
              for a, b in zip(e, o))
    assert err <= 1e-9


def test_weights_normalized_per_vertex():
    _, _, weights = _cube()
    m = meshdeform.MeshDeform(*_cube())
    assert m.weights_sum() <= 1e-12
    for row, w in zip(weights, m.weights_sum_per_vertex()):
        assert sum(row) == 1.0
        assert abs(w - 1.0) <= 1e-12


def test_volume_near_preserved():
    m = meshdeform.MeshDeform(*_cube())
    v0 = m.volume()
    assert v0 == pytest.approx(1.0)
    m.deform([[0.4, 0.0, 0.0], [0.0, 0.3, 0.0]])
    assert m.volume_change() <= 1e-9 * abs(v0)


def test_identity_zero_displacement():
    verts, tris, weights = _cube()
    m = meshdeform.MeshDeform(verts, tris, weights)
    out = m.deform([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    err = max(abs(a - b) for u, v in zip(verts, out) for a, b in zip(u, v))
    assert err <= 1e-12
    assert m.volume_change() == 0.0


def test_performance_10k_8bones():
    n, b = 10000, 8
    rng = random.Random(11)
    verts = [(rng.uniform(-1, 1), rng.uniform(-1, 1),
              rng.uniform(-1, 1)) for _ in range(n)]
    weights = []
    for _ in range(n):
        row = [rng.random() for _ in range(b)]
        total = sum(row)
        weights.append([w / total for w in row])
    tris = [(i, (i + 1) % n, (i + 2) % n) for i in range(n)]
    m = meshdeform.MeshDeform(verts, tris, weights)
    poses = [[rng.uniform(-0.1, 0.1) for _ in range(3)] for _ in range(b)]
    t0 = time.perf_counter()
    out = m.deform(poses)
    elapsed = time.perf_counter() - t0
    assert len(out) == n
    assert elapsed < 0.8


def test_bone_and_weight_errors_distinct():
    verts, tris, _ = _cube()
    # 非法骨骼数：权重行宽与骨数不一致（单骨行里出现两列）
    with pytest.raises(meshdeform.BoneCountError):
        meshdeform.MeshDeform(verts, tris,
                              [[1.0], [1.0], [1.0], [1.0],
                               [1.0], [1.0], [1.0], [1.0, 0.0]])
    # 非法权重：负权 / 未归一
    with pytest.raises(meshdeform.WeightError):
        meshdeform.MeshDeform(verts, tris,
                              [[1.5], [1.0], [1.0], [1.0],
                               [1.0], [1.0], [1.0], [0.5]])
    assert issubclass(meshdeform.BoneCountError, ValueError)
    assert issubclass(meshdeform.WeightError, ValueError)
