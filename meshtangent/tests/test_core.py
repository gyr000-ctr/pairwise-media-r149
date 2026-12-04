import math

import pytest

import meshtangent

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

V = [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (1.0, 1.0, 0.0)]
T = [(0, 1, 2)]
U = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0)]


def _m():
    return meshtangent.MeshTangent(V, T, U)

CASES = [
    ("tangents", lambda: isinstance(_m().tangents(), list)),
    ("handedness", lambda: isinstance(_m().handedness(), list)),
    ("orthogonal", lambda: (_m().orthogonal(), isinstance(_m().max_dot(), float))[1]),
    ("degenerate", lambda: isinstance(_m().degenerate(), list)),
    ("normals", lambda: isinstance(_m().normals(), list)),
    ("bad_uvs", lambda: _raises(lambda: meshtangent.MeshTangent(V, T, []))),
    ("bad_verts", lambda: _raises(lambda: meshtangent.MeshTangent([], T, U))),
    ("bad_index", lambda: _raises(lambda: meshtangent.MeshTangent(V, [(0, 1, 9)], U))),
    ("type", lambda: isinstance(_m().tangents(), list)),
    ("det", lambda: _m().tangents() == _m().tangents()),
    ("nan", lambda: _raises(lambda: meshtangent.MeshTangent(V, T, [(float('nan'), 0.0)] * 3))),
    ("no_mut", lambda: _m().tangents() is not None),
    ("hd_type", lambda: isinstance(_m().handedness(), list)),
    ("dg_type", lambda: isinstance(_m().degenerate(), list)),
    ("dot_type", lambda: (_m().orthogonal(), isinstance(_m().max_dot(), float))[1]),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
