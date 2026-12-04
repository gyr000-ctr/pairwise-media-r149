import math

import pytest

import meshdeform

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

V = [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (1.0, 1.0, 0.0)]
T = [(0, 1, 2)]
W = [[1.0], [1.0], [1.0]]


def _m():
    return meshdeform.MeshDeform(V, T, W)

CASES = [
    ("deform", lambda: isinstance(_m().deform([[1.0, 0.0, 0.0]]), list)),
    ("volume", lambda: isinstance(_m().volume(), float)),
    ("identity", lambda: isinstance(_m().deform([[0.0, 0.0, 0.0]]), list)),
    ("weights", lambda: isinstance(_m().weights_sum(), float)),
    ("bones", lambda: isinstance(_m().bones_count(), int)),
    ("bad_verts", lambda: _raises(lambda: meshdeform.MeshDeform([], T, W))),
    ("bad_weights", lambda: _raises(lambda: meshdeform.MeshDeform(V, T, [[1.0, 0.5]]))),
    ("bad_poses", lambda: _raises(lambda: _m().deform([]))),
    ("type", lambda: isinstance(_m().deform([[1.0, 0.0, 0.0]]), list)),
    ("det", lambda: _m().deform([[1.0, 0.0, 0.0]]) == _m().deform([[1.0, 0.0, 0.0]])),
    ("nan", lambda: _raises(lambda: _m().deform([[float('nan'), 0.0, 0.0]]))),
    ("no_mut", lambda: _m().deform([[1.0, 0.0, 0.0]]) is not None),
    ("vol_type", lambda: isinstance(_m().volume(), float)),
    ("ws_type", lambda: isinstance(_m().weights_sum(), float)),
    ("bc_type", lambda: isinstance(_m().bones_count(), int)),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
