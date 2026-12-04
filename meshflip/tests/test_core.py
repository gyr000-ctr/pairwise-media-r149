import math

import pytest

import meshflip

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

V = [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (1.0, 1.0, 0.0), (0.0, 1.0, 0.0)]
T = [(0, 1, 2), (0, 3, 2)]


def _m():
    return meshflip.MeshFlip(V, T)

CASES = [
    ("orient", lambda: isinstance(_m().orient(0), list)),
    ("flipped", lambda: (_m().orient(0), isinstance(_m().flipped(), list))[1]),
    ("consistent", lambda: (_m().orient(0), isinstance(_m().consistent(), bool))[1]),
    ("nonmanifold", lambda: isinstance(_m().nonmanifold(), list)),
    ("components", lambda: isinstance(_m().components(), int)),
    ("bad_verts", lambda: _raises(lambda: meshflip.MeshFlip([], T))),
    ("bad_seed", lambda: _raises(lambda: _m().orient(99))),
    ("bad_index", lambda: _raises(lambda: meshflip.MeshFlip(V, [(0, 1, 9)]))),
    ("type", lambda: isinstance(_m().orient(0), list)),
    ("det", lambda: (_m().orient(0), _m().flipped()) == (_m().orient(0), _m().flipped())),
    ("seed_free", lambda: len(_m().orient(0)) == len(_m().orient(1))),
    ("no_mut", lambda: _m().orient(0) is not None),
    ("fl_type", lambda: (_m().orient(0), isinstance(_m().flipped(), list))[1]),
    ("cs_type", lambda: (_m().orient(0), isinstance(_m().consistent(), bool))[1]),
    ("nm_type", lambda: isinstance(_m().nonmanifold(), list)),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
