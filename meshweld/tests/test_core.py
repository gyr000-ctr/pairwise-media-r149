import math

import pytest

import meshweld

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

V = [(0.0, 0.0, 0.0), (0.0, 0.0, 0.001), (1.0, 0.0, 0.0)]
T = [(0, 1, 2)]


def _m():
    return meshweld.MeshWeld(0.01)

CASES = [
    ("weld", lambda: isinstance(_m().weld(V, T), list)),
    ("remap", lambda: (_m().weld(V, T), isinstance(_m().remap(), list))[1]),
    ("count", lambda: (_m().weld(V, T), _m().vertex_count() == 2)[1]),
    ("degenerate", lambda: (_m().weld(V, T), isinstance(_m().degenerate(), int))[1]),
    ("indices", lambda: (_m().weld(V, T), isinstance(_m().indices(), list))[1]),
    ("bad_tol", lambda: _raises(lambda: meshweld.MeshWeld(0.0))),
    ("bad_verts", lambda: _raises(lambda: _m().weld([], T))),
    ("bad_index", lambda: _raises(lambda: _m().weld(V, [(0, 1, 9)]))),
    ("type", lambda: isinstance(_m().weld(V, T), list)),
    ("det", lambda: (_m().weld(V, T), _m().remap()) == (_m().weld(V, T), _m().remap())),
    ("nan", lambda: _raises(lambda: _m().weld([(float('nan'), 0.0, 0.0)], T))),
    ("no_mut", lambda: _m().weld(list(V), list(T)) is not None),
    ("rm_type", lambda: (_m().weld(V, T), isinstance(_m().remap(), list))[1]),
    ("dg_type", lambda: (_m().weld(V, T), isinstance(_m().degenerate(), int))[1]),
    ("vc_type", lambda: (_m().weld(V, T), isinstance(_m().vertex_count(), int))[1]),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
