import math

import pytest

import meshlodmerge

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

V = [(float(i), float(i % 3), 0.0) for i in range(9)]
T = [(0, 1, 2), (3, 4, 5)]
B = [0, 1]


def _m():
    return meshlodmerge.MeshLodMerge(V, T, 2, B)

CASES = [
    ("build", lambda: isinstance(_m().build(), list)),
    ("level", lambda: (_m().build(), isinstance(_m().level(0), list))[1]),
    ("strict", lambda: (_m().build(), _m().counts()[0] < len(V))[1]),
    ("boundary", lambda: (_m().build(), isinstance(_m().kept_boundary(), list))[1]),
    ("error", lambda: (_m().build(), isinstance(_m().error(), float))[1]),
    ("bad_levels", lambda: _raises(lambda: meshlodmerge.MeshLodMerge(V, T, 0, B))),
    ("bad_verts", lambda: _raises(lambda: meshlodmerge.MeshLodMerge([], T, 2, B))),
    ("bad_index", lambda: _raises(lambda: meshlodmerge.MeshLodMerge(V, [(0, 1, 9)], 2, B))),
    ("type", lambda: isinstance(_m().build(), list)),
    ("det", lambda: (_m().build(), _m().counts()) == (_m().build(), _m().counts())),
    ("nan", lambda: _raises(lambda: meshlodmerge.MeshLodMerge([(float('nan'), 0.0, 0.0)], T, 2, B))),
    ("no_mut", lambda: _m().build() is not None),
    ("lv_type", lambda: (_m().build(), isinstance(_m().level(0), list))[1]),
    ("cnt_type", lambda: (_m().build(), isinstance(_m().counts(), list))[1]),
    ("err_type", lambda: (_m().build(), isinstance(_m().error(), float))[1]),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
