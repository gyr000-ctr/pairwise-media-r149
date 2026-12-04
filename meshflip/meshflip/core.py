"""meshflip: triangle-mesh normal / winding orientation repair.

The module orients a triangle soup so that, inside every face-adjacency
component, neighbouring faces traverse their shared edge in opposite
directions (which is the topological equivalent of consistent normals).

Only the Python standard library is used.

Public API
----------
MeshFlip(verts, tris)
    Build the topology from ``verts`` (sequence of 3D points) and ``tris``
    (sequence of 3 integer vertex indices per face).  Vertex coordinates are
    never modified and are not needed for the topological propagation.

MeshFlip.orient(seed) -> list
    Propagate orientation from the face ``seed`` over the face-adjacency
    graph and return the canonically oriented triangle list.  The result is
    independent of ``seed`` (each component's global sign is fixed
    deterministically by its lowest-index face).

MeshFlip.flipped() -> list[int]
    Sorted indices of faces whose winding was reversed by the canonical
    orientation.

MeshFlip.consistent() -> bool
    Whether the current effective winding (the oriented result after
    ``orient``/``flipped`` have run, otherwise the raw input) satisfies
    opposite traversal on every manifold edge.

MeshFlip.nonmanifold() -> list[tuple[int, int]]
    Sorted canonical edge keys ``(u, v)`` with ``u < v`` that are incident
    to more than two distinct faces.

MeshFlip.components() -> int
    Number of connected components of the face-adjacency graph built through
    manifold (exactly two-face) edges.

Errors
------
MeshFlipError(ValueError)
    Base class for all meshflip validation errors.
InvalidFaceIndexError(MeshFlipError)
    A face references a non-integer / out-of-range vertex index (raised at
    construction time).
InvalidSeedError(MeshFlipError)
    The seed passed to ``orient`` is not a valid face index.
"""

from __future__ import annotations

import operator

__all__ = [
    "MeshFlip",
    "MeshFlipError",
    "InvalidFaceIndexError",
    "InvalidSeedError",
]


class MeshFlipError(ValueError):
    """Base class for meshflip input errors (a :class:`ValueError`)."""

    #: Stable machine-readable error kind.
    kind = "meshflip_error"


class InvalidFaceIndexError(MeshFlipError):
    """A triangle contains an illegal vertex index."""

    kind = "invalid_face_index"


class InvalidSeedError(MeshFlipError):
    """The orientation seed is not a valid face index."""

    kind = "invalid_seed"


def _coerce_index(value, error_type, what):
    """Convert an index-like value via the ``__index__`` protocol.

    Accepts plain ints, bools and other integer scalars (e.g. numpy
    integers); rejects floats and strings.  Raises ``error_type`` (a
    :class:`ValueError` subclass) with a clear message.
    """
    try:
        return operator.index(value)
    except TypeError as exc:
        raise error_type(f"{what} must be an integer index, got {value!r}") from exc


class MeshFlip:
    """Orient a triangle mesh by propagating winding across shared edges."""

    def __init__(self, verts, tris):
        # ---- validate / materialise vertices --------------------------------
        try:
            self._verts = list(verts)
        except TypeError as exc:
            raise MeshFlipError("verts must be a sequence of 3D points") from exc

        # ---- validate / normalise faces -------------------------------------
        try:
            raw_tris = list(tris)
        except TypeError as exc:
            raise MeshFlipError("tris must be a sequence of triangles") from exc

        self._raw_tris = raw_tris
        faces = []
        n_verts = len(self._verts)
        for face_index, face in enumerate(raw_tris):
            try:
                indices = tuple(face)
            except TypeError as exc:
                raise InvalidFaceIndexError(
                    f"face {face_index} is not a sequence of 3 vertex indices"
                ) from exc
            if len(indices) != 3:
                raise InvalidFaceIndexError(
                    f"face {face_index} must have exactly 3 vertex indices, "
                    f"got {len(indices)}"
                )
            normalised = []
            for slot, vi in enumerate(indices):
                idx = _coerce_index(
                    vi,
                    InvalidFaceIndexError,
                    f"face {face_index} slot {slot}",
                )
                if idx < 0 or idx >= n_verts:
                    raise InvalidFaceIndexError(
                        f"face {face_index} references illegal vertex index {idx}; "
                        f"valid range is 0..{n_verts - 1}"
                    )
                normalised.append(idx)
            faces.append(tuple(normalised))

        self._faces = faces
        self._n_faces = len(faces)

        # ---- topology --------------------------------------------------------
        # edge key (u, v) with u <= v -> list of (face_index, direction)
        # direction is +1 when the face's cyclic winding traverses the key
        # low->high and -1 when it traverses high->low.
        edge_incidence = {}
        for f, (a, b, c) in enumerate(faces):
            for u, v in ((a, b), (b, c), (c, a)):
                if u < v:
                    key = (u, v)
                    direction = 1
                elif u > v:
                    key = (v, u)
                    direction = -1
                else:
                    # Degenerate self-loop edge (repeated vertex inside a
                    # face); direction carries no geometric meaning.
                    key = (u, u)
                    direction = 1
                edge_incidence.setdefault(key, []).append((f, direction))

        self._edge_incidence = edge_incidence

        # Non-manifold edges: incident to more than two *distinct* faces.
        nonmanifold = []
        # adjacency[f] = list of (g, weight) with x_g = x_f * weight, where
        # x in {+1 (keep winding), -1 (reverse winding)}.
        adjacency = [[] for _ in range(self._n_faces)]

        for key, inc in edge_incidence.items():
            distinct_faces = {f for f, _d in inc}
            if len(distinct_faces) > 2:
                nonmanifold.append(key)
                continue
            if len(inc) == 2 and inc[0][0] != inc[1][0]:
                (f, df), (g, dg) = inc
                # Coherent winding requires effective traversals to oppose:
                # x_f * df == -(x_g * dg)  =>  x_g = x_f * (-df * dg).
                weight = -df * dg
                adjacency[f].append((g, weight))
                adjacency[g].append((f, weight))
            # Boundary edges (one incidence) and degenerate self-incidences
            # impose no cross-face constraint.

        self._nonmanifold = sorted(nonmanifold)
        self._adjacency = adjacency

        # ---- connected components of the face-adjacency graph ---------------
        component = [-1] * self._n_faces
        component_count = 0
        for start in range(self._n_faces):
            if component[start] != -1:
                continue
            component[start] = component_count
            stack = [start]
            while stack:
                f = stack.pop()
                for g, _w in adjacency[f]:
                    if component[g] == -1:
                        component[g] = component_count
                        stack.append(g)
            component_count += 1

        self._component = component
        self._component_count = component_count

        # ---- cached orientation plan (lazily built) -------------------------
        self._plan_ready = False
        self._flip_sign = None
        self._oriented = None          # list of face sequences (input-like)
        self._oriented_tuples = None   # list of normalised ordered triples
        self._flipped_indices = None
        self._plan_consistent = False

    # ------------------------------------------------------------------ API
    @property
    def verts(self):
        """The validated vertex sequence (not copied)."""
        return self._verts

    @property
    def tris(self):
        """The original input triangle sequences (not copied)."""
        return self._raw_tris

    def orient(self, seed=0):
        """Propagate orientation from ``seed`` and return oriented faces.

        The returned list has one entry per input face in original order;
        each entry is the original face sequence when its winding is kept
        and a same-type reversed sequence otherwise.

        The canonical result is independent of ``seed``: propagation is
        driven by face adjacency and each component's global sign is fixed
        deterministically by its lowest-index face.

        Raises
        ------
        InvalidSeedError
            If ``seed`` is not an integer index in ``[0, len(tris))``.
        """
        seed_index = _coerce_index(seed, InvalidSeedError, "seed")
        if seed_index < 0 or seed_index >= self._n_faces:
            raise InvalidSeedError(
                f"seed face index {seed_index} is out of range; "
                f"valid range is 0..{self._n_faces - 1}"
            )
        self._build_plan(seed_index)
        # Return a fresh outer list so callers cannot disturb cached state.
        return list(self._oriented)

    def flipped(self):
        """Return sorted indices of faces reversed in the canonical result."""
        if not self._plan_ready:
            self._build_plan(None)
        return list(self._flipped_indices)

    def consistent(self):
        """Return whether the effective winding is edge-coherent.

        After :meth:`orient` (or a lazy :meth:`flipped`) this checks the
        oriented result; otherwise it checks the raw input mesh.
        """
        if self._plan_ready:
            faces = self._oriented_tuples
        else:
            faces = self._faces
        return self._check_coherence(faces)

    def nonmanifold(self):
        """Return sorted ``(u, v)`` keys of edges with >2 incident faces."""
        return list(self._nonmanifold)

    def components(self):
        """Return the number of manifold face-adjacency components."""
        return self._component_count

    def component_ids(self):
        """Return the component id of every face (in face order)."""
        return list(self._component)

    # ------------------------------------------------------------ internals
    def _build_plan(self, seed):
        """Compute the seed-independent canonical flip plan.

        Propagation is a BFS over manifold adjacency constraints.  Each
        component's solution is defined up to a global sign; the sign is
        fixed deterministically by requiring the component's lowest-index
        face to keep its original winding (flip sign +1).  This makes the
        result identical for every seed and leaves an already-coherent
        component completely untouched.
        """
        n = self._n_faces
        sign = [0] * n  # 0 = unvisited, +1 = keep, -1 = reverse

        members_by_component = {}
        for f, cid in enumerate(self._component):
            members_by_component.setdefault(cid, []).append(f)

        for cid, members in members_by_component.items():
            min_face = min(members)
            if seed is not None and self._component[seed] == cid:
                root = seed
            else:
                root = min_face

            sign[root] = 1
            stack = [root]
            while stack:
                f = stack.pop()
                current = sign[f]
                for g, weight in self._adjacency[f]:
                    wanted = current * weight
                    if sign[g] == 0:
                        sign[g] = wanted
                        stack.append(g)
                    # Already-assigned constraints are verified in bulk
                    # below (cycle / contradiction check).

            # Canonical global sign: anchor the lowest-index face to its
            # original winding.
            if sign[min_face] == -1:
                for f in members:
                    sign[f] = -sign[f]

        # Verify every adjacency constraint (catches non-orientable cycles).
        plan_consistent = True
        for f in range(n):
            sf = sign[f]
            for g, weight in self._adjacency[f]:
                if sign[g] != sf * weight:
                    plan_consistent = False
                    break
            if not plan_consistent:
                break

        oriented = []
        oriented_tuples = []
        flipped_indices = []
        for f in range(n):
            a, b, c = self._faces[f]
            if sign[f] == 1:
                ordered = (a, b, c)
                oriented.append(self._raw_tris[f])  # preserve original object/type
            else:
                ordered = (a, c, b)  # reverse winding
                oriented.append(self._face_like(self._raw_tris[f], ordered))
                flipped_indices.append(f)
            oriented_tuples.append(ordered)

        self._flip_sign = sign
        self._oriented = oriented
        self._oriented_tuples = oriented_tuples
        self._flipped_indices = flipped_indices
        self._plan_consistent = plan_consistent
        self._plan_ready = True

    @staticmethod
    def _face_like(original, ordered):
        """Rebuild a reversed face using the same sequence type as input."""
        if isinstance(original, list):
            return list(ordered)
        # Tuples and any other immutable/sequence input yield a plain tuple,
        # which compares equal to tuple fixtures.
        return tuple(ordered)

    @staticmethod
    def _check_coherence(faces):
        """True iff every exactly-two-face edge is traversed oppositely."""
        edge_directions = {}
        for f, face in enumerate(faces):
            a, b, c = face[0], face[1], face[2]
            for u, v in ((a, b), (b, c), (c, a)):
                if u == v:
                    continue
                if u < v:
                    key = (u, v)
                    direction = 1
                else:
                    key = (v, u)
                    direction = -1
                edge_directions.setdefault(key, []).append((f, direction))

        for inc in edge_directions.values():
            # Only manifold edges carry the binary opposition requirement;
            # non-manifold edges are reported separately.
            if len(inc) == 2 and inc[0][0] != inc[1][0]:
                if inc[0][1] == inc[1][1]:
                    # Both windings traverse the canonical edge the same way
                    # -> the two faces are not coherently oriented.
                    return False
        return True
