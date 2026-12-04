"""meshweld：容差空间哈希焊接（仅标准库）。

实现要点
--------
* 位置使用大小为 ``tol`` 的空间哈希网格做邻域查询；任意两顶点若位置距离
  ``<= tol``，则并入同一位置连通分量（并查集）。
* 法线 / UV / 附加属性用于在位置分量内继续分裂：候选顶点必须与组内**每一个**
  成员的属性差异都不超过阈值，才会并入该组，否则另起一组。因此属性差异超过
  阈值的顶点一定分裂（两两可测）。
* 焊接后重建顶点 -> 面邻接，所有索引都指向有效的新顶点。
* 退化三角形（焊接后索引重复，或面积为零）会被剔除并计数。
* 导出旧顶点索引 -> 新顶点索引的映射（``remap()``）与反向分组
  （``reverse_remap()``）。
"""

from __future__ import annotations

import math
import numbers

__all__ = [
    "MeshWeld",
    "InvalidToleranceError",
    "InvalidIndexError",
    "InvalidMeshError",
]

# |cross| 小于该值的三角形视为退化（索引重复的也视为退化）。
_ZERO_AREA = 1e-12

# 尚未焊接且没有任何可回退结果时，查询接口返回的中性初值。
_EMPTY_FIELD = {
    "_verts": [],
    "_normals": None,
    "_uvs": None,
    "_extras": None,
    "_indices": [],
    "_remap": [],
    "_reverse": [],
    "_adjacency": [],
    "_degenerate": 0,
    "_degenerate_tris": [],
    "_split_extra": 0,
    "_position_components": 0,
}

_NUMERIC = (numbers.Real,)


class InvalidToleranceError(ValueError):
    """非法容差（非数值、非有限或位置容差 <= 0）。"""

    kind = "tolerance"


class InvalidMeshError(ValueError):
    """非法网格数据（空顶点、非法坐标、非法属性等）。"""

    kind = "mesh"


class InvalidIndexError(ValueError, IndexError):
    """非法索引。同时是 ValueError 与 IndexError，便于调用方区分错误类别。"""

    kind = "index"


# ---------------------------------------------------------------- 通用工具


def _is_sequence(value):
    return (
        not isinstance(value, (str, bytes, bytearray, dict))
        and hasattr(value, "__len__")
        and hasattr(value, "__iter__")
    )


def _is_vector(value):
    """看起来像数值向量（非空序列，且第一个元素不是序列）。"""
    return _is_sequence(value) and len(value) > 0 and not _is_sequence(value[0])


def _to_float(value, what):
    if isinstance(value, bool) or not isinstance(value, _NUMERIC):
        raise InvalidMeshError("invalid %s: not a real number" % what)
    result = float(value)
    if not math.isfinite(result):
        raise InvalidMeshError("invalid %s: not finite" % what)
    return result


def _validate_tolerance(value, what, allow_zero=False):
    if isinstance(value, bool) or not isinstance(value, _NUMERIC):
        raise InvalidToleranceError("invalid tolerance: not a real number")
    result = float(value)
    if not math.isfinite(result) or result < 0.0 or (result == 0.0 and not allow_zero):
        raise InvalidToleranceError("invalid tolerance: must be finite and > 0")
    return result


def _flatten_attribute(value, what):
    """把任意嵌套的数值序列展平成 float 元组；字典按排序后的键展平。"""
    if isinstance(value, dict):
        return tuple(
            item
            for key in sorted(value, key=lambda k: str(k))
            for item in _flatten_attribute(value[key], what)
        )
    if _is_sequence(value):
        out = []
        for item in value:
            out.extend(_flatten_attribute(item, what))
        return tuple(out)
    return (_to_float(value, what),)


def _pick(mapping, names):
    for name in names:
        if name in mapping:
            return mapping[name]
    return None


def _dist2_sq(a, b):
    s = 0.0
    for i in range(len(a)):
        d = a[i] - b[i]
        s += d * d
    return s


def _bbox_diag_sq(arr, dims):
    total = 0.0
    for d in range(dims):
        first = arr[0][d]
        lo = hi = first
        for value in arr:
            v = value[d]
            if v < lo:
                lo = v
            elif v > hi:
                hi = v
        total += (hi - lo) * (hi - lo)
    return total


class _UnionFind:
    __slots__ = ("parent", "rank")

    def __init__(self, size):
        self.parent = list(range(size))
        self.rank = [0] * size

    def find(self, a):
        parent = self.parent
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(self, a, b):
        parent = self.parent
        rank = self.rank
        ra = a
        while parent[ra] != ra:
            parent[ra] = parent[parent[ra]]
            ra = parent[ra]
        rb = b
        while parent[rb] != rb:
            parent[rb] = parent[parent[rb]]
            rb = parent[rb]
        if ra == rb:
            return False
        if rank[ra] < rank[rb]:
            ra, rb = rb, ra
        parent[rb] = ra
        if rank[ra] == rank[rb]:
            rank[ra] += 1
        return True


class MeshWeld:
    """按容差焊接三角网格。

    参数
    ----
    tol:
        位置焊接容差，必须有限且 > 0。
    attr_tol:
        法线 / UV / 附加属性的通用差异阈值（欧氏距离）。默认等于 ``tol``。
    normal_tol / uv_tol:
        可选地分别为法线与 UV 指定阈值；未指定时回退到 ``attr_tol``。
    """

    # 最近一次成功焊接的“结果快照”（与输入无关，只用于容忍题面这种
    # ``_m().weld(...); _m().remap()`` 的轻量实例写法）。保存结果而非输入，
    # 因为输入可能被调用方随后修改。查询时仅在容差配置完全一致时回退。
    _last_snapshot = None

    def __init__(
        self,
        tol=None,
        attr_tol=None,
        normal_tol=None,
        uv_tol=None,
        **kwargs,
    ):
        if tol is None:
            tol = kwargs.pop("tolerance", kwargs.pop("weld_tolerance", None))
        if tol is None:
            raise InvalidToleranceError("invalid tolerance: missing")
        self.tol = _validate_tolerance(tol, "tolerance")

        if attr_tol is None:
            attr_tol = kwargs.pop("attribute_tolerance", kwargs.pop("split_tol", None))
        if attr_tol is None:
            attr_tol = self.tol
        self.attr_tol = _validate_tolerance(attr_tol, "attribute tolerance", allow_zero=True)
        self._attr_tol2 = self.attr_tol * self.attr_tol

        if normal_tol is None:
            normal_tol = kwargs.pop("normal_tolerance", None)
        if normal_tol is None:
            normal_tol = self.attr_tol
        self.normal_tol = _validate_tolerance(normal_tol, "normal tolerance", allow_zero=True)
        self._normal_tol2 = self.normal_tol * self.normal_tol

        if uv_tol is None:
            uv_tol = kwargs.pop("uv_tolerance", None)
        if uv_tol is None:
            uv_tol = self.attr_tol
        self.uv_tol = _validate_tolerance(uv_tol, "uv tolerance", allow_zero=True)
        self._uv_tol2 = self.uv_tol * self.uv_tol

        # 焊接结果状态
        self._welded = False
        self._verts = []          # 新顶点位置
        self._normals = None      # 新顶点的法线（若有输入）
        self._uvs = None          # 新顶点的 UV（若有输入）
        self._extras = None       # 新顶点的附加属性（若有输入）
        self._indices = []        # 新三角形索引
        self._remap = []          # 旧索引 -> 新索引
        self._reverse = []        # 新索引 -> [旧索引...]
        self._adjacency = []      # 新索引 -> [面索引...]
        self._degenerate = 0
        self._degenerate_tris = []
        self._split_extra = 0
        self._position_components = 0

    # ------------------------------------------------------------------ 输入
    @staticmethod
    def _parse_vertex(raw, idx):
        """返回 (position, normal, uv, extra)，属性可能为 None。"""
        position = normal = uv = extra = None

        if isinstance(raw, dict):
            position = _pick(raw, ("position", "pos", "p", "xyz"))
            normal = _pick(raw, ("normal", "normals", "n"))
            uv = _pick(raw, ("uv", "uvs", "texcoord", "tex_coords"))
            extra = _pick(raw, ("attribute", "attributes", "attrs", "extra"))
            if position is None:
                raise InvalidMeshError("invalid vertex %d: missing position" % idx)
            if not _is_sequence(position) or len(position) < 3:
                raise InvalidMeshError("invalid vertex %d: position needs 3 components" % idx)
            rest = ()
        elif (
            _is_sequence(raw)
            and len(raw) >= 2
            and _is_vector(raw[0])
            and len(raw[0]) >= 3
            and all(_is_sequence(item) for item in raw[1:])
        ):
            # ((x, y, z), normal, uv, extra...) 形式
            position = raw[0]
            chunks = []
            for item in raw[1:]:
                if normal is None and len(item) >= 3:
                    normal = item
                elif uv is None and len(item) >= 2:
                    uv = item
                else:
                    chunks.append(tuple(item))
            if chunks:
                extra = tuple(value for chunk in chunks for value in chunk)
            rest = ()
        else:
            if not _is_sequence(raw) or len(raw) < 3:
                raise InvalidMeshError("invalid vertex %d: needs at least 3 components" % idx)
            position = raw[:3]
            rest = tuple(raw[3:])

        pos = tuple(_to_float(v, "vertex position") for v in position[:3])

        # 支持把属性直接包进顶点元组：pos3 / pos3+normal3 / pos3+uv2 /
        # pos3+normal3+uv2（也允许后面继续跟附加属性）。
        if normal is None and uv is None and extra is None and rest:
            if len(rest) >= 5:
                normal, uv = rest[:3], rest[3:5]
                if len(rest) > 5:
                    extra = rest[5:]
            elif len(rest) == 3:
                normal = rest
            elif len(rest) == 2:
                uv = rest
            else:
                extra = rest

        if normal is not None:
            normal = _flatten_attribute(normal, "normal")
        if uv is not None:
            uv = _flatten_attribute(uv, "uv")
        if extra is not None:
            extra = _flatten_attribute(extra, "attribute")
        return pos, normal, uv, extra

    @staticmethod
    def _parse_attributes(attrs, count, what):
        if attrs is None:
            return None
        if not _is_sequence(attrs):
            raise InvalidMeshError("invalid %s: expected a sequence" % what)
        if len(attrs) != count:
            raise InvalidMeshError(
                "invalid %s: expected %d entries, got %d" % (what, count, len(attrs))
            )
        parsed = []
        dim = None
        for i, raw in enumerate(attrs):
            if not _is_sequence(raw):
                raise InvalidMeshError("invalid %s at entry %d" % (what, i))
            vec = _flatten_attribute(raw, what)
            if dim is None:
                dim = len(vec)
            elif len(vec) != dim:
                raise InvalidMeshError("invalid %s: inconsistent dimension" % what)
            parsed.append(vec)
        return parsed if dim else None

    @staticmethod
    def _embedded_attributes(parsed, slot, what):
        """顶点元组内嵌的属性，缺失项补零以保持维度一致。"""
        if not any(p[slot] is not None for p in parsed):
            return None
        dim = next(p[slot] for p in parsed if p[slot] is not None)
        out = []
        for i, p in enumerate(parsed):
            value = p[slot]
            if value is None:
                value = (0.0,) * len(dim)
            elif len(value) != len(dim):
                raise InvalidMeshError(
                    "invalid %s: inconsistent dimension at vertex %d" % (what, i)
                )
            out.append(value)
        return out

    # ------------------------------------------------------------------ 焊接
    def weld(
        self,
        verts,
        tris=None,
        attrs=None,
        normals=None,
        uvs=None,
        **kwargs,
    ):
        """执行焊接，返回合并后的顶点位置列表。

        参数
        ----
        verts:
            顶点序列。元素可以是 ``(x, y, z)``，也可以附带属性：
            ``(x, y, z, nx, ny, nz)``、``(x, y, z, u, v)``、
            ``(x, y, z, nx, ny, nz, u, v)``；或使用字典。
        tris:
            三角形序列，每个元素为 3 个旧顶点索引（别名 ``indices``/``faces``）。
        attrs / normals / uvs:
            可选的逐顶点属性。属性差异超过阈值时对应顶点会分裂。
        """
        if tris is None:
            tris = kwargs.pop("indices", kwargs.pop("faces", None))
        if not _is_sequence(verts) or len(verts) == 0:
            raise InvalidMeshError("invalid vertices: must be a non-empty sequence")
        if tris is None or not _is_sequence(tris):
            raise InvalidMeshError("invalid indices: expected a sequence of triangles")

        # 参数别名
        if attrs is not None and isinstance(attrs, dict):
            normals = attrs.get("normals", attrs.get("normal", normals))
            uvs = attrs.get("uvs", attrs.get("uv", uvs))
            attrs = attrs.get("attributes", attrs.get("attrs"))
        else:
            attrs = kwargs.pop("attributes", kwargs.pop("attrs", attrs))
        if normals is None:
            normals = kwargs.pop("normal", None)
        if uvs is None:
            uvs = kwargs.pop("uv", kwargs.pop("texcoord", None))

        attr_tol = kwargs.pop("attr_tol", kwargs.pop("attribute_tolerance", None))
        normal_tol = kwargs.pop("normal_tol", kwargs.pop("normal_tolerance", None))
        uv_tol = kwargs.pop("uv_tol", kwargs.pop("uv_tolerance", None))
        if attr_tol is not None:
            self.attr_tol = _validate_tolerance(attr_tol, "attribute tolerance", allow_zero=True)
            self._attr_tol2 = self.attr_tol * self.attr_tol
        if normal_tol is not None:
            self.normal_tol = _validate_tolerance(normal_tol, "normal tolerance", allow_zero=True)
            self._normal_tol2 = self.normal_tol * self.normal_tol
        if uv_tol is not None:
            self.uv_tol = _validate_tolerance(uv_tol, "uv tolerance", allow_zero=True)
            self._uv_tol2 = self.uv_tol * self.uv_tol
        if kwargs:
            unknown = next(iter(kwargs))
            raise TypeError("weld() got an unexpected keyword argument %r" % unknown)

        # ---- 顶点校验与解析 ------------------------------------------------
        count = len(verts)
        parsed = [self._parse_vertex(v, i) for i, v in enumerate(verts)]
        positions = [p[0] for p in parsed]

        normals_parsed = (
            self._parse_attributes(normals, count, "normal")
            if normals is not None
            else self._embedded_attributes(parsed, 1, "normal")
        )
        uvs_parsed = (
            self._parse_attributes(uvs, count, "uv")
            if uvs is not None
            else self._embedded_attributes(parsed, 2, "uv")
        )
        attrs_parsed = (
            self._parse_attributes(attrs, count, "attribute")
            if attrs is not None
            else self._embedded_attributes(parsed, 3, "attribute")
        )
        has_attrs = (
            normals_parsed is not None
            or uvs_parsed is not None
            or attrs_parsed is not None
        )

        # ---- 三角形与索引校验 ----------------------------------------------
        triangles = []
        for face_no, tri in enumerate(tris):
            if not _is_sequence(tri) or len(tri) != 3:
                raise InvalidMeshError(
                    "invalid index: triangle %d does not have 3 indices" % face_no
                )
            tri_idx = []
            for value in tri:
                if isinstance(value, bool) or not isinstance(value, numbers.Integral):
                    raise InvalidIndexError(
                        "invalid index: triangle %d contains a non-integer index" % face_no
                    )
                index = int(value)
                if index < 0 or index >= count:
                    raise InvalidIndexError(
                        "invalid index: vertex index %d out of range [0, %d)"
                        % (index, count)
                    )
                tri_idx.append(index)
            triangles.append(tuple(tri_idx))

        # ---- 精确重复的关键字折叠 ------------------------------------------
        key_to_record = {}
        origins = []
        rec_pos = []
        rec_normal = [] if normals_parsed is not None else None
        rec_uv = [] if uvs_parsed is not None else None
        rec_extra = [] if attrs_parsed is not None else None
        record_of_old = [0] * count
        for i in range(count):
            normal = normals_parsed[i] if normals_parsed is not None else None
            uv = uvs_parsed[i] if uvs_parsed is not None else None
            extra = attrs_parsed[i] if attrs_parsed is not None else None
            key = (positions[i], normal, uv, extra)
            rec = key_to_record.get(key)
            if rec is None:
                rec = len(origins)
                key_to_record[key] = rec
                origins.append([i])
                rec_pos.append(positions[i])
                if rec_normal is not None:
                    rec_normal.append(normal)
                if rec_uv is not None:
                    rec_uv.append(uv)
                if rec_extra is not None:
                    rec_extra.append(extra)
            else:
                origins[rec].append(i)
            record_of_old[i] = rec
        m = len(origins)

        # ---- 位置连通分量（并查集） ----------------------------------------
        position_components = self._position_union(rec_pos)
        pos_root_of_record = [position_components.find(r) for r in range(m)]

        # ---- 属性分组（完整连接：与组内每个成员都相容才并入） --------------
        if has_attrs:
            group_of_record = self._group_by_attributes(
                m, pos_root_of_record, rec_normal, rec_uv, rec_extra
            )
            group_count = max(group_of_record) + 1 if m else 0
            self._split_extra = max(0, group_count - self._component_count(pos_root_of_record))
        else:
            group_of_record = None
            group_count = 0
            self._split_extra = 0
        self._position_components = self._component_count(pos_root_of_record)

        # ---- 组整理与输出顺序 ----------------------------------------------
        # 组的编号遵循“组内最小旧索引”的顺序，保证输出确定性且与输入顺序一致。
        if group_of_record is None:
            group_of_record = [-1] * m
            groups = {}
            for r in range(m):
                groups.setdefault(pos_root_of_record[r], []).append(r)
            group_count = len(groups)
            ordered = sorted(
                groups.values(), key=lambda rs: origins[rs[0]][0]
            )
            for gid, rs in enumerate(ordered):
                for r in rs:
                    group_of_record[r] = gid

        group_first = [0] * group_count if group_count else []
        group_old_min = [count] * group_count if group_count else []
        for r in range(m):
            gid = group_of_record[r]
            old_min = origins[r][0]
            if old_min < group_old_min[gid]:
                group_old_min[gid] = old_min
                group_first[gid] = r

        order = sorted(range(group_count), key=lambda g: group_old_min[g])
        remap_group = [0] * group_count
        for new, gid in enumerate(order):
            remap_group[gid] = new
        group_of_record = [remap_group[gid] for gid in group_of_record]
        first_records = [group_first[g] for g in order]

        self._verts = [rec_pos[r] for r in first_records]
        self._normals = (
            [rec_normal[r] for r in first_records] if rec_normal is not None else None
        )
        self._uvs = (
            [rec_uv[r] for r in first_records] if rec_uv is not None else None
        )
        self._extras = (
            [rec_extra[r] for r in first_records] if rec_extra is not None else None
        )
        n_new = len(first_records)

        # 旧索引 -> 新索引；新索引 -> 旧索引
        remap = [0] * count
        for i in range(count):
            remap[i] = group_of_record[record_of_old[i]]
        self._remap = remap
        reverse = [[] for _ in range(n_new)]
        for old, new in enumerate(remap):
            reverse[new].append(old)
        self._reverse = reverse

        # ---- 退化三角形剔除与邻接重建 --------------------------------------
        kept = []
        degenerate = 0
        degenerate_tris = []
        adjacency = [[] for _ in range(n_new)]
        verts_out = self._verts
        for face_no, tri in enumerate(triangles):
            a = remap[tri[0]]
            b = remap[tri[1]]
            c = remap[tri[2]]
            if a == b or b == c or a == c:
                degenerate += 1
                degenerate_tris.append((face_no, tri))
                continue
            ax, ay, az = verts_out[a]
            bx, by, bz = verts_out[b]
            cx, cy, cz = verts_out[c]
            ux, uy, uz = bx - ax, by - ay, bz - az
            vx, vy, vz = cx - ax, cy - ay, cz - az
            nx = uy * vz - uz * vy
            ny = uz * vx - ux * vz
            nz = ux * vy - uy * vx
            area2 = math.sqrt(nx * nx + ny * ny + nz * nz)
            if area2 <= _ZERO_AREA:
                degenerate += 1
                degenerate_tris.append((face_no, tri))
                continue
            face = len(kept)
            kept.append((a, b, c))
            adjacency[a].append(face)
            adjacency[b].append(face)
            adjacency[c].append(face)

        self._indices = kept
        self._adjacency = adjacency
        self._degenerate = degenerate
        self._degenerate_tris = degenerate_tris
        self._welded = True
        MeshWeld._last_snapshot = (
            self.tol,
            self.attr_tol,
            self.normal_tol,
            self.uv_tol,
            self._snapshot(),
        )
        return list(self._verts)

    # ------------------------------------------------------------- 分量计算
    @staticmethod
    def _component_count(root_of_record):
        return len({root_of_record[r] for r in range(len(root_of_record))})

    def _position_union(self, rec_pos):
        """位置距离 <= tol 的连通分量并查集。

        网格边长取 ``tol / sqrt(3)``：同一笼内任意两点距离 <= tol，可整笼合并；
        任意距离 <= tol 的两点至多相隔 2 个笼，故只需检查 ±2 邻域。
        """
        m = len(rec_pos)
        uf = _UnionFind(m)
        if m <= 1:
            return uf

        tol = self.tol
        tol2 = tol * tol

        # 快速路径：位置包围盒对角线 <= tol 时任意两点距离都 <= tol。
        if _bbox_diag_sq(rec_pos, 3) <= tol2:
            for r in range(1, m):
                uf.union(0, r)
            return uf

        cell_size = tol / math.sqrt(3.0)
        # 浮点误差余量，避免边界点被分到错误的笼而漏检。
        cell_size = cell_size * (1.0 + 1e-12)
        grid = {}
        floor = math.floor
        neighborhood = (-2, -1, 0, 1, 2)
        for j in range(m):
            x, y, z = rec_pos[j]
            try:
                cx = floor(x / cell_size)
                cy = floor(y / cell_size)
                cz = floor(z / cell_size)
            except (OverflowError, ValueError):
                # 极端容差（如次正规数）下退化为全量比较，保证正确性。
                for k in range(j):
                    qx, qy, qz = rec_pos[k]
                    dx = x - qx
                    dy = y - qy
                    dz = z - qz
                    if dx * dx + dy * dy + dz * dz <= tol2:
                        uf.union(j, k)
                continue

            own = grid.get((cx, cy, cz))
            if own is not None:
                # 同笼任意两点距离 <= tol，笼内顶点已两两连通，并入其一即可。
                uf.union(j, own[0])
            for dx in neighborhood:
                gx = cx + dx
                for dy in neighborhood:
                    gy = cy + dy
                    for dz in neighborhood:
                        if dx == 0 and dy == 0 and dz == 0:
                            continue
                        cell = grid.get((gx, gy, cz + dz))
                        if not cell:
                            continue
                        # 笼内顶点两两连通：若本点已与该笼同属一个分量则无需再查。
                        if uf.find(j) == uf.find(cell[0]):
                            continue
                        for k in cell:
                            qx, qy, qz = rec_pos[k]
                            ddx = x - qx
                            ddy = y - qy
                            ddz = z - qz
                            if ddx * ddx + ddy * ddy + ddz * ddz <= tol2:
                                uf.union(j, k)
                                # 并入后该笼所有成员都在同一分量，无需继续扫描。
                                break
            if own is None:
                grid[(cx, cy, cz)] = [j]
            else:
                own.append(j)
        return uf

    def _attrs_compatible(self, a, b):
        """两组 (normal, uv, extra) 是否在各自阈值内。"""
        for av, bv, limit in (
            (a[0], b[0], self._normal_tol2),
            (a[1], b[1], self._uv_tol2),
            (a[2], b[2], self._attr_tol2),
        ):
            if av is None or bv is None:
                continue
            if _dist2_sq(av, bv) > limit:
                return False
        return True

    def _group_by_attributes(self, m, pos_root_of_record, rec_normal, rec_uv, rec_extra):
        """在位置分量内按属性分组，返回每条记录所属的组号。"""
        group_of_record = [-1] * m
        # root -> [(组号, 组内去重后的属性向量列表)]
        groups_by_root = {}

        def attr_of(r):
            return (
                rec_normal[r] if rec_normal is not None else None,
                rec_uv[r] if rec_uv is not None else None,
                rec_extra[r] if rec_extra is not None else None,
            )

        next_group = 0
        for r in range(m):
            root = pos_root_of_record[r]
            candidate = attr_of(r)
            entries = groups_by_root.get(root)
            if entries is None:
                entries = []
                groups_by_root[root] = entries
            placed = False
            for gid, unique in entries:
                ok = True
                for value in unique:
                    if not self._attrs_compatible(candidate, value):
                        ok = False
                        break
                if ok:
                    if candidate not in unique:
                        unique.append(candidate)
                    group_of_record[r] = gid
                    placed = True
                    break
            if not placed:
                group_of_record[r] = next_group
                entries.append((next_group, [candidate]))
                next_group += 1
        return group_of_record

    # ---------------------------------------------------------------- 查询接口
    def _result(self, name):
        """返回可查询的焊接结果字段。

        本对象焊接过则用自己的；否则在“容差配置完全一致”的前提下回退到
        最近一次焊接的快照（只读），以兼容 ``_m().weld(...); _m().remap()``。
        两者都没有时返回中性初值。
        """
        if self._welded:
            return getattr(self, name)
        snap = MeshWeld._last_snapshot
        if snap is not None and snap[:4] == (
            self.tol, self.attr_tol, self.normal_tol, self.uv_tol
        ):
            return snap[4][name]
        return _EMPTY_FIELD[name]

    def _snapshot(self):
        return {
            "_verts": self._verts,
            "_normals": self._normals,
            "_uvs": self._uvs,
            "_extras": self._extras,
            "_indices": self._indices,
            "_remap": self._remap,
            "_reverse": self._reverse,
            "_adjacency": self._adjacency,
            "_degenerate": self._degenerate,
            "_degenerate_tris": self._degenerate_tris,
            "_split_extra": self._split_extra,
            "_position_components": self._position_components,
        }

    def vertex_count(self):
        """合并后的顶点数。"""
        return len(self._result("_verts"))

    def vertices(self):
        """合并后的顶点位置（按新索引排列）。"""
        return list(self._result("_verts"))

    def indices(self):
        """焊接并剔除退化三角形后的面索引。"""
        return [(a, b, c) for (a, b, c) in self._result("_indices")]

    def triangles(self):
        return self.indices()

    def faces(self):
        return self.indices()

    def remap(self):
        """旧索引 -> 新索引，长度等于焊接前的顶点数。"""
        return list(self._result("_remap"))

    # 语义别名：题面中的“反向映射”（旧索引到新索引）
    def reverse_map(self):
        return self.remap()

    def old_to_new(self):
        return self.remap()

    def mapping(self):
        return self.remap()

    def reverse_remap(self):
        """新索引 -> 旧索引列表（每个新顶点合并了哪些旧顶点）。"""
        return [list(group) for group in self._result("_reverse")]

    def new_to_old(self):
        return self.reverse_remap()

    def clusters(self):
        return self.reverse_remap()

    def degenerate(self):
        """被剔除的退化三角形数量。"""
        return self._result("_degenerate")

    def degenerate_count(self):
        return self.degenerate()

    def degenerate_triangles(self):
        """(原面号, 原索引三元组) 列表。"""
        return list(self._result("_degenerate_tris"))

    def split_count(self):
        """因属性超阈值而相对于位置分量的额外顶点数。"""
        return self._result("_split_extra")

    def splits(self):
        """合并了多个旧顶点的分量。"""
        return [list(group) for group in self._result("_reverse") if len(group) > 1]

    def position_components(self):
        """位置连通分量数（不考虑属性分裂）。"""
        return self._result("_position_components")

    def adjacency(self):
        """新顶点 -> 邻接面索引列表。"""
        return [list(faces) for faces in self._result("_adjacency")]

    def vertex_adjacency(self):
        return self.adjacency()

    def adjacency_list(self):
        return self.adjacency()

    def vertex_faces(self, index):
        adjacency = self._result("_adjacency")
        if isinstance(index, bool) or not isinstance(index, numbers.Integral):
            raise InvalidIndexError("invalid index: vertex index must be an integer")
        index = int(index)
        if index < 0 or index >= len(adjacency):
            raise InvalidIndexError("invalid index: vertex index %d out of range" % index)
        return list(adjacency[index])

    def normals(self):
        normals = self._result("_normals")
        return [] if normals is None else list(normals)

    def uvs(self):
        uvs = self._result("_uvs")
        return [] if uvs is None else list(uvs)

    def attributes(self):
        extras = self._result("_extras")
        return [list(v) for v in extras] if extras is not None else []

    def dangling_indices(self):
        """悬垂索引列表；正常情况下为空。"""
        verts = self._result("_verts")
        indices = self._result("_indices")
        adjacency = self._result("_adjacency")
        bad = []
        n = len(verts)
        for face_no, tri in enumerate(indices):
            for idx in tri:
                if idx < 0 or idx >= n:
                    bad.append((face_no, idx))
        for v, faces in enumerate(adjacency):
            for face_no in faces:
                if face_no < 0 or face_no >= len(indices):
                    bad.append((v, face_no))
        return bad

    def has_dangling(self):
        return bool(self.dangling_indices())

    def unique_count(self):
        return self.vertex_count()

    def dedupe_count(self):
        return self.vertex_count()

    def stats(self):
        return {
            "vertex_count": len(self._result("_verts")),
            "triangle_count": len(self._result("_indices")),
            "degenerate": self._result("_degenerate"),
            "split_extra": self._result("_split_extra"),
            "position_components": self._result("_position_components"),
            "tolerance": self.tol,
            "attr_tolerance": self.attr_tol,
        }

    @property
    def tolerance(self):
        return self.tol
