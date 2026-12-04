"""meshtangent 核心 API（切线空间：多 UV 通道 + 角度加权平均 + 镜像分裂）。

实现只依赖 Python 标准库。

核心流程（每个 UV 通道独立求解）：

1. 逐面由 UV 导数解出切线（``dP/du``）与副切线（``dP/dv``）：
   对三角形两条边建立线性方程组并解 2x2 矩阵，得到面切线方向。
2. 面法线由顶点绕序叉积得到；顶点法线按面角加权平均。
3. 顶点切线按「面角」加权平均，权重归一化后和恒为 1（末项做闭包修正，
   误差远小于 1e-12）。
4. 每条顶点切线与顶点法线做 Gram-Schmidt 正交化后单位化。
   因此切线与法线点积在机器精度量级（远小于 1e-9）。
5. 镜像 UV（UV 三角形相对面绕序为负号）处按手性分组，同一顶点会输出
   多个切线顶点（``tangent vertex``），并在 ``handedness`` 中标记 +1/-1。
6. UV 退化（零面积 UV、共线 UV 等）无法由 UV 导数得到切线时，回退到
   任意与法线正交的单位基，并在 ``degenerate`` 中标记。

错误区分：

* 非法 UV（长度不符、非二元组、NaN/inf、空通道……）抛出
  :class:`InvalidUVError`。
* 非法通道号（越界、类型不对、负号……）抛出
  :class:`InvalidChannelError`。

两个异常都继承自 ``ValueError``，因此既可按 ``ValueError`` 捕获，也可按
具体类型区分。
"""

from __future__ import annotations

import math

__all__ = [
    "MeshTangent",
    "MeshTangentError",
    "InvalidUVError",
    "InvalidChannelError",
    "IllegalUVError",
    "IllegalChannelError",
    "UVError",
    "ChannelError",
]

#: UV 三角形退化判定的相对阈值：|det| <= _REL_UV_EPS * |duv1| * |duv2|
_REL_UV_EPS = 1e-12
#: 正交化后残量相对原长度低于该阈值时认为方向不可靠，走退化回退。
_REL_TANGENT_EPS = 1e-12
#: 正交性验收阈值。
ORTHO_TOL = 1e-9


class MeshTangentError(ValueError):
    """meshtangent 参数错误基类。"""


class InvalidUVError(MeshTangentError):
    """非法 UV 数据（与非法通道号可区分）。"""


class InvalidChannelError(MeshTangentError):
    """非法 UV 通道号（与非法 UV 数据可区分）。"""


# 常见别名，便于调用方按自己的命名习惯捕获。
IllegalUVError = InvalidUVError
IllegalChannelError = InvalidChannelError
UVError = InvalidUVError
ChannelError = InvalidChannelError


# ---------------------------------------------------------------------------
# 输入校验辅助
# ---------------------------------------------------------------------------

def _is_number(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def _is_seq(x):
    return isinstance(x, (list, tuple))


def _as_float(x, kind):
    if not _is_number(x):
        raise kind("illegal %s: expected a real number, got %r" % (kind.__name__, x))
    value = float(x)
    if not math.isfinite(value):
        raise kind("illegal %s: non-finite value %r" % (kind.__name__, x))
    return value


def _parse_verts(verts):
    if not _is_seq(verts) or len(verts) == 0:
        raise ValueError("invalid verts: expected a non-empty sequence of 3D points")
    out = []
    for i, p in enumerate(verts):
        if not _is_seq(p) or len(p) != 3:
            raise ValueError("invalid verts: vertex %d is not a 3-tuple" % (i,))
        x = _as_float(p[0], ValueError)
        y = _as_float(p[1], ValueError)
        z = _as_float(p[2], ValueError)
        out.append((x, y, z))
    return out


def _parse_tris(tris, nv):
    if not _is_seq(tris):
        raise ValueError("invalid tris: expected a sequence of index triples")
    out = []
    for i, t in enumerate(tris):
        if not _is_seq(t) or len(t) != 3:
            raise ValueError("invalid tris: face %d is not a 3-index triple" % (i,))
        tri = []
        for idx in t:
            if not isinstance(idx, int) or isinstance(idx, bool):
                raise ValueError("invalid tris: face %d has a non-integer index" % (i,))
            if idx < 0 or idx >= nv:
                raise ValueError(
                    "invalid tris: face %d index %d out of range [0, %d)" % (i, idx, nv)
                )
            tri.append(idx)
        out.append((tri[0], tri[1], tri[2]))
    return out


def _parse_uv_pair(p, where):
    if not _is_seq(p) or len(p) != 2:
        raise InvalidUVError("illegal UV: %s is not a (u, v) pair" % (where,))
    u = p[0]
    v = p[1]
    if not _is_number(u) or not _is_number(v):
        raise InvalidUVError("illegal UV: %s has non-numeric coordinates" % (where,))
    u = float(u)
    v = float(v)
    if not math.isfinite(u) or not math.isfinite(v):
        raise InvalidUVError("illegal UV: %s has non-finite coordinates" % (where,))
    return (u, v)


def _parse_uv_flat(flat, nv, where):
    if not _is_seq(flat):
        raise InvalidUVError("illegal UV: %s is not a sequence" % (where,))
    if len(flat) != nv:
        raise InvalidUVError(
            "illegal UV: %s has %d entries, expected %d" % (where, len(flat), nv)
        )
    return [_parse_uv_pair(p, "%s[%d]" % (where, i)) for i, p in enumerate(flat)]


def _channel_key(key):
    """把字典形式 UV 的键转成非负整数通道号；非法返回 None。"""
    if isinstance(key, int) and not isinstance(key, bool):
        return key if key >= 0 else None
    if isinstance(key, str):
        s = key.strip().lower()
        if s.startswith("uvchannel"):
            s = s[len("uvchannel"):]
        elif s.startswith("uv"):
            s = s[2:]
        elif s.startswith("channel"):
            s = s[len("channel"):]
        if s.isdigit():
            return int(s)
    return None


class _UVPack:
    """解析后的 UV 数据：通道主序的 UV、通道标识与查找表。"""

    __slots__ = ("channels", "ids", "lookup")

    def __init__(self, channels, ids, lookup):
        self.channels = channels
        self.ids = ids
        self.lookup = lookup


def _lookup_key(value):
    """用户传入的通道选择器 -> 规范化键；无法规范化时返回原值。"""
    if isinstance(value, str):
        idx = _channel_key(value)
        if idx is not None:
            return idx
    return value


def _parse_uvs(uvs, nv):
    """解析 UV，支持单通道、通道主序多通道、顶点主序多通道与映射形式。"""
    if isinstance(uvs, dict):
        if not uvs:
            raise InvalidUVError("illegal UV: no UV channels")
        channels = []
        ids = []
        lookup = {}
        for key in sorted(
            uvs,
            key=lambda k: (0, _channel_key(k), "")
            if _channel_key(k) is not None
            else (1, 0, str(k)),
        ):
            value = uvs[key]
            channels.append(_parse_uv_flat(value, nv, "channel %r" % (key,)))
            ids.append(key)
            lookup[key] = len(channels) - 1
            idx = _channel_key(key)
            if idx is not None and idx not in lookup:
                lookup[idx] = len(channels) - 1
        return _UVPack(channels, ids, lookup)

    if not _is_seq(uvs):
        raise InvalidUVError("illegal UV: expected a sequence or mapping")
    if len(uvs) == 0:
        raise InvalidUVError("illegal UV: no UV channels")

    first = uvs[0]
    if _is_number(first):
        raise InvalidUVError("illegal UV: expected (u, v) pairs, got a scalar")

    # 单通道：[(u, v), ...]
    if _is_seq(first) and len(first) == 2 and _is_number(first[0]):
        return _UVPack(
            [_parse_uv_flat(uvs, nv, "channel 0")],
            [0],
            {0: 0},
        )

    if not _is_seq(first):
        raise InvalidUVError("illegal UV: expected (u, v) pairs")

    # 区分通道主序与顶点主序：
    #   通道主序：uvs[c] 是长度 nv 的 [(u, v)] 列表；
    #   顶点主序：uvs[v] 是长度 K 的 [(u, v)] 列表（len(uvs) == nv）。
    channel_major = all(_is_seq(ch) and len(ch) == nv for ch in uvs)
    if channel_major:
        channels = [
            _parse_uv_flat(ch, nv, "channel %d" % (ci,))
            for ci, ch in enumerate(uvs)
        ]
    elif len(uvs) == nv and all(_is_seq(ch) and len(ch) >= 1 for ch in uvs):
        # 顶点主序转通道主序。
        k = len(uvs[0])
        for i, ch in enumerate(uvs):
            if len(ch) != k:
                raise InvalidUVError(
                    "illegal UV: vertex %d has %d channels, expected %d"
                    % (i, len(ch), k)
                )
        channels = [
            _parse_uv_flat([uvs[v][c] for v in range(nv)], nv, "channel %d" % (c,))
            for c in range(k)
        ]
    else:
        raise InvalidUVError(
            "illegal UV: neither channel-major (each channel of length %d) "
            "nor vertex-major (length %d with per-vertex channels)" % (nv, nv)
        )

    ids = list(range(len(channels)))
    lookup = {i: i for i in ids}
    return _UVPack(channels, ids, lookup)


def _parse_channel_arg(value, pack):
    """把通道选择器解析为通道下标；非法抛 InvalidChannelError。"""
    key = _lookup_key(value)
    try:
        return pack.lookup[key]
    except (KeyError, TypeError):
        pass
    raise InvalidChannelError(
        "illegal channel: %r out of range; available channels: %r"
        % (value, pack.ids)
    )


# ---------------------------------------------------------------------------
# 向量小工具
# ---------------------------------------------------------------------------

def _project_unit(tx, ty, tz, nx, ny, nz):
    """把向量与单位法线正交化并单位化；不可靠时返回 None。"""
    length = math.sqrt(tx * tx + ty * ty + tz * tz)
    if length <= 0.0:
        return None
    d = tx * nx + ty * ny + tz * nz
    ax = tx - d * nx
    ay = ty - d * ny
    az = tz - d * nz
    alen = math.sqrt(ax * ax + ay * ay + az * az)
    if alen <= _REL_TANGENT_EPS * length:
        return None
    return (ax / alen, ay / alen, az / alen)


def _fallback_unit(nx, ny, nz):
    """任取一个与法线正交的单位方向（退化 UV 回退）。"""
    ax = math.fabs(nx)
    ay = math.fabs(ny)
    az = math.fabs(nz)
    if ax <= ay and ax <= az:
        # axis = (1, 0, 0) -> cross(axis, n) = (0, -nz, ny)
        ux, uy, uz = 0.0, -nz, ny
    elif ay <= az:
        # axis = (0, 1, 0) -> cross(axis, n) = (nz, 0, -nx)
        ux, uy, uz = nz, 0.0, -nx
    else:
        # axis = (0, 0, 1) -> cross(axis, n) = (-ny, nx, 0)
        ux, uy, uz = -ny, nx, 0.0
    length = math.sqrt(ux * ux + uy * uy + uz * uz)
    if length == 0.0:  # 理论上不会发生；兜底
        return (1.0, 0.0, 0.0)
    return (ux / length, uy / length, uz / length)


def _normalize_weights(raw):
    """把一组角权重归一化，并保证总和恰好为 1（末项闭包修正）。"""
    if not raw:
        return (1.0,)
    total = 0.0
    for w in raw:
        total += w
    if total <= 0.0:
        return (1.0,)
    out = []
    acc = 0.0
    last = len(raw) - 1
    for i in range(last):
        x = raw[i] / total
        out.append(x)
        acc += x
    out.append(1.0 - acc)
    return tuple(out)


def _channel_index(value, n_channels):
    """（保留的便捷函数）把整数通道号校验到范围内。"""
    if isinstance(value, str):
        idx = _channel_key(value)
        if idx is None:
            raise InvalidChannelError("illegal channel: cannot parse %r" % (value,))
    elif isinstance(value, int) and not isinstance(value, bool):
        idx = value
    else:
        raise InvalidChannelError(
            "illegal channel: expected an integer, got %r" % (value,)
        )
    if idx < 0 or idx >= n_channels:
        raise InvalidChannelError(
            "illegal channel: %d out of range [0, %d)" % (idx, n_channels)
        )
    return idx


# ---------------------------------------------------------------------------
# 主体
# ---------------------------------------------------------------------------

class MeshTangent:
    """网格切线空间求解器。

    参数
    ----
    verts : 顶点序列，每项 ``(x, y, z)``。
    tris : 三角形索引序列，每项 ``(i0, i1, i2)``。
    uvs : UV 数据。支持三种形式：

        * 单通道：``[(u, v), ...]``（长度等于顶点数）；
        * 多通道（通道主序）：``[[(u, v), ...], ...]``；
        * 映射：``{0: [(u, v), ...], 1: [(u, v), ...]}``。

    channel : 可选，默认通道号；不传则为 0。
    """

    def __init__(self, verts, tris, uvs, channel=None):
        self._verts = _parse_verts(verts)
        self._nv = len(self._verts)
        self._tris = _parse_tris(tris, self._nv)
        self._uv = _parse_uvs(uvs, self._nv)
        self._n_channels = len(self._uv.channels)
        self._cache = {}
        if channel is None:
            self._default_channel = 0
        else:
            self._default_channel = _parse_channel_arg(channel, self._uv)

    # -- 基本信息 ----------------------------------------------------------

    def vertex_count(self):
        """输入顶点数。"""
        return self._nv

    def channels(self):
        """UV 通道数。"""
        return self._n_channels

    channel_count = channels

    def channel_ids(self):
        """可用通道号列表。"""
        return list(self._uv.ids)

    def uvs(self, channel=None):
        """返回指定通道的 UV 副本。"""
        c = self._resolve(channel)
        return list(self._uv.channels[c])

    # -- 核心求解 ----------------------------------------------------------

    def _resolve(self, channel):
        if channel is None:
            return self._default_channel
        return _parse_channel_arg(channel, self._uv)

    def _solve(self, channel):
        c = self._resolve(channel)
        cached = self._cache.get(c)
        if cached is not None:
            return cached

        verts = self._verts
        tris = self._tris
        uvs = self._uv.channels[c]
        nv = self._nv

        atan2 = math.atan2
        sqrt = math.sqrt
        hypot = math.hypot
        fabs = math.fabs

        # 顶点法线累加（面角加权）
        nx = [0.0] * nv
        ny = [0.0] * nv
        nz = [0.0] * nv

        # 两个手性分组的切线累加；wpos/wneg 同时充当“该分组是否存在”的标记，
        # 保存该组内各面角权重（原始值，稍后归一化）。
        px = [0.0] * nv
        py = [0.0] * nv
        pz = [0.0] * nv
        qx = [0.0] * nv
        qy = [0.0] * nv
        qz = [0.0] * nv
        wpos = [None] * nv
        wneg = [None] * nv

        for i0, i1, i2 in tris:
            x0, y0, z0 = verts[i0]
            x1, y1, z1 = verts[i1]
            x2, y2, z2 = verts[i2]

            e1x = x1 - x0
            e1y = y1 - y0
            e1z = z1 - z0
            e2x = x2 - x0
            e2y = y2 - y0
            e2z = z2 - z0

            fx = e1y * e2z - e1z * e2y
            fy = e1z * e2x - e1x * e2z
            fz = e1x * e2y - e1y * e2x
            flen = sqrt(fx * fx + fy * fy + fz * fz)
            if flen == 0.0 or not math.isfinite(flen):
                # 零面积（或数值溢出）面：无面法线，也不产生切线贡献。
                continue

            inv = 1.0 / flen
            fnx = fx * inv
            fny = fy * inv
            fnz = fz * inv

            # 三角形三个内角（几何角，用于面角加权）
            d01 = e1x * e2x + e1y * e2y + e1z * e2z
            l1sq = e1x * e1x + e1y * e1y + e1z * e1z
            l2sq = e2x * e2x + e2y * e2y + e2z * e2z
            a0 = atan2(flen, d01)
            a1 = atan2(flen, l1sq - d01)
            a2 = atan2(flen, l2sq - d01)

            # 面法线按角加权累加到顶点法线
            nx[i0] += a0 * fnx
            ny[i0] += a0 * fny
            nz[i0] += a0 * fnz
            nx[i1] += a1 * fnx
            ny[i1] += a1 * fny
            nz[i1] += a1 * fnz
            nx[i2] += a2 * fnx
            ny[i2] += a2 * fny
            nz[i2] += a2 * fnz

            # ---- 由 UV 导数解面切线 ----
            u0, v0 = uvs[i0]
            u1, v1 = uvs[i1]
            u2, v2 = uvs[i2]
            du1u = u1 - u0
            du1v = v1 - v0
            du2u = u2 - u0
            du2v = v2 - v0
            det = du1u * du2v - du2u * du1v
            luv1 = hypot(du1u, du1v)
            luv2 = hypot(du2u, du2v)

            if luv1 == 0.0 or luv2 == 0.0:
                continue
            if fabs(det) <= _REL_UV_EPS * luv1 * luv2:
                # UV 退化（零/共线展开）：该面不提供切线方向。
                continue

            inv_det = 1.0 / det
            tx = (e1x * du2v - e2x * du1v) * inv_det
            ty = (e1y * du2v - e2y * du1v) * inv_det
            tz = (e1z * du2v - e2z * du1v) * inv_det
            tlen = sqrt(tx * tx + ty * ty + tz * tz)
            if tlen == 0.0 or not (math.isfinite(tx) and math.isfinite(ty)
                                   and math.isfinite(tz)):
                continue
            # 面切线方向（单位化后参与角度加权平均）
            tx /= tlen
            ty /= tlen
            tz /= tlen

            positive = det > 0.0

            for idx, ang in ((i0, a0), (i1, a1), (i2, a2)):
                if ang <= 0.0:
                    continue
                if positive:
                    px[idx] += ang * tx
                    py[idx] += ang * ty
                    pz[idx] += ang * tz
                    lst = wpos[idx]
                    if lst is None:
                        wpos[idx] = [ang]
                    else:
                        lst.append(ang)
                else:
                    qx[idx] += ang * tx
                    qy[idx] += ang * ty
                    qz[idx] += ang * tz
                    lst = wneg[idx]
                    if lst is None:
                        wneg[idx] = [ang]
                    else:
                        lst.append(ang)

        # ---- 顶点法线单位化（零向量回退到 +Z）----
        for i in range(nv):
            ln = sqrt(nx[i] * nx[i] + ny[i] * ny[i] + nz[i] * nz[i])
            if ln > 0.0 and math.isfinite(ln):
                inv = 1.0 / ln
                nx[i] *= inv
                ny[i] *= inv
                nz[i] *= inv
            else:
                nx[i] = 0.0
                ny[i] = 0.0
                nz[i] = 1.0

        # ---- 组装切线顶点（镜像 UV 处按手性分裂）----
        out_t = []
        out_n = []
        out_b = []
        out_h = []
        out_w = []
        out_map = []
        degenerate = []

        for i in range(nv):
            n = (nx[i], ny[i], nz[i])
            made = False

            if wpos[i] is not None:
                t = _project_unit(px[i], py[i], pz[i], n[0], n[1], n[2])
                deg = t is None
                if deg:
                    t = _fallback_unit(n[0], n[1], n[2])
                out_t.append(t)
                out_n.append(n)
                out_b.append((
                    (n[1] * t[2] - n[2] * t[1]),
                    (n[2] * t[0] - n[0] * t[2]),
                    (n[0] * t[1] - n[1] * t[0]),
                ))
                out_h.append(1)
                out_w.append(_normalize_weights(wpos[i]))
                out_map.append(i)
                if deg:
                    degenerate.append(len(out_t) - 1)
                made = True

            if wneg[i] is not None:
                t = _project_unit(qx[i], qy[i], qz[i], n[0], n[1], n[2])
                deg = t is None
                if deg:
                    t = _fallback_unit(n[0], n[1], n[2])
                out_t.append(t)
                out_n.append(n)
                # 左手系：副切线取 N x T 的反向
                cx = n[1] * t[2] - n[2] * t[1]
                cy = n[2] * t[0] - n[0] * t[2]
                cz = n[0] * t[1] - n[1] * t[0]
                out_b.append((-cx, -cy, -cz))
                out_h.append(-1)
                out_w.append(_normalize_weights(wneg[i]))
                out_map.append(i)
                if deg:
                    degenerate.append(len(out_t) - 1)
                made = True

            if not made:
                # 所有相邻面 UV 都退化：回退到任意正交基并标记。
                t = _fallback_unit(n[0], n[1], n[2])
                out_t.append(t)
                out_n.append(n)
                out_b.append((
                    (n[1] * t[2] - n[2] * t[1]),
                    (n[2] * t[0] - n[0] * t[2]),
                    (n[0] * t[1] - n[1] * t[0]),
                ))
                out_h.append(1)
                out_w.append((1.0,))
                out_map.append(i)
                degenerate.append(len(out_t) - 1)

        flags = [False] * len(out_t)
        for idx in degenerate:
            flags[idx] = True

        result = {
            "tangents": out_t,
            "normals": out_n,
            "bitangents": out_b,
            "handedness": out_h,
            "degenerate": degenerate,
            "degenerate_flags": flags,
            "weights": out_w,
            "vertex_map": out_map,
        }
        self._cache[c] = result
        return result

    # -- 访问接口 ----------------------------------------------------------

    def tangents(self, channel=None):
        """逐切线顶点的单位切线（列表，元素为 ``(x, y, z)``）。"""
        return list(self._solve(channel)["tangents"])

    def normals(self, channel=None):
        """逐切线顶点的单位法线。"""
        return list(self._solve(channel)["normals"])

    def bitangents(self, channel=None):
        """逐切线顶点的副切线（已按手性定向）。"""
        return list(self._solve(channel)["bitangents"])

    def handedness(self, channel=None):
        """逐切线顶点的手性：右手 UV 为 ``1``，镜像 UV 为 ``-1``。"""
        return list(self._solve(channel)["handedness"])

    chirality = handedness

    def degenerate(self, channel=None):
        """退化 UV 回退的切线顶点索引列表。"""
        return list(self._solve(channel)["degenerate"])

    def degenerate_flags(self, channel=None):
        """逐切线顶点的退化标记（``True`` 表示回退到任意正交基）。"""
        return list(self._solve(channel)["degenerate_flags"])

    is_degenerate = degenerate_flags

    def weights(self, channel=None):
        """逐切线顶点的面角权重（每项之和为 1）。"""
        return [list(w) for w in self._solve(channel)["weights"]]

    def weight_sums(self, channel=None):
        """逐切线顶点的权重和（应恒为 1）。"""
        out = []
        for w in self._solve(channel)["weights"]:
            total = 0.0
            for x in w:
                total += x
            out.append(total)
        return out

    def max_weight_error(self, channel=None):
        """权重和与 1 的最大偏差。"""
        worst = 0.0
        for w in self._solve(channel)["weights"]:
            total = 0.0
            for x in w:
                total += x
            err = math.fabs(total - 1.0)
            if err > worst:
                worst = err
        return float(worst)

    def vertex_map(self, channel=None):
        """切线顶点 -> 输入顶点索引的映射。"""
        return list(self._solve(channel)["vertex_map"])

    source_index = vertex_map
    origins = vertex_map

    def tangent_count(self, channel=None):
        """切线顶点数（镜像 UV 分裂后会大于输入顶点数）。"""
        return len(self._solve(channel)["tangents"])

    def splits(self, channel=None):
        """因镜像 UV 被分裂的输入顶点索引列表。"""
        vm = self._solve(channel)["vertex_map"]
        seen = {}
        for idx in vm:
            seen[idx] = seen.get(idx, 0) + 1
        return sorted(i for i, cnt in seen.items() if cnt > 1)

    split_vertices = splits
    mirrored = splits

    def dot_products(self, channel=None):
        """逐切线顶点 ``tangent · normal`` 的绝对值。"""
        data = self._solve(channel)
        out = []
        for t, n in zip(data["tangents"], data["normals"]):
            out.append(math.fabs(t[0] * n[0] + t[1] * n[1] + t[2] * n[2]))
        return out

    def max_dot(self, channel=None):
        """逐切线顶点 ``|tangent · normal|`` 的最大值。"""
        data = self._solve(channel)
        worst = 0.0
        for t, n in zip(data["tangents"], data["normals"]):
            d = math.fabs(t[0] * n[0] + t[1] * n[1] + t[2] * n[2])
            if d > worst:
                worst = d
        return float(worst)

    def orthogonal(self, channel=None):
        """所有切线是否都与法线正交（阈值 1e-9）。"""
        return self.max_dot(channel) <= ORTHO_TOL

    # -- 便捷视图 ----------------------------------------------------------

    def axis(self, index, channel=None):
        """取第 ``index`` 个切线顶点的 ``(tangent, normal, bitangent, handedness)``。"""
        data = self._solve(channel)
        i = int(index)
        if i < 0 or i >= len(data["tangents"]):
            raise IndexError("tangent index %d out of range" % (i,))
        return (
            data["tangents"][i],
            data["normals"][i],
            data["bitangents"][i],
            data["handedness"][i],
        )

    def frame(self, index, channel=None):
        """``axis`` 的别名：单个切线顶点的完整标架。"""
        return self.axis(index, channel)

    def frames(self, channel=None):
        """逐切线顶点的 ``(tangent, normal, bitangent, handedness)`` 列表。"""
        data = self._solve(channel)
        return [
            (t, n, b, h)
            for t, n, b, h in zip(
                data["tangents"],
                data["normals"],
                data["bitangents"],
                data["handedness"],
            )
        ]

    def per_vertex(self, values, channel=None):
        """把逐切线顶点的值折叠回逐输入顶点（分裂顶点取首个，无符号冲突）。

        ``values`` 可以是 ``tangents``/``normals``/``bitangents``/``handedness``/
        ``degenerate_flags`` 的任意一个列表，缺省使用当前通道解。
        """
        if isinstance(values, str):
            data = self._solve(channel)
            try:
                values = data[values]
            except KeyError:
                raise ValueError("unknown field %r" % (values,)) from None
        else:
            data = self._solve(channel)
        vm = data["vertex_map"]
        out = [None] * self._nv
        for val, src in zip(values, vm):
            if out[src] is None:
                out[src] = val
        return out

    def vertex_tangents(self, channel=None):
        """逐输入顶点的切线（分裂顶点取首个切线顶点）。"""
        return self.per_vertex("tangents", channel)

    def vertex_normals(self, channel=None):
        """逐输入顶点的法线。"""
        return self.per_vertex("normals", channel)

    def vertex_handedness(self, channel=None):
        """逐输入顶点的手性（仅当该顶点未被分裂时有唯一值）。"""
        return self.per_vertex("handedness", channel)

    def vertex_degenerate(self, channel=None):
        """逐输入顶点的退化标记。"""
        return self.per_vertex("degenerate_flags", channel)

    def vertex_weights(self, channel=None):
        """逐输入顶点的面角权重（分裂顶点取首个分组）。"""
        return self.per_vertex("weights", channel)
