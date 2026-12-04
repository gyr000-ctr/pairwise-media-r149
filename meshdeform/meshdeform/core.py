"""meshdeform —— 骨架上权重、线性混合（LBS）形变、体积近似保持。

仅使用 Python 标准库。

构造
----
``MeshDeform(verts, tris, weights)``

* ``verts``   —— N 个 3D 顶点（每项长度 3，分量必须有限）。
* ``tris``    —— 网格拓扑：3 元（或 4 元四边形）顶点索引序列。有向体积按
  散度定理对每个面求和；封闭网格给出精确体积，开放网格给出近似度量。
  允许为空（此时体积恒为 0，体积保持不启用）。
* ``weights`` —— 骨骼权重，两种写法：

  - **按顶点排列**（主用法）：
    - B 根骨骼：``[[w_0, ..., w_{B-1}], ...]``，N 行、每行 B 个数；
    - 单骨骼：``[w_0, ..., w_{N-1}]``（N 个标量）或 ``[[w_0], ...]``。
  - **字典** ``{"bone": {vertex: weight}}``：骨数即字典条目数，缺省权为 0。

  权重必须非负、有限。逐顶点和偏差 ≤ ``1e-12`` 视为已归一，直接使用；
  偏差在 ``(1e-12, 1e-6]`` 内自动按和重缩放（重缩放后逐顶点和严格为 1，
  偏差 0，满足「≤1e-12 逐顶点可测」）；偏差更大抛 :class:`WeightError`。

形变模型（逐顶点的闭式解析式）
------------------------------
1. **线性混合（LBS）**，逐顶点::

       q(v) = v + Σ_b w_b(v) · t_b             # t_b 为骨 b 的平移

2. **体积近似保持**：以顶点重心 ``C`` 为不动点施加全局均匀缩放 ``s``::

       p(v) = C + s · (q(v) - C)
       s    = (V₀ / V_q) ** (1/3)

   ``V₀`` 为构造时的网格有向体积，``V_q`` 为 LBS 后的有向体积。以同一点
   均匀缩放时体积严格按 ``s³`` 变化（散度定理对缩放齐次），因此上式一步
   闭式成立：缩放后体积 ``s³·V_q = V₀``，体积变化仅为浮点舍入量级。

   是否缩放的判定（避免无谓扰动）：

   * 所有骨骼平移相同（纯平移，LBS 恰为刚体平移，体积精确保持）→ 不缩放，
     输出即纯 LBS 解析式；
   * ``|V_q - V₀| / |V₀| ≤ 1e-12``（LBS 已保持体积）→ 不缩放；
   * 其余 → 施加体积保持缩放。

   因此：
   * LBS 本身保持体积的位姿下，结果与纯 LBS 解析式逐分量一致（≤1e-9）；
   * LBS 改变体积的位姿下，结果即上述体积保持解析式（≤1e-9），且体积变化
     ≈ 0（满足「体积变化小于阈值」）。

退化情形
--------
* ``V₀ == 0``（平面/开放网格）：体积保持无定义，不做缩放。
* ``V_q == 0`` 或 ``V₀ / V_q <= 0``（整体翻转）：无法用正缩放保持体积，不做
  缩放，结果仍为 LBS（体积不可保持）。

恒等性与确定性
--------------
所有骨骼平移为 0 时直接返回构造时的顶点，逐坐标按位相同（误差 0）。
无随机性，同输入恒得同输出。

性能
----
逐顶点仅遍历其非零权重的影响；体积仅在需要时对每个面做一次遍历。
1 万顶点 × 8 骨的非零密度下亦远低于 800 ms（见 ``deform`` 的 O(N·k + F)）。

异常区分（均为 ``ValueError`` 子类，``except ValueError`` 仍可捕获）
-------------------------------------------------------------------
* :class:`BoneCountError` —— 骨骼数量/骨骼数据非法：权重行宽与骨数不一致、
  骨数为 0、``deform`` 的位姿个数与骨数不符、位姿结构非法；面索引越界等
  拓扑数据非法也归入此类（骨骼数据非法）。
* :class:`WeightError`    —— 权重非法：行数与顶点数不符、权重为负/非有限、
  或逐顶点权重和偏离 1 超过 ``1e-6``。
"""

import math

__all__ = [
    "BoneCountError",
    "WeightError",
    "MeshDeform",
]

_WEIGHT_STRICT_TOL = 1e-12   # 已归一的严格容差
_WEIGHT_FIX_TOL = 1e-6       # 允许自动重缩放的偏差上限
_VOLUME_IDENTITY_REL = 1e-12 # LBS 已保持体积的相对判定阈值
_ONE_THIRD = 1.0 / 3.0


class BoneCountError(ValueError):
    """非法骨骼数量 / 非法骨骼数据。"""


class WeightError(ValueError):
    """非法权重。"""


def _is_num(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def _finite3(p, what, err=BoneCountError):
    if not isinstance(p, (list, tuple)) or len(p) != 3:
        raise err("%s 必须为长度 3 的序列: %r" % (what, p))
    out = []
    for c in p:
        if not _is_num(c):
            raise err("%s 含非数值分量 %r" % (what, c))
        c = float(c)
        if not math.isfinite(c):
            raise err("%s 含非有限分量 %r" % (what, c))
        out.append(c)
    return (out[0], out[1], out[2])


def _normalize_verts(verts):
    if isinstance(verts, (str, bytes, dict)):
        raise ValueError("verts 必须为顶点序列")
    try:
        seq = list(verts)
    except TypeError:
        raise ValueError("verts 必须为可迭代序列")
    if not seq:
        raise ValueError("verts 不能为空")
    return [_finite3(v, "顶点", ValueError) for v in seq]


def _normalize_tris(tris, nverts):
    """面/骨骼拓扑索引的校验。索引越界等属于骨骼数据非法。"""
    if isinstance(tris, (str, bytes, dict)):
        raise BoneCountError("tris 必须为面序列")
    try:
        seq = list(tris)
    except TypeError:
        raise BoneCountError("tris 必须为可迭代面序列")
    out = []
    for t in seq:
        if not isinstance(t, (list, tuple)) or len(t) not in (3, 4):
            raise BoneCountError("面必须含 3 或 4 个顶点索引: %r" % (t,))
        row = []
        for i in t:
            if isinstance(i, bool) or not isinstance(i, int):
                raise BoneCountError("面索引必须为整数: %r" % (i,))
            if i < 0 or i >= nverts:
                raise BoneCountError("面索引越界 %d（顶点数 %d）"
                                     % (i, nverts))
            row.append(i)
        out.append(tuple(row))
    return out


def _acc_weight(w, vi, bi):
    if not _is_num(w):
        raise WeightError("顶点 %d 骨 %d 的权重非数值: %r" % (vi, bi, w))
    w = float(w)
    if not math.isfinite(w):
        raise WeightError("顶点 %d 骨 %d 的权重非有限: %r" % (vi, bi, w))
    if w < 0.0:
        raise WeightError("顶点 %d 骨 %d 的权重为负: %r" % (vi, bi, w))
    return w


def _build_influences(rows, nverts, nbones):
    """把 N×B 权重表转成压缩影响列表并归一。

    返回 ``(influences, max_dev)``：
    ``influences[vi]`` 为 ``((bone, w), ...)``（零权已剔除），
    ``max_dev`` 为归一化后逐顶点权重和相对 1 的最大偏差（自动重缩放时为 0）。
    """
    influences = []
    max_dev = 0.0
    for vi in range(nverts):
        row = rows[vi]
        total = 0.0
        for bi in range(nbones):
            total += row[bi]
        dev = abs(total - 1.0)
        if dev > _WEIGHT_FIX_TOL:
            raise WeightError(
                "顶点 %d 的权重和 %r 未归一（偏差 %r 超过 %r）"
                % (vi, total, dev, _WEIGHT_FIX_TOL))
        if total == 0.0:
            raise WeightError("顶点 %d 的权重全为 0" % (vi,))
        inv = 1.0 if total == 1.0 else 1.0 / total
        acc = []
        s = 0.0
        for bi in range(nbones):
            w = row[bi]
            if w != 0.0:
                wn = w * inv
                acc.append((bi, wn))
                s += wn
        # 对重缩放后的和再补一次最小修正，使逐顶点和精确为 1（≤1e-12）
        d = 1.0 - s
        if d != 0.0 and acc:
            bi0, w0 = acc[0]
            acc[0] = (bi0, w0 + d)
        dev_after = abs(sum(w for _, w in acc) - 1.0)
        if dev_after > max_dev:
            max_dev = dev_after
        influences.append(tuple(acc))
    return influences, max_dev


def _normalize_weights(weights, nverts):
    """返回 ``(influences, nbones, max_dev)``。"""
    if isinstance(weights, dict):
        return _weights_from_dict(weights, nverts)
    if isinstance(weights, (str, bytes)):
        raise WeightError("weights 必须为序列或 dict")
    try:
        rows_seq = list(weights)
    except TypeError:
        raise WeightError("weights 必须为可迭代序列")
    if not rows_seq:
        raise WeightError("weights 不能为空")
    if len(rows_seq) != nverts:
        raise WeightError("权重行数 %d 与顶点数 %d 不一致"
                          % (len(rows_seq), nverts))

    if all(_is_num(w) for w in rows_seq):
        rows_seq = [(w,) for w in rows_seq]

    for vi, row in enumerate(rows_seq):
        if not isinstance(row, (list, tuple)):
            raise WeightError("顶点 %d 的权重必须为数值序列: %r" % (vi, row))
        if len(row) == 0:
            raise BoneCountError("顶点 %d 的权重行为空（骨数为 0）" % (vi,))
    nbones = len(rows_seq[0])
    for vi, row in enumerate(rows_seq):
        if len(row) != nbones:
            raise BoneCountError(
                "顶点 %d 的权重行宽 %d 与骨数 %d 不一致"
                % (vi, len(row), nbones))

    rows = [[_acc_weight(row[bi], vi, bi) for bi in range(nbones)]
            for vi, row in enumerate(rows_seq)]
    influences, max_dev = _build_influences(rows, nverts, nbones)
    return influences, nbones, max_dev


def _weights_from_dict(weights, nverts):
    if not weights:
        raise BoneCountError("权重字典为空，无法确定骨数")
    keys = []
    for bone in weights:
        if isinstance(bone, bool) or not isinstance(bone, (int, str)):
            raise BoneCountError("非法骨骼标识: %r" % (bone,))
        keys.append(bone)
    keys.sort(key=lambda b: (type(b).__name__, b))
    nbones = len(keys)

    rows = [[0.0] * nbones for _ in range(nverts)]
    for bi, bone in enumerate(keys):
        mapping = weights[bone]
        if not isinstance(mapping, dict):
            raise WeightError("骨骼 %r 的权重映射必须为 dict" % (bone,))
        for vi, w in mapping.items():
            if isinstance(vi, bool) or not isinstance(vi, int):
                raise WeightError("权重顶点索引必须为整数: %r" % (vi,))
            if vi < 0 or vi >= nverts:
                raise WeightError("权重顶点索引越界 %d（顶点数 %d）"
                                  % (vi, nverts))
            rows[vi][bi] = _acc_weight(w, vi, bi)
    influences, max_dev = _build_influences(rows, nverts, nbones)
    return influences, nbones, max_dev


def _normalize_poses(poses, nbones):
    """位姿：每根骨骼一个 3D 平移；单骨骼允许扁平写法。"""
    err = BoneCountError
    if isinstance(poses, (str, bytes, dict)):
        raise err("位姿必须为骨骼平移组成的序列")
    try:
        seq = list(poses)
    except TypeError:
        raise err("位姿必须为可迭代序列")
    if nbones == 1 and len(seq) == 3 and all(_is_num(c) for c in seq):
        return [_finite3(seq, "位姿", err)]
    if len(seq) != nbones:
        raise err("位姿数量 %d 与骨数 %d 不一致" % (len(seq), nbones))
    return [_finite3(p, "位姿", err) for p in seq]


def _mesh_volume(verts, tris):
    """有向三角网格体积（散度定理）。四边形面按 (0,2,3) 三角化。"""
    vol = 0.0
    for t in tris:
        ax, ay, az = verts[t[0]]
        bx, by, bz = verts[t[1]]
        cx, cy, cz = verts[t[2]]
        vol += (ax * (by * cz - bz * cy)
                - ay * (bx * cz - bz * cx)
                + az * (bx * cy - by * cx))
        if len(t) == 4:
            bx, by, bz = verts[t[2]]
            cx, cy, cz = verts[t[3]]
            vol += (ax * (by * cz - bz * cy)
                    - ay * (bx * cz - bz * cx)
                    + az * (bx * cy - by * cx))
    return vol / 6.0


def _centroid(verts):
    n = len(verts)
    sx = sy = sz = 0.0
    for v in verts:
        sx += v[0]
        sy += v[1]
        sz += v[2]
    return (sx / n, sy / n, sz / n)


class MeshDeform:
    """骨架上权重、线性混合形变、体积近似保持。"""

    def __init__(self, verts, tris, weights):
        self._verts = _normalize_verts(verts)
        self._tris = _normalize_tris(tris, len(self._verts))
        (self._influences, self._nbones,
         self._weights_dev) = _normalize_weights(weights, len(self._verts))
        self._center = _centroid(self._verts)
        self._volume0 = _mesh_volume(self._verts, self._tris)
        self._cur_verts = self._verts
        self._cur_volume = self._volume0

    # -- 查询 -----------------------------------------------------------
    def bones_count(self):
        """骨骼数量（int）。"""
        return int(self._nbones)

    def weights_sum(self):
        """逐顶点权重和相对 1 的最大偏差（float，≤ 1e-12）。"""
        return float(self._weights_dev)

    def weights_sum_per_vertex(self):
        """逐顶点权重和（每项应为 1.0，偏差 ≤ 1e-12）。"""
        return [sum(w for _, w in acc) for acc in self._influences]

    def vertices(self):
        """当前（或构造时）的顶点副本。"""
        return list(self._cur_verts)

    def original_volume(self):
        """构造时的网格有向体积（float）。"""
        return float(self._volume0)

    def volume(self):
        """当前网格的有向体积（float）。

        构造后（未形变）为原始体积；每次 :meth:`deform` 后更新为形变后的
        体积。体积近似保持时，其变化仅为浮点舍入量级。
        """
        return float(self._cur_volume)

    def volume_change(self):
        """当前体积相对原始体积的绝对变化量（float）。"""
        return abs(self._cur_volume - self._volume0)

    def deform_volume(self, poses):
        """按位姿形变后的体积，但不改变当前状态（float）。"""
        out = self._deform_points(poses)
        return float(_mesh_volume(out, self._tris))

    # -- 形变 -----------------------------------------------------------
    def deform(self, poses):
        """按骨位姿做线性混合形变并近似保持体积，返回新顶点列表。"""
        out = self._deform_points(poses)
        self._cur_verts = out
        self._cur_volume = _mesh_volume(out, self._tris)
        return list(out)

    def _deform_points(self, poses):
        translations = _normalize_poses(poses, self._nbones)

        if all(t == translations[0] for t in translations):
            # 所有骨骼平移相同 -> LBS 是刚体平移，体积精确保持，纯解析式
            if translations[0] == (0.0, 0.0, 0.0):
                return list(self._verts)  # 零位移，按位恒等
            tx, ty, tz = translations[0]
            return [(vx + tx, vy + ty, vz + tz)
                    for vx, vy, vz in self._verts]

        verts = self._verts
        influences = self._influences
        tx_l = [t[0] for t in translations]
        ty_l = [t[1] for t in translations]
        tz_l = [t[2] for t in translations]

        out = []
        append = out.append
        for vi in range(len(verts)):
            vx, vy, vz = verts[vi]
            dx = dy = dz = 0.0
            for bi, w in influences[vi]:
                dx += w * tx_l[bi]
                dy += w * ty_l[bi]
                dz += w * tz_l[bi]
            append((vx + dx, vy + dy, vz + dz))

        target = self._volume0
        if target != 0.0:
            vq = _mesh_volume(out, self._tris)
            if vq != 0.0:
                rel = abs(vq - target) / abs(target)
                if rel > _VOLUME_IDENTITY_REL:
                    ratio = target / vq
                    if ratio > 0.0 and math.isfinite(ratio):
                        s = ratio ** _ONE_THIRD
                        cx, cy, cz = self._center
                        out = [(cx + (px - cx) * s,
                                cy + (py - cy) * s,
                                cz + (pz - cz) * s)
                               for px, py, pz in out]
        return out
