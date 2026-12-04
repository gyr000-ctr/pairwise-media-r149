"""meshlodmerge 核心 API：空间簇聚类 LOD 合并（仅使用 Python 标准库）。

算法概述
--------
1. 边界顶点不参与任何聚类，原样（精确坐标）保留在每一级 LOD 中。
2. 非边界顶点按 *均匀空间网格* 计算整数格键，按 ``(格键, 原始索引)`` 做
   确定性全序排序（一种空间填充序：同格及相邻格的顶点在序列中相邻，
   即“按空间簇合并”），并先聚成不跨格键边界的“空间单元”——重合点因此
   永不被拆散或与远处点混并。
3. 把连续空间单元归并为 q 个簇（单元数不足下限 r 时才在单元内按索引
   中位数确定性分裂），每个簇用其成员坐标的算术平均值（质心）替代。
   目标 ``target = max(r, ceil(m/2))``，其中 m 为当前非边界顶点数、
   r 为含当前级的剩余层数；有效簇数满足 r <= q <= target <= m-1，且
   每个簇至少含一个顶点。因此 *构造性保证* 每级输出 r <= q < m 个顶点：
   严格递减，且为后续层级留足顶点，整条层级链可行。
4. 全部迭代按整数格键/索引的确定顺序进行，浮点求和顺序固定，
   同输入必然同输出。
"""

import heapq
import math

__all__ = [
    "MeshLodMerge",
    "MeshLodError",
    "LevelCountError",
    "ClusterSizeError",
    "MeshDataError",
]


class MeshLodError(ValueError):
    """所有 LOD 相关错误的基类（本身仍是 ValueError）。"""


class LevelCountError(MeshLodError):
    """非法（或对当前网格不可行的）层级数。"""


class ClusterSizeError(MeshLodError):
    """非法簇尺寸参数。"""


class MeshDataError(MeshLodError):
    """非法网格数据（顶点、三角形索引或边界索引）。"""


def _is_real(x):
    """有限的 int/float（排除 bool、NaN、Inf）。"""
    return type(x) in (int, float) and not isinstance(x, bool) and math.isfinite(x)


class MeshLodMerge:
    """基于空间簇聚类的 LOD 合并器。

    参数
    ----
    verts: 非空的 ``[(x, y, z), ...]`` 序列，坐标必须为有限数值。
    tris:  ``[(i, j, k), ...]`` 三角形索引序列，索引必须落在顶点范围内。
    levels: 要生成的 LOD 层级数，必须为正整数；第 0 级即已比原始网格稀疏。
    boundary: 边界顶点索引序列（可选）。边界顶点永不参与合并，其坐标
              逐顶点、精确保留在每一级中。
    cluster_size: 可选的固定空间网格边长（正数），用于决定空间排序的
              网格分辨率；缺省使用按点数自适应的解析式网格。传入非法
              值时抛出 :class:`ClusterSizeError`，与
              :class:`LevelCountError` 可区分。
    """

    def __init__(self, verts, tris, levels, boundary=None, cluster_size=None):
        # ---- 校验层级数 ----
        if type(levels) is not int or levels < 1:
            raise LevelCountError(
                "levels 必须为正整数，实际为 %r" % (levels,)
            )

        # ---- 校验顶点 ----
        if not isinstance(verts, (list, tuple)) or len(verts) == 0:
            raise MeshDataError("verts 必须为非空序列")
        n = len(verts)
        pts = []
        for i, v in enumerate(verts):
            if not isinstance(v, (list, tuple)) or len(v) != 3:
                raise MeshDataError("顶点 %d 必须是三分量序列" % i)
            coords = []
            for c in v:
                if not _is_real(c):
                    raise MeshDataError(
                        "顶点 %d 含有非数值或非有限坐标（NaN/Inf 非法）" % i
                    )
                coords.append(float(c))
            pts.append((coords[0], coords[1], coords[2]))

        # ---- 校验三角形索引 ----
        if not isinstance(tris, (list, tuple)):
            raise MeshDataError("tris 必须为索引三元组序列")
        for ti, tri in enumerate(tris):
            if not isinstance(tri, (list, tuple)) or len(tri) != 3:
                raise MeshDataError("三角形 %d 必须含 3 个索引" % ti)
            for idx in tri:
                if type(idx) is not int or idx < 0 or idx >= n:
                    raise MeshDataError(
                        "三角形 %d 含越界索引 %r（顶点数 %d）" % (ti, idx, n)
                    )

        # ---- 校验边界索引 ----
        if boundary is None:
            boundary = []
        if not isinstance(boundary, (list, tuple)):
            raise MeshDataError("boundary 必须为顶点索引序列")
        bset = set()
        for b in boundary:
            if type(b) is not int or b < 0 or b >= n:
                raise MeshDataError("边界索引 %r 越界（顶点数 %d）" % (b, n))
            bset.add(b)
        boundary_idx = sorted(bset)

        # ---- 校验簇尺寸 ----
        if cluster_size is not None:
            if not _is_real(cluster_size) or cluster_size <= 0:
                raise ClusterSizeError(
                    "cluster_size 必须为有限正数，实际为 %r" % (cluster_size,)
                )
            cluster_size = float(cluster_size)

        self._n = n
        self._pts = pts
        self._boundary_idx = boundary_idx
        self._boundary_pos = [pts[i] for i in boundary_idx]
        self._levels = levels
        self._cluster_size = cluster_size

        self._built = False
        self._lod = []
        self._counts = []
        self._per_level_errors = []
        self._rmse = 0.0

    # ------------------------------------------------------------------
    # 几何/网格原语
    # ------------------------------------------------------------------
    @staticmethod
    def _bbox(points):
        minx = miny = minz = math.inf
        maxx = maxy = maxz = -math.inf
        for x, y, z in points:
            if x < minx:
                minx = x
            if y < miny:
                miny = y
            if z < minz:
                minz = z
            if x > maxx:
                maxx = x
            if y > maxy:
                maxy = y
            if z > maxz:
                maxz = z
        return (minx, miny, minz), (maxx - minx, maxy - miny, maxz - minz)

    @staticmethod
    def _fine_key(p, lo, spans, k):
        """每轴 k 桶自适应网格的整数格键，钳制到 [0, k-1]。"""
        key = []
        for a in range(3):
            span = spans[a]
            if span == 0.0:
                key.append(0)
            else:
                q = int(math.floor((p[a] - lo[a]) / (span / k)))
                if q < 0:
                    q = 0
                elif q >= k:
                    q = k - 1
                key.append(q)
        return (key[0], key[1], key[2])

    @staticmethod
    def _fixed_key(p, lo, h):
        """固定边长 h 网格的整数格键。"""
        return (
            int(math.floor((p[0] - lo[0]) / h)),
            int(math.floor((p[1] - lo[1]) / h)),
            int(math.floor((p[2] - lo[2]) / h)),
        )

    def _cluster_once(self, points, r):
        """对当前点集做一次空间簇合并。

        返回 (质心列表, 簇内位移平方和, 参与计数)。
        构造性保证：r <= 质心数 < len(points)。

        两阶段：先按整数格键把点聚成有序“空间单元”（同键/重合点永不被
        拆开）；再把连续单元归并为目标簇数；仅当单元数少于下限时，才在
        单元内按索引中位数分裂（重合点分裂产生的是全等质心，误差仍为 0）。
        """
        m = len(points)
        # 目标簇数：优先减半，且不少于为后续层级留足顶点所需的下限 r
        target = max(r, (m + 1) // 2)
        # 前置可行性 r <= m-1 蕴含 target <= m-1
        if not (r <= target < m):  # 防御性校验，正常输入不会触发
            raise LevelCountError(
                "目标簇数 %d 不满足 %d <= q < %d" % (target, r, m)
            )

        lo, spans = self._bbox(points)
        if self._cluster_size is not None:
            keys = [self._fixed_key(p, lo, self._cluster_size) for p in points]
        else:
            k = 1 << (m - 1).bit_length()  # 每轴桶数，2 的幂且 >= m
            keys = [self._fine_key(p, lo, spans, k) for p in points]

        # 确定性空间填充序：先按整数格键、同格再按原索引
        order = sorted(range(m), key=lambda i: (keys[i], i))

        # ---- 阶段 1：聚成空间单元（全局序上的连续切片 [s,e)）----
        cells = []
        s = 0
        while s < m:
            e = s + 1
            ks = keys[order[s]]
            while e < m and keys[order[e]] == ks:
                e += 1
            cells.append((s, e))
            s = e
        c = len(cells)

        # 有效目标簇数：单元足够时不超过单元数（重合点不被人为复制）；
        # 单元不足下限时才接受单元内分裂。
        q = min(target, c) if c >= r else r

        # ---- 阶段 2a：单元数 >= q，连续归并为 q 个非空组 ----
        if c >= q:
            groups = []
            ci = 0
            for g in range(q):
                end_cell = (g + 1) * c // q
                start = cells[ci][0]
                end = cells[end_cell - 1][1]
                groups.append((start, end))
                ci = end_cell
        else:
            # ---- 阶段 2b：单元数 < q，最大组中位数分裂，直到恰有 q 组 ----
            # 纯堆维护存活切片 (-size, start, end)，无线性 remove；
            # size 相同时取较小 start，全序确定。
            heap = [(-(e - s), s, e) for (s, e) in cells]
            heapq.heapify(heap)
            while len(heap) < q:
                _neg, s, e = heapq.heappop(heap)
                mid = (s + e) // 2  # 成员按索引有序，中位数分裂确定
                heapq.heappush(heap, (-(mid - s), s, mid))
                heapq.heappush(heap, (-(e - mid), mid, e))
            groups = sorted(((s, e) for _n, s, e in heap),
                            key=lambda se: se[0])

        # ---- 折叠为质心（组按空间序，成员按全局序，求和顺序确定）----
        centroids = []
        sum_sq = 0.0
        count = 0
        for s, e in groups:
            sx = sy = sz = 0.0
            for pos in range(s, e):
                p = points[order[pos]]
                sx += p[0]
                sy += p[1]
                sz += p[2]
            mc = e - s
            cen = (sx / mc, sy / mc, sz / mc)
            centroids.append(cen)
            for pos in range(s, e):
                p = points[order[pos]]
                dx = p[0] - cen[0]
                dy = p[1] - cen[1]
                dz = p[2] - cen[2]
                sum_sq += dx * dx + dy * dy + dz * dz
                count += 1
        return centroids, sum_sq, count

    # ------------------------------------------------------------------
    # 构建与查询
    # ------------------------------------------------------------------
    def build(self):
        """构建 LOD 层级，返回 ``levels`` 个顶点列表组成的列表。"""
        bset = set(self._boundary_idx)
        # 初始非边界顶点，按原始索引顺序，确定
        current = [p for i, p in enumerate(self._pts) if i not in bset]
        m = len(current)

        # 每级至少合并一次、最后至少剩 1 个 => 初始非边界顶点 >= levels+1
        if m < self._levels + 1:
            raise LevelCountError(
                "levels=%d 不可行：非边界顶点仅 %d 个，至少需要 %d 个"
                % (self._levels, m, self._levels + 1)
            )

        lod = []
        per_level_errors = []
        acc_sq = 0.0
        acc_cnt = 0

        for level in range(self._levels):
            r = self._levels - level  # 含当前级的剩余层数 => 输出下限
            centroids, lvl_sq, lvl_cnt = self._cluster_once(current, r)

            # 不变量（防御性检查）：严格递减且为后续层级留足顶点
            if not (r <= len(centroids) < len(current)):
                raise LevelCountError(
                    "第 %d 级无法满足严格递减（%d -> %d）"
                    % (level, len(current), len(centroids))
                )

            acc_sq += lvl_sq
            acc_cnt += lvl_cnt
            per_level_errors.append(
                math.sqrt(lvl_sq / lvl_cnt) if lvl_cnt else 0.0
            )

            # 边界顶点精确前置保留，质心按空间序追加
            lod.append(list(self._boundary_pos) + centroids)
            current = centroids

        self._lod = lod
        self._counts = [len(lv) for lv in lod]
        self._per_level_errors = per_level_errors
        self._rmse = math.sqrt(acc_sq / acc_cnt) if acc_cnt else 0.0
        self._built = True
        return self._lod

    def _ensure_built(self):
        """惰性构建：允许在未显式 build() 的实例上直接查询。"""
        if not self._built:
            self.build()

    def level(self, i):
        """返回第 i 级 LOD 的顶点列表（副本，外部修改不影响内部状态）。"""
        self._ensure_built()
        if type(i) is not int or i < 0 or i >= self._levels:
            raise LevelCountError("层级索引 %r 越界" % (i,))
        return list(self._lod[i])

    def counts(self):
        """返回每级顶点数列表，满足严格递减且首项小于原始顶点数。"""
        self._ensure_built()
        return list(self._counts)

    def kept_boundary(self):
        """返回被保留的边界顶点（原始索引，升序）。"""
        return list(self._boundary_idx)

    def error(self):
        """返回解析形式的总体合并误差（所有簇内位移的 RMSE，float）。

        解析式：``sqrt( sum|p - centroid(cluster(p))|^2 / N )``，
        对所有层级中的全部簇内成员求和；重合顶点合并时误差恰为 0.0。
        """
        self._ensure_built()
        return float(self._rmse)

    def errors(self):
        """返回每级各自的 RMSE 列表（附加查询接口）。"""
        self._ensure_built()
        return list(self._per_level_errors)
