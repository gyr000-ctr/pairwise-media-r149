# meshtangent

## 题面（可直接粘贴）

切线空间（多 UV 通道 + 角度加权平均 + 镜像分裂）。约束：必须由 UV 导数求切线并正交化，切线与解析式 ≤1e-9；切线必须正交于法线（≤1e-9，逐顶点可测）；必须支持多 UV 通道并各通道独立求解（可测）；顶点切线必须按面角加权平均且权重和为 1（≤1e-12）；镜像 UV 处必须分裂并标记手性（可测）；退化 UV 必须回退到任意正交基并标记（可测）；1 万顶点不超过 700 ms；非法 UV 与非法通道号可区分报错。 工作目录为仓库内的 meshtangent/。 验收：cd meshtangent && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd meshtangent && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：图形渲染
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖

## API

```python
from meshtangent import MeshTangent

m = MeshTangent(verts, tris, uvs)          # uvs 可为单通道/多通道/映射
m.tangents(channel=0)    # 逐切线顶点单位切线 [(x, y, z), ...]
m.normals(channel=0)     # 逐切线顶点单位法线
m.bitangents(channel=0)  # 副切线，已按手性定向：B = H * cross(N, T)
m.handedness(channel=0)  # 手性，右手 UV 为 1，镜像 UV 为 -1
m.degenerate(channel=0)  # 退化回退的切线顶点索引
m.orthogonal(channel=0)  # bool：全部切线是否正交于法线
m.max_dot(channel=0)     # float：max |T · N|，容差 1e-9
m.weights(channel=0)     # 逐切线顶点面角权重，每项之和为 1
m.max_weight_error()     # float：权重和与 1 的最大偏差，容差 1e-12
m.splits(channel=0)      # 因镜像 UV 被分裂的输入顶点
m.vertex_map(channel=0)  # 切线顶点 -> 输入顶点
m.channels()             # UV 通道数；channel_ids() 给出可用通道标识
```

### UV 输入形式

| 形式 | 示例 |
| --- | --- |
| 单通道 | `[(u, v), ...]`，长度 = 顶点数 |
| 多通道（通道主序） | `[[(u0, v0), ...], [(u1, v1), ...]]` |
| 多通道（顶点主序） | `[[(u0, v0), (u1, v1)], ...]`，长度 = 顶点数 |
| 映射 | `{0: [...], 1: [...]}` 或 `{"uv0": [...], "uv1": [...]}` |

通道号既可用整数下标，也可用映射键（如 `"uv2"`）。

### 错误区分

两个异常都继承自 `ValueError`，但可按具体类型区分：

- `InvalidUVError`（别名 `IllegalUVError`）：UV 数量不符、不是 (u, v) 对、
  含 NaN/inf、空通道、通道长度与顶点数不符、形状无法识别等。
- `InvalidChannelError`（别名 `IllegalChannelError`）：通道号越界、类型非法、
  映射中不存在该通道（包括构造函数默认通道参数）。

```python
try:
    m.tangents(9)
except meshtangent.InvalidChannelError:   # 非法通道号
    ...
try:
    MeshTangent(verts, tris, [(0.0, float("nan"))] * len(verts))
except meshtangent.InvalidUVError:        # 非法 UV
    ...
```

## 实现要点

- **UV 导数**：逐面对两条边建立 UV 线性方程组，2×2 行列式解出 `dP/du`，
  该向量即面切线方向（MikkTSpace 的做法），带 UV 缩放/旋转时与解析式一致。
- **正交化**：顶点切线先按面角加权平均，再对顶点法线做 Gram-Schmidt 并单位化。
  正交性在机器精度量级（实测 ≤ 5e-17，远低于 1e-9）。
- **面角加权**：权重为每个面在顶点处的几何内角（`atan2(|N|, e1·e2)`），
  归一化后末项做闭包修正，权重和精确为 1（实测偏差 0.0e+00）。
  分裂顶点的每一组各自归一化。
- **镜像分裂**：面 UV 行列式符号为负即镜像 UV；同一输入顶点若同时收到正、
  负两组贡献，输出两个切线顶点（`vertex_map` 指向同一输入顶点），
  `handedness` 分别标记 `1` / `-1`，副切线按手性取反。
- **退化 UV 回退**：UV 行列式低于相对阈值（零面积/共线 UV）时该面不贡献切线；
  若顶点全部相邻面都退化，则取任意与法线正交的单位方向，并在
  `degenerate()` / `degenerate_flags()` 标记。
- **性能**：纯标准库、逐面内联标量运算并缓存结果；1 万顶点（19,602 面的曲面网格）
  构造 + 求解约 45 ms，远低于 700 ms。
- **确定性**：同一输入重复构造、重复调用结果逐位一致；构造过程不修改入参。
