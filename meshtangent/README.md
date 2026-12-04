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
