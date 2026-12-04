# meshdeform

## 题面（可直接粘贴）

网格形变（骨架上权重 + 线性混合 + 体积保持）。约束：必须按骨骼权重做线性混合形变并做体积近似保持，形变后顶点与解析式 ≤1e-9；权重必须归一（≤1e-12，逐顶点可测）；形变后体积变化必须小于阈值（可测）；形变 0 位移时必须恒等（≤1e-12）；1 万顶点 × 8 骨不超过 800 ms；非法骨骼数与非法权重可区分报错。 工作目录为仓库内的 meshdeform/。 验收：cd meshdeform && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd meshdeform && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：图形渲染
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖
