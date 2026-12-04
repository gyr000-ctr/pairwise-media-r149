# meshlodmerge

## 题面（可直接粘贴）

LOD 合并（簇聚类 + 边界保持 + 顶点数递减）。约束：必须按空间簇合并顶点生成 LOD 层级，每级顶点数必须严格小于上一级（可测）；边界顶点必须被保留（逐顶点可测）；层级数与解析式 ≤1e-12；合并必须确定性（同输入同输出，可测）；1 万顶点不超过 800 ms；非法层级数与非法簇尺寸可区分报错。 工作目录为仓库内的 meshlodmerge/。 验收：cd meshlodmerge && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd meshlodmerge && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：图形渲染
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖
