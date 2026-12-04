"""meshlodmerge 核心 API（初始未实现，仅标准库）。"""


class MeshLodMerge:
    def __init__(self, verts, tris, levels):
        """构造"""
        raise NotImplementedError

    def build(self):
        """构建"""
        raise NotImplementedError

    def level(self, i):
        """取级"""
        raise NotImplementedError
