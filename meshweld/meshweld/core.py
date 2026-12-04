"""meshweld 核心 API（初始未实现，仅标准库）。"""


class MeshWeld:
    def __init__(self, tol):
        """构造"""
        raise NotImplementedError

    def weld(self, verts, tris):
        """焊接"""
        raise NotImplementedError

    def remap(self):
        """重映射"""
        raise NotImplementedError
