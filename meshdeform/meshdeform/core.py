"""meshdeform 核心 API（初始未实现，仅标准库）。"""


class MeshDeform:
    def __init__(self, verts, bones, weights):
        """构造"""
        raise NotImplementedError

    def deform(self, poses):
        """形变"""
        raise NotImplementedError

    def volume(self):
        """体积"""
        raise NotImplementedError
