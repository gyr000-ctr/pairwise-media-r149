"""meshtangent 核心 API（初始未实现，仅标准库）。"""


class MeshTangent:
    def __init__(self, verts, tris, uvs):
        """构造"""
        raise NotImplementedError

    def tangents(self):
        """切线"""
        raise NotImplementedError

    def handedness(self):
        """手性"""
        raise NotImplementedError
