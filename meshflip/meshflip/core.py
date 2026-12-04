"""meshflip 核心 API（初始未实现，仅标准库）。"""


class MeshFlip:
    def __init__(self, verts, tris):
        """构造"""
        raise NotImplementedError

    def orient(self, seed):
        """定向"""
        raise NotImplementedError

    def flipped(self):
        """翻面列表"""
        raise NotImplementedError
