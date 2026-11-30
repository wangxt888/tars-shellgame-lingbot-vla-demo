"""管理用户选中的跟踪ID，不根据位置擅自替换目标。"""


class TargetState:
    """保存目标ID；输入轨迹为(ID, xyxy框)列表。"""

    def __init__(self):
        self.target_id = None

    def select(self, x, y, tracks):
        """选择点击位置包含的最小框，返回是否选中目标。"""
        hits = [(identity, box) for identity, box in tracks
                if box[0] <= x <= box[2] and box[1] <= y <= box[3]]
        if not hits:
            return False
        self.target_id = min(hits, key=lambda item:
                             (item[1][2] - item[1][0]) * (item[1][3] - item[1][1]))[0]
        return True

    def locate(self, tracks):
        """返回当前目标框；未选择或丢失时返回None，保留原ID。"""
        return next((box for identity, box in tracks if identity == self.target_id), None)

    def reset(self):
        """显式清除当前目标。"""
        self.target_id = None
