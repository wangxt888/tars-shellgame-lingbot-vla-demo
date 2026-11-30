"""本地手部与区域运动检测；只产生待分析事件，不直接驱动机械臂。"""
from pathlib import Path
import cv2
import numpy as np


class SettleGate:
    """按单调时间累计无人手且无运动的持续时间，每回合只触发一次。"""

    def __init__(self, seconds=5):
        """seconds指定连续静止门槛，单位秒。"""
        self.seconds, self.since, self.fired = seconds, None, False
        self.remaining = seconds

    def update(self, now, hand, moving, valid=True):
        """输入当前时间与检测状态，首次满足条件返回True；坏帧也会复位。"""
        if self.fired:
            return False
        if hand or moving or not valid:
            self.since = None
            self.remaining = self.seconds
            return False
        if self.since is None:
            self.since = now
        self.remaining = max(0, self.seconds - (now-self.since))
        self.fired = self.remaining == 0
        return self.fired


class RegionMotion:
    """同时比较相邻帧和静止参考帧，避免缓慢移动一直漏检。"""

    def __init__(self):
        """初始化运动参考；每次新回合应重新创建实例。"""
        self.previous = self.anchor = None

    def update(self, frame):
        """输入BGR区域图像，返回是否运动及最大变化像素比例。"""
        gray = cv2.GaussianBlur(cv2.cvtColor(cv2.resize(frame, (320,180)), cv2.COLOR_BGR2GRAY), (5,5), 0)
        if self.previous is None:
            self.previous, self.anchor = gray, gray
            return True, 1.0
        ratios = [float(np.mean(cv2.absdiff(gray, ref) > 18)) for ref in (self.previous,self.anchor)]
        moving = max(ratios) > .003
        if moving:
            self.anchor = gray
        self.previous = gray
        return moving, max(ratios)


class HandPresence:
    """使用CPU MediaPipe检测手部，包含静止的手；不按肤色推断。"""

    def __init__(self, model):
        """model指定本地官方hand_landmarker.task权重文件。"""
        import mediapipe as mp
        from mediapipe.tasks import python
        from mediapipe.tasks.python import vision
        if not Path(model).is_file():
            raise FileNotFoundError(model)
        self.mp = mp
        options = vision.HandLandmarkerOptions(
            base_options=python.BaseOptions(model_asset_path=str(model)),
            running_mode=vision.RunningMode.VIDEO, num_hands=2,
            min_hand_detection_confidence=.35, min_hand_presence_confidence=.35,
            min_tracking_confidence=.35)
        self.detector = vision.HandLandmarker.create_from_options(options)
        self.timestamp = -1

    def detect(self, frame, now):
        """输入BGR画面和单调时钟秒，返回是否检测到手及推理耗时之外的原始结果。"""
        self.timestamp = max(self.timestamp+1, int(now*1000))
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = self.detector.detect_for_video(
            self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb), self.timestamp)
        return bool(result.hand_landmarks), result

    def close(self):
        """释放本地手部模型。"""
        self.detector.close()
