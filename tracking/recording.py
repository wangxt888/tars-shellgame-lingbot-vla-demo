"""保存原始和叠加视频，真实时间由同帧JSONL日志提供。"""
from pathlib import Path
import cv2


class Recording:
    """延迟创建两路MJPG录像，输入为同尺寸BGR帧。"""

    def __init__(self, folder, fps=20):
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.fps = fps
        self.writers = []

    def write(self, raw, overlay):
        """将同一时刻的原始与叠加画面写入各自视频。"""
        if not self.writers:
            height, width = raw.shape[:2]
            for name in ['raw.avi', 'overlay.avi']:
                writer = cv2.VideoWriter(str(self.folder / name),
                                         cv2.VideoWriter_fourcc(*'MJPG'),
                                         self.fps, (width, height))
                self.writers.append(writer)
                if not writer.isOpened():
                    self.close()
                    raise RuntimeError(f'Cannot create video {name}')
        self.writers[0].write(raw)
        self.writers[1].write(overlay)

    def close(self):
        """释放视频资源并落盘文件索引。"""
        for writer in self.writers:
            writer.release()
        self.writers = []
