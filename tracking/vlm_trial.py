"""保存聊天模拟VLM的单次录像回合及可核查时间戳。"""
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import time
import uuid
import cv2


def save_json(path,data):
    """以UTF-8原子替换JSON文件，避免界面和分析端读到半写内容。"""
    path = Path(path)
    # ###wxt改，改动为：独立临时文件加短暂占用重试，避免Windows并发读取中断界面状态发布。
    temporary = path.with_name(path.name+'.'+uuid.uuid4().hex+'.tmp')
    temporary.write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf-8')
    try:
        for attempt in range(40):
            try:
                temporary.replace(path)
                return
            except PermissionError:
                if attempt==39:
                    raise
                time.sleep(.05)
    finally:
        temporary.unlink(missing_ok=True)


class TrialRecorder:
    """管理一次独立回合；root指定保存目录，fps仅指定视频播放帧率。"""

    def __init__(self,root,fps=30):
        """分配回合ID及资源，实际录制在start后开始。"""
        now = datetime.now(timezone(timedelta(hours=8)))
        self.trial_id = now.strftime('%Y%m%d_%H%M%S')+'_'+uuid.uuid4().hex[:6]
        self.folder = Path(root) / self.trial_id
        self.fps = fps
        self.writer = self.timestamps = None
        self.frames = 0
        self.last_frame = None
        self.metadata = None
        self.start_clock = None

    def publish(self):
        """更新回合清单及供聊天端读取的当前回合指针。"""
        save_json(self.folder / 'session.json',self.metadata)
        save_json(self.folder.parent / 'current.json',self.metadata)

    def start(self):
        """创建回合目录与时间戳文件，进入录制状态。"""
        if self.metadata is not None:
            raise RuntimeError('Trial already started.')
        self.folder.mkdir(parents=True,exist_ok=False)
        self.timestamps = (self.folder / 'frames.jsonl').open('w',encoding='utf-8')
        self.start_clock = time.perf_counter()
        self.metadata = {'trial_id':self.trial_id,'phase':'recording','frames':0,
                         'folder':str(self.folder),'started_at':time.time(),
                         'video_playback_fps':self.fps,'mirrored':False,
                         'analysis_mode':'Chat assistant reviews recorded frames; no external API.'}
        self.publish()

    def write(self,frame):
        """写入原始BGR帧及实际采集时间，返回当前帧数。"""
        if self.metadata is None or self.metadata['phase']!='recording':
            raise RuntimeError('Trial is not recording.')
        if self.writer is None:
            height,width = frame.shape[:2]
            self.writer = cv2.VideoWriter(str(self.folder / 'raw.avi'),
                           cv2.VideoWriter_fourcc(*'MJPG'),self.fps,(width,height))
            if not self.writer.isOpened():
                raise RuntimeError('Cannot create recording file.')
            self.metadata['width'],self.metadata['height'] = width,height
        if frame.shape[:2]!=(self.metadata['height'],self.metadata['width']):
            raise ValueError('Camera frame size changed during recording.')
        self.writer.write(frame)
        self.timestamps.write(json.dumps({'frame':self.frames,'time':time.time(),
                              'elapsed':time.perf_counter()-self.start_clock})+'\n')
        self.timestamps.flush()
        self.last_frame = frame.copy()
        self.frames += 1
        return self.frames

    def finish(self):
        """关闭录像、保存末帧并标记待分析；重复调用返回同一结果。"""
        if self.metadata is None:
            raise RuntimeError('Trial has not started.')
        if self.metadata['phase']!='recording':
            return self.metadata
        if self.writer is not None:
            self.writer.release()
        self.timestamps.close()
        elapsed = time.perf_counter()-self.start_clock
        self.metadata.update({'phase':'awaiting_analysis' if self.frames else 'empty',
                              'frames':self.frames,'duration_seconds':elapsed,
                              'ended_at':time.time(),
                              'actual_capture_fps':self.frames/elapsed if elapsed else 0})
        if self.last_frame is not None:
            cv2.imwrite(str(self.folder / 'final.jpg'),self.last_frame)
        self.publish()
        return self.metadata
