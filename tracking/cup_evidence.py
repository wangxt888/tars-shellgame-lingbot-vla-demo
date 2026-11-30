"""保存每轮揭秘视频和人工标准答案，与视觉模型输入及预测分开存储。"""
import time
import json
from pathlib import Path
import cv2
from vlm_trial import save_json


def export_review(folder,fps=15):
    """按真实帧时间合并交换和揭秘片段，跳过中间等待，返回可播放的复核录像路径。"""
    folder=Path(folder)
    output=folder/'review.avi'
    writer=None
    shape=None
    try:
        for video_name,stamps_name in [('raw.avi','frames.jsonl'),('reveal.avi','reveal_frames.jsonl')]:
            if not (folder/video_name).exists() or not (folder/stamps_name).exists():
                continue
            stamps=[json.loads(line) for line in (folder/stamps_name).read_text(encoding='utf-8').splitlines()]
            if not stamps:
                continue
            capture=cv2.VideoCapture(str(folder/video_name))
            try:
                tick=0
                base=stamps[0]['elapsed']
                for index,stamp in enumerate(stamps):
                    ok,frame=capture.read()
                    if not ok:
                        raise RuntimeError('证据视频帧无法读取：'+video_name)
                    if writer is None:
                        height,width=frame.shape[:2]
                        shape=(width,height)
                        writer=cv2.VideoWriter(str(output),cv2.VideoWriter_fourcc(*'MJPG'),fps,shape)
                        if not writer.isOpened():
                            raise RuntimeError('复核录像编码器无法打开')
                    if (frame.shape[1],frame.shape[0])!=shape:
                        frame=cv2.resize(frame,shape)
                    boundary=(stamps[index+1]['elapsed']-base) if index+1<len(stamps) else stamp['elapsed']-base+1/fps
                    while tick/fps<boundary-1e-8:
                        writer.write(frame)
                        tick+=1
            finally:
                capture.release()
    finally:
        if writer is not None:
            writer.release()
    return output


class RevealRecorder:
    """将交换前后的证据分段保存，中间等待时间可以省略。"""

    def __init__(self,folder,trial_id,fps=15):
        """绑定回合目录、标识和视频播放帧率，首次收到画面才创建编码器。"""
        self.folder=Path(folder)
        self.trial_id=trial_id
        self.fps=fps
        self.frames=0
        self.writer=None
        self.closed=False
        self.started=time.time()
        self.stamps=(self.folder/'reveal_frames.jsonl').open('w',encoding='utf-8')
        save_json(self.folder/'evidence.json',{'trial_id':trial_id,'segments':[
            {'phase':'initial_cover_and_shuffle','video':'raw.avi','timestamps':'frames.jsonl'},
            {'phase':'reveal','video':'reveal.avi','timestamps':'reveal_frames.jsonl'}],
            'gap_between_segments':True,'ground_truth_status':'pending',
            'coordinate_system':'unmirrored_saved_camera_before_grasp'})

    def write(self,frame):
        """写入一帧BGR揭秘画面及真实时间，返回累计帧数。"""
        if self.closed:
            return self.frames
        if self.writer is None:
            height,width=frame.shape[:2]
            self.writer=cv2.VideoWriter(str(self.folder/'reveal.avi'),cv2.VideoWriter_fourcc(*'MJPG'),self.fps,(width,height))
            if not self.writer.isOpened():
                raise RuntimeError('揭秘录像编码器无法打开')
        self.writer.write(frame)
        self.stamps.write(json.dumps({'frame':self.frames,'time':time.time(),'elapsed':time.time()-self.started})+'\n')
        self.stamps.flush()
        self.frames+=1
        return self.frames

    def finish(self,target='unknown'):
        """停止揭秘录像并保存人工答案；target按抓取前末帧定义左右，未知不算已验证。"""
        if target not in ('left','middle','right','unknown'):
            raise ValueError('标准答案必须为画面左、中、右或unknown')
        if self.closed:
            return
        if self.writer is not None:
            self.writer.release()
        self.stamps.close()
        self.closed=True
        verified=target!='unknown' and self.frames>0
        save_json(self.folder/'ground_truth.json',{'trial_id':self.trial_id,
            'target_before_grasp':target,'source':'human_reveal','verified':verified,
            'reveal_frames':self.frames,'recorded_at':time.time(),
            'reference_image':'final.jpg','video':'reveal.avi'})
        # 证据清单只更新标签状态，预测和人工答案始终分别保存。
        manifest=json.loads((self.folder/'evidence.json').read_text(encoding='utf-8'))
        manifest['ground_truth_status']='verified' if verified else 'unverified'
        if self.frames:
            try:
                manifest['review_video']=export_review(self.folder).name
            except Exception as error:
                # 原始证据与人工答案已保存；复核副本导出失败时保留原因，不删除原件。
                manifest['review_export_error']=str(error)
        save_json(self.folder/'evidence.json',manifest)
