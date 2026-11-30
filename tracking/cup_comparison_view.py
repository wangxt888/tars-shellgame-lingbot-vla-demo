"""渲染紧凑的四方法预测，按人工揭秘着色并保存本窗口截图。"""
import copy
from functools import lru_cache
from pathlib import Path
import time
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageGrab
from cup_comparison import CARDS, initial_snapshot
from vlm_trial import save_json


@lru_cache(maxsize=8)
def font(size):
    """优先加载Windows中文字体，返回指定字号的Pillow字体。"""
    for path in ('C:/Windows/Fonts/msyh.ttc', 'C:/Windows/Fonts/simhei.ttf'):
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def grade_snapshot(snapshot, truth):
    """以同回合已验证的人工真值给预测标对错，保留原预测及演示来源。"""
    graded = copy.deepcopy(snapshot)
    valid = (truth.get('trial_id') == snapshot.get('trial_id') and truth.get('verified') is True
             and truth.get('source') == 'human_reveal' and truth.get('target_before_grasp') in ('left','middle','right'))
    for row in graded.get('results', {}).values():
        row['correct'] = (row['target'] == truth['target_before_grasp']) if valid and row.get('status') == 'complete' and row.get('target') in ('left','middle','right') else None
    graded['ground_truth'] = truth if valid else None
    graded['truth_revealed'] = truth.get('trial_id') == snapshot.get('trial_id') and truth.get('source') == 'human_reveal'
    return graded


def display_snapshot(snapshot):
    """三家尚未全部结束时隐藏部分答案，全部返回后才同时展示四项预测。"""
    if snapshot.get('phase') == 'complete':
        return snapshot
    pending = initial_snapshot(snapshot.get('trial_id', ''))
    if snapshot.get('phase') == 'analyzing':
        for row in pending['results'].values():
            row['status'] = 'running'
    return pending


def render_panel(snapshot):
    """绘制一行BGR结果卡：预测统一蓝色，人工确认后正确绿、错误红、无结果灰。"""
    snapshot = display_snapshot(snapshot)
    panel = Image.new('RGB', (960, 56), '#f1f5f9')
    draw = ImageDraw.Draw(panel)
    labels = {'left': '左', 'middle': '中', 'right': '右'}
    for index, card in enumerate(CARDS):
        left = index*240
        row = snapshot.get('results', {}).get(card['key'], {})
        state, correct = row.get('status', 'pending'), row.get('correct')
        color = '#16a34a' if correct is True else ('#dc2626' if correct is False else ('#64748b' if state == 'failed' or snapshot.get('truth_revealed') else '#2563eb'))
        draw.rounded_rectangle((left+3, 2, left+237, 54), radius=8, fill=color)
        if state == 'complete':
            detail = '预测：'+labels.get(row.get('target'), '—')
            # ###wxt改，改动为：预测卡只显示位置及对错，演示标识保留在方法名称。
            detail += ' · 正确' if correct is True else (' · 错误' if correct is False else '')
        else:
            detail = {'pending': '等待预测', 'running': '正在预测…', 'failed': '失败 · 查看日志'}.get(state, state)
        draw.text((left+11, 5), card['label'], font=font(14), fill='white')
        draw.text((left+11, 28), detail, font=font(15), fill='white')
    return cv2.cvtColor(np.asarray(panel), cv2.COLOR_RGB2BGR)


def render_presentation(frame, snapshot, stale=False):
    """合成相机主画面与四项结果，保持原方向，不叠加时间或耗时。"""
    canvas = np.full((620,960,3), (42,23,15), dtype=np.uint8)
    height,width = frame.shape[:2]
    scale = min(960/width,540/height)
    view = cv2.resize(frame,(round(width*scale),round(height*scale)))
    x,y = (960-view.shape[1])//2,(540-view.shape[0])//2+56
    canvas[y:y+view.shape[0],x:x+view.shape[1]] = view
    canvas[:56] = render_panel(snapshot)
    image = Image.fromarray(cv2.cvtColor(canvas,cv2.COLOR_BGR2RGB))
    caption = '等待控制端实时画面（当前为最近一帧）' if stale else '三仙归洞 · 预测与抓取 · 左右以画面为准'
    ImageDraw.Draw(image).text((12,598),caption,font=font(14),fill='white')
    return cv2.cvtColor(np.asarray(image),cv2.COLOR_RGB2BGR)


class PredictionRecorder:
    """四项结果同时出现后，保存固定15秒的抓取展示副本，不录入之后的揭秘。"""

    def __init__(self, folder, trial_id, snapshot, started_at=None):
        """绑定回合及冻结预测；首次画面到达时创建MP4。"""
        self.folder,self.trial_id = Path(folder),trial_id
        self.snapshot = copy.deepcopy(snapshot)
        self.started = time.time() if started_at is None else started_at
        self.path = self.folder/'predictions_grasp_15s.mp4'
        self.writer,self.previous = None,None
        self.count,self.fps,self.duration = 0,15,15
        self.closed = False

    def write(self, frame, now=None, stale=False):
        """用真实时间补齐帧数，达到15秒自动封装；不因刷新频率改变播放速度。"""
        if self.closed:
            return
        now = time.time() if now is None else now
        elapsed = max(0.,min(self.duration,now-self.started))
        current = render_presentation(frame,self.snapshot,stale)
        if self.writer is None:
            self.writer = cv2.VideoWriter(str(self.path),cv2.VideoWriter_fourcc(*'mp4v'),self.fps,(960,620))
            if not self.writer.isOpened():
                raise RuntimeError('抓取展示MP4编码器无法打开')
            self.previous = current
        while self.count/self.fps < elapsed-1e-8:
            self.writer.write(self.previous)
            self.count += 1
        self.previous = current
        if now-self.started >= self.duration:
            self.finish(now=now)

    def finish(self, now=None):
        """释放编码器并保存冻结结果；窗口提前退出时明确标注片段未完成。"""
        if self.closed:
            return self.path
        if self.writer is not None:
            self.writer.release()
        self.closed = True
        save_json(self.folder/'predictions_grasp_15s.json',{'trial_id':self.trial_id,'video':self.path.name,
                  'phase':'complete' if self.count==225 else 'interrupted','frames':self.count,
                  'fps':self.fps,'started_at':self.started,'ended_at':time.time() if now is None else now,
                  'prediction_snapshot':self.snapshot,'is_presentation_copy':True,
                  'timestamps_visible':False,'includes_demo_card':True})
        return self.path


def capture_result_window(window, folder, snapshot, truth, frame_time=None):
    """仅截取本GUI窗口并保存预测/人工答案快照，返回PNG路径；不截取其他应用。"""
    import ctypes
    folder = Path(folder)
    window.update_idletasks()
    # Tk的winfo_id可能指向客户区子窗口，取根窗口保证截图含完整界面。
    user32 = ctypes.windll.user32
    user32.GetAncestor.argtypes = [ctypes.c_void_p, ctypes.c_uint]
    user32.GetAncestor.restype = ctypes.c_void_p
    handle = user32.GetAncestor(window.winfo_id(), 2) or window.winfo_id()
    image = ImageGrab.grab(window=handle)
    if image.width < 300 or image.height < 200 or np.asarray(image).std() < 2:
        raise RuntimeError('窗口截图为空或尺寸异常，请保持窗口展开后重试')
    path = folder/'result_reveal.png'
    image.save(path)
    save_json(folder/'result_reveal.json', {'trial_id': snapshot['trial_id'], 'screenshot': path.name,
              'captured_at': time.time(), 'reveal_frame_at': frame_time,
              'prediction_snapshot': snapshot, 'ground_truth': truth,
              'capture_kind': 'actual_gui_window', 'includes_demo_card': True,
              'demo_excluded_from_independent_model_count': True})
    return path
