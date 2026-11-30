"""读取相机后台缓存显示双画面并录像，不访问或控制机械臂电机。"""
import argparse
import json
from pathlib import Path
import threading
import time
import traceback
import tkinter as tk
import cv2
import numpy as np
from PIL import Image,ImageTk


class VideoRecorder:
    """将各路RGB帧按原尺寸保存为独立MP4，close后可正常播放。"""
    def __init__(self,root,fps=15):
        """指定视频目录及帧率，按首帧尺寸建立各路编码器。"""
        self.root=Path(root)
        self.root.mkdir(parents=True,exist_ok=True)
        self.fps=fps
        self.writers={}
        self.frames=0

    def write(self,frames):
        """把名称到RGB图像的映射写入对应视频，不修改输入帧。"""
        for name,rgb in frames.items():
            if name not in self.writers:
                height,width=rgb.shape[:2]
                writer=cv2.VideoWriter(str(self.root/f'{name}.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),self.fps,(width,height))
                if not writer.isOpened():
                    raise RuntimeError(f'{name}视频编码器无法打开')
                self.writers[name]=writer
            self.writers[name].write(cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR))
        self.frames+=1

    def close(self):
        """刷新视频索引并关闭编码器，避免录完无法播放。"""
        for writer in self.writers.values():
            writer.release()


class CameraMonitor:
    """独立线程录制相机缓存，主线程仅负责窗口事件，不消费推理观测事件。"""
    def __init__(self,cameras,root,fps=15,preview_path=None):
        """绑定已连接的官方OpenCV相机和输出目录，读取缓存而非争抢采集设备。"""
        self.cameras=cameras
        self.root=Path(root)
        self.root.mkdir(parents=True,exist_ok=True)
        self.recorder=VideoRecorder(self.root,fps)
        self.done=threading.Event()
        self.lock=threading.Lock()
        self.canvas=None
        self.error=None
        self.frames=0
        self.thread=None
        # ###wxt改，改动为：本机OpenCV无HighGUI，使用Tk显示以免更换相机运行环境。
        self.window=None
        self.label=None
        self.photo=None
        self.window_stop=False
        self.last_display=0.
        # ###wxt改，改动为：可选向游戏界面发布固定相机JPEG缓存，不额外打开采集设备。
        self.preview_path=Path(preview_path) if preview_path else None
        self.preview_error=None

    def start(self):
        """先启动相机自身采集线程，再启动独立录像线程。"""
        for camera in self.cameras.values():
            camera.async_read(timeout_ms=2000)
        self.thread=threading.Thread(target=self._record,name='so101-video',daemon=True)
        self.thread.start()

    def _record(self):
        """只拷贝latest_frame，不清除相机供推理使用的new_frame_event。"""
        started=time.monotonic()
        try:
            with (self.root/'frames.jsonl').open('w',encoding='utf-8') as stamps:
                while not self.done.is_set():
                    tick=time.monotonic()
                    frames={}
                    for name,camera in self.cameras.items():
                        with camera.frame_lock:
                            frame=camera.latest_frame
                            if frame is None:
                                raise RuntimeError(f'{name}没有相机画面')
                            frames[name]=frame.copy()
                    self.recorder.write(frames)
                    if self.preview_path is not None:
                        try:
                            ok,encoded=cv2.imencode('.jpg',cv2.cvtColor(frames['fixed'],cv2.COLOR_RGB2BGR),[cv2.IMWRITE_JPEG_QUALITY,80])
                            if ok:
                                temporary=self.preview_path.with_suffix('.tmp')
                                temporary.write_bytes(encoded.tobytes())
                                temporary.replace(self.preview_path)
                        except OSError as error:
                            # 预览缓存失败不干扰录像和机械臂控制；界面通过时间戳显示断流。
                            self.preview_error=str(error)
                    views=[]
                    for name in ['fixed','handeye']:
                        bgr=cv2.cvtColor(frames[name],cv2.COLOR_RGB2BGR)
                        # 仅为预览加边框，录像与模型输入均保持各路原尺寸。
                        pad=480-bgr.shape[0]
                        bgr=cv2.copyMakeBorder(bgr,pad//2,pad-pad//2,0,0,cv2.BORDER_CONSTANT)
                        cv2.putText(bgr,name,(15,30),cv2.FONT_HERSHEY_SIMPLEX,.8,(0,255,0),2)
                        views.append(bgr)
                    with self.lock:
                        self.canvas=np.hstack(views)
                    stamps.write(json.dumps({'frame':self.frames,'elapsed_seconds':tick-started})+'\n')
                    self.frames+=1
                    self.done.wait(max(0,1/self.recorder.fps-(time.monotonic()-tick)))
        except Exception:
            self.error=traceback.format_exc()
        finally:
            self.recorder.close()

    def poll(self):
        """主线程刷新预览，窗口内Esc中断评测；录像错误如实上报。"""
        if self.error:
            raise RuntimeError(self.error)
        with self.lock:
            canvas=None if self.canvas is None else self.canvas.copy()
        if canvas is not None:
            if self.window is None:
                self.window=tk.Tk()
                self.window.title('SO101 fixed | handeye - Esc stops')
                self.label=tk.Label(self.window)
                self.label.pack()
                self.window.bind('<Escape>',lambda event:setattr(self,'window_stop',True))
                self.window.protocol('WM_DELETE_WINDOW',lambda:setattr(self,'window_stop',True))
            # ###wxt改，改动为：预览按15Hz刷新，窗口事件仍及时处理，不占用每个动作步的图像转换。
            if time.monotonic()-self.last_display>=1/15:
                self.photo=ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(canvas,cv2.COLOR_BGR2RGB)),master=self.window)
                self.label.configure(image=self.photo)
                self.last_display=time.monotonic()
            self.window.update()
            if self.window_stop:
                raise KeyboardInterrupt()

    def close(self):
        """停止录像、关闭窗口，返回帧数与视频路径。"""
        self.done.set()
        if self.thread is not None:
            self.thread.join(timeout=5)
        if self.window is not None:
            self.window.destroy()
        return {'frames':self.frames,'fps':self.recorder.fps,
                'fixed':str(self.root/'fixed.mp4'),'handeye':str(self.root/'handeye.mp4'),'error':self.error}


def camera_test():
    """独立只读相机测试入口，不导入机械臂控制类或写电机。"""
    from lerobot.cameras.opencv.camera_opencv import OpenCVCamera
    from lerobot.cameras.opencv.configuration_opencv import OpenCVCameraConfig
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--seconds',type=float,default=3.)
    # ###wxt改，改动为：只读相机测试可验证主界面共享预览，不连接机械臂。
    parser.add_argument('--preview-path',type=Path)
    args=parser.parse_args()
    cameras={name:OpenCVCamera(OpenCVCameraConfig(index_or_path=index,width=640,height=height,fps=30))
             for name,index,height in [('fixed',1,360),('handeye',2,480)]}
    monitor=CameraMonitor(cameras,args.output,preview_path=args.preview_path)
    try:
        for camera in cameras.values():
            camera.connect()
        monitor.start()
        end=time.monotonic()+args.seconds
        while time.monotonic()<end:
            monitor.poll()
            time.sleep(.02)
    finally:
        print(json.dumps(monitor.close()),flush=True)
        for camera in cameras.values():
            if camera.is_connected:
                camera.disconnect()


if __name__=='__main__':
    camera_test()
