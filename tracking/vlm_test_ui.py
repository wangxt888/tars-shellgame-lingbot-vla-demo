"""本地摄像头录像界面，供当前聊天模拟视频VLM判断三仙归洞。"""
import argparse
import json
import os
from pathlib import Path
import sys
import time
import tkinter as tk
from tkinter import ttk
import cv2
from PIL import Image, ImageTk
from vlm_trial import TrialRecorder, save_json

ROOT = Path(__file__).resolve().parent


def read_ui_state(path):
    """读取跨进程状态；短暂占用或写入不可读时返回空字典，留待下次轮询。"""
    try:
        value=json.loads(Path(path).read_text(encoding='utf-8-sig'))
        return value if isinstance(value,dict) else {}
    except (OSError,ValueError):
        return {}


def vla_ready():
    """读取预加载控制端心跳；缺失、过期或忙碌时返回False。"""
    try:
        worker=read_ui_state(ROOT/'cup_commands/worker_status.json')
        return worker.get('phase')=='ready' and 0<=time.time()-worker.get('updated_at',0)<4
    except (OSError,ValueError,TypeError):
        return False


class CupTestUI:
    """提供相机预览、开始和结束按钮，显示聊天端写入的本轮分析结果。"""

    def __init__(self,window,camera,auto_stop=False,api_mode=False):
        """创建窗口并连接指定相机，录像由用户点击按钮后才开始。"""
        self.window,self.capture,self.frame,self.trial = window,None,None,None
        self.closing = False
        # ###wxt改，改动为：可选启用本地手部检测及连续3秒静止触发，默认保留原手动模式。
        self.auto_stop = auto_stop
        # ###wxt改，改动为：区分后台自动视觉接口与聊天判断，确保界面提示符合实际运行模式。
        self.api_mode = api_mode
        # ###wxt改，改动为：独立显示控制服务状态，开局前检查有效就绪心跳。
        self.worker_available=False
        # ###wxt改，改动为：每轮结束后单独录制揭秘，人工保存答案前不覆盖该轮证据。
        self.reveal=None
        # ###wxt改，改动为：保存本轮四项结果、15秒抓取展示和人工揭秘截图。
        from cup_comparison_view import initial_snapshot
        self.comparison_enabled=True
        self.comparison_snapshot=initial_snapshot('')
        self.prediction_recorder=None
        self.presentation_frame=None
        self.presentation_frame_at=0.
        self.comparison_signature=None
        self.presentation_error=False
        self.comparison_truth={}
        self.hand_detector = self.gate = self.motion = self.detection_log = None
        if auto_stop:
            from auto_settle import HandPresence
            self.hand_detector = HandPresence(ROOT / 'models/hand_landmarker.task')
        # ###wxt改，改动为：自动接口模式使用对应窗口标题，并直接标明摄像头画面的左右。
        window.title('三仙归洞 · 自动视觉推理与抓杯' if api_mode else '三仙归洞 · 聊天模拟视频VLM测试')
        # ###wxt改，改动为：统一浅色背景、按钮和标题样式，缩减状态区以突出相机主画面。
        window.geometry('1040x840')
        window.configure(background='#f1f5f9')
        window.option_add('*Font',('Microsoft YaHei UI',10))
        style=ttk.Style(window)
        style.theme_use('clam')
        style.configure('TFrame',background='#f1f5f9')
        style.configure('TLabel',background='#f1f5f9',foreground='#334155')
        # ###wxt改，改动为：缩减按钮及顶部留白，将空间留给相机主画面。
        style.configure('TButton',padding=(8,4),background='#e2e8f0',foreground='#0f172a',borderwidth=0)
        style.map('TButton',background=[('active','#cbd5e1')])
        style.configure('Accent.TButton',background='#2563eb',foreground='white')
        style.map('Accent.TButton',background=[('active','#1d4ed8'),('disabled','#cbd5e1')])
        self.camera_index = tk.StringVar(value=str(camera))
        self.status = tk.StringVar(value='正在连接摄像头……')
        self.result_text = tk.StringVar(value=('尚未录制。停稳后由后台视觉接口判断并向VLA发送目标。' if api_mode else '尚未录制。结束后由当前聊天读取录像分析，不调用外部API。'))
        controls = ttk.Frame(window)
        controls.pack(fill='x',padx=15,pady=(5,2))
        # ###wxt改，改动为：标题缩成右上角小红字，不再独占一行。
        ttk.Label(controls,text='三仙归洞 · 视觉抓取',font=('Microsoft YaHei UI',9,'bold'),foreground='#dc2626').pack(side='right')
        ttk.Label(controls,text='相机编号').pack(side='left')
        ttk.Combobox(controls,textvariable=self.camera_index,values=['0','1','2'],
                     width=4,state='readonly').pack(side='left',padx=5)
        self.connect_button = ttk.Button(controls,text='连接 / 重连',command=self.connect)
        self.connect_button.pack(side='left',padx=5)
        self.start_button = ttk.Button(controls,text='① 开始录制',command=self.start,state='disabled',style='Accent.TButton')
        self.start_button.pack(side='left',padx=15)
        self.finish_button = ttk.Button(controls,text='② 结束并分析',command=self.finish,state='disabled')
        self.finish_button.pack(side='left',padx=5)
        # ###wxt改，改动为：操作说明压成小字一行，停稳门限统一为3秒。
        instruction='展示瓶盖与杯子 → 盖好交换 → 手离开并停稳 → 预测后抓取 → 揭杯保存'
        if auto_stop:
            instruction+='（自动停稳触发）'
        ttk.Label(window,text=instruction,font=('Microsoft YaHei UI',9),foreground='#64748b').pack(pady=0)
        # ###wxt改，改动为：VLA状态改为同一行右侧的小灰字，减少顶部高度。
        status_bar=ttk.Frame(window)
        status_bar.pack(fill='x',padx=15,pady=1)
        self.service_status=tk.StringVar(value='检查VLA状态' if api_mode else '聊天判断模式')
        ttk.Label(status_bar,textvariable=self.service_status,foreground='#94a3b8',font=('Microsoft YaHei UI',8)).pack(side='right')
        ttk.Label(status_bar,textvariable=self.status,foreground='#475569',font=('Microsoft YaHei UI',9),wraplength=730).pack(side='left')
        evidence_bar=ttk.Frame(window)
        ttk.Label(evidence_bar,text='揭晓位置（抓取前）：',font=('Microsoft YaHei UI',9)).pack(side='left')
        self.truth_choice=tk.StringVar(value='请选择')
        ttk.Combobox(evidence_bar,textvariable=self.truth_choice,values=['请选择','画面左','画面中','画面右','无法确认'],state='readonly',width=9).pack(side='left',padx=5)
        self.reveal_button=ttk.Button(evidence_bar,text='③ 揭晓并保存截图',command=self.save_reveal,state='disabled',style='Accent.TButton')
        self.reveal_button.pack(side='left')
        ttk.Button(evidence_bar,text='查看停稳末帧',command=self.open_reference).pack(side='left',padx=5)
        # ###wxt改，改动为：结果检查期间可终止后续重试，必要时由人工恢复布局后继续本轮。
        recovery_bar=ttk.Frame(window)
        # ###wxt改，改动为：仅在启用结果检查时显示恢复及重试按钮。
        if read_ui_state(ROOT/'yuzapi_config.json').get('supervisor_enabled',False):
            recovery_bar.pack(fill='x',padx=15)
        self.resume_button=ttk.Button(recovery_bar,text='恢复停稳布局及机械臂后继续',command=self.resume_recovery,state='disabled')
        self.resume_button.pack(side='left')
        self.stop_retry_button=ttk.Button(recovery_bar,text='结束重试并揭秘',command=self.stop_retry,state='disabled')
        self.stop_retry_button.pack(side='left',padx=8)
        # ###wxt改，改动为：用与画面同向的左中右标识替代抽象视角说明，不翻转预览或录像。
        direction_bar = ttk.Frame(window)
        direction_bar.pack(fill='x',padx=15)
        for position,text,color in [(0,'← 画面左边 = 左杯 / LEFT','#0056a6'),
                                     (1,'画面中间 = 中杯 / MIDDLE','#087f5b'),
                                     (2,'画面右边 = 右杯 / RIGHT →','#b45309')]:
            direction_bar.columnconfigure(position,weight=1)
            ttk.Label(direction_bar,text=text,foreground=color,anchor='center',
                      font=('Microsoft YaHei UI',9,'bold')).grid(row=0,column=position,sticky='ew')
        # ###wxt改，改动为：四个彩色结果只占预览上方一行，保留主相机画面面积。
        self.comparison_bar=ttk.Label(window,anchor='center')
        self.comparison_bar.pack(fill='x',padx=15,pady=(3,2))
        self.preview = ttk.Label(window,anchor='center')
        self.preview.pack(expand=True,fill='both',padx=10)
        # ###wxt改，改动为：揭秘控件移到画面下方，结果说明缩成一行小字。
        evidence_bar.pack(fill='x',padx=15,pady=(3,1))
        ttk.Label(window,textvariable=self.result_text,wraplength=960,justify='left',font=('Microsoft YaHei UI',9),foreground='#64748b').pack(padx=15,pady=(0,5))
        window.protocol('WM_DELETE_WINDOW',self.close)
        save_json(ROOT / 'vlm_trials/ui_ready.json',{'pid':os.getpid(),'phase':'starting'})
        window.after(100,self.connect)
        window.after(1000,self.check_result)
        window.after(100,self.update_comparison)

    def connect(self):
        """释放旧设备并连接用户选择的相机，保留原始画面方向。"""
        # ###wxt改，改动为：重连前取消旧刷新任务，避免叠加多个预览循环。
        if getattr(self,'frame_after',None) is not None:
            self.window.after_cancel(self.frame_after)
            self.frame_after=None
        if self.capture is not None:
            self.capture.release()
        self.frame = None
        self.capture = cv2.VideoCapture(int(self.camera_index.get()),cv2.CAP_DSHOW)
        self.capture.set(cv2.CAP_PROP_FRAME_WIDTH,640)
        self.capture.set(cv2.CAP_PROP_FRAME_HEIGHT,360)
        self.capture.set(cv2.CAP_PROP_FPS,30)
        if not self.capture.isOpened():
            self.status.set('相机无法打开，请关闭占用相机的程序，或切换相机编号后重连。')
            return
        self.status.set('预览已连接。摆好三个杯子后点击“开始录制”；预览不做镜像。')
        save_json(ROOT / 'vlm_trials/ui_ready.json',{'pid':os.getpid(),'phase':'preview',
                                                   'camera':int(self.camera_index.get())})
        print('UI_READY: camera='+self.camera_index.get(),flush=True)
        self.update_frame()

    def update_frame(self):
        """采集一帧、更新预览并在录制期间写盘；读取失败时显示可重连状态。"""
        self.frame_after=None
        if self.closing:
            return
        # ###wxt改，改动为：收到同回合交接请求才释放相机，随后显示控制端共享的实时固定相机画面。
        if self.trial and self.trial.metadata['phase']=='awaiting_analysis':
            request=self.trial.folder/'camera_release_request.json'
            if request.exists():
                try:
                    matches=json.loads(request.read_text(encoding='utf-8')).get('trial_id')==self.trial.trial_id
                except (OSError,ValueError):
                    matches=False
                # ###wxt改，改动为：核验期间归还相机预览；每次重试重新握手，禁止旧回执授权新动作。
                resume=read_ui_state(self.trial.folder/'camera_resume_request.json')
                resumed=matches and 'request_id' in resume and resume.get('request_id')==read_ui_state(request).get('request_id')
                if resumed and (self.capture is None or not self.capture.isOpened()):
                    self.connect()
                    return
                if matches and not resumed:
                    if self.capture is not None and self.capture.isOpened():
                        request_data=read_ui_state(request)
                        reference='before_'+str(request_data.get('request_id','initial'))+'.jpg'
                        if self.frame is not None:
                            cv2.imwrite(str(self.trial.folder/reference),self.frame)
                        self.capture.release()
                        save_json(self.trial.folder/'camera_release_ack.json',{'trial_id':self.trial.trial_id,'phase':'released',
                            'request_id':request_data.get('request_id'),'reference_image':reference if self.frame is not None else None})
                    shared=self.trial.folder/'live_preview.jpg'
                    try:
                        age=time.time()-shared.stat().st_mtime
                        frame=cv2.imread(str(shared)) if age<2 else None
                    except OSError:
                        frame=None
                    if frame is not None:
                        self.show_frame(frame)
                    else:
                        self.preview.configure(image='',text='正在交接相机 / 等待控制端实时画面……')
                    self.frame_after=self.window.after(66,self.update_frame)
                    return
        if self.closing or self.capture is None or not self.capture.isOpened():
            return
        ok,frame = self.capture.read()
        if not ok:
            self.status.set('相机读取失败。若正在录制，请结束后重连。')
            return
        self.frame = frame
        # ###wxt改，改动为：完成推理和抓取后继续录制真实揭秘，不把揭秘帧送入模型。
        if getattr(self,'reveal',None) is not None and not self.reveal.closed:
            try:
                self.reveal.write(frame)
            except Exception as error:
                self.status.set('揭秘录像保存异常，请保留本轮并检查：'+str(error))
        if self.trial and self.trial.metadata['phase']=='recording':
            try:
                self.trial.write(frame)
            except Exception as error:
                # ###wxt改，改动为：录制异常单独标记，禁止作为正常结束自动下发。
                self.finish('recording_error')
                self.status.set('录制异常：'+str(error))
                return
            elapsed = time.perf_counter()-self.trial.start_clock
            # ###wxt改，改动为：状态区不显示经过时间，保留录像与自动停稳逻辑。
            self.status.set('正在录制。交换后停稳，点击“结束并分析”。')
            # ###wxt改，改动为：手存在或区域运动即清零倒计时，记录证据并自动释放相机供VLA使用。
            if self.auto_stop:
                now = time.perf_counter()
                try:
                    hand, _ = self.hand_detector.detect(frame,now)
                    moving, ratio = self.motion.update(frame)
                    fired = self.gate.update(now,hand,moving)
                except Exception as error:
                    self.gate.update(now,False,False,valid=False)
                    self.status.set('检测失败，自动触发已暂停：'+str(error))
                    self.window.after(50,self.update_frame)
                    return
                self.detection_log.write(json.dumps({'elapsed':elapsed,'hand':hand,'moving':moving,
                    'change_ratio':ratio,'remaining':self.gate.remaining,'trigger':fired})+'\n')
                self.detection_log.flush()
                state = '检测到手，继续录制' if hand else ('区域运动，继续录制' if moving else '无人手且静止，正在确认停稳')
                self.status.set('正在录制 | '+state)
                if fired:
                    # ###wxt改，改动为：通过统一结束入口保存停稳触发原因。
                    self.finish('no_hand_and_region_still_3_seconds')
                    # ###wxt改，改动为：结束录制后继续实时预览，不再运行手部或运动检测。
                    self.status.set('已自动触发，实时预览继续。请保持杯子不动，等待视觉判断。')
                    print('AUTO_SETTLED: '+str(self.trial.folder),flush=True)
            if elapsed>=90:
                # ###wxt改，改动为：达到录像上限时明确标记原因，避免后台静默跳过。
                self.finish('duration_limit')
        self.show_frame(frame)
        if not self.trial or self.trial.metadata['phase']!='recording':
            if not self.trial or self.trial.metadata['phase'] in ('completed','failed'):
                pending=getattr(self,'reveal',None) is not None and not self.reveal.closed
                enabled=(not getattr(self,'api_mode',False) or getattr(self,'worker_available',False)) and not pending
                self.start_button.configure(state='normal' if enabled else 'disabled')
        self.frame_after=self.window.after(5,self.update_frame)

    def show_frame(self,frame):
        """将BGR画面按原方向放大显示，保留实时标识。"""
        # ###wxt改，改动为：缓存实际显示的画面用于抓取展示与揭秘截图，不显示时钟。
        self.presentation_frame=frame.copy()
        self.presentation_frame_at=time.time()
        height,width=frame.shape[:2]
        # ###wxt改，改动为：主画面高度上限由420增至540，利用压缩顶部腾出的空间。
        scale=min(960/width,540/height)
        view=cv2.resize(frame,(int(width*scale),int(height*scale)))
        cv2.putText(view,'LIVE',(12,26),cv2.FONT_HERSHEY_SIMPLEX,.65,(0,255,0),2)
        rgb=cv2.cvtColor(view,cv2.COLOR_BGR2RGB)
        self.photo=ImageTk.PhotoImage(Image.fromarray(rgb))
        self.preview.configure(image=self.photo,text='')

    def update_comparison(self):
        """同时展示四项预测，维护15秒展示录像；人工真值只控制对错颜色。"""
        from cup_comparison_view import grade_snapshot,PredictionRecorder
        if self.closing:
            return
        if self.trial is not None:
            snapshot=read_ui_state(self.trial.folder/'comparison_results.json')
            if snapshot.get('trial_id')==self.trial.trial_id:
                self.comparison_snapshot=grade_snapshot(snapshot,self.comparison_truth)
        self.paint_comparison()
        if (self.trial is not None and self.comparison_snapshot.get('phase')=='complete'
                and self.comparison_snapshot['results'].get('astra',{}).get('status')=='complete'
                and self.prediction_recorder is None and self.presentation_frame is not None):
            self.prediction_recorder=PredictionRecorder(self.trial.folder,self.trial.trial_id,self.comparison_snapshot)
        recorder=self.prediction_recorder
        if recorder is not None and not recorder.closed and not self.presentation_error:
            try:
                recorder.write(self.presentation_frame,stale=time.time()-self.presentation_frame_at>2)
            except Exception as error:
                self.presentation_error=True
                recorder.finish()
                self.status.set('抓取展示视频保存异常：'+str(error))
                save_json(self.trial.folder/'prediction_video_error.json',{'error':str(error),'time':time.time()})
        self.window.after(100,self.update_comparison)

    def paint_comparison(self):
        """仅在本轮结果变化时刷新色条，截图前可同步调用此方法完成着色。"""
        from cup_comparison_view import render_panel
        signature=json.dumps(self.comparison_snapshot,sort_keys=True,ensure_ascii=False)
        if signature!=self.comparison_signature:
            panel=render_panel(self.comparison_snapshot)
            self.comparison_photo=ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(panel,cv2.COLOR_BGR2RGB)))
            self.comparison_bar.configure(image=self.comparison_photo)
            self.comparison_signature=signature

    def start(self):
        """点击后建立新回合，不读取或覆盖上一轮结果。"""
        recorder=getattr(self,'prediction_recorder',None)
        if recorder is not None and not recorder.closed:
            self.status.set('正在完成本轮截图或抓取展示视频，请稍候再开始。')
            return
        if getattr(self,'reveal',None) is not None and not self.reveal.closed:
            self.status.set('请先揭杯并保存本轮真实答案，再开始下一轮。')
            return
        # ###wxt改，改动为：未就绪时禁止开局，并阻止重复开始覆盖正在处理的回合。
        if getattr(self,'api_mode',False) and not vla_ready():
            self.status.set('VLA尚未就绪，暂不能开始；就绪后开始按钮会自动启用。')
            self.start_button.configure(state='disabled')
            return
        if getattr(self,'trial',None) and self.trial.metadata['phase'] in ('recording','awaiting_analysis'):
            return
        # ###wxt改，改动为：自动触发释放相机后，新回合先重连，失败时禁止使用旧末帧启动录像。
        if self.capture is None or not self.capture.isOpened():
            self.connect()
        if self.capture is None or not self.capture.isOpened() or self.frame is None:
            return
        self.trial = TrialRecorder(ROOT / 'vlm_trials')
        self.trial.start()
        # ###wxt改，改动为：新回合清空四项显示，避免沿用上一回合的预测。
        if getattr(self,'comparison_enabled',False):
            from cup_comparison_view import initial_snapshot
            self.comparison_snapshot=initial_snapshot(self.trial.trial_id)
            self.prediction_recorder=None
            self.presentation_error=False
            self.comparison_truth={}
        # ###wxt改，改动为：自动接口回合记录实际分析模式，避免清单仍误标聊天人工判断。
        if getattr(self,'api_mode',False):
            # ###wxt改，改动为：从当前配置记录实际视觉模型名称。
            self.trial.metadata['analysis_mode']='Automatic Responses API; '+str(read_ui_state(ROOT/'yuzapi_config.json').get('model','unknown'))+'; saved camera coordinates.'
            self.trial.publish()
        # ###wxt改，改动为：每轮重置静止计时并单独保存检测日志，避免继承上一轮状态。
        if self.auto_stop:
            from auto_settle import SettleGate, RegionMotion
            # ###wxt改，改动为：无人手且静止持续3秒即触发分析。
            self.gate, self.motion = SettleGate(3), RegionMotion()
            self.detection_log = (self.trial.folder / 'settle.jsonl').open('w',encoding='utf-8')
        self.start_button.configure(state='disabled')
        self.connect_button.configure(state='disabled')
        self.finish_button.configure(state='normal')
        self.result_text.set('录制中：先让镜头清楚看到瓶盖在哪，再盖好并开始操作。')
        print('RECORDING: '+str(self.trial.folder),flush=True)

    def begin_reveal(self):
        """流程结束后启动独立揭秘视频，等待人工选择抓取前的真实位置。"""
        from cup_evidence import RevealRecorder
        self.reveal=RevealRecorder(self.trial.folder,self.trial.trial_id)
        self.truth_choice.set('请选择')
        self.reveal_button.configure(state='normal')
        self.start_button.configure(state='disabled')
        self.status.set('请揭杯展示瓶盖，选择抓取前的真实位置，再点③：自动标绿/红并保存截图。')

    def save_reveal(self):
        """保存用户依据实物揭秘给出的标准答案，不复制模型预测。"""
        mapping={'画面左':'left','画面中':'middle','画面右':'right','无法确认':'unknown'}
        target=mapping.get(self.truth_choice.get())
        if target is None:
            self.status.set('请先选择真实位置；若无法对应抓取前杯子，选择“无法确认”。')
            return
        if self.reveal is None or self.reveal.closed:
            return
        if self.reveal.frames==0:
            self.status.set('揭秘录像还没有画面，请等待相机恢复后再保存。')
            return
        # ###wxt改，改动为：冻结点击揭晓时的相机画面，人工确认后才判对错并截取当前GUI。
        reveal_frame=self.frame.copy() if self.frame is not None else self.presentation_frame.copy()
        frame_time=time.time()
        self.reveal.finish(target)
        self.reveal_button.configure(state='disabled')
        if getattr(self,'comparison_enabled',False):
            from cup_comparison_view import grade_snapshot,capture_result_window
            self.comparison_truth=read_ui_state(self.trial.folder/'ground_truth.json')
            self.comparison_snapshot=grade_snapshot(self.comparison_snapshot,self.comparison_truth)
            self.paint_comparison()
            self.show_frame(reveal_frame)
            # ###wxt改，改动为：揭晓说明只保留真实位置和对错颜色。
            self.result_text.set('真实位置：'+{'left':'画面左','middle':'画面中','right':'画面右','unknown':'无法确认'}[target]+'  ·  绿色正确，红色错误。')
            self.status.set('本轮已揭晓 · 正在保存结果截图')
            try:
                path=capture_result_window(self.window,self.trial.folder,self.comparison_snapshot,self.comparison_truth,frame_time)
                self.status.set('结果截图已保存：'+path.name+'；可开始新一轮。')
            except Exception as error:
                self.status.set('答案已保存，截图失败：'+str(error))
                save_json(self.trial.folder/'result_screenshot_error.json',{'error':str(error)})
        else:
            self.status.set('揭秘录像和标准答案已保存，可开始新一轮。')

    def open_reference(self):
        """打开当前回合抓取前的停稳末帧，帮助人工按原位置标注答案。"""
        if self.trial and (self.trial.folder/'final.jpg').exists():
            os.startfile(str(self.trial.folder/'final.jpg'))

    def resume_recovery(self):
        """记录人工已恢复抓取前布局与起始姿态；真正重试仍须服务和相机交接通过。"""
        if not self.trial or self.trial.metadata['phase']!='awaiting_analysis' or not vla_ready():
            return
        request=read_ui_state(self.trial.folder/'recovery_request.json')
        if request.get('trial_id')!=self.trial.trial_id:
            return
        save_json(self.trial.folder/'recovery_resume.json',{'trial_id':self.trial.trial_id,
            'attempt':request['attempt'],'restored_reference_layout':True,'time':time.time()})
        self.resume_button.configure(state='disabled')
        self.status.set('已记录人工复位，等待检查流程继续；请保持场景不动。')

    def stop_retry(self):
        """阻止后续抓取；正在执行的一次由控制端正常结束，紧急停止仍用Esc。"""
        if self.trial and self.trial.metadata['phase']=='awaiting_analysis':
            save_json(self.trial.folder/'stop_retry.json',{'trial_id':self.trial.trial_id,'time':time.time()})
            self.status.set('已请求结束后续重试；当前动作结束后进入揭秘录像。紧急停止请按Esc。')

    def finish(self, reason='manual_stop'):
        """按reason标记录像结束原因并完整落盘，供后台识别正常触发。"""
        if not self.trial or self.trial.metadata['phase']!='recording':
            return
        # ###wxt改，改动为：结束原因先于清单发布写入，手动结束也能被后台识别。
        self.trial.metadata['trigger_reason']=reason
        metadata = self.trial.finish()
        # ###wxt改，改动为：结束录像时关闭检测日志，确保触发依据可复核。
        if self.detection_log is not None:
            self.detection_log.close()
            self.detection_log = None
        self.finish_button.configure(state='disabled')
        self.connect_button.configure(state='disabled' if self.api_mode else 'normal')
        # ###wxt改，改动为：按真实模式和结束原因提示，自动接口不再误报等待聊天。
        ending='（达到90秒录像上限）' if reason=='duration_limit' else ''
        pending='等待后台视觉接口处理……' if self.api_mode else '等待当前聊天分析……'
        self.status.set(f'录像已保存，共{metadata["frames"]}帧{ending}。'+pending)
        self.result_text.set('等待后台视觉接口，请保持场景不动。' if self.api_mode else '等待分析。若聊天没有继续，请在聊天发送“录好了”。这不是自动VLM API。')
        print('AWAITING_ANALYSIS: '+json.dumps(metadata,ensure_ascii=False),flush=True)

    def check_result(self):
        """仅接收回合ID匹配的分析文件，避免展示上一轮答案。"""
        if self.closing:
            return
        if getattr(self,'api_mode',False):
            self.worker_available=vla_ready()
            # ###wxt改，改动为：区分执行中、等待视觉判断与服务未就绪，避免忙碌被误报为故障。
            worker=read_ui_state(ROOT/'cup_commands/worker_status.json')
            pending=getattr(self,'reveal',None) is not None and not self.reveal.closed
            active=self.trial and self.trial.metadata['phase'] in ('recording','awaiting_analysis')
            if worker.get('phase')=='executing':
                self.service_status.set('VLA抓取中')
            elif self.worker_available:
                self.service_status.set('VLA就绪 · 待揭秘' if pending else ('VLA处理中' if active else 'VLA就绪'))
            else:
                self.service_status.set('VLA未就绪')
        if self.trial and self.trial.metadata['phase']=='awaiting_analysis':
            # ###wxt改，改动为：显示后台MLLM调用和VLA执行进度，防止自动触发后界面只有等待聊天提示。
            pipeline_path = self.trial.folder / 'pipeline_status.json'
            if pipeline_path.exists():
                # ###wxt改，改动为：短暂读锁不打断结果轮询，避免界面停留在旧状态。
                pipeline = read_ui_state(pipeline_path)
                # ###wxt改，改动为：比较模式状态区使用短句，详细分数仍保存在原回执中。
                if getattr(self,'comparison_enabled',False) and pipeline.get('phase') in ('analyzing','executing'):
                    self.status.set('正在预测，四项结果将同时展示。' if pipeline['phase']=='analyzing' else '四项预测已展示 · VLA正在抓取')
                else:
                    self.status.set(pipeline.get('message','自动流程处理中……'))
                if getattr(self,'api_mode',False):
                    self.stop_retry_button.configure(state='normal')
                    resumed=read_ui_state(self.trial.folder/'recovery_resume.json')
                    request=read_ui_state(self.trial.folder/'recovery_request.json')
                    needs_resume=pipeline.get('phase')=='needs_reset' and resumed.get('attempt')!=request.get('attempt')
                    self.resume_button.configure(state='normal' if needs_resume and self.worker_available else 'disabled')
            result_path = self.trial.folder / 'result.json'
            if result_path.exists():
                result = read_ui_state(result_path)
                if result.get('trial_id')==self.trial.trial_id:
                    self.result_text.set(result['message'])
                    # ###wxt改，改动为：失败回执保留失败状态，不再统一显示分析完成。
                    failed=result.get('phase')=='failed' or result.get('execution',{}).get('phase','complete')!='complete'
                    if getattr(self,'comparison_enabled',False) and not failed:
                        self.result_text.set('抓取流程已结束。请揭杯展示瓶盖，选择真实位置并点击③保存截图。')
                    self.trial.metadata['phase']='failed' if failed else 'completed'
                    self.trial.publish()
                    enabled=not getattr(self,'api_mode',False) or self.worker_available
                    self.start_button.configure(text='① 开始新一轮',state='normal' if enabled else 'disabled')
                    # ###wxt改，改动为：控制端完成并释放设备后自动恢复本地实时预览。
                    self.connect_button.configure(state='normal')
                    if self.capture is None or not self.capture.isOpened():
                        self.connect()
                    self.status.set('本轮失败，请查看下方原因；未完成自动抓取。' if failed else '本轮流程结束，请揭杯验证结果；抓取是否成功需现场确认。')
                    if getattr(self,'api_mode',False):
                        self.resume_button.configure(state='disabled')
                        self.stop_retry_button.configure(state='disabled')
                        self.begin_reveal()
        self.window.after(1000,self.check_result)

    def close(self):
        """退出时落盘当前录像并释放相机。"""
        self.closing = True
        # ###wxt改，改动为：关闭窗口也正常封装MP4，将未完成片段标为中止。
        recorder=getattr(self,'prediction_recorder',None)
        if recorder is not None and not recorder.closed:
            recorder.finish()
        if self.trial and self.trial.metadata['phase']=='awaiting_analysis':
            save_json(self.trial.folder/'stop_retry.json',{'trial_id':self.trial.trial_id,'time':time.time(),'reason':'ui_closed'})
        # ###wxt改，改动为：关闭窗口也落盘揭秘录像，但未人工确认的答案只能标为未知。
        if getattr(self,'reveal',None) is not None and not self.reveal.closed:
            self.reveal.finish('unknown')
        if self.trial and self.trial.metadata['phase']=='recording':
            self.trial.finish()
        if self.capture is not None:
            self.capture.release()
        # ###wxt改，改动为：窗口退出时释放检测器和未关闭的日志。
        if self.detection_log is not None:
            self.detection_log.close()
        if self.hand_detector is not None:
            self.hand_detector.close()
        save_json(ROOT / 'vlm_trials/ui_ready.json',{'pid':os.getpid(),'phase':'closed'})
        self.window.destroy()


def main():
    """打开本地可交互窗口，不连接机器人或外部模型服务。"""
    sys.stdout.reconfigure(encoding='utf-8')
    parser = argparse.ArgumentParser(description=__doc__)
    # ###wxt改，改动为：默认使用本次实拍确认的固定相机0。
    parser.add_argument('--camera',type=int,default=0)
    # ###wxt改，改动为：提供自动停稳结束开关，不改变默认录像行为。
    parser.add_argument('--auto-stop',action='store_true')
    # ###wxt改，改动为：自动接口模式显示后台进度，视觉与控制进程需在外部先启动。
    parser.add_argument('--api-mode',action='store_true')
    args = parser.parse_args()
    (ROOT / 'vlm_trials').mkdir(exist_ok=True)
    window = tk.Tk()
    CupTestUI(window,args.camera,args.auto_stop,args.api_mode)
    window.mainloop()


if __name__ == '__main__':
    main()
