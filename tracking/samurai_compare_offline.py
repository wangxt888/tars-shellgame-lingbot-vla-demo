"""用SAMURAI逐帧跟踪三段录像的目标杯，独立保存定位、疑难窗口和回放，不控制机械臂。"""
import argparse
import bisect
import gc
import json
from pathlib import Path
import sys
import time
from unittest.mock import patch

import cv2
import numpy as np

ROOT=Path(__file__).resolve().parent


def iou(a,b):
    """计算两个矩形的交并比；空框返回零。"""
    if a is None or b is None:return 0.
    inter=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
    union=max(0,a[2]-a[0])*max(0,a[3]-a[1])+max(0,b[2]-b[0])*max(0,b[3]-b[1])-inter
    return inter/union if union>0 else 0.


def final_slot(box,detections):
    """按末帧三个杯框匹配目标；目标丢失、框数不足或匹配不唯一时返回空。"""
    if box is None or len(detections)!=3:return None
    ordered=sorted(detections,key=lambda b:b[0]+b[2])
    scores=[iou(box,b) for b in ordered]
    ranked=sorted(scores,reverse=True)
    if ranked[0]<.2 or ranked[0]-ranked[1]<.1:return None
    return ['left','middle','right'][int(np.argmax(scores))]


def uncertainty_windows(flags,stamps,padding=.4):
    """按逐帧真实时间扩展并合并疑难标记，返回包含所有事件的帧索引区间。"""
    windows=[]
    for i,flag in enumerate(flags):
        if not flag:continue
        a=max(0,bisect.bisect_left(stamps,stamps[i]-padding))
        b=min(len(stamps)-1,bisect.bisect_right(stamps,stamps[i]+padding)-1)
        if windows and a<=windows[-1][1]+1:
            windows[-1][1]=max(windows[-1][1],b)
        else:
            windows.append([a,b])
    return windows


def run_trial(name,destination,image_size):
    """用与旧跟踪器相同的初始杯框跟踪单一目标，保存每帧分割及末帧位置。"""
    import torch
    from lazy_video_frames import LazyVideoFrames
    sys.path.insert(0,str(ROOT/'vendor/samurai-source/sam2'))
    from sam2.build_sam import build_sam2_video_predictor
    import sam2.sam2_video_predictor as module
    trial=ROOT/'vlm_trials'/name
    prior=ROOT/'research/hybrid_comparison_20261024'/name
    initial=json.loads((prior/'initial_response.json').read_text(encoding='utf-8'))
    from cup_mllm import response_text
    holder=json.loads(response_text(initial['response']))['holder']
    if type(holder) is not int or holder not in range(3):raise ValueError('起始片段未确认目标')
    detection={int(k):v for k,v in json.loads((prior/'detections.json').read_text()).items()}
    oldtrack=json.loads((prior/'track.json').read_text())
    init=oldtrack['init']
    if init!=0:raise ValueError('本次对照仅支持首帧三杯初始化')
    boxes=sorted(detection[init],key=lambda b:b[0]+b[2])
    if len(boxes)!=3:raise ValueError('首帧没有三个杯框')
    # 三段开头拼图均已核对：首次展示瓶盖前无换杯，开头识别标签对应首帧同一杯。
    prompt=boxes[holder]
    stamps=[json.loads(l)['elapsed'] for l in (trial/'frames.jsonl').read_text().splitlines()]
    output=destination/name
    output.mkdir(parents=True,exist_ok=False)
    started=time.perf_counter()
    # 每段新建预测器，隔离模型内部卡尔曼状态，避免三段互相污染。
    predictor=build_sam2_video_predictor('configs/samurai/sam2.1_hiera_t.yaml',str(ROOT/'models/sam2.1_hiera_tiny.pt'),device='cpu',hydra_overrides_extra=[f'++model.image_size={image_size}'])
    if not predictor.samurai_mode:raise ValueError('加载结果不是SAMURAI模式')
    predictor.fill_hole_area=0
    frames=LazyVideoFrames(trial/'raw.avi',image_size=image_size)
    if len(stamps)!=len(frames):raise ValueError('视频帧数与时间戳不一致')
    fps=(len(stamps)-1)/(stamps[-1]-stamps[0])
    writer=cv2.VideoWriter(str(output/'replay.avi'),cv2.VideoWriter_fourcc(*'MJPG'),fps,(frames.width,frames.height))
    if not writer.isOpened():raise OSError('回放文件创建失败')
    records=[]
    reference_area=None
    last_box=None
    try:
        with torch.inference_mode():
            with patch.object(module,'load_video_frames',return_value=(frames,frames.height,frames.width)):
                state=predictor.init_state(str(output),offload_video_to_cpu=True)
            predictor.add_new_points_or_box(state,frame_idx=0,obj_id=1,box=prompt)
            with (output/'frames.jsonl').open('w',encoding='utf-8') as log:
                tick=time.perf_counter()
                for idx,ids,masks in predictor.propagate_in_video(state):
                    duration=time.perf_counter()-tick
                    mask=masks[0,0].float().cpu().numpy()>0
                    xy=np.argwhere(mask)
                    area=int(mask.sum())
                    box=None
                    if xy.size:
                        y,x=xy.min(axis=0);y2,x2=xy.max(axis=0)
                        box=list(map(int,[x,y,x2,y2]))
                    if reference_area is None:reference_area=max(1,area)
                    reasons=[]
                    if box is None:reasons.append('empty_mask')
                    if area<.35*reference_area or area>2.5*reference_area:reasons.append('mask_area_changed')
                    if len(detection.get(idx,[]))!=3:reasons.append('not_three_visible_detections')
                    if box is not None:
                        if max([iou(box,b) for b in detection.get(idx,[])]+[0])<.2:reasons.append('no_detection_agreement')
                        if last_box is not None:
                            delta=np.linalg.norm(np.array(box[:2])+np.array(box[2:])-np.array(last_box[:2])-np.array(last_box[2:]))/2
                            if delta>.7*max(1,last_box[2]-last_box[0]):reasons.append('large_jump')
                    record={'frame':idx,'time_seconds':stamps[idx],'box':box,'mask_area':area,'inference_seconds':duration,'review_reasons':reasons}
                    records.append(record)
                    log.write(json.dumps(record)+'\n');log.flush()
                    raw=frames.raw(idx)
                    raw[mask]=(raw[mask]*.6+np.array([0,255,0])*.4).astype(np.uint8)
                    if box:cv2.rectangle(raw,tuple(box[:2]),tuple(box[2:]),(0,255,0),2)
                    cv2.putText(raw,f'SAMURAI target | frame {idx} | t={stamps[idx]:.2f}s',(5,22),cv2.FONT_HERSHEY_SIMPLEX,.5,(0,0,255),1)
                    writer.write(raw)
                    if idx%100==0 or idx==len(frames)-1:
                        progress={'trial':name,'processed':idx+1,'total':len(frames),'elapsed_seconds':time.perf_counter()-started,'last_box':box}
                        (output/'progress.json').write_text(json.dumps(progress),encoding='utf-8')
                        cv2.imwrite(str(output/f'frame_{idx:04d}.jpg'),raw)
                        print(json.dumps(progress),flush=True)
                    last_box=box
                    tick=time.perf_counter()
        if len(records)!=len(frames):raise ValueError('传播未覆盖完整录像')
        windows=uncertainty_windows([bool(r['review_reasons']) for r in records],stamps)
        answer=final_slot(last_box,detection[len(frames)-1])
        result={'trial':name,'model':'SAMURAI + SAM2.1 Hiera Tiny','samurai_mode':bool(predictor.samurai_mode),'device':'cpu','image_size':image_size,'frames':len(records),'initial_box':prompt,'initial_holder_label':holder,'initialization_source':'previous initial-only astra decision; no initial exchange verified on startup sheets','initial_api_seconds':initial['seconds'],'initial_api_usage':{k:initial['response'].get('usage',{}).get(k) for k in ['input_tokens','output_tokens']},'seconds':time.perf_counter()-started,'median_frame_seconds':float(np.median([r['inference_seconds'] for r in records[1:]])),'final_box':last_box,'final_detections':detection[len(frames)-1],'answer':answer,'review_windows':windows,'review_duration_fraction':sum(stamps[b]-stamps[a] for a,b in windows)/(stamps[-1]-stamps[0]),'notes':['每帧处理；无中途人工修正，无最终答案输入。','单目标跟踪，最终位置匹配复用同一YOLO末帧三杯检测。','疑难覆盖为启发式告警，不能检出所有身份错误；未调用局部MLLM。','输入512，CPU关闭可选CUDA小孔后处理；不代表默认1024结果。','samurai seconds仅含本次模型加载、跟踪和写盘，不含已缓存检测与初始API。']}
        (output/'result.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
        print('SAMURAI_RESULT',json.dumps(result,ensure_ascii=False),flush=True)
    finally:
        writer.release();frames.close()
    del state,predictor
    gc.collect()


def main():
    """依次处理三段原始录像，CPU线程固定四个，结果不覆盖既有实验。"""
    import torch
    torch.set_num_threads(4)
    parser=argparse.ArgumentParser()
    parser.add_argument('--trials',nargs='+',required=True)
    parser.add_argument('--out',required=True)
    parser.add_argument('--image-size',type=int,default=512)
    args=parser.parse_args()
    for name in args.trials:
        run_trial(name,Path(args.out),args.image_size)


if __name__=='__main__':
    main()
