"""云端SAMURAI离线对照入口；只读取上传的交换视频和初始提示，不读取最终答案。"""
import argparse
import gc
import json
from pathlib import Path
import sys
import time
from unittest.mock import patch

import cv2
import numpy as np
import torch
from lazy_video_frames import LazyVideoFrames
from samurai_compare_offline import final_slot, uncertainty_windows


def track_one(spec,root,destination,variant,size,checkpoint):
    """逐帧跟踪一个目标，隔离每段卡尔曼状态，保存回放、告警和末帧位置。"""
    from sam2.build_sam import build_sam2_video_predictor
    import sam2.sam2_video_predictor as module
    output=destination/spec['trial']
    output.mkdir(parents=True,exist_ok=False)
    stamps=[json.loads(l)['elapsed'] for l in (root/spec['stamps']).read_text().splitlines()]
    detections={int(k):v for k,v in json.loads((root/spec['detections']).read_text()).items()}
    started=time.perf_counter()
    predictor=build_sam2_video_predictor(f'configs/samurai/{variant}.yaml',str(checkpoint),device='cuda:0',hydra_overrides_extra=[f'++model.image_size={size}'])
    if not predictor.samurai_mode:raise ValueError('不是SAMURAI模式')
    frames=LazyVideoFrames(root/spec['video'],image_size=size)
    if len(frames)!=len(stamps):raise ValueError('时间戳和帧数不符')
    writer=cv2.VideoWriter(str(output/'replay.avi'),cv2.VideoWriter_fourcc(*'MJPG'),(len(stamps)-1)/(stamps[-1]-stamps[0]),(frames.width,frames.height))
    if not writer.isOpened():raise OSError('回放创建失败')
    records=[]
    previous_box=None
    reference_area=None
    try:
        with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
            with patch.object(module,'load_video_frames',return_value=(frames,frames.height,frames.width)):
                state=predictor.init_state(str(output),offload_video_to_cpu=True)
            predictor.add_new_points_or_box(state,frame_idx=0,obj_id=1,box=spec['initial_box'])
            torch.cuda.synchronize()
            tick=time.perf_counter()
            with (output/'frames.jsonl').open('w') as log:
                for idx,ids,masks in predictor.propagate_in_video(state):
                    mask=masks[0,0].float().cpu().numpy()>0
                    elapsed=time.perf_counter()-tick
                    xy=np.argwhere(mask)
                    box=None
                    area=int(mask.sum())
                    if xy.size:
                        y,x=xy.min(axis=0);y2,x2=xy.max(axis=0)
                        box=list(map(int,[x,y,x2,y2]))
                    if reference_area is None:reference_area=max(1,area)
                    reasons=[]
                    if box is None:reasons.append('empty_mask')
                    if area<.35*reference_area or area>2.5*reference_area:reasons.append('mask_area_changed')
                    if len(detections[idx])!=3:reasons.append('not_three_visible_detections')
                    from samurai_compare_offline import iou
                    if box is not None:
                        if max([iou(box,b) for b in detections[idx]]+[0])<.2:reasons.append('no_detection_agreement')
                        if previous_box is not None:
                            delta=np.linalg.norm(np.array(box[:2])+np.array(box[2:])-np.array(previous_box[:2])-np.array(previous_box[2:]))/2
                            if delta>.7*max(1,previous_box[2]-previous_box[0]):reasons.append('large_jump')
                    record={'frame':idx,'time_seconds':stamps[idx],'box':box,'mask_area':area,'inference_seconds':elapsed,'review_reasons':reasons}
                    records.append(record);log.write(json.dumps(record)+'\n')
                    raw=frames.raw(idx)
                    raw[mask]=(raw[mask]*.6+np.array([0,255,0])*.4).astype(np.uint8)
                    if box:cv2.rectangle(raw,tuple(box[:2]),tuple(box[2:]),(0,255,0),2)
                    cv2.putText(raw,f'SAMURAI {variant} | frame {idx} t={stamps[idx]:.2f}s',(5,22),cv2.FONT_HERSHEY_SIMPLEX,.45,(0,0,255),1)
                    writer.write(raw)
                    if idx%100==0 or idx==len(stamps)-1:
                        log.flush()
                        progress={'trial':spec['trial'],'processed':idx+1,'total':len(stamps),'seconds':time.perf_counter()-started}
                        (output/'progress.json').write_text(json.dumps(progress))
                        cv2.imwrite(str(output/f'frame_{idx:04d}.jpg'),raw)
                        print(json.dumps(progress),flush=True)
                    previous_box=box
                    tick=time.perf_counter()
        if len(records)!=len(stamps):raise ValueError('尚未处理全部帧')
        windows=uncertainty_windows([bool(r['review_reasons']) for r in records],stamps)
        result={'trial':spec['trial'],'variant':variant,'image_size':size,'device':'RTX4090','dtype':'cuda autocast bfloat16','samurai_mode':bool(predictor.samurai_mode),'frames':len(records),'initial_box':spec['initial_box'],'initial_holder_label':spec['initial_holder_label'],'initialization_source':spec['initialization_source'],'seconds':time.perf_counter()-started,'median_frame_seconds':float(np.median([r['inference_seconds'] for r in records[1:]])),'final_box':records[-1]['box'],'final_detections':detections[len(stamps)-1],'answer':final_slot(records[-1]['box'],detections[len(stamps)-1]),'empty_masks':sum(r['box'] is None for r in records),'review_windows':windows,'review_duration_fraction':sum(stamps[b]-stamps[a] for a,b in windows)/(stamps[-1]-stamps[0]),'gpu_peak_allocated_gib':torch.cuda.max_memory_allocated()/2**30,'notes':['起点沿用之前仅开头片段的astra识别，已核对开头无换杯。','未上传GT或揭秘；单目标逐帧跟踪；末帧定位用同一YOLO缓存。','疑难覆盖包含YOLO漏检告警，不能当作SAMURAI身份置信度。','耗时含加载、跟踪、回放写盘，不含上传、缓存检测及初始API；未运行局部复核。']}
        # ###wxt改，改动为：按每段清单记录真实初始化来源，避免新录像误沿用旧实验说明。
        result['notes'][0]='起点来源：'+str(spec['initialization_source'])
        (output/'result.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
        print('RESULT',json.dumps(result,ensure_ascii=False),flush=True)
    finally:
        writer.release();frames.close()
    del state,predictor
    gc.collect();torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()


def main():
    """按清单处理独立录像；仅使用现有GPU推理，不加载VLA或操作机器人。"""
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',required=True)
    parser.add_argument('--out',required=True)
    parser.add_argument('--checkpoint',required=True)
    parser.add_argument('--variant',required=True)
    parser.add_argument('--size',type=int,required=True)
    parser.add_argument('--samurai-root',required=True)
    args=parser.parse_args()
    sys.path.insert(0,args.samurai_root)
    torch.set_num_threads(4)
    root=Path(args.root)
    for spec in json.loads((root/'manifest.json').read_text()):
        track_one(spec,root,Path(args.out),args.variant,args.size,Path(args.checkpoint))


if __name__=='__main__':
    main()
