"""用独立视觉请求检查实际执行证据，输出受约束的成功或恢复决策。"""
import argparse
import base64
import json
import math
from pathlib import Path
import time
import cv2
import numpy as np
from cup_mllm import api_json, build_request, load_config, response_text
from vlm_trial import save_json

PROMPT='''你是机械臂三仙归洞任务的结果检查员，只根据图片中的实际证据判断。
REF是抓取前固定相机末帧；F编号为执行中固定相机帧，W编号为同时间轴的腕相机帧。
任务是抬起盖住瓶盖的杯子，使瓶盖显露。控制端执行完不等于抓取成功。
success必须实际看到杯子被抬离桌面，并且该杯底下的瓶盖显露；看到夹爪闭合、杯子倾斜、
别处的黄色物体或仅听说目标在哪，均不能证明成功。遮挡时必须unknown。
wrong_cup仅当确实抬起杯子且清楚看到该杯底下没有瓶盖；看不清不能断言抓错。
grasp_failed表示没有成功抬起杯子。held_object描述最后帧夹爪实际是否持杯，不能用历史状态代替。
retry_target指本轮被尝试抓取的计划杯子当前的画面左中右。target_identity_preserved指能否从参考帧连续跟踪这只计划杯，
不是声称知道隐藏瓶盖的位置；夹爪为空且这只计划杯仍在原位时可以给出原位置。
杯子被推乱、交叉或这只计划杯身份不明必须unknown。
不得把计划选择的杯子当作有瓶盖的真值；本请求没有人工答案。
仅输出JSON：{"outcome":"success|grasp_failed|wrong_cup|unknown","confidence":0到1,
"cup_lifted":true或false或null,"cap_revealed":true或false或null,
"held_object":"empty|cup|unknown","hand_present":true或false或null,
"scene_stable":true或false或null,"target_identity_preserved":true或false或null,
"retry_target":"left|middle|right|unknown","reason":"可见证据与不确定原因"}。'''


def parse_check(content):
    """校验独立检查输出，拒绝越界数值、字符串布尔值和未知状态。"""
    content=content.strip()
    if content.startswith('```') and content.endswith('```'):
        content=content.split('\n',1)[1].rsplit('```',1)[0].strip()
    data=json.loads(content)
    if not isinstance(data,dict) or data.get('outcome') not in ('success','grasp_failed','wrong_cup','unknown'):
        raise ValueError('检查模型未返回有效结果类型')
    confidence=data.get('confidence')
    if type(confidence) not in (int,float) or not math.isfinite(confidence) or not 0<=confidence<=1:
        raise ValueError('检查模型分数无效')
    if data.get('held_object') not in ('empty','cup','unknown') or data.get('retry_target') not in ('left','middle','right','unknown'):
        raise ValueError('检查模型的夹持状态或当前目标无效')
    for field in ('cup_lifted','cap_revealed','hand_present','scene_stable','target_identity_preserved'):
        if field not in data or (data[field] is not None and type(data[field]) is not bool):
            raise ValueError('检查模型字段无效：'+field)
    return data


def recovery_action(check,minimum=.8):
    """将已校验观察映射为success、retry或pause，不生成任何任意动作文本。"""
    check=parse_check(json.dumps(check))
    if check['confidence']<minimum:
        return 'pause'
    if check['outcome']=='success' and check['cup_lifted'] is True and check['cap_revealed'] is True:
        return 'success'
    if (check['outcome']=='grasp_failed' and check['cup_lifted'] is False and
        check['held_object']=='empty' and check['hand_present'] is False and
        check['scene_stable'] is True and check['target_identity_preserved'] is True and
        check['retry_target'] in ('left','middle','right')):
        return 'retry'
    return 'pause'


def jpeg_frame(frame,label,elapsed):
    """把BGR证据帧编码为接口图片，附视角标识及执行时间。"""
    ok,encoded=cv2.imencode('.jpg',frame,[cv2.IMWRITE_JPEG_QUALITY,80])
    if not ok:
        raise ValueError('检查证据无法编码')
    return {'frame':label,'elapsed':float(elapsed),'jpeg_base64':base64.b64encode(encoded).decode('ascii')}


def execution_frames(trial_folder,eval_folder,max_per_camera=32,reference_path=None):
    """读取抓取前末帧及两路执行视频，绝不读取人工答案或揭秘录像。"""
    trial_folder,eval_folder=Path(trial_folder),Path(eval_folder)
    reference=cv2.imread(str(reference_path or trial_folder/'final.jpg'))
    if reference is None:
        raise ValueError('缺少抓取前末帧')
    frames=[jpeg_frame(reference,'REF',-1)]
    stamps=[json.loads(line) for line in (eval_folder/'videos/frames.jsonl').read_text(encoding='utf-8').splitlines()]
    for name,prefix in [('fixed','F'),('handeye','W')]:
        capture=cv2.VideoCapture(str(eval_folder/'videos'/f'{name}.mp4'))
        try:
            count=int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
            if not capture.isOpened() or count<=0 or len(stamps)<count:
                raise ValueError('执行视频或时间戳缺失：'+name)
            selected=np.unique(np.linspace(0,count-1,min(count,max_per_camera)).astype(int))
            for index in selected:
                capture.set(cv2.CAP_PROP_POS_FRAMES,int(index))
                ok,frame=capture.read()
                if not ok:
                    raise ValueError('执行视频无法读帧：'+name)
                frames.append(jpeg_frame(frame,prefix+str(index),stamps[index]['elapsed_seconds']))
        finally:
            capture.release()
    return [frames[0]]+sorted(frames[1:],key=lambda item:item['elapsed'])


def assess_execution(trial_folder,eval_folder,config,attempt='attempt_001',planned_target=None,reference_path=None):
    """检查一次已结束执行并保存独立审计，返回观察与恢复建议；本函数不控制电机。"""
    folder=Path(trial_folder)/'checks'/attempt
    folder.mkdir(parents=True,exist_ok=False)
    frames=execution_frames(trial_folder,eval_folder,config.get('supervisor_frames_per_camera',32),reference_path)
    request=build_request(config.get('supervisor_model',config['model']),frames)
    request['instructions']=PROMPT
    if planned_target is None:
        try:
            planned_target=json.loads((Path(trial_folder)/'mllm_decision.json').read_text(encoding='utf-8')).get('target')
        except (OSError,ValueError):
            pass
    if planned_target in ('left','middle','right'):
        request['input'][0]['content'].insert(0,{'type':'input_text','text':f'本轮计划抓取REF画面中的{planned_target}杯。此标签只是执行计划，不是瓶盖真实位置；仅用于跟踪本轮尝试的杯子。'})
    request['max_output_tokens']=1800
    save_json(folder/'frames.json',{'execution_folder':str(eval_folder),
        'reference_image':str(reference_path or Path(trial_folder)/'final.jpg'),
        'planned_target':planned_target,
        'frames':[{k:v for k,v in frame.items() if k!='jpeg_base64'} for frame in frames]})
    started=time.monotonic()
    response=api_json(config,'responses',request)
    save_json(folder/'response.json',{'response':response,'elapsed_seconds':time.monotonic()-started})
    check=parse_check(response_text(response))
    check['action']=recovery_action(check,config.get('supervisor_minimum_confidence',.8))
    check['model']=request['model']
    check['inference_seconds']=time.monotonic()-started
    save_json(folder/'check.json',check)
    return check


def main():
    """仅对保存的执行录像进行离线检查，不发送机器人动作。"""
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--trial',type=Path,required=True)
    parser.add_argument('--execution',type=Path,required=True)
    parser.add_argument('--attempt',default='offline_'+str(time.time_ns()))
    parser.add_argument('--config',type=Path,default=Path(__file__).with_name('yuzapi_config.json'))
    args=parser.parse_args()
    print(json.dumps(assess_execution(args.trial,args.execution,load_config(args.config),args.attempt),ensure_ascii=False,indent=2))


if __name__=='__main__':
    main()
