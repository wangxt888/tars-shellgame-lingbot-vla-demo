"""自动监听停稳回合、调用视觉模型，并可向预加载VLA发布一次性抓杯任务。"""
import argparse
import json
from pathlib import Path
import sys
import time
import uuid
from datetime import datetime
from cup_mllm import analyze_trial, api_json, load_config, parse_decision
from vlm_trial import save_json

ROOT = Path(__file__).resolve().parent
TOOLS = Path('D:/vla/lingbot_so101_setup/tools')
sys.path.insert(0,str(TOOLS))
from cup_command_queue import write_json


def authorize_dispatch(decision, stale, worker, now):
    """检查场景未变且VLA仍在等待，返回原始画面目标标签，异常时拒绝下发。"""
    # ###wxt改，改动为：执行前沿用已声明的评分策略复核，不把低分最高候选重新按严格阈值拒绝。
    checked=parse_decision(json.dumps(decision),selection_policy=decision.get('selection_policy','strict'))
    if checked['target']!=decision.get('target'):
        raise ValueError('目标与候选最高分不一致，未发送动作')
    if stale:
        raise ValueError('推理期间手重新进入或画面移动，本次结果作废，请重新录制')
    if worker.get('phase')!='ready' or not 0 <= now-worker.get('updated_at',0)<4:
        raise ValueError('VLA未就绪或就绪心跳已过期，未发送抓取指令')
    return decision['target']


def read_json(path):
    """读取共享状态；文件不存在或尚不可读时返回空字典。"""
    try:
        return json.loads(Path(path).read_text(encoding='utf-8-sig'))
    except (OSError,ValueError):
        return {}


def publish_result(metadata, message, **extra):
    """发布当前回合的界面结果，不把API输出直接当作控制命令。"""
    save_json(Path(metadata['folder'])/'result.json',
              {'trial_id':metadata['trial_id'],'message':message,'verified':False,**extra})
    print(message,flush=True)


def release_preview_camera(metadata, timeout=10):
    """请求界面释放相机，等待同回合确认；超时禁止下发动作。"""
    folder=Path(metadata['folder'])
    # ###wxt改，改动为：每次抓取使用独立交接标识，重试不能复用旧释放确认。
    request_id=uuid.uuid4().hex
    save_json(folder/'camera_release_request.json',{'trial_id':metadata['trial_id'],'request_id':request_id})
    deadline=time.monotonic()+timeout
    while time.monotonic()<deadline:
        ack=read_json(folder/'camera_release_ack.json')
        if ack.get('trial_id')==metadata['trial_id'] and ack.get('phase')=='released' and ack.get('request_id')==request_id:
            return ack
        time.sleep(.05)
    raise TimeoutError('界面未确认释放相机，未发送机械臂指令')


def resume_preview_camera(metadata):
    """执行结束后把相机归还界面，检查模型等待期间继续实时预览。"""
    folder=Path(metadata['folder'])
    request=read_json(folder/'camera_release_request.json')
    save_json(folder/'camera_resume_request.json',{'trial_id':metadata['trial_id'],'request_id':request.get('request_id')})


def find_execution(command,receipt,root=Path('D:/vla/lingbot_so101_setup')):
    """按指令时间窗口及语言任务唯一匹配执行记录，拒绝错用上轮录像。"""
    from cup_command_queue import TASKS
    matches=[]
    for folder in root.glob('eval30_*'):
        report=read_json(folder/'report.json')
        try:
            started=datetime.fromisoformat(report['started_utc']).timestamp()
        except (KeyError,ValueError,TypeError):
            continue
        if (command['created_at']-1<=started<=receipt['updated_at']+1 and
            report.get('task')==TASKS[command['target']] and report.get('phase')==receipt['phase']):
            matches.append(folder)
    if len(matches)!=1:
        raise ValueError('无法唯一匹配本次执行录像，停止重试以免误用旧证据')
    return matches[0]


def wait_receipt(command_dir,job_id,timeout=210):
    """等待一次动作终态，不把执行超时当作动作已经结束。"""
    deadline=time.monotonic()+timeout
    while time.monotonic()<deadline:
        receipt=read_json(Path(command_dir)/(job_id+'.result.json'))
        if receipt.get('phase') in ('complete','failed','interrupted','rejected'):
            return receipt
        time.sleep(.2)
    raise ValueError('等待VLA回执超时；未确认动作结束，不会继续抓取')


def supervised_execution(metadata,decision,config):
    """逐次检查实际录像，抓空自动重试；持错杯或状态不明时等待人工恢复。"""
    from cup_supervisor import assess_execution
    folder=Path(metadata['folder'])
    command_dir=Path(config['command_dir'])
    job_id=metadata['trial_id']
    target=decision['target']
    logical_candidate=target
    attempt=0
    consecutive_failures=0
    excluded=set()
    checks=[]
    while True:
        attempt+=1
        command=read_json(command_dir/(job_id+'.claimed')) or read_json(command_dir/(job_id+'.json'))
        receipt=wait_receipt(command_dir,job_id)
        command=read_json(command_dir/(job_id+'.claimed')) or command
        if receipt['phase']!='complete':
            raise ValueError('控制端未正常结束：'+receipt['phase']+'；不继续重试')
        resume_preview_camera(metadata)
        if (folder/'stop_retry.json').exists():
            return {'outcome':'stopped','execution':receipt,'checks':checks,'attempts':attempt}
        eval_folder=find_execution(command,receipt)
        status={'phase':'verifying','message':f'第{attempt}次动作已结束，视觉检查员正在检查实际抓取结果；实时预览继续。'}
        save_json(folder/'pipeline_status.json',status)
        ack=read_json(folder/'camera_release_ack.json')
        reference=folder/ack['reference_image'] if ack.get('reference_image') else folder/'final.jpg'
        check=assess_execution(folder,eval_folder,config,f'attempt_{attempt:03d}',target,reference)
        checks.append(check)
        save_json(folder/'supervisor_history.json',{'checks':checks,'attempts':attempt})
        if check['action']=='success':
            return {'outcome':'visual_success','execution':receipt,'checks':checks,'attempts':attempt}
        if (folder/'stop_retry.json').exists():
            return {'outcome':'stopped','execution':receipt,'checks':checks,'attempts':attempt}
        consecutive_failures+=1
        retry=check['action']=='retry' and consecutive_failures<config.get('max_automatic_attempts',3)
        if retry:
            target=check['retry_target']
        else:
            if check['outcome']=='wrong_cup':
                excluded.add(logical_candidate)
            choices=[label for label in ('left','middle','right') if label not in excluded]
            if not choices:
                raise ValueError('三个候选均未检查到瓶盖，请人工核实场景，不继续猜测抓取')
            target=max(choices,key=lambda label:decision.get('scores',{}).get(label,0))
            logical_candidate=target
            save_json(folder/'recovery_request.json',{'trial_id':metadata['trial_id'],'attempt':attempt,'next_target':target})
            save_json(folder/'pipeline_status.json',{'phase':'needs_reset','message':
                f'检查结果：{check["outcome"]}。{check["reason"]} 请放回杯子并恢复停稳末帧布局、机械臂起始姿态，点击“复位后继续”；下次尝试{target}。也可结束并揭秘。'})
            while True:
                if (folder/'stop_retry.json').exists():
                    return {'outcome':'stopped','execution':receipt,'checks':checks,'attempts':attempt}
                resume=read_json(folder/'recovery_resume.json')
                if resume.get('trial_id')==metadata['trial_id'] and resume.get('attempt')==attempt and resume.get('restored_reference_layout') is True:
                    break
                time.sleep(.2)
            consecutive_failures=0
        deadline=time.monotonic()+10
        while time.monotonic()<deadline:
            worker=read_json(command_dir/'worker_status.json')
            if worker.get('phase')=='ready' and 0<=time.time()-worker.get('updated_at',0)<4:
                break
            time.sleep(.1)
        else:
            raise ValueError('VLA未恢复就绪，停止后续尝试')
        if (folder/'stop_retry.json').exists():
            return {'outcome':'stopped','execution':receipt,'checks':checks,'attempts':attempt}
        release_preview_camera(metadata)
        if (folder/'stop_retry.json').exists():
            resume_preview_camera(metadata)
            return {'outcome':'stopped','execution':receipt,'checks':checks,'attempts':attempt}
        worker=read_json(command_dir/'worker_status.json')
        if worker.get('phase')!='ready' or not 0<=time.time()-worker.get('updated_at',0)<4:
            raise ValueError('相机交接后VLA未就绪，未发送下一次抓取')
        job_id=metadata['trial_id']+f'_attempt_{attempt+1:03d}'
        now=time.time()
        write_json(command_dir/(job_id+'.json'),{'trial_id':job_id,'target':target,'created_at':now,'expires_at':now+10,
            'folder':str(folder),'coordinate_system':'unmirrored_saved_camera','parent_trial_id':metadata['trial_id']})
        save_json(folder/'pipeline_status.json',{'phase':'executing','message':f'第{attempt+1}次尝试：抓取画面{target}杯；可点击“结束重试并揭秘”阻止后续尝试。'})


def guarded_analysis(metadata, config, execute=False):
    """按静态场景分析已保存录像，校验VLA就绪后按需下发；验证模式不执行动作。"""
    # ###wxt改，改动为：停稳触发后不再重开相机或监视变化，保留函数入口以兼容现有调度调用。
    folder = Path(metadata['folder'])
    if execute:
        worker = read_json(Path(config['command_dir'])/'worker_status.json')
        if worker.get('phase')!='ready' or not 0 <= time.time()-worker.get('updated_at',0)<4:
            raise ValueError('请先启动并等待VLA自动指令模式就绪')
    # ###wxt改，改动为：可并行比较三家真实模型并发布四项显示，抓取仍只使用Astra结果。
    if config.get('comparison_enabled',False):
        from cup_comparison import analyze_comparison
        decision = analyze_comparison(folder,config)
    else:
        decision = analyze_trial(folder,config)
    save_json(folder/'mllm_decision.json',decision)
    if not execute:
        return decision
    if (folder/'stop_retry.json').exists():
        raise ValueError('本轮已请求结束，未下发首次抓取')
    # ###wxt改，改动为：推理期间保留预览，仅在发送动作前等待界面释放相机。
    if config.get('live_preview_handoff',False):
        release_preview_camera(metadata)
    if (folder/'stop_retry.json').exists():
        resume_preview_camera(metadata)
        raise ValueError('本轮已请求结束，相机已归还，未下发抓取')
    command_dir = Path(config['command_dir'])
    target = authorize_dispatch(decision,False,read_json(command_dir/'worker_status.json'),time.time())
    now = time.time()
    write_json(command_dir/(metadata['trial_id']+'.json'),
        {'trial_id':metadata['trial_id'],'target':target,'created_at':now,'expires_at':now+10,
         'folder':str(folder),'coordinate_system':'unmirrored_saved_camera'})
    decision['dispatched'] = True
    return decision


def should_analyze(metadata, started, seen):
    """根据回合清单、监听启动时间和已处理集合判断是否处理正常结束的新录像。"""
    return (bool(metadata.get('trial_id')) and metadata.get('phase')=='awaiting_analysis'
            and metadata['trial_id'] not in seen and metadata.get('started_at',0)>=started
            and metadata.get('trigger_reason') in
            # ###wxt改，改动为：接受3秒停稳触发，兼容已有5秒回合的结束原因。
            ('no_hand_and_region_still_3_seconds','no_hand_and_region_still_5_seconds','manual_stop','duration_limit'))


def watch(config, execute):
    """只处理监听启动后新录制且已自动停稳的回合，等待动作回执后才开放下一轮。"""
    started, seen = time.time(), set()
    print('AUTO_PIPELINE_READY：新回合停稳后自动调用视觉接口；execute='+str(execute),flush=True)
    while True:
        metadata = read_json(ROOT/'vlm_trials/current.json')
        trial_id = metadata.get('trial_id')
        # ###wxt改，改动为：统一接收停稳、手动和时长上限结束的新回合，继续拒绝旧回合和异常录像。
        if should_analyze(metadata,started,seen):
            seen.add(trial_id)
            folder = Path(metadata['folder'])
            save_json(folder/'pipeline_status.json',{'phase':'analyzing','message':'正在自动调用视觉模型，请保持杯子不动'})
            try:
                decision = guarded_analysis(metadata,config,execute)
                if execute:
                    # ###wxt改，改动为：可选启用独立执行检查及恢复循环，只有视觉证据满足条件才判为成功。
                    if config.get('supervisor_enabled',False):
                        result=supervised_execution(metadata,decision,config)
                        success=result['outcome']=='visual_success'
                        message=(f"视觉检查员认为已抬杯并露出瓶盖，共尝试{result['attempts']}次；请再揭秘保存人工答案。" if success else
                                 f"已结束自动重试，共尝试{result['attempts']}次；未认定成功，请揭秘保存答案。")
                        publish_result(metadata,message,phase='complete' if success else 'failed',decision=decision,
                                       execution=result['execution'],supervision=result)
                        continue
                    save_json(folder/'pipeline_status.json',{'phase':'executing','message':f"选择{decision['target']}，候选分数{decision.get('scores',{})}；已发布VLA任务，等待执行回执"})
                    deadline = time.monotonic()+210
                    while time.monotonic()<deadline:
                        receipt = read_json(Path(config['command_dir'])/(trial_id+'.result.json'))
                        if receipt.get('phase') in ('complete','failed','interrupted','rejected'):
                            break
                        time.sleep(.2)
                    else:
                        raise ValueError('等待VLA回执超时，请检查控制端；不要重复发送同一回合')
                    # ###wxt改，改动为：最终回执也显示三候选分数及不确定标记，便于与揭秘答案对照。
                    scores=decision.get('scores',{})
                    score_text='；模型相对分数：'+str(scores) if scores else ''
                    message = f"MLLM选择：{decision['target']}{score_text}；不确定标记：{decision.get('uncertain')}；VLA回执：{receipt['phase']}。请揭秘并保存真实答案。"
                    publish_result(metadata,message,decision=decision,execution=receipt)
                else:
                    publish_result(metadata,f"仅视觉验证：{decision['target']}。本模式没有发送机械臂动作。",decision=decision)
            except Exception as error:
                publish_result(metadata,'自动流程未完成：'+str(error),phase='failed')
        time.sleep(.2)


def main():
    """提供模型列表、旧录像验证与连续新回合监听；默认不执行真实动作。"""
    sys.stdout.reconfigure(encoding='utf-8')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,default=ROOT/'yuzapi_config.json')
    parser.add_argument('--list-models',action='store_true')
    parser.add_argument('--analyze-trial',type=Path)
    parser.add_argument('--watch',action='store_true')
    parser.add_argument('--execute',action='store_true')
    args = parser.parse_args()
    if args.list_models:
        config = read_json(args.config)
        response = api_json(config,'models')
        print(json.dumps([x['id'] for x in response.get('data',[])],ensure_ascii=False,indent=2))
        return
    config = load_config(args.config)
    if args.analyze_trial:
        # 旧录像只用于视觉评估，禁止通过这个入口发机械臂动作。
        print(json.dumps(analyze_trial(args.analyze_trial,config),ensure_ascii=False,indent=2))
    elif args.watch:
        watch(config,args.execute)
    else:
        parser.error('请选择 --list-models、--analyze-trial 或 --watch')


if __name__=='__main__':
    main()
