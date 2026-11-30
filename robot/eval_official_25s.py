"""官方LingBot infer生成完整动作块，LeRobot send_action执行30秒单回合。"""
import argparse
import os
import base64
import concurrent.futures
import ctypes
from datetime import datetime,timezone
import getpass
import io
import json
from pathlib import Path
import shlex
import time
import traceback
import numpy as np
import paramiko
from capture_readonly import JOINTS
from full_chunk_execution import execute_chunk
from camera_monitor import CameraMonitor
from ssh_handshake import open_ssh_socket
from lerobot.cameras.opencv.configuration_opencv import OpenCVCameraConfig
from lerobot.robots.so101_follower.config_so101_follower import SO101FollowerConfig
from lerobot.robots.so101_follower.so101_follower import SO101Follower

# ###wxt改，改动为：推理任务与新50回合白盒放黑垫示范保持一致。
TASK='Pick up the white box and place it on the black mat.'


def stop():
    """Esc停止整轮发送；不修改任何模型动作。"""
    if ctypes.windll.user32.GetAsyncKeyState(0x1B)&0x8000:
        raise KeyboardInterrupt()


def receive(stdout):
    """读取云端结构化结果，其他输出直接显示。"""
    for line in stdout:
        if line.startswith('SO101_RESPONSE '):
            result=json.loads(line[15:])
            if 'error' in result:
                raise RuntimeError(result['error'])
            return result
        print(line.rstrip(),flush=True)
    raise RuntimeError('云端推理进程关闭')


def positions(robot):
    """按训练关节顺序返回官方总线读取的标定位置。"""
    values=robot.bus.sync_read('Present_Position')
    return [values[key.removesuffix('.pos')] for key in JOINTS]


def send_logged_action(robot,index,target,started,readback=False):
    """原样发送单步动作并返回日志；readback开启时额外读取位置和目标寄存器。"""
    before=positions(robot) if readback else None
    sent=robot.send_action(dict(zip(JOINTS,target.tolist())))
    goal=robot.bus.sync_read('Goal_Position') if readback else None
    return {'index':index,'elapsed':time.monotonic()-started,
            'raw_target':target.tolist(),'send_action_return':[sent[key] for key in JOINTS],
            'motor_goal':None if goal is None else [goal[key.removesuffix('.pos')] for key in JOINTS],
            'feedback_before':before}


def open_policy_session(args):
    """加载一次云端官方策略，返回SSH客户端、请求流、结果流及就绪信息。"""
    client=paramiko.SSHClient()
    client.load_system_host_keys()
    client.set_missing_host_key_policy(paramiko.RejectPolicy())
    try:
        password=getpass.getpass('SSH password: ')
        # ###wxt改，改动为：SSH地址和端口从本机环境变量读取。
        host=os.environ['SO101_SSH_HOST']
        ssh_port=int(os.environ.get('SO101_SSH_PORT','22'))
        client.connect(host,port=ssh_port,username='root',password=password,sock=open_ssh_socket(host,ssh_port),
                       look_for_keys=False,allow_agent=False,timeout=30)
        del password
        client.get_transport().set_keepalive(10)
        worker=Path(__file__).with_name('official_ssh_worker.py').read_text(encoding='utf-8')
        command='source /root/soarm101/lingbot_prepare/lingbot_env.sh\nexport HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=4\npython -u -c '+shlex.quote(worker)
        # ###wxt改，改动为：云端先检查GPU占用，再以独立环境变量传入指定评测配置。
        env={}
        if args.model:
            env['SO101_MODEL']=args.model
        if args.norm:
            env['SO101_NORM']=args.norm
        prefix=' '.join(key+'='+shlex.quote(value) for key,value in env.items())
        command=command.replace('python -u -c ',prefix+' python -u -c ',1)
        guard="if [ -n \"$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)\" ]; then echo 'GPU已有计算进程，请等训练退出后再评测。'; exit 2; fi\n"
        command=guard+command
        stdin,stdout,_=client.exec_command(command)
        stdout.channel.set_combine_stderr(True)
        stdout.channel.settimeout(180)
        ready=receive(stdout)
        assert ready['phase']=='ready' and ready['use_length']==50
        return client,stdin,stdout,ready
    except BaseException:
        client.close()
        raise


def main():
    """解析评测参数，逐轮执行并等待人工复位；报错或中断后结束整组。"""
    # ###wxt改，改动为：将模型、统计、语言任务和回合时长作为显式评测参数。
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model')
    parser.add_argument('--norm')
    parser.add_argument('--task',default=TASK)
    # ###wxt改，改动为：每轮VLA默认执行15秒，仍允许命令行显式覆盖。
    parser.add_argument('--seconds',type=float,default=15)
    # ###wxt改，改动为：新增评测轮数，每轮之间显式等待人工复位。
    parser.add_argument('--episodes',type=int,default=1)
    # ###wxt改，改动为：逐步电机读回改为可选诊断，默认只在动作块结束读取反馈。
    parser.add_argument('--step-readback',action='store_true')
    # ###wxt改，改动为：交互模式在等待目标前加载模型，所有回合复用同一云进程。
    parser.add_argument('--interactive',action='store_true')
    # ###wxt改，改动为：支持本机自动指令队列，复用同一预加载策略，不再依赖聊天输入目标。
    parser.add_argument('--command-dir',type=Path)
    args=parser.parse_args()
    if args.seconds<=0:
        parser.error('--seconds必须大于0')
    if args.episodes<1:
        parser.error('--episodes必须大于0')
    args.policy_session=None
    # ###wxt改，改动为：记录自动队列启动时间，禁止消费本次启动前的遗留动作任务。
    queue_started=time.time()
    queue_job=None
    try:
        if args.interactive or args.command_dir:
            args.policy_session=open_policy_session(args)
            print('MODEL_PRELOADED：模型已常驻，等待目标；尚未连接机械臂。',flush=True)
        for episode in range(1,args.episodes+1):
            args.episode=episode
            # ###wxt改，改动为：自动模式仅接受固定目标标签，逐轮发布执行回执并避免重复消费。
            if args.command_dir:
                from cup_command_queue import wait_command,write_json,TASKS
                queue_job=wait_command(args.command_dir,queue_started,stop)
                args.task=TASKS[queue_job['target']]
                # ###wxt改，改动为：按当前回合发布预览缓存，避免主界面显示其他回合画面。
                args.preview_path=Path(queue_job['folder'])/'live_preview.jpg' if queue_job.get('folder') else None
                write_json(args.command_dir/'worker_status.json',{'phase':'executing','updated_at':time.time(),'trial_id':queue_job['trial_id']})
                write_json(args.command_dir/(queue_job['trial_id']+'.result.json'),{'phase':'executing','task':args.task,'updated_at':time.time()})
            elif args.interactive:
                choices={'left':'Lift the left cup','middle':'Lift the middle cup','right':'Lift the right cup','左':'Lift the left cup','中':'Lift the middle cup','右':'Lift the right cup'}
                while True:
                    answer=input('目标 left / middle / right，q退出（输入后执行）：').strip().lower()
                    if answer=='q':
                        return
                    if answer in choices:
                        args.task=choices[answer]
                        break
                    print('请输入 left、middle、right 或 q。',flush=True)
            elif episode>1:
                answer=input('摆好机械臂和杯子后按回车继续，输入q结束：').strip().lower()
                if answer=='q':
                    break
            print(f'EPISODE {episode}/{args.episodes}',flush=True)
            phase=run_episode(args)
            # ###wxt改，改动为：动作结束后回写对应回合的结果，供界面再开放新一轮按钮。
            if args.command_dir and queue_job is not None:
                write_json(args.command_dir/(queue_job['trial_id']+'.result.json'),{'phase':phase,'task':args.task,'updated_at':time.time()})
                queue_job=None
            if phase!='complete':
                break
    except (KeyboardInterrupt,EOFError):
        print('已结束整组评测。',flush=True)
    finally:
        # ###wxt改，改动为：自动控制端退出时撤销就绪状态，避免监听器向已退出进程下发任务。
        if args.command_dir:
            from cup_command_queue import write_json
            write_json(args.command_dir/'worker_status.json',{'phase':'stopped','updated_at':time.time()})
            if queue_job is not None:
                write_json(args.command_dir/(queue_job['trial_id']+'.result.json'),{'phase':'failed','error':'控制进程中断','updated_at':time.time()})
        if args.policy_session is not None:
            args.policy_session[0].close()


def run_episode(args):
    """执行一轮指定时长的评测，保存录像和动作反馈，返回完成或中止状态。"""
    root=Path('D:/vla/lingbot_so101_setup')/('eval30_'+datetime.now().strftime('%Y%m%d_%H%M%S'))
    root.mkdir(parents=True,exist_ok=False)
    report={'phase':'loading','episode':args.episode,'episodes':args.episodes,'requested_seconds':args.seconds,'commands_sent':0,'chunks':[],
            'step_readback':args.step_readback,'custom_action_limits':False,'chunk_length':50,'nominal_fps':30,
            'entry':'LingbotVLAv2Server.infer -> SO101Follower.send_action',
            'started_utc':datetime.now(timezone.utc).isoformat(),'task':args.task}
    client=None
    robot=None
    monitor=None
    armed=False
    started=None
    pool=concurrent.futures.ThreadPoolExecutor(max_workers=1)
    pending=None
    def save():
        """刷新审计记录，不丢弃出错前已发送的数据。"""
        (root/'report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    def observe():
        """刷新相机预览和停止键，不改写动作或执行队列。"""
        stop()
        if monitor is not None:
            monitor.poll()
    try:
        # ###wxt改，改动为：交互模式复用已预加载策略，每轮只重置动作缓存。
        if args.policy_session is None:
            client,stdin,stdout,ready=open_policy_session(args)
        else:
            client,stdin,stdout,ready=args.policy_session
            stdin.write(json.dumps({'reset':True})+'\n')
            stdin.flush()
            ready=receive(stdout)
            if ready.get('phase')!='ready':
                raise RuntimeError('策略重置未成功')
        report['model']=ready['model']
        print(f'MODEL_READY：即将开始一轮{args.seconds:g}秒，无额外动作限幅；Esc停止。',flush=True)
        robot=SO101Follower(SO101FollowerConfig(port='COM21',id='my_follow',use_degrees=False,
            max_relative_target=None,disable_torque_on_disconnect=False,cameras={
                'handeye':OpenCVCameraConfig(index_or_path=1,width=640,height=480,fps=30),
                'fixed':OpenCVCameraConfig(index_or_path=0,width=640,height=360,fps=30)}))
        robot.bus.connect()
        if not robot.calibration or not robot.is_calibrated:
            raise RuntimeError('电机校准与my_follow不匹配')
        for camera in robot.cameras.values():
            camera.connect()
        # ###wxt改，改动为：独立录制相机后台缓存，执行和等待期间由主线程刷新双画面。
        monitor=CameraMonitor(robot.cameras,root/'videos',preview_path=getattr(args,'preview_path',None))
        monitor.start()
        report['initial_state']=positions(robot)
        deadline=float('inf')
        seq=0
        while time.monotonic()<deadline:
            observe()
            observed=time.monotonic()
            obs=robot.get_observation()
            state=np.array([obs[key] for key in JOINTS],dtype=np.float32)
            images={name:obs[name] for name in ['handeye','fixed']}
            np.savez_compressed(root/f'observation_{seq}.npz',state=state,**images)
            buffer=io.BytesIO()
            np.savez_compressed(buffer,state=state,**images)
            stdin.write(json.dumps({'seq':seq,'task':args.task,'observation':base64.b64encode(buffer.getvalue()).decode('ascii')})+'\n')
            stdin.flush()
            pending=pool.submit(receive,stdout)
            while not pending.done() and time.monotonic()<deadline:
                observe()
                time.sleep(.02)
            if time.monotonic()>=deadline:
                break
            result=pending.result()
            actions=np.asarray(result['actions'],dtype=float)
            if result['seq']!=seq or actions.shape!=(50,6) or not np.isfinite(actions).all():
                raise RuntimeError('模型动作序号、维度或数值异常')
            np.savez_compressed(root/f'prediction_{seq}.npz',prediction=actions,state=state)
            chunk={'seq':seq,'observed_state':state.tolist(),'roundtrip_seconds':time.monotonic()-observed,
                   'compute_seconds':result['compute_seconds'],'steps':[]}
            report['chunks'].append(chunk)
            if not armed:
                current=positions(robot)
                robot.bus.sync_write('Goal_Position',{key.removesuffix('.pos'):x for key,x in zip(JOINTS,current)})
                armed=True
                robot.bus.enable_torque()
                report['torque']=robot.bus.sync_read('Torque_Enable',normalize=False)
                if any(value!=1 for value in report['torque'].values()):
                    raise RuntimeError('电机力矩未全部启用')
                started=time.monotonic()
                deadline=started+args.seconds
                report['phase']='executing'
                print(f'EVALUATION_STARTED：现在开始{args.seconds:g}秒。',flush=True)
            def send(index,target):
                """记录原始动作及发送值，按需启用逐步寄存器审计。"""
                # ###wxt改，改动为：默认不在每步插入两次同步读，避免审计拖慢动作发送。
                chunk['steps'].append(send_logged_action(robot,index,target,started,args.step_readback))
                report['commands_sent']+=1
            execute_chunk(actions,send,deadline,stop=observe)
            chunk['feedback_after']=positions(robot)
            save()
            print('CHUNK',seq,'sent',len(chunk['steps']),'elapsed',round(time.monotonic()-started,2),flush=True)
            seq+=1
        report['phase']='complete'
    except KeyboardInterrupt:
        report['phase']='interrupted'
    except Exception:
        report.update(phase='failed',error=traceback.format_exc())
        print(report['error'],flush=True)
    finally:
        report['elapsed_seconds']=None if started is None else time.monotonic()-started
        # ###wxt改，改动为：先完成视频索引写入，再断开相机，保证MP4可播放。
        if monitor is not None:
            report['videos']=monitor.close()
        if robot is not None:
            try:
                if robot.bus.is_connected and armed:
                    report['final_state']=positions(robot)
                    robot.bus.sync_write('Goal_Position',{key.removesuffix('.pos'):x for key,x in zip(JOINTS,report['final_state'])})
                if robot.bus.is_connected:
                    robot.bus.disconnect(disable_torque=False)
                for camera in robot.cameras.values():
                    if camera.is_connected:
                        camera.disconnect()
            except Exception:
                report['cleanup_error']=traceback.format_exc()
        # ###wxt改，改动为：复用连接前消费截止时仍在返回的结果，避免下一轮响应错位。
        if args.policy_session is not None and pending is not None and not pending.done():
            try:
                pending.result(timeout=180)
            except Exception:
                report['phase']='failed'
                report['response_drain_error']=traceback.format_exc()
        if client is not None and args.policy_session is None:
            client.close()
        pool.shutdown(wait=False,cancel_futures=True)
        save()
        print('RESULT',report['phase'],'seconds',report['elapsed_seconds'],'commands',report['commands_sent'],str(root),flush=True)
        if armed:
            print('已停止发送，电机保持力矩。',flush=True)

    # ###wxt改，改动为：将单轮结果交给调度层，失败、中断或清理异常时不启动下一轮。
    return 'failed' if report.get('cleanup_error') else report['phase']


if __name__=='__main__':
    main()
