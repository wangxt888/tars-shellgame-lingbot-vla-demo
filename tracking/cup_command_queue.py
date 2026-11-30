"""在本机传递杯子目标任务；仅接受固定左右标签并拦截重复、过期任务。"""
import json
import os
from pathlib import Path
import time
import uuid

TASKS = {'left':'Lift the left cup','middle':'Lift the middle cup','right':'Lift the right cup'}


def write_json(path, data):
    """原子发布一个JSON文件，避免消费者读取半写内容。"""
    path = Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    # ###wxt改，改动为：临时文件独立命名，Windows短暂读锁时重试替换，避免心跳写入使控制端退出。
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


def take_command(root, now=None, not_before=0):
    """领取一个未处理且未过期的任务，返回任务或None；异常任务记录拒绝回执。"""
    root = Path(root)
    root.mkdir(parents=True,exist_ok=True)
    now = time.time() if now is None else now
    for path in sorted(root.glob('*.json')):
        if path.name.endswith('.result.json') or path.name=='worker_status.json':
            continue
        claimed = path.with_suffix('.claimed')
        try:
            path.rename(claimed)
        except FileNotFoundError:
            continue
        try:
            job = json.loads(claimed.read_text(encoding='utf-8'))
            if not isinstance(job,dict):
                raise ValueError('任务必须为JSON对象')
            if job.get('trial_id')!=path.stem or job.get('target') not in TASKS:
                raise ValueError('回合ID或目标标签无效')
            created, expires = job.get('created_at'), job.get('expires_at')
            if type(created) not in (int,float) or type(expires) not in (int,float):
                raise ValueError('任务时间戳无效')
            if not not_before <= created <= now+1 or not now < expires <= created+30:
                raise ValueError('任务已过期或来自模型本次启动前')
            if (root/(path.stem+'.result.json')).exists():
                raise ValueError('任务已经有处理回执')
            return job
        except (ValueError,TypeError) as error:
            write_json(root/(path.stem+'.result.json'),{'phase':'rejected','error':str(error),'time':now})
    return None


def wait_command(root, not_before, stop):
    """发布就绪心跳并等待有效指令；stop用于处理本地Esc中断。"""
    root = Path(root)
    heartbeat = 0.
    while True:
        stop()
        now = time.time()
        if now-heartbeat>=.5:
            write_json(root/'worker_status.json',{'phase':'ready','updated_at':now,'pid':os.getpid()})
            heartbeat = now
        job = take_command(root,now,not_before)
        if job is not None:
            return job
        time.sleep(.1)
