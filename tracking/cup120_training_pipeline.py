"""顺序验证4卡训练、比较三档batch，按稳定吞吐与时间预算启动正式训练。"""
import copy
from datetime import datetime, timezone, timedelta
import json
import math
import os
from pathlib import Path
import re
import shutil
import statistics
import subprocess
import time

ROOT = Path('/root/soarm101')
REPO = ROOT/'lingbot-vla-v2'
WORK = ROOT/'lingbot_prepare/cup120_20261025'
CONFIG = REPO/'configs/so101_cup120_20261025'
STATE = WORK/'pipeline_state.json'


def choose_result(rows):
    """吞吐在最快结果5%以内时优先batch64，其次32，再128。"""
    fastest = max(row['samples_per_second'] for row in rows)
    eligible = [row for row in rows if row['samples_per_second'] >= fastest*.95]
    return min(eligible, key=lambda row: [64,32,128].index(row['batch']))


def plan_budget(batch, step_seconds):
    """以正式训练4.75小时为目标，八轮覆盖作为软目标，五小时作为预算上限。"""
    # ###wxt改，改动为：按4.5小时实测计算量定步数，不为凑数据轮数延长训练。
    steps = max(1, math.floor(4.5*3600/step_seconds))
    expected = steps*step_seconds+900
    return {'epochs':steps*batch/19258, 'max_steps':steps,
            'estimated_wall_seconds':expected, 'within_budget':expected <= 5*3600,
            'exceeds_eight_epochs':steps*batch/19258 > 8}


def write_state(**values):
    """更新北京时间运行状态，并使用临时文件原子发布。"""
    current = json.loads(STATE.read_text()) if STATE.exists() else {}
    current.update(values, observed_beijing=datetime.now(timezone(timedelta(hours=8))).isoformat())
    temporary = STATE.with_suffix('.tmp')
    temporary.write_text(json.dumps(current, indent=2))
    temporary.replace(STATE)


def hf_verified(checkpoint):
    """检查独立HF导出分片与张量键，禁止残留未合并LoRA权重。"""
    from safetensors import safe_open
    folder = checkpoint/'hf_ckpt'
    index = json.loads((folder/'model.safetensors.index.json').read_text())
    expected = index['weight_map']
    keys = set()
    for name in set(expected.values()):
        path = folder/name
        assert path.is_file() and path.stat().st_size > 0
        with safe_open(path, framework='pt', device='cpu') as stream:
            for key in stream.keys():
                assert 'lora_' not in key and expected[key] == name
                keys.add(key)
    assert keys == set(expected)
    assert (checkpoint/'model/.metadata').is_file() and (checkpoint/'optimizer/.metadata').is_file()
    return {'hf_tensors':len(keys), 'hf_bytes':sum((folder/n).stat().st_size for n in set(expected.values()))}


def prune_formal(output):
    """保留最新完整DCP与中途HF，磁盘紧张时仅清理最旧中途模型。"""
    checkpoints = output/'checkpoints'
    if not checkpoints.exists():
        return
    complete = sorted([p for p in checkpoints.glob('global_step_*')
                       if (p/'hf_ckpt/model.safetensors.index.json').exists()],
                      key=lambda p:int(p.name.rsplit('_',1)[1]))
    for old in complete[:-1]:
        for sub in ['model','optimizer','extra_state']:
            target = old/sub
            if target.is_dir() and not target.is_symlink():
                shutil.rmtree(target)
    if shutil.disk_usage(output).free < 35*2**30:
        for old in complete[:-2]:
            assert old.parent == checkpoints and not old.is_symlink()
            shutil.rmtree(old)
            if shutil.disk_usage(output).free > 50*2**30:
                break


def run_config(config, tag, temporary=False):
    """运行单个四卡任务，记录GPU显存、日志与退出码，禁止并行GPU任务。"""
    import yaml
    cfg = yaml.safe_load(config.read_text())
    output = Path(cfg['train']['output_dir'])
    assert output.parent == ROOT/'outputs' and not output.exists()
    log_path = ROOT/f'logs/cup120_{tag}.log'
    # ###wxt改，改动为：已有完整性能时间线后恢复常规入口，避免重复采样开销。
    entry = 'train_cup120_entry.py'
    command = ['torchrun','--standalone','--nproc_per_node=4',str(WORK/entry),str(config)]
    env = os.environ.copy()
    # ###wxt改，改动为：为四个子进程传递官方仓库导入路径。
    env.update(PYTHONUNBUFFERED='1', OMP_NUM_THREADS='2', TOKENIZERS_PARALLELISM='false',
               # ###wxt改，改动为：主机共享内存链路使用Simple协议，验证LL聚合瓶颈。
               NCCL_DEBUG='INFO', NCCL_PROTO='Simple',
               PYTHONPATH=str(REPO)+os.pathsep+env.get('PYTHONPATH',''))
    # ###wxt改，改动为：仅应用已实测的通信环境项，不读取或传播其他环境配置。
    transport_file = WORK/'transport_selection.json'
    if transport_file.exists():
        selected_env = json.loads(transport_file.read_text())['environment']
        allowed = {'NCCL_PROTO','NCCL_SHM_USE_CUDA_MEMCPY','NCCL_SHM_MEMCPY_MODE',
                   'NCCL_SHM_DISABLE','NCCL_P2P_DISABLE'}
        assert set(selected_env) <= allowed
        for key in allowed:
            env.pop(key, None)
        env.update(selected_env)
    start = time.monotonic()
    with log_path.open('w') as log:
        proc = subprocess.Popen(command,cwd=REPO,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
        write_state(phase=tag, pid=proc.pid, active_config=str(config), active_log=str(log_path),
                    active_output=str(output), max_steps=cfg['train']['max_steps'])
        peak = []
        while proc.poll() is None:
            gpu = subprocess.run(['nvidia-smi','--query-gpu=memory.used','--format=csv,noheader,nounits'],capture_output=True,text=True)
            try:
                values = [int(v) for v in gpu.stdout.split()]
                peak = [max(a,b) for a,b in zip(peak,values)] if peak else values
            except ValueError:
                pass
            if not temporary:
                prune_formal(output)
            time.sleep(5)
    text = log_path.read_text(errors='replace')
    result = {'tag':tag,'returncode':proc.returncode,'log':str(log_path),'output':str(output),
              'seconds':time.monotonic()-start,'peak_gpu_mib':peak,'config':str(config)}
    if proc.returncode != 0:
        result.update(error_tail=text[-10000:], oom='out of memory' in text.lower())
        (WORK/(tag+'_result.json')).write_text(json.dumps(result,indent=2))
        return result
    assert text.count('CUP120_LORA_GRAD') >= 3,'缺少真实适配器梯度证据'
    max_steps = cfg['train']['max_steps']
    checkpoint = output/f'checkpoints/global_step_{max_steps}'
    if cfg['train']['save_hf_weights']:
        result.update(hf_verified(checkpoint))
    else:
        # ###wxt改，改动为：测速只检查DCP，HF合并沿用预检结果，省去反复完整导出。
        assert (checkpoint/'model/.metadata').is_file() and (checkpoint/'optimizer/.metadata').is_file()
        result['hf_export_validation'] = 'preflight12_result.json'
    metrics = re.findall(r'Step\s+(\d+)/\d+.*?\bLoss\s+([\deE.+-]+).*?GradNorm\s+([\deE.+-]+).*?StepTime\s+([\d.]+)s',text)
    assert metrics and int(metrics[-1][0]) == max_steps
    # ###wxt改，改动为：短测排除前五步，避免预热与三次梯度审计影响吞吐比较。
    stable = [(int(step),float(loss),float(grad),float(seconds)) for step,loss,grad,seconds in metrics if int(step)>5]
    assert all(math.isfinite(float(loss)) and math.isfinite(float(grad)) for _,loss,grad,_ in metrics)
    if stable:
        result['median_step_seconds'] = statistics.median(v[3] for v in stable)
        result['mean_step_seconds'] = statistics.mean(v[3] for v in stable)
        result['samples_per_second'] = cfg['train']['global_batch_size']/result['mean_step_seconds']
        result['mean_loss'] = statistics.mean(v[1] for v in stable)
    result.update(batch=cfg['train']['global_batch_size'], micro=cfg['train']['micro_batch_size'],
                  accumulation=cfg['train']['gradient_accumulation_steps'])
    (WORK/(tag+'_result.json')).write_text(json.dumps(result,indent=2))
    if temporary:
        if (output/'runs').exists():
            shutil.copytree(output/'runs',WORK/(tag+'_tensorboard'))
        assert output.name.startswith('cup120_bench_') and not output.is_symlink()
        shutil.rmtree(output)
    return result


def main():
    """先验证导出，再顺序测试32/64/128；失败保留证据且不盲目长训。"""
    import yaml
    # ###wxt改，改动为：允许复用已完成预检；启动时间延续首次短测，预算不重新计时。
    previous = json.loads(STATE.read_text()) if STATE.exists() else {}
    started = previous.get('started_unix', time.time())
    WORK.mkdir(exist_ok=True)
    write_state(phase='preflight_start', started_unix=started, formal_started=False)
    base = yaml.safe_load((CONFIG/'benchmark_micro8_acc1_batch32.yaml').read_text())
    preflight = copy.deepcopy(base)
    preflight['train'].update(max_steps=12,save_steps=12,lr_warmup_ratio=0,
                              output_dir=str(ROOT/'outputs/cup120_bench_preflight12'))
    file = CONFIG/'preflight12.yaml'
    file.write_text(yaml.safe_dump(preflight,sort_keys=False))
    receipt = WORK/'preflight12_result.json'
    first = json.loads(receipt.read_text()) if receipt.exists() else run_config(file,'preflight12',temporary=True)
    if first['returncode']:
        write_state(phase='preflight_failed',failure=first)
        return
    rows = []
    # ###wxt改，改动为：batch128增加16×2累积候选，优先使用更大的有效微批量。
    recipes = {32:[(8,1),(4,2)],64:[(16,1),(8,2),(4,4)],128:[(32,1),(16,2),(8,4),(4,8)]}
    for batch, options in recipes.items():
        for micro, accumulation in options:
            name = f'micro{micro}_acc{accumulation}_batch{batch}'
            result = run_config(CONFIG/f'benchmark_{name}.yaml',name,temporary=True)
            if result['returncode'] == 0:
                rows.append(result)
                write_state(benchmark_results=rows)
                break
            if not result.get('oom'):
                write_state(phase='benchmark_failed',failure=result)
                return
        else:
            write_state(phase='benchmark_all_oom',batch=batch)
            return
    best = choose_result(rows)
    # 预留保存与调度时间，优先12次覆盖；至少10次，最多15次，不热改训练调度。
    budget = plan_budget(best['batch'], best['mean_step_seconds'])
    epochs = budget['epochs']
    cfg = yaml.safe_load(Path(best['config']).read_text())
    steps = budget['max_steps']
    # ###wxt改，改动为：正式训练固定每2000步保存，结束时由官方循环额外保存最终模型。
    cfg['train'].update(max_steps=steps,save_steps=2000,
                         lr_warmup_ratio=.05,lr=3e-5,lr_min=3e-6,
                         save_hf_weights=True,
                         output_dir=str(ROOT/f'outputs/lingbot_so101_cup108_lora_b{best["batch"]}_20261025'))
    formal = CONFIG/'train_selected.yaml'
    formal.write_text(yaml.safe_dump(cfg,sort_keys=False))
    selection = {'selected':best,'epochs':epochs,'max_steps':steps,'base_lr':3e-5,
                 'epoch_target':8, 'exceeds_eight_epochs':budget['exceeds_eight_epochs'],
                 'expert_peak_lr':3e-5*math.sqrt(8),'lora_peak_lr':6e-6,
                 'estimated_training_seconds':steps*best['mean_step_seconds'],
                 'within_five_hour_budget':budget['within_budget'],
                 'formal_budget_seconds':5*3600, 'estimated_wall_seconds':budget['estimated_wall_seconds'],
                 'criterion':'finite gradients, verified HF export; within 5% throughput prefer batch64'}
    (WORK/'selection.json').write_text(json.dumps(selection,indent=2))
    # ###wxt改，改动为：吞吐不足时保留测速证据，阻止自动启动远超五小时的长训练。
    if not budget['within_budget']:
        write_state(phase='budget_unmet',selection=selection,formal_started=False)
        return
    write_state(phase='formal_start',selection=selection,formal_started=True)
    result = run_config(formal,'formal',temporary=False)
    write_state(phase='complete' if result['returncode']==0 else 'formal_failed',final=result)


if __name__ == '__main__':
    try:
        main()
    except Exception as error:
        write_state(phase='pipeline_exception',error=repr(error))
        raise
