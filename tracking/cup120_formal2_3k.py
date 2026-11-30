"""启动已测速的双卡杯子训练，保留2000步和3000步完整检查点。"""
from datetime import datetime, timedelta, timezone
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import time
import yaml
import cup120_training_pipeline as pipeline


def main():
    """核验双卡基线，写入正式配置并运行训练，退出后检查两份DCP及HF。"""
    receipt = json.loads((pipeline.WORK / 'two_gpu_comparison.json').read_text())
    baseline = next(row for row in receipt['results'] if row['batch'] == 32)
    assert baseline['all_gradients_finite'] and baseline['world_size'] == 2
    gpu = subprocess.check_output(
        ['nvidia-smi', '--query-gpu=name', '--format=csv,noheader'], text=True)
    assert len(gpu.splitlines()) == 2
    assert not subprocess.check_output(
        ['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader'], text=True).strip()
    cfg = yaml.safe_load(Path(baseline['config']).read_text())
    output = pipeline.ROOT / 'outputs/lingbot_so101_cup108_lora_b32_3k_20261025'
    assert not output.exists(), '已有输出目录，禁止重复启动或覆盖'
    cfg['train'].update(
        output_dir=str(output), max_steps=3000, global_batch_size=32,
        micro_batch_size=4, gradient_accumulation_steps=4,
        data_parallel_replicate_size=2, data_parallel_shard_size=1,
        save_steps=2000, save_epochs=29000, save_hf_weights=True,
        async_save_hf_weights=False, enable_resume=False,
        lr=3.5e-5, lr_min=3.5e-6, lr_warmup_ratio=.05)
    assert cfg['train']['global_batch_size'] == 2 * 4 * 4
    assert cfg['train']['freeze_vision_encoder']
    assert Path(cfg['data']['train_path']).is_dir()
    assert Path(cfg['data']['norm_stats_file']).is_file()
    config = pipeline.CONFIG / 'train_2gpu_b32_3k.yaml'
    config.write_text('# 双卡正式训练：每卡微批4、累积4次；2000及最终3000步保存。\n'
                      + yaml.safe_dump(cfg, sort_keys=False), encoding='utf-8')
    log = pipeline.ROOT / 'logs/cup120_formal_2gpu_b32_3k.log'
    settings = {
        'world_size': 2, 'batch': 32, 'micro': 4, 'accumulation': 4,
        'max_steps': 3000, 'epochs': 3000 * 32 / 19258,
        'base_lr': 3.5e-5, 'expert_peak_lr': 3.5e-5 * math.sqrt(8),
        'lora_peak_lr': 7e-6, 'warmup_steps': 150, 'save_steps': 2000,
        'lora_start_layer': 0, 'language_adapted_layers': 36,
        'vision_frozen': True, 'estimated_compute_seconds': 3000 * baseline['mean_step_seconds'],
        'formal_started_beijing': datetime.now(timezone(timedelta(hours=8))).isoformat(),
        'config': str(config), 'output': str(output), 'log': str(log),
        'initialization': cfg['model']['model_path']}
    (pipeline.WORK / 'selection_2gpu_3k.json').write_text(json.dumps(settings, indent=2))
    # 保存旧状态回执，再建立本轮状态，避免旧测速故障和停止标志混入正式训练。
    if pipeline.STATE.exists():
        (pipeline.WORK / 'state_before_formal2_3k.json').write_text(pipeline.STATE.read_text())
    pipeline.STATE.write_text('{}')
    env = os.environ.copy()
    env.update(PYTHONUNBUFFERED='1', OMP_NUM_THREADS='2', TOKENIZERS_PARALLELISM='false',
               CUP120_LORA_START_LAYER='0', CUP120_BF16_COMM='0',
               PYTHONPATH=str(pipeline.REPO))
    # 双卡沿用测速时的通信环境，不继承四卡通信候选。
    for key in ['NCCL_PROTO', 'NCCL_SHM_USE_CUDA_MEMCPY', 'NCCL_SHM_MEMCPY_MODE',
                'NCCL_SHM_DISABLE', 'NCCL_P2P_DISABLE']:
        env.pop(key, None)
    # ###wxt改，改动为：通过当前训练解释器启动分布式模块，消除后台PATH依赖。
    command = [sys.executable, '-m', 'torch.distributed.run', '--standalone', '--nproc_per_node=2',
               str(pipeline.WORK / 'train_cup120_entry.py'), str(config)]
    start = time.monotonic()
    with log.open('w') as stream:
        proc = subprocess.Popen(command, cwd=pipeline.REPO, env=env,
                                stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT)
        pipeline.write_state(phase='formal_2gpu_b32_3k', formal_started=True,
                             user_requested_stop=False, selection=settings, pid=proc.pid,
                             supervisor_pid=os.getpid(), active_config=str(config),
                             active_log=str(log), active_output=str(output), max_steps=3000,
                             batch=32, world_size=2)
        code = proc.wait()
    result = dict(returncode=code, seconds=time.monotonic() - start, **settings)
    (pipeline.WORK / 'formal_2gpu_3k_result.json').write_text(json.dumps(result, indent=2))
    if code:
        pipeline.write_state(phase='formal_failed', final=result, error=log.read_text()[-6000:])
        raise RuntimeError(f'训练退出码{code}，保留全部输出与日志')
    text = log.read_text(errors='replace')
    metrics = re.findall(r'Step\s+(\d+)/\d+.*?\bLoss\s+([\deE.+-]+).*?GradNorm\s+([\deE.+-]+)', text)
    assert metrics and int(metrics[-1][0]) == 3000
    assert all(math.isfinite(float(loss)) and math.isfinite(float(grad)) for _, loss, grad in metrics)
    assert text.count('CUP120_LORA_GRAD') >= 3
    result['checkpoints'] = {
        str(step): pipeline.hf_verified(output / f'checkpoints/global_step_{step}')
        for step in [2000, 3000]}
    (pipeline.WORK / 'formal_2gpu_3k_result.json').write_text(json.dumps(result, indent=2))
    pipeline.write_state(phase='complete', final=result)


if __name__ == '__main__':
    try:
        main()
    except Exception as error:
        pipeline.write_state(phase='formal_failed', error=repr(error))
        raise
