"""杯子训练隔离入口：语言LoRA、分组学习率与标准HF合并导出。"""
import os
import json
import sys
from pathlib import Path
# ###wxt改，改动为：隔离入口显式加入官方仓库路径，供torchrun子进程导入tasks。
sys.path.insert(0, '/root/soarm101/lingbot-vla-v2')
from cup120_lora import inject_language_lora, merge_lora_state
from cup120_lr_logging import group_rates, format_message
from cup120_accumulation import install_accumulation_sync


def main():
    """复用官方训练循环，仅在建模、优化器分组和HF保存边界注入适配。"""
    import tasks.vla.train_lingbotvla as trainer
    import lingbotvla.utils.async_hf_checkpoint as exporter
    import lingbotvla.data.vla_data.transform as image_ops
    import lingbotvla.data.vla_data.utils as feature_ops
    import lingbotvla.distributed.torch_parallelize as parallel_ops
    import torch
    original_build = trainer.build_foundation_model
    original_groups = trainer.get_moe_param_groups
    original_save = exporter.save_model_weights
    original_optimizer = trainer.build_optimizer
    original_images = image_ops.prepare_images
    active_optimizer = None
    training_accumulation = 1
    original_ddp = parallel_ops.DDP

    # ###wxt改，改动为：原生DDP共享梯度桶存储并检测未使用分支，减少显存峰值。
    def ddp(*args, **kwargs):
        """保留官方DDP路径，开启梯度桶视图和未用参数检测。"""
        kwargs.update(gradient_as_bucket_view=True, find_unused_parameters=True,
                      broadcast_buffers=False, bucket_cap_mb=64)
        value = original_ddp(*args, **kwargs)
        # ###wxt改，改动为：仅显式启用时压缩DDP梯度传输，权重与优化器仍使用原精度。
        if os.environ.get('CUP120_BF16_COMM') == '1':
            from cup120_ddp_compression import enable_gradient_compression
            enable_gradient_compression(value)
        return value

    parallel_ops.DDP = ddp

    # ###wxt改，改动为：日志与TensorBoard分别记录三组学习率，避免把最小LoRA率标为基础率。
    original_info = trainer.logger.info_rank0
    original_writer = trainer.SummaryWriter

    def info(message, *args, **kwargs):
        """使用优化器当前值修正逐步日志中的基础学习率名称。"""
        if active_optimizer is not None and isinstance(message, str) and message.startswith('Step '):
            message = format_message(message, group_rates(active_optimizer.param_groups))
        return original_info(message, *args, **kwargs)

    class Writer(original_writer):
        """沿用全部训练曲线，并为LoRA新增独立学习率曲线。"""

        def add_scalar(self, tag, scalar_value, *args, **kwargs):
            """将基础率曲线替换为具名基础组的真实值。"""
            if tag == 'training/lr' and active_optimizer is not None:
                rates = group_rates(active_optimizer.param_groups)
                scalar_value = rates['base']
                super().add_scalar('training/lora_lr', rates['lora'], *args, **kwargs)
            return super().add_scalar(tag, scalar_value, *args, **kwargs)

    # ###wxt改，改动为：使用50%原图与±10%光度变化，并保持教师读取原图。
    def sample_light(reference):
        """为同一样本的相机与未来帧生成一致的温和光度参数。"""
        enabled = torch.rand((), device=reference.device) < .5
        return {key: 1+(torch.rand((), device=reference.device)*.2-.1)*enabled
                for key in ['brightness', 'contrast', 'saturation']}

    def images(*args, **kwargs):
        """复用官方图像处理，辅助教师图像恢复为增强前像素。"""
        values = list(original_images(*args, **kwargs))
        if kwargs.get('train') and kwargs.get('use_depth_align'):
            observation = kwargs.get('observation', args[1] if len(args) > 1 else None)
            keys = kwargs.get('image_keys')
            originals = observation['image']
            reference = next(iter(originals.values()))
            values[2] = torch.stack([originals.get(key, torch.zeros_like(reference)) for key in keys])
        return tuple(values)

    def build(*args, **kwargs):
        """官方预训练模型加载完成后注入语言适配器并记录训练参数。"""
        # ###wxt改，改动为：语言适配起始层通过启动环境固定，并写入复现回执。
        start_layer = int(os.environ.get('CUP120_LORA_START_LAYER', '0'))
        model = inject_language_lora(original_build(*args, **kwargs), start_layer=start_layer)
        report = {name:parameter.numel() for name,parameter in model.named_parameters() if parameter.requires_grad}
        assert any('.qwen_expert.' in name for name in report)
        assert any('.lora_' in name for name in report)
        assert not any('.visual.' in name for name in report)
        output = Path(os.environ.get('CUP120_AUDIT_DIR', '/root/soarm101/lingbot_prepare/cup120_20261025'))
        output.mkdir(parents=True, exist_ok=True)
        if os.environ.get('RANK', '0') == '0':
            (output/'adaptation_settings.json').write_text(json.dumps({
                'lora_start_layer':start_layer,
                'bf16_gradient_communication':os.environ.get('CUP120_BF16_COMM') == '1'}))
        (output/f'trainable_rank{os.environ.get("RANK", "0")}.json').write_text(json.dumps(report, indent=2))
        return model

    def groups(model, args):
        """保留官方专家倍率，语言LoRA使用基础学习率的五分之一。"""
        nonlocal training_accumulation
        # ###wxt改，改动为：由真实全局批量与四卡微批量计算累积次数，不依赖未使用的配置字段。
        denominator = args.micro_batch_size*torch.distributed.get_world_size()
        assert args.global_batch_size % denominator == 0
        training_accumulation = args.global_batch_size//denominator
        source = original_groups(model, args)
        if source is None:
            raise RuntimeError('未启用预期MoE参数分组')
        lora_ids = {id(p) for name,p in model.named_parameters() if '.lora_' in name and p.requires_grad}
        result, low_rank = [], []
        for group in source:
            ordinary = [p for p in group['params'] if id(p) not in lora_ids]
            low_rank.extend(p for p in group['params'] if id(p) in lora_ids)
            if ordinary:
                result.append(dict(group, params=ordinary,
                                   cup120_role='base' if group['lr'] == args.lr else 'expert'))
        assert low_rank and len(low_rank) == len(lora_ids)
        # ###wxt改，改动为：语言LoRA学习率随基础率同比例设置，正式训练为6e-6。
        result.append({'params': low_rank, 'lr': args.lr*.2, 'cup120_role':'lora'})
        return result

    def save(path, state, **kwargs):
        """仅HF导出合并LoRA，DCP保留适配器与优化器用于完整恢复。"""
        return original_save(path, merge_lora_state(state), **kwargs)

    # ###wxt改，改动为：在真实优化器步骤检查LoRA梯度，阻止适配器未参与训练的空跑。
    def optimizer(*args, **kwargs):
        """构建官方优化器并记录前三步语言适配器梯度与有限性。"""
        nonlocal active_optimizer
        value = original_optimizer(*args, **kwargs)
        active_optimizer = value
        model = args[0]
        # ###wxt改，改动为：只在累积末尾同步梯度，减少小微批量反复通信。
        install_accumulation_sync(model, training_accumulation)
        parameters = [p for name,p in model.named_parameters() if '.lora_' in name and p.requires_grad]
        count = 0

        def inspect(opt, hook_args, hook_kwargs):
            """聚合本地分片梯度，要求适配器梯度有限且至少一项非零。"""
            nonlocal count
            count += 1
            if count > 3:
                return
            total = torch.zeros((), device='cuda', dtype=torch.float32)
            for parameter in parameters:
                grad = parameter.grad
                if grad is None:
                    continue
                if hasattr(grad, 'to_local'):
                    grad = grad.to_local()
                total += grad.float().square().sum()
            if torch.distributed.is_initialized():
                torch.distributed.all_reduce(total)
            if not torch.isfinite(total) or total <= 0:
                raise RuntimeError('LoRA梯度非有限或为零，停止训练')
            if os.environ.get('RANK', '0') == '0':
                print('CUP120_LORA_GRAD', count, total.sqrt().item(), flush=True)

        value.register_step_pre_hook(inspect)
        return value

    trainer.build_foundation_model = build
    trainer.logger.info_rank0 = info
    trainer.SummaryWriter = Writer
    trainer.get_moe_param_groups = groups
    trainer.build_optimizer = optimizer
    exporter.save_model_weights = save
    image_ops.sample_visual_augmentation_params = sample_light
    image_ops.prepare_images = images
    feature_ops.prepare_images = images
    trainer.main()


if __name__ == '__main__':
    main()
