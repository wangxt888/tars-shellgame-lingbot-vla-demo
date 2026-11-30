"""使用PyTorch官方BF16通信钩子，保留FP32参数与优化器状态。"""
from torch.distributed.algorithms.ddp_comm_hooks.default_hooks import bf16_compress_hook


def enable_gradient_compression(model):
    """给DDP注册先平均再BF16传输的钩子，回写时恢复原梯度类型。"""
    model.register_comm_hook(state=None, hook=bf16_compress_hook)
    return model
