"""在梯度累积最后一个微批量才同步，保持全局梯度的数学含义。"""


def install_accumulation_sync(model, microbatches):
    """给FSDP根模型安装累积调度，返回钩子句柄；单微批量无需修改。"""
    assert microbatches >= 1
    if microbatches == 1:
        return None
    count = 0

    def prepare(module, inputs):
        """中间微批量保留完整梯度和权重，最后一次反向再同步并释放分片。"""
        nonlocal count
        count += 1
        last = count % microbatches == 0
        # ###wxt改，改动为：原生DDP使用同等的反向同步开关，FSDP沿用分片控制接口。
        if hasattr(module, 'set_requires_gradient_sync'):
            module.set_requires_gradient_sync(last)
            module.set_reshard_after_backward(last)
        else:
            module.require_backward_grad_sync = last

    return model.register_forward_pre_hook(prepare)
