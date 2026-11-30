"""在语言注意力线性层添加低秩适配，导出时合并为标准模型权重。"""
import math
import re
import torch
from torch import nn
from torch.nn import functional as F


class LoRALinear(nn.Linear):
    """复用并冻结原线性层参数，增加可训练的低秩A、B矩阵。"""

    def __init__(self, original, rank=16, alpha=32):
        """接收原始线性层及秩、缩放，初始输出与原层完全一致。"""
        nn.Module.__init__(self)
        self.in_features, self.out_features = original.in_features, original.out_features
        self.weight = original.weight
        self.bias = original.bias
        self.weight.requires_grad_(False)
        if self.bias is not None:
            self.bias.requires_grad_(False)
        self.scale = alpha/rank
        self.lora_A = nn.Parameter(torch.empty(rank, self.in_features, device=self.weight.device, dtype=self.weight.dtype))
        self.lora_B = nn.Parameter(torch.zeros(self.out_features, rank, device=self.weight.device, dtype=self.weight.dtype))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x):
        """返回基础线性投影与低秩增量之和。"""
        return F.linear(x, self.weight, self.bias) + self.scale*F.linear(F.linear(x, self.lora_A), self.lora_B)


def merge_lora_state(state, scale=2):
    """在CPU合并低秩权重并删除适配器键，返回标准推理模型状态。"""
    result = {key:value for key,value in state.items() if not key.endswith(('.lora_A', '.lora_B'))}
    for key, value in state.items():
        if not key.endswith('.lora_A'):
            continue
        prefix = key[:-len('lora_A')]
        base = state[prefix+'weight']
        a, b = value.float(), state[prefix+'lora_B'].float()
        result[prefix+'weight'] = (base.float()+scale*(b@a)).to(base.dtype)
    return result


def inject_language_lora(model, start_layer=0):
    """仅替换qwenvl语言主干注意力q/k/v/o投影，保持视觉与专家模块结构。"""
    names = []
    for name, module in list(model.named_modules()):
        if '.qwenvl.' not in name or '.visual.' in name:
            continue
        # ###wxt改，改动为：允许仅适配语言高层，降低早期语言层反向计算开销。
        layer = re.search(r'\.layers\.(\d+)\.', name)
        if layer is None or int(layer.group(1)) < start_layer:
            continue
        if name.rsplit('.', 1)[-1] not in ['q_proj', 'k_proj', 'v_proj', 'o_proj']:
            continue
        if not isinstance(module, nn.Linear):
            continue
        parent_name, child = name.rsplit('.', 1)
        setattr(model.get_submodule(parent_name), child, LoRALinear(module))
        names.append(name)
    if not names:
        raise RuntimeError('没有找到语言注意力投影，拒绝空LoRA训练')
    for name, parameter in model.named_parameters():
        if '.qwenvl.' in name and '.lora_' not in name:
            parameter.requires_grad_(False)
    print('CUP120_LORA_MODULES', len(names), names[:2], flush=True)
    return model
