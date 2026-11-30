"""按参数组角色区分基础、专家与语言LoRA学习率。"""
import re


def group_rates(groups):
    """读取优化器当前参数组学习率，返回角色到学习率的映射。"""
    return {group['cup120_role']:group['lr'] for group in groups}


def format_message(message, rates):
    """将训练日志的基础学习率修正，并单独补充LoRA学习率。"""
    return re.sub(r'\bLR [^,]+',
                  f"LR {rates['base']:.2e}, LoRA_LR {rates['lora']:.2e}", message, count=1)
