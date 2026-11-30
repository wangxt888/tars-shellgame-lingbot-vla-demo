"""通过SSH调用官方LingBot infer入口，不手写采样或归一化流程。"""
import base64
import io
import os
import json
import sys
import time
import traceback
import numpy as np
import torch
from deploy.lingbot_vla_v2_policy import LingbotVLAv2Server


def respond(value):
    """将模型结果和自身日志分开，以固定前缀返回JSON。"""
    print('SO101_RESPONSE '+json.dumps(value),flush=True)


def main():
    """加载现有权重后调用官方infer，返回完整50步动作块和耗时。"""
    torch.set_num_threads(4)
    # ###wxt改，改动为：使用新50回合4000步权重及匹配的归一化统计。
    # ###wxt改，改动为：允许评测显式传入权重和统计路径，保留原默认配置。
    path=os.environ.get('SO101_MODEL','/root/soarm101/outputs/lingbot_so101_train50_4k_20261021/checkpoints/global_step_4000/hf_ckpt')
    norm=os.environ.get('SO101_NORM','/root/soarm101/lingbot-vla-v2/assets/norm_stats/so101_train50_20261021.json')
    policy=LingbotVLAv2Server(path,robot_norm_path=norm,use_length=50,chunk_ret=True,use_bf16=True,use_compile=False)
    policy.reset('so101')
    respond({'phase':'ready','model':path,'entry':'LingbotVLAv2Server.infer','use_length':50})
    for line in sys.stdin:
        try:
            request=json.loads(line)
            if request.get('quit'):
                break
            # ###wxt改，改动为：常驻模型跨回合仅重置策略缓存，不重复加载权重。
            if request.get('reset'):
                policy.reset('so101')
                respond({'phase':'ready','model':path,'norm':norm,'use_length':50})
                continue
            started=time.monotonic()
            with np.load(io.BytesIO(base64.b64decode(request['observation'])),allow_pickle=False) as data:
                obs={'observation.state':data['state'].copy(),'task':request['task'],
                     'observation.images.handeye':data['handeye'].copy(),
                     'observation.images.fixed':data['fixed'].copy()}
            with torch.inference_mode():
                result=policy.infer(obs)
            actions=np.asarray(result['action'])
            respond({'seq':request['seq'],'actions':actions.tolist(),'compute_seconds':time.monotonic()-started})
        except Exception:
            respond({'error':traceback.format_exc()})


if __name__=='__main__':
    main()
