"""调用OpenAI兼容视觉接口分析真实时间排序的换杯录像，不直接控制机器人。"""
import base64
import json
import math
from pathlib import Path
import time
import urllib.error
import urllib.request
import cv2
import numpy as np

PROMPT = '''你分析三仙归洞的完整连续过程。所有图片都是固定相机保存的未镜像画面。
left=图片左侧，middle=图片中间，right=图片右侧；禁止采用操作者或机械臂自身的左右。
先确认瓶盖被哪只杯子盖住，然后按时间顺序跟踪该杯子的每次交换，直到最后一帧。
手指落在哪不是身份凭据；手可能换抓另一只杯子。不要只看最终帧猜答案。
即使存在遮挡或运动模糊，也必须评估左中右三种候选的相对可能性，scores三项之和为1。
target选择scores最高的位置；证据不足时如实输出uncertain=true，不要虚构交换轨迹或抬高分数。
仅输出JSON：{"target":"left|middle|right","confidence":最高候选的分数,
"scores":{"left":0到1,"middle":0到1,"right":0到1},
"uncertain":false,"initial_target":"left|middle|right|unknown",
"trace":[{"time_seconds":数字,"position":"left|middle|right","event":"交换简述"}],
"reason":"最终位置的简短依据"}。trace记录关键交换后的目标位置。'''


def parse_decision(content, minimum=.8, selection_policy='strict'):
    """校验模型JSON，返回可执行位置；不确定、低分或格式异常均抛出ValueError。"""
    content = content.strip()
    if content.startswith('```') and content.endswith('```'):
        content = content.split('\n',1)[1].rsplit('```',1)[0].strip()
    data = json.loads(content)
    # ###wxt改，改动为：可按三个有效候选分数取最大值，保留不确定性，低分不再自动拦截。
    if selection_policy=='argmax':
        scores=data.get('scores') if isinstance(data,dict) else None
        labels=('left','middle','right')
        if not isinstance(scores,dict) or set(scores)!=set(labels):
            raise ValueError('模型未返回完整的左中右三项分数，不能选取最高分')
        if any(type(scores[key]) not in (int,float) or not math.isfinite(scores[key]) or not 0<=scores[key]<=1 for key in labels):
            raise ValueError('候选分数必须是0到1之间的有限数字')
        if not math.isclose(sum(scores.values()),1,abs_tol=.01):
            raise ValueError('候选分数之和必须为1')
        if type(data.get('uncertain')) is not bool:
            raise ValueError('模型未提供有效的不确定性标记')
        target=max(labels,key=lambda key:scores[key])
        ordered=sorted(scores.values(),reverse=True)
        data.update(model_target=data.get('model_target',data.get('target')),target=target,
                    confidence=scores[target],selection_policy='argmax',score_margin=ordered[0]-ordered[1],
                    tied_candidates=[key for key in labels if scores[key]==scores[target]])
        return data
    if selection_policy!='strict':
        raise ValueError('不支持的目标选择策略')
    # ###wxt改，改动为：模型主动表示不确定时优先报告该原因，避免误显示为接口格式错误。
    if isinstance(data,dict) and data.get('uncertain') is True:
        raise ValueError('模型无法确认目标杯身份：'+str(data.get('reason','遮挡或抽帧导致跟踪不确定')))
    if not isinstance(data,dict) or data.get('target') not in ('left','middle','right'):
        raise ValueError('模型没有给出有效的画面左/中/右目标')
    confidence = data.get('confidence')
    if type(confidence) not in (int,float) or not math.isfinite(confidence) or not minimum <= confidence <= 1:
        raise ValueError('模型置信度无效或低于阈值；分数未经校准，不代表真实正确率')
    if data.get('uncertain') is not False:
        raise ValueError('模型认为目标身份不确定')
    return data


def sample_trial(folder, fps=4, max_frames=192):
    """按真实时间采样录像并保留首末帧，返回时间戳、帧号及JPEG列表。"""
    folder = Path(folder)
    stamps = [json.loads(line) for line in (folder/'frames.jsonl').read_text(encoding='utf-8').splitlines()]
    if not stamps or fps <= 0 or max_frames < 2:
        raise ValueError('录像为空或采样配置无效')
    selected, next_time = [], 0.
    for i, stamp in enumerate(stamps):
        if stamp['elapsed'] >= next_time:
            selected.append(i)
            next_time = stamp['elapsed']+1/fps
    if selected[-1] != len(stamps)-1:
        selected.append(len(stamps)-1)
    if len(selected)>max_frames:
        selected = [selected[i] for i in np.linspace(0,len(selected)-1,max_frames).astype(int)]
    wanted, frames = set(selected), []
    capture = cv2.VideoCapture(str(folder/'raw.avi'))
    try:
        for i in range(selected[-1]+1):
            ok, frame = capture.read()
            if not ok:
                raise ValueError(f'录像第{i}帧无法读取')
            if i not in wanted:
                continue
            height,width = frame.shape[:2]
            if width>640:
                frame = cv2.resize(frame,(640,round(height*640/width)))
            ok, jpg = cv2.imencode('.jpg',frame,[cv2.IMWRITE_JPEG_QUALITY,80])
            if not ok:
                raise ValueError('视频帧JPEG编码失败')
            frames.append({'frame':i,'elapsed':stamps[i]['elapsed'],
                           'jpeg_base64':base64.b64encode(jpg).decode('ascii')})
    finally:
        capture.release()
    return frames


def build_request(model, frames):
    """构建包含按时间排序多图的请求，固定左右定义，禁止外部文本作为动作指令。"""
    if not model or not frames:
        raise ValueError('必须指定视觉模型且提供录像帧')
    # ###wxt改，改动为：使用Responses的input_text和input_image格式传入连续帧。
    content = [{'type':'input_text','text':'下面是同一段录像按真实时间排序的帧，请跟踪瓶盖所属杯子。'}]
    for frame in frames:
        content.extend([{'type':'input_text','text':f"t={frame['elapsed']:.3f}s frame={frame['frame']}"},
                        {'type':'input_image','image_url':'data:image/jpeg;base64,'+frame['jpeg_base64'],'detail':'auto'}])
    return {'model':model,'instructions':PROMPT,'input':[{'role':'user','content':content}],
            'max_output_tokens':4000,'reasoning':{'effort':'medium'},'store':False,'stream':False}


def response_text(response):
    """从Responses结构提取最终文本，拒绝未完成、拒绝回答或空输出。"""
    if response.get('status') not in (None,'completed'):
        raise ValueError('视觉响应未完整完成：'+str(response.get('status')))
    texts = [part['text'] for item in response.get('output',[]) if item.get('type')=='message'
             for part in item.get('content',[]) if part.get('type')=='output_text']
    if not texts:
        raise ValueError('视觉接口没有返回可解析的output_text')
    return '\n'.join(texts)


def load_config(path):
    """读取非密钥配置，限制HTTPS端点；密钥只从单独文件读取。"""
    config = json.loads(Path(path).read_text(encoding='utf-8-sig'))
    if not config.get('base_url','').startswith('https://'):
        raise ValueError('base_url必须为HTTPS接口地址')
    if not config.get('model'):
        raise ValueError('请先配置已确认支持多图输入的视觉模型名')
    if not Path(config['key_file']).is_file():
        raise ValueError('缺少API Key文件：'+config['key_file'])
    return config


def api_json(config, route, payload=None):
    """发起一次有超时的HTTPS请求，返回JSON；错误日志不包含密钥或请求图像。"""
    key = Path(config['key_file']).read_text(encoding='utf-8-sig').strip()
    if not key:
        raise ValueError('API Key文件为空')
    request = urllib.request.Request(config['base_url'].rstrip('/')+'/'+route.lstrip('/'),
        data=None if payload is None else json.dumps(payload,ensure_ascii=False).encode('utf-8'),
        headers={'Authorization':'Bearer '+key,'Content-Type':'application/json','User-Agent':'CupDemo/1.0'})
    try:
        with urllib.request.urlopen(request,timeout=config.get('timeout_seconds',120)) as response:
            return json.load(response)
    except urllib.error.HTTPError as error:
        raise RuntimeError(f'视觉API返回HTTP {error.code}；请检查密钥、模型权限、图片数量及余额') from None
    except urllib.error.URLError:
        raise RuntimeError('视觉API网络连接失败或超时') from None


def analyze_trial(folder, config):
    """分析一个已保存回合并记录原始响应、选帧索引；解析成功才返回可执行决策。"""
    folder = Path(folder)
    frames = sample_trial(folder,config.get('sample_fps',4),config.get('max_frames',192))
    selected = [{k:v for k,v in frame.items() if k!='jpeg_base64'} for frame in frames]
    (folder/'mllm_frames.json').write_text(json.dumps(selected,indent=2),encoding='utf-8')
    started = time.monotonic()
    # ###wxt改，改动为：请求Responses端点并保留原始返回，按message.output_text解析最终决策。
    response = api_json(config,'responses',build_request(config['model'],frames))
    audit = {'model':config['model'],'elapsed_seconds':time.monotonic()-started,'frames':len(frames),
             'coordinate_system':'unmirrored_saved_camera','response':response}
    (folder/'mllm_response.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding='utf-8')
    decision = parse_decision(response_text(response),config.get('minimum_confidence',.8),config.get('selection_policy','strict'))
    decision.update(model=config['model'],inference_seconds=audit['elapsed_seconds'],frames_sent=len(frames))
    return decision
