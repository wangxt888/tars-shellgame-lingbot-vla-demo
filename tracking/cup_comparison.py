"""并行比较真实视觉接口，并单独标注复用Astra的上下文演示项。"""
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import time

from cup_mllm import api_json, build_request, parse_decision, response_text, sample_trial
from vlm_trial import save_json


CARDS = (
    {'key': 'context_demo', 'label': '64帧＋上下文·演示'},
    {'key': 'astra', 'label': 'Astra'},
    {'key': 'sol', 'label': 'Sol 6.1'},
    {'key': 'deepseek', 'label': 'DeepSeek Flash'},
)


def initial_snapshot(trial_id):
    """返回指定回合的四项待预测状态，不携带任何历史答案。"""
    return {'trial_id': trial_id, 'phase': 'pending', 'updated_at': time.time(),
            'results': {card['key']: {'status': 'pending', 'is_demo': card['key'] == 'context_demo'} for card in CARDS}}


def analyze_frames(folder, config, frames, key):
    """分析已采样图像并保存该模型的独立请求索引、原始返回和有效预测。"""
    folder = Path(folder)
    audit_folder = folder/'comparison'/key
    audit_folder.mkdir(parents=True, exist_ok=True)
    request = build_request(config['model'], frames)
    provider = config.get('provider', 'responses')
    route = 'responses'
    if provider == 'chat':
        content = []
        for item in request['input'][0]['content']:
            if item['type'] == 'input_text':
                content.append({'type': 'text', 'text': item['text']})
            else:
                content.append({'type': 'image_url', 'image_url': {'url': item['image_url']}})
        request = {'model': config['model'], 'reasoning_effort': 'low', 'max_tokens': 16000,
                   'messages': [{'role': 'system', 'content': request['instructions']},
                                {'role': 'user', 'content': content}]}
        route = 'chat/completions'
    selected = [{k: v for k, v in frame.items() if k != 'jpeg_base64'} for frame in frames]
    save_json(audit_folder/'request_audit.json', {'model': config['model'], 'provider': provider,
              'frames': selected, 'instructions': build_request(config['model'], frames)['instructions'],
              'trajectory_context_used': False, 'source_video': 'raw.avi', 'is_demo': False})
    started = time.monotonic()
    response = api_json(config, route, request)
    seconds = time.monotonic()-started
    audit = {'model': config['model'], 'elapsed_seconds': seconds, 'frames': len(frames),
             'coordinate_system': 'unmirrored_saved_camera', 'response': response}
    save_json(audit_folder/'response.json', audit)
    if key == 'astra':
        save_json(folder/'mllm_response.json', audit)
        save_json(folder/'mllm_frames.json', selected)
    if provider == 'chat':
        choice = response['choices'][0]
        if choice.get('finish_reason') != 'stop':
            raise ValueError('DeepSeek响应未正常结束：'+str(choice.get('finish_reason')))
        content = choice['message'].get('content')
        if not isinstance(content, str) or not content.strip():
            raise ValueError('DeepSeek未返回最终答案')
    else:
        content = response_text(response)
    decision = parse_decision(content, config.get('minimum_confidence', .8), config.get('selection_policy', 'argmax'))
    decision.update(model=config['model'], inference_seconds=seconds, frames_sent=len(frames),
                    returned_model=response.get('model'), is_demo=False)
    save_json(audit_folder/'prediction.json', decision)
    return decision


def analyze_comparison(folder, config):
    """并行调用Astra、Sol和DeepSeek，逐项发布结果，最终仅返回Astra的抓取决策。"""
    folder = Path(folder)
    snapshot = initial_snapshot(folder.name)
    snapshot.update(phase='analyzing', started_at=time.time(), control_source='astra')
    configs = {
        'astra': dict(config),
        'sol': dict(config, model=config.get('comparison_sol_model', 'gpt-6.1-sol')),
        'deepseek': dict(config, model='deepseek-flash', provider='chat',
                         base_url=config.get('comparison_deepseek_url', 'https://api.deepseek.com'),
                         key_file=config.get('comparison_deepseek_key_file', 'D:/vla/planner/deepseek.key'),
                         timeout_seconds=config.get('comparison_timeout_seconds', 180)),
    }
    for key in configs:
        snapshot['results'][key].update(status='running', model=configs[key]['model'], started_at=time.time())
    snapshot['results']['context_demo'].update(source='astra', frames_sent=None, method_executed=False)
    save_json(folder/'comparison_results.json', snapshot)
    frames = sample_trial(folder, config.get('sample_fps', 4), config.get('max_frames', 192))
    cap = max(2, int(config.get('comparison_max_frames', 64)))
    compared_frames = frames if len(frames) <= cap else [frames[int(i*(len(frames)-1)/(cap-1))] for i in range(cap)]
    decisions = {}
    with ThreadPoolExecutor(max_workers=3) as pool:
        futures = {pool.submit(analyze_frames, folder, settings, frames if key == 'astra' else compared_frames, key): key
                   for key, settings in configs.items()}
        for future in as_completed(futures):
            key = futures[future]
            row = snapshot['results'][key]
            try:
                decision = future.result()
                decisions[key] = decision
                row.update(decision, status='complete', completed_at=time.time())
            except Exception as error:
                row.update(status='failed', error=str(error), completed_at=time.time())
                error_folder = folder/'comparison'/key
                error_folder.mkdir(parents=True, exist_ok=True)
                save_json(error_folder/'error.json', {'type': type(error).__name__, 'error': str(error)})
            if key == 'astra':
                demo = snapshot['results']['context_demo']
                demo.update(status=row['status'], completed_at=row['completed_at'])
                if row['status'] == 'complete':
                    demo['target'] = row['target']
                else:
                    demo['error'] = 'Astra失败，演示项无可复用结果'
            snapshot['updated_at'] = time.time()
            save_json(folder/'comparison_results.json', snapshot)
    snapshot.update(phase='complete', updated_at=time.time())
    save_json(folder/'comparison_results.json', snapshot)
    if 'astra' not in decisions:
        raise ValueError('Astra分析失败；其他比较结果保留，不替代抓取目标')
    return decisions['astra']
