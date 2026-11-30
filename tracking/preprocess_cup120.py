"""裁剪已审核杯子示范并合并新旧数据，保持原始动作和视频字节不变。"""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import shutil
import sys
import cv2
import numpy as np

sys.path.insert(0, 'D:/tracking/audit_deps')
import pyarrow as pa
import pyarrow.parquet as pq

TASKS = ['Lift the left cup', 'Lift the middle cup', 'Lift the right cup']
SOURCE = Path('D:/so101_cup58add60')
OLD = Path('D:/so101_cup60_train_v1')
CLEAN = Path('D:/so101_cup_add60_clean_v1')
MERGED = Path('D:/so101_cup120_train_v1')
AUDIT = Path('D:/tracking/research/cup_add60_full_20261025')


def read_json(path):
    """读取UTF-8格式的数据和处理记录。"""
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write_json(path, data):
    """保存可复核的处理记录，自动转换数组标量。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2,
                    default=lambda x: x.tolist() if hasattr(x, 'tolist') else str(x)), encoding='utf-8')


def fingerprint(root):
    """分块计算目录内文件SHA256，检查原数据未被改写。"""
    result = {}
    for path in sorted(Path(root).rglob('*')):
        if not path.is_file():
            continue
        digest = hashlib.sha256()
        with path.open('rb') as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b''):
                digest.update(block)
        result[path.relative_to(root).as_posix()] = digest.hexdigest()
    return result


def choose_window(actions, states, fps):
    """返回保留片段的左闭右开帧号，保留动作前0.3秒和终点约1秒。"""
    actions, states = np.asarray(actions), np.asarray(states)
    if len(actions) < 60 or not np.isfinite(actions).all() or not np.isfinite(states).all():
        raise ValueError('回合过短或存在非有限数值')
    thresholds = np.array([1.5] * 5 + [2.0])
    active = np.any(np.abs(actions - actions[0]) > thresholds, axis=1)
    active |= np.any(np.abs(states - states[0]) > thresholds, axis=1)
    sustained = np.convolve(active.astype(int), np.ones(3, dtype=int), mode='valid') >= 3
    indices = np.flatnonzero(sustained)
    if not len(indices):
        raise ValueError('没有持续动作')
    start = max(0, int(indices[0]) - round(.3 * fps))
    outside = np.any(np.abs(actions - actions[-1]) > .75, axis=1)
    outside |= np.any(np.abs(states - states[-1]) > 1.5, axis=1)
    last = int(np.flatnonzero(outside)[-1]) if outside.any() else len(actions) - 1
    end = min(len(actions), last + 1 + round(fps))
    if end - start < 60:
        raise ValueError('裁剪后不足2秒，需人工复核')
    return start, end


def numeric_stats(table):
    """按保留的实际样本计算数值特征统计。"""
    result = {}
    for key in table.column_names:
        array = np.asarray(table[key].to_pylist())
        result[key] = {'min': np.atleast_1d(array.min(0)), 'max': np.atleast_1d(array.max(0)),
                       'mean': np.atleast_1d(array.mean(0)), 'std': np.atleast_1d(array.std(0)),
                       'count': np.array([len(array)])}
    return result


def slice_episode(table, original, start, end, episode_index, global_start, task_id, fps):
    """裁剪回合、重建索引与时间，并同步调整两路视频时间范围。"""
    result = table.slice(start, end - start)
    size = result.num_rows
    values = {'timestamp': np.arange(size) / fps, 'frame_index': np.arange(size),
              'episode_index': np.full(size, episode_index), 'index': np.arange(global_start, global_start + size),
              'task_index': np.full(size, task_id)}
    for key, array in values.items():
        field = result.schema.field(key)
        result = result.set_column(result.schema.get_field_index(key), field, pa.array(array, type=field.type))
    meta = copy.deepcopy(original)
    meta.update(episode_index=episode_index, length=size, tasks=[TASKS[task_id]],
                dataset_from_index=global_start, dataset_to_index=global_start + size)
    for key in list(meta):
        if key.startswith('videos/') and key.endswith('/from_timestamp'):
            base = float(original[key])
            meta[key] = base + start / fps
            meta[key.replace('/from_timestamp', '/to_timestamp')] = base + end / fps
    for key, stats in numeric_stats(result).items():
        for stat, value in stats.items():
            meta[f'stats/{key}/{stat}'] = value.tolist()
    return result, meta


def aggregate_stats(stats_list):
    """按样本计数合并总体均值和方差，支持数值及图像通道特征。"""
    result = {}
    for feature in stats_list[0]:
        parts = [s[feature] for s in stats_list]
        counts = np.array([s['count'][0] for s in parts])
        means = np.array([s['mean'] for s in parts])
        stds = np.array([s['std'] for s in parts])
        weights = counts.reshape((len(parts),) + (1,) * (means.ndim - 1))
        mean = (means * weights).sum(0) / counts.sum()
        variance = ((stds ** 2 + (means - mean) ** 2) * weights).sum(0) / counts.sum()
        result[feature] = {'min': np.min([s['min'] for s in parts], axis=0),
                           'max': np.max([s['max'] for s in parts], axis=0),
                           'mean': mean, 'std': np.sqrt(variance), 'count': np.array([int(counts.sum())])}
    return result


def stats_from_meta(meta):
    """从LeRobot扁平回合元数据恢复统计字典。"""
    features = [k[6:-5] for k in meta if k.startswith('stats/') and k.endswith('/mean')]
    return {key: {s: np.asarray(meta[f'stats/{key}/{s}']) for s in ['min', 'max', 'mean', 'std', 'count']}
            for key in features}


def plan():
    """按数值检查和已复核的视觉问题生成逐回合处理清单。"""
    data = pq.read_table(SOURCE / 'data/chunk-000/file-000.parquet')
    episodes = pq.read_table(SOURCE / 'meta/episodes/chunk-000/file-000.parquet').to_pylist()
    info = read_json(SOURCE / 'meta/info.json')
    assert len(episodes) == 60 and data.num_rows == 12479
    result = []
    for ep in episodes:
        index = ep['episode_index']
        table = data.slice(ep['dataset_from_index'], ep['length'])
        assert table['episode_index'].to_pylist() == [index] * ep['length']
        action = np.asarray(table['action'].to_pylist())
        state = np.asarray(table['observation.state'].to_pylist())
        start, end = choose_window(action, state, info['fps'])
        task = TASKS.index(ep['tasks'][0])
        reasons = ['裁剪开头等待，保留动作前0.3秒', '缩短末端长静止，保留约1秒稳定段']
        if index == 44:
            task = 1
            reasons.append('固定相机完整时序确认实际揭起中杯，右杯标签修正为中杯')
        if index == 54:
            end = min(end, 195)
            reasons.append('保留首次成功揭杯及稳定保持，移除之后重复上下移动')
        result.append({'source_episode_index': index, 'source_length': ep['length'], 'start': start, 'end': end,
                       'original_task': ep['tasks'][0], 'task_id': task, 'task': TASKS[task], 'reasons': reasons})
    write_json(AUDIT / 'preprocess_plan.json', result)
    return result


def recompute_image_stats(episodes, info):
    """从保留时间范围均匀采样图像，按LeRobot通道统计规则重算图像统计。"""
    for key, feature in info['features'].items():
        if feature['dtype'] != 'video':
            continue
        wanted = {}
        buffers = {e['episode_index']: [] for e in episodes}
        for ep in episodes:
            n = ep['length']
            count = max(min(n, 100), min(int(n ** .75), 10000))
            offsets = np.round(np.linspace(0, n - 1, count)).astype(int)
            first = round(ep[f'videos/{key}/from_timestamp'] * info['fps'])
            for offset in offsets:
                wanted[first + int(offset)] = ep['episode_index']
        video = SOURCE / info['video_path'].format(video_key=key, chunk_index=0, file_index=0)
        cap = cv2.VideoCapture(str(video))
        decoded = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if decoded in wanted:
                ep_id = wanted[decoded]
                factor = max(1, max(frame.shape[:2]) // 150)
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)[::factor, ::factor]
                buffers[ep_id].append(rgb)
            decoded += 1
        cap.release()
        assert decoded == 12479
        for ep in episodes:
            array = np.stack(buffers[ep['episode_index']])
            expected = max(min(ep['length'], 100), min(int(ep['length'] ** .75), 10000))
            assert len(array) == expected
            for stat in ['min', 'max', 'mean', 'std']:
                value = getattr(array, stat)(axis=(0, 1, 2)).reshape(3, 1, 1) / 255.
                ep[f'stats/{key}/{stat}'] = value.tolist()
            ep[f'stats/{key}/count'] = [len(array)]
        print('IMAGE_STATS', key, len(episodes), flush=True)


def write_dataset(destination, info, data, episodes, schema, tasks):
    """写入LeRobot v3数据表、回合元数据和重新聚合的统计。"""
    for relative in ['data/chunk-000', 'meta/episodes/chunk-000']:
        (destination / relative).mkdir(parents=True, exist_ok=True)
    pq.write_table(data, destination / 'data/chunk-000/file-000.parquet')
    pq.write_table(pa.Table.from_pylist(episodes, schema=schema), destination / 'meta/episodes/chunk-000/file-000.parquet')
    pq.write_table(tasks, destination / 'meta/tasks.parquet')
    current = copy.deepcopy(info)
    current.update(total_episodes=len(episodes), total_frames=data.num_rows, total_tasks=3,
                   splits={'train': f'0:{len(episodes)}'})
    write_json(destination / 'meta/info.json', current)
    write_json(destination / 'meta/stats.json', aggregate_stats([stats_from_meta(e) for e in episodes]))


def build():
    """生成新增清洗副本及120回合合并副本，核对原文件哈希并保存处理回执。"""
    for path in [CLEAN, MERGED]:
        if path.exists():
            raise FileExistsError('输出已存在，拒绝覆盖：' + str(path))
        assert path.parent == Path('D:/') and path not in [SOURCE, OLD]
    before = {str(p): fingerprint(p) for p in [SOURCE, OLD]}
    items = plan()
    info = read_json(SOURCE / 'meta/info.json')
    original = pq.read_table(SOURCE / 'data/chunk-000/file-000.parquet')
    ep_table = pq.read_table(SOURCE / 'meta/episodes/chunk-000/file-000.parquet')
    source_eps = ep_table.to_pylist()
    tables, episodes = [], []
    offset = 0
    for item, ep in zip(items, source_eps):
        table = original.slice(ep['dataset_from_index'], ep['length'])
        table, meta = slice_episode(table, ep, item['start'], item['end'], len(episodes), offset,
                                     item['task_id'], info['fps'])
        offset += table.num_rows
        tables.append(table)
        episodes.append(meta)
    recompute_image_stats(episodes, info)
    tasks = pq.read_table(SOURCE / 'meta/tasks.parquet')
    write_dataset(CLEAN, info, pa.concat_tables(tables), episodes, ep_table.schema, tasks)
    shutil.copytree(SOURCE / 'videos', CLEAN / 'videos')
    write_json(CLEAN / 'preprocess_receipt.json', {'source': str(SOURCE), 'source_sha256': before[str(SOURCE)],
               'source_unchanged': fingerprint(SOURCE) == before[str(SOURCE)], 'episodes': len(episodes),
               'frames_before': original.num_rows, 'frames_after': offset, 'processing': items,
               'video_policy': '字节一致复制；按元数据时间范围裁剪训练片段，无重编码',
               'action_policy': '保留片段内action和observation.state原值，不平滑、不重采样'})
    old_info = read_json(OLD / 'meta/info.json')
    old_data = pq.read_table(OLD / 'data/chunk-000/file-000.parquet')
    old_meta = pq.read_table(OLD / 'meta/episodes/chunk-000/file-000.parquet')
    old_tasks = pq.read_table(OLD / 'meta/tasks.parquet').to_pylist()
    assert {t['task_index']: t['__index_level_0__'] for t in old_tasks} == dict(enumerate(TASKS))
    assert old_info['fps'] == info['fps'] and old_info['features'] == info['features']
    merged_tables = [old_data]
    merged_eps = old_meta.to_pylist()
    global_start = old_data.num_rows
    for table, ep in zip(tables, episodes):
        shifted, meta = slice_episode(table, ep, 0, table.num_rows, len(merged_eps), global_start,
                                      int(table['task_index'][0].as_py()), info['fps'])
        merged_tables.append(shifted)
        merged_eps.append(meta)
        global_start += table.num_rows
    video_mapping = {}
    for source, source_rows in [(OLD, merged_eps[:60]), (CLEAN, merged_eps[60:])]:
        for ep in source_rows:
            ep['data/chunk_index'] = ep['data/file_index'] = 0
            ep['meta/episodes/chunk_index'] = ep['meta/episodes/file_index'] = 0
            for key, feature in info['features'].items():
                if feature['dtype'] != 'video':
                    continue
                prefix = f'videos/{key}'
                pair = (str(source), key, ep[prefix + '/chunk_index'], ep[prefix + '/file_index'])
                if pair not in video_mapping:
                    number = sum(1 for p in video_mapping if p[1] == key)
                    relative = info['video_path'].format(video_key=key, chunk_index=pair[2], file_index=pair[3])
                    target = info['video_path'].format(video_key=key, chunk_index=0, file_index=number)
                    (MERGED / target).parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(source / relative, MERGED / target)
                    video_mapping[pair] = {'index': number, 'source_relative': relative, 'target': target}
                ep[prefix + '/chunk_index'] = 0
                ep[prefix + '/file_index'] = video_mapping[pair]['index']
    write_dataset(MERGED, info, pa.concat_tables(merged_tables), merged_eps, ep_table.schema, tasks)
    assert before == {str(p): fingerprint(p) for p in [SOURCE, OLD]}, '源文件在处理期间变化'
    assert fingerprint(CLEAN / 'videos') == fingerprint(SOURCE / 'videos')
    mapping = [{'source': pair[0], 'camera': pair[1], **value} for pair, value in video_mapping.items()]
    for value in mapping:
        assert hashlib.sha256((Path(value['source']) / value['source_relative']).read_bytes()).hexdigest() == hashlib.sha256((MERGED / value['target']).read_bytes()).hexdigest()
    counts = {task: sum(e['tasks'] == [task] for e in merged_eps) for task in TASKS}
    write_json(MERGED / 'preprocess_receipt.json', {'sources': [str(OLD), str(CLEAN)],
               'original_source_hashes': before, 'original_sources_unchanged': True,
               'episodes': len(merged_eps), 'frames': global_start, 'task_counts': counts,
               'new_episode_processing': items, 'video_mapping': mapping, 'video_hashes_verified': True,
               'validation_heldout': False, 'view_convention': '固定相机未镜像保存画面'})
    print('COMPLETE', MERGED, global_start, counts, flush=True)


if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan-only', action='store_true')
    args = parser.parse_args()
    if args.plan_only:
        print(json.dumps(plan(), ensure_ascii=False, indent=2))
    else:
        build()
