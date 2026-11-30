"""按完整回合生成杯子108条训练和12条验证副本，不改变原始动作或视频。"""
import json
from pathlib import Path
import shutil
import numpy as np
from preprocess_cup120 import (pa, pq, read_json, write_json, fingerprint,
                               slice_episode, write_dataset)

SOURCE = Path('D:/so101_cup120_train_v1')
OUTPUT = Path('D:/so101_cup120_split_v1')


def select_validation(tasks):
    """按新旧60条批次和目标类别各选中间连续两条，返回固定验证回合号。"""
    chosen = []
    for batch in range(2):
        for task in range(3):
            ids = [i for i, label in enumerate(tasks) if i//60 == batch and label == task]
            if len(ids) < 4:
                raise ValueError('批次任务样本不足')
            start = (len(ids)-2)//2
            chosen.extend(ids[start:start+2])
    return sorted(chosen)


def build():
    """物理隔离两份数据表并重建索引、统计与映射，视频字节一致复制。"""
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    before = fingerprint(SOURCE)
    info = read_json(SOURCE/'meta/info.json')
    table = pq.read_table(SOURCE/'data/chunk-000/file-000.parquet')
    metadata = pq.read_table(SOURCE/'meta/episodes/chunk-000/file-000.parquet')
    episodes = metadata.to_pylist()
    tasks = [int(table['task_index'][e['dataset_from_index']].as_py()) for e in episodes]
    val = select_validation(tasks)
    groups = {'train': [i for i in range(120) if i not in val], 'validation': val}
    receipt = {'source': str(SOURCE), 'validation_is_episode_disjoint': True, 'splits': {}}
    for name, ids in groups.items():
        dest = OUTPUT/name
        tables, metas, offset = [], [], 0
        for new_id, old_id in enumerate(ids):
            ep = episodes[old_id]
            original = table.slice(ep['dataset_from_index'], ep['length'])
            data, meta = slice_episode(original, ep, 0, ep['length'], new_id, offset, tasks[old_id], info['fps'])
            assert np.array_equal(np.asarray(original['action'].to_pylist()), np.asarray(data['action'].to_pylist()))
            assert np.array_equal(np.asarray(original['observation.state'].to_pylist()), np.asarray(data['observation.state'].to_pylist()))
            tables.append(data)
            metas.append(meta)
            offset += data.num_rows
        write_dataset(dest, info, pa.concat_tables(tables), metas, metadata.schema,
                      pq.read_table(SOURCE/'meta/tasks.parquet'))
        shutil.copytree(SOURCE/'videos', dest/'videos')
        counts = {str(t): sum(tasks[i] == t for i in ids) for t in range(3)}
        receipt['splits'][name] = {'episodes': len(ids), 'frames': offset,
                                  'source_episode_ids': ids, 'task_counts': counts}
        write_json(dest/'split_mapping.json', receipt['splits'][name])
        assert fingerprint(dest/'videos') == fingerprint(SOURCE/'videos')
    assert not set(groups['train']) & set(groups['validation'])
    assert before == fingerprint(SOURCE)
    receipt.update(source_unchanged=True, action_state_exact=True, video_bytes_unchanged=True)
    write_json(OUTPUT/'split_receipt.json', receipt)
    print(json.dumps(receipt, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    build()
