"""在已保存独立预测上回放64→96→192预算路由；不额外调用API，不按GT挑答案。"""
from shellgame_explore import ROOT,TRIALS,NEW,read,save


def route(candidates,minimum_margin=.2):
    """按候选分数差决定是否增加证据预算，返回采用的预测和实际使用的级别索引。"""
    used=[]
    for i,p in enumerate(candidates):
        used.append(i)
        values=sorted(p.get('decision',{}).get('scores',{}).values(),reverse=True)
        if len(values)==3 and values[0]-values[1]>=minimum_margin:return p,used
    return candidates[-1],used


def prediction(name,method,repeated=False):
    """读取严格或数学恢复的独立预测，重复检查仅使用该段已另存的独立响应。"""
    directory=ROOT/(method+'_repeat' if repeated else method)/name
    f=directory/'prediction.json'
    if not f.exists():f=directory/'prediction_recovered.json'
    return read(f)


def evaluate():
    """固定0.2分差回放首轮15段与独立重复3段，预测选定后才读取真值评分。"""
    names=read(NEW/'selected.json')+['20261024_152616_ff8587','20261024_152900_3655d4','20261024_154506_0a70dd']
    methods=['sam64','sam96','sam192'];rows=[]
    for name in names:
        candidates=[prediction(name,m) for m in methods]
        chosen,used=route(candidates)
        gt=read(TRIALS/name/'ground_truth.json')['target_before_grasp']
        rows.append({'trial':name,'answer':chosen['answer'],'gt':gt,'correct':chosen['answer']==gt,'used':[methods[i] for i in used],
          'seconds':sum(candidates[i]['seconds'] for i in used),'usage':{k:sum(candidates[i]['usage'].get(k,0) for i in used) for k in ('input_tokens','output_tokens')}})
    repeats=[]
    for name in read(ROOT/'repeat_protocol.json')['trials']:
        chosen,used=route([prediction(name,m,True) for m in methods])
        gt=read(TRIALS/name/'ground_truth.json')['target_before_grasp']
        repeats.append({'trial':name,'answer':chosen['answer'],'gt':gt,'correct':chosen['answer']==gt,'used':[methods[i] for i in used]})
    result={'threshold':.2,'threshold_provenance':'沿用初次级联实验已固定的0.2，未搜索阈值','type':'对已保存候选做离线路由回放，尚非独立在线运行',
      'correct':sum(r['correct'] for r in rows),'n':len(rows),'repeat_correct':sum(r['correct'] for r in repeats),'repeat_n':len(repeats),
      'rows':rows,'repeat_rows':repeats,'usage':{k:sum(r['usage'][k] for r in rows) for k in ('input_tokens','output_tokens')},
      'mean_model_api_seconds':sum(r['seconds'] for r in rows)/len(rows),'caveats':['分差未经校准，不代表真实正确率','所有被路由到的独立响应都计入token和等待时间','初始化和GPU开销由总报告加一次','回放后仍需新视频独立验证，不能当作调参后泛化率']}
    save(ROOT/'budget_route.json',result);print('BUDGET_ROUTE',result['correct'],result['n'],result['repeat_correct'],result['usage'])


if __name__=='__main__':
    evaluate()
