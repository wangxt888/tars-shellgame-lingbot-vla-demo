"""三仙归洞离线方案探索：固定关键帧策略、可核查上下文与冲突复核，不接机械臂。"""
import argparse
import base64
import concurrent.futures
import hashlib
import json
import math
from pathlib import Path
import sys
import time
import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
from cup_mllm import PROMPT,api_json,load_config,parse_decision,response_text

ROOT=Path('D:/tracking/research/shellgame_explore_20261024')
TRIALS=Path('D:/tracking/vlm_trials')
NEW=Path('D:/tracking/research/samurai_validation_20261024_new12')
OLD=Path('D:/tracking/research/samurai_gpu_comparison_20261024/large1024')
CONTEXT='''任务上下文：三只杯子外观相同，瓶盖藏入某一只物理杯后，应追踪该物理杯直到最后画面。
图片始终按时间从早到晚排列，画面左右不镜像。图片角落的时间是原始录像时间，间隔可能不均匀。
开头可能先有无关抬杯，必须真正看见瓶盖后才建立目标，不能把首次抬杯自动当目标。
杯子在交叉和遮挡后可能换手；手的身份、手环、杯子最终位置、预测框颜色均不能代替物理杯身份。
请先定位瓶盖展示和盖回，再逐次核对目标相关交换。遇到不清楚的交换时保留可能路径，并用之后的连续画面消歧。
最后把目标投影到最后一帧的左中右槽位。机器轨迹若提供，只是可能错误的建议；必须用原始帧检验，发现矛盾应覆盖建议。
不要为了迎合建议编造运动。证据不足仍给三候选相对分数，保留uncertain=true。'''


def read(path):
    """按UTF-8读取本地审计JSON。"""
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def save(path,data):
    """保存独立实验审计，不覆盖历史预测。"""
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf-8')


def parse_experiment_decision(text):
    """仅对数学上唯一确定的目标分数漏项做恢复，其他格式错误继续拒绝，不改变候选目标。"""
    text=text.strip()
    if text.startswith('```'):text=text.split('\n',1)[1].rsplit('```',1)[0]
    d=json.loads(text);scores=d.get('scores');target=d.get('target');confidence=d.get('confidence')
    repaired=False
    if isinstance(scores,dict) and target in ('left','middle','right'):
        missing=set(('left','middle','right'))-set(scores)
        valid=all(type(v) in (int,float) and math.isfinite(v) and 0<=v<=1 for v in scores.values())
        if missing=={target} and len(scores)==2 and valid and type(confidence) in (int,float) and 0<=confidence<=1:
            if math.isclose(sum(scores.values())+confidence,1,abs_tol=.01) and confidence>=max(scores.values()):
                scores[target]=confidence;repaired=True
    result=parse_decision(json.dumps(d),selection_policy='argmax')
    result['schema_repaired']=repaired
    return result


def recover_outputs():
    """只从已保存原始响应恢复格式漏项，保留严格预测文件，不读GT也不重复请求API。"""
    # ###wxt改，改动为：首次、低预算、加密和重复实验分别恢复格式，始终保留各自原始响应。
    for method in ('compact64','event96','init96','sam96','sam64','sam32','sam192','sam96_repeat','sam64_repeat','sam192_repeat','judge_full','judge_cheap'):
        for f in (ROOT/method).glob('*/response.json'):
            if (f.parent/'prediction.json').exists():continue
            audit=read(f)
            try:d=parse_experiment_decision(response_text(audit['response']))
            except (ValueError,KeyError):continue
            request=read(f.parent/'request_audit.json')
            save(f.parent/'prediction_recovered.json',{'trial':f.parent.name,'method':method,'answer':d['target'],'decision':d,'seconds':audit['seconds'],'usage':audit['response'].get('usage',{}),'frames':len(request['sampling']['indices']),'schema_repaired':d['schema_repaired']})


def choose_frames(stamps,motion,budget,adaptive):
    """按真实时间和运动分配预算，保留开头展示、首末帧与全程覆盖，返回排序唯一帧号。"""
    n=len(stamps)
    if n<=budget:return list(range(n))
    t=np.asarray(stamps);m=np.asarray(motion)
    anchors=np.linspace(t[0],min(t[-1],15.),max(8,budget//4))
    selected={0,n-1}|{int(np.abs(t-v).argmin()) for v in anchors}
    weights=np.ones(n)
    if adaptive:
        scale=max(.01,float(np.percentile(m,80)))
        weights+=4*np.clip(m/scale,0,1)
    dt=np.maximum(.001,np.diff(t,prepend=t[0]))
    cumulative=np.cumsum(weights*dt)
    count=budget-len(selected)
    selected|=set(np.searchsorted(cumulative,np.linspace(cumulative[0],cumulative[-1],count+2)[1:-1]).tolist())
    while len(selected)<budget:
        known=np.asarray(sorted(selected))
        distance=np.min(np.abs(t[:,None]-t[known][None,:]),axis=1)*weights
        distance[list(selected)]=-1
        selected.add(int(distance.argmax()))
    return sorted(selected)


def sources(name):
    """返回检测及跟踪审计路径，优先使用本轮独立的渐进初始化结果。"""
    if (NEW/name).exists():
        base=NEW/name;detections=base/'detections.json'
    else:
        base=OLD/name;detections=Path('D:/tracking/research/hybrid_comparison_20261024')/name/'detections.json'
    corrected=ROOT/'progressive_sam'/name
    return detections,corrected if (corrected/'result.json').exists() else base


def prepare(name):
    """复用纯检测几何计算运动强弱和固定裁剪区域，不读取真值及历史MLLM答案。"""
    out=ROOT/'inputs'/name;out.mkdir(parents=True,exist_ok=True)
    if (out/'meta.json').exists():return read(out/'meta.json')
    stamps=[json.loads(s)['elapsed'] for s in (TRIALS/name/'frames.jsonl').read_text().splitlines()]
    detfile,_=sources(name);d={int(k):v for k,v in read(detfile).items()}
    motion=[];previous=None;all_boxes=[]
    for i in range(len(stamps)):
        boxes=d[i];all_boxes+=boxes
        centers=np.array([[(b[0]+b[2])/2,(b[1]+b[3])/2] for b in boxes])
        if len(boxes)!=3 or previous is None or len(previous)!=3:value=12.
        else:
            cost=np.linalg.norm(centers[:,None,:]-previous[None,:,:],axis=2)
            a,b=linear_sum_assignment(cost);value=float(cost[a,b].mean())
        motion.append(value);previous=centers
    cap=cv2.VideoCapture(str(TRIALS/name/'raw.avi'));width=int(cap.get(3));height=int(cap.get(4));cap.release()
    b=np.asarray(all_boxes)
    crop=[max(0,int(b[:,0].min()-70)),max(0,int(b[:,1].min()-100)),min(width,int(b[:,2].max()+70)),height]
    meta={'trial':name,'stamps':stamps,'motion':motion,'crop':crop,'frames':len(stamps)}
    save(out/'meta.json',meta);return meta


def images(name,budget,adaptive):
    """解码固定关键帧并裁去无关背景，保留原始坐标与时间审计，返回API多图内容。"""
    meta=prepare(name);indices=choose_frames(meta['stamps'],meta['motion'],budget,adaptive)
    wanted=set(indices);cap=cv2.VideoCapture(str(TRIALS/name/'raw.avi'));content=[]
    x,y,x2,y2=meta['crop']
    for i in range(indices[-1]+1):
        ok,frame=cap.read()
        if not ok:raise ValueError('录像解码提前结束')
        if i not in wanted:continue
        frame=frame[y:y2,x:x2]
        ok,jpg=cv2.imencode('.jpg',frame,[cv2.IMWRITE_JPEG_QUALITY,80])
        if not ok:raise ValueError('关键帧编码失败')
        content.extend([{'type':'input_text','text':f"原始frame={i}, t={meta['stamps'][i]:.3f}s"},
          {'type':'input_image','image_url':'data:image/jpeg;base64,'+base64.b64encode(jpg).decode(),'detail':'auto'}])
    cap.release()
    audit={'indices':indices,'times':[meta['stamps'][i] for i in indices],'crop':meta['crop'],'budget':budget,'adaptive':adaptive}
    return content,audit


def tracker_context(name):
    """只读取独立跟踪预测，生成带不可靠性声明的轨迹提示，不访问揭秘或GT。"""
    _,base=sources(name);r=read(base/'result.json')
    if r.get('answer') is None:return {'available':False,'reason':'开头身份未知，未产生跟踪结果'}
    records=[json.loads(s) for s in (base/'frames.jsonl').read_text().splitlines()]
    selected=np.linspace(0,len(records)-1,min(24,len(records))).astype(int)
    points=[{'time':round(records[i]['time_seconds'],2),'box':records[i]['box'],'warnings':records[i]['review_reasons']} for i in selected]
    return {'available':True,'reliability':'未校准且可能发生身份切换，不能当真值','initial_label':r['initial_holder_label'],'initial_label_definition':'首帧杯子按原始画面左中右编号0/1/2','final_candidate':r['answer'],'original_pixel_coordinates':True,'trajectory':points}


def initial_context(name):
    """只提供独立开头模型的首帧标签，禁止附带最终跟踪候选，用于去掉GPU依赖的消融对照。"""
    _,base=sources(name);r=read(base/'result.json')
    return {'initial_label':r.get('initial_holder_label'),'initialization_source':r.get('initialization_source'),
            'definition':'第一帧中从左到右的物理杯编号0/1/2；这是独立开头模型的候选，可能错误；请按画面核对。没有提供末帧答案。'}


def baseline(name):
    """读取历史完整astra预测作为独立候选，去除任何评分字段后才能提供给复核器。"""
    if (NEW/name).exists():
        d=read(TRIALS/name/'mllm_decision.json');a=read(TRIALS/name/'mllm_response.json')
        return d,a['response'].get('usage',{}),a['elapsed_seconds']
    a=read(Path('D:/tracking/research/astra_comparison_20261024')/(name+'_response.json'))
    d=parse_decision(response_text(a['response']),selection_policy='argmax')
    return d,a['response'].get('usage',{}),a['seconds']


def infer(name,method,prior=None,output_tag=None):
    """调用固定候选方案，原始响应与帧索引先保存，解析后保存预测，绝不向API发送GT。"""
    # ###wxt改，改动为：重复推理写入独立标签目录，保持输入方案不变并保留首次响应。
    out=ROOT/(output_tag or method)/name
    if (out/'prediction.json').exists():return read(out/'prediction.json')
    # ###wxt改，改动为：对轨迹上下文方案测试64和32帧预算，单独保存各自预测。
    # ###wxt改，改动为：增加192帧同上下文版本，仅提高原始时间证据密度以检查错误先验的影响。
    budget={'compact64':64,'sam64':64,'sam32':32,'sam192':192}.get(method,128 if method.startswith('judge') else 96)
    content,audit=images(name,budget,method!='compact64')
    # ###wxt改，改动为：同时提供裁剪坐标，机器轨迹的原图像素坐标才能与裁剪图片正确对应。
    context={'task_context':CONTEXT,'image_crop_in_original_pixels':audit['crop'],
             'coordinate_note':'轨迹框采用原图坐标；对应裁剪图片时需减去crop的左上角坐标。裁剪不改变左右顺序。'}
    if method in ('sam96','sam64','sam32','sam192','judge_full','judge_cheap'):
        context['untrusted_tracker']=tracker_context(name)
    # ###wxt改，改动为：新增仅开头身份提示的对照，区分初始身份上下文与后续GPU轨迹的收益。
    if method=='init96':
        context['opening_only_identity']=initial_context(name)
    if prior is not None:
        context['untrusted_other_prediction']={k:prior.get(k) for k in ('target','scores','uncertain','initial_target','trace','reason')}
        context['review_task']='两个独立来源意见冲突或不确定。请重新检查原始画面中的瓶盖展示和交叉遮挡，不要投票，不要照抄任一来源；以连续运动证据消除冲突。'
    instructions=CONTEXT+'\n'+PROMPT
    content.insert(0,{'type':'input_text','text':json.dumps(context,ensure_ascii=False)})
    config=load_config('D:/tracking/yuzapi_config.json');started=time.monotonic()
    payload={'model':config['model'],'instructions':instructions,'input':[{'role':'user','content':content}],'reasoning':{'effort':'medium'},'max_output_tokens':4000,'store':False}
    save(out/'request_audit.json',{'method':method,'sampling':audit,'context':context,'instructions':instructions,'model':config['model']})
    response=api_json(config,'responses',payload)
    seconds=time.monotonic()-started
    save(out/'response.json',{'seconds':seconds,'response':response})
    d=parse_decision(response_text(response),selection_policy='argmax')
    prediction={'trial':name,'method':method,'decision':d,'answer':d['target'],'seconds':seconds,'usage':response.get('usage',{}),'frames':len(audit['indices'])}
    save(out/'prediction.json',prediction)
    print('PREDICTED',name,method,d['target'],round(seconds,1),prediction['usage'].get('input_tokens'),flush=True)
    return prediction


def run(names,methods):
    """并行请求最多三条，单项失败独立留痕，不隐瞒失败或覆盖已保存预测。"""
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        futures={pool.submit(infer,n,m):(n,m) for n in names for m in methods}
        for f in concurrent.futures.as_completed(futures):
            n,m=futures[f]
            try:f.result()
            except Exception as e:
                save(ROOT/m/n/'error.json',{'error':str(e),'type':type(e).__name__})
                print('ERROR',n,m,type(e).__name__,str(e),flush=True)


def cascades(names,cheap):
    """以固定分歧或低分差条件触发复核；一致时复用预测，审计真实额外请求。"""
    method='judge_cheap' if cheap else 'judge_full';output='cascade_cheap' if cheap else 'cascade_full'
    tasks=[]
    for name in names:
        if (ROOT/output/name/'prediction.json').exists():continue
        if cheap:
            file=ROOT/'event96'/name/'prediction.json'
            if not file.exists():continue
            original=read(file);d=original['decision'];usage=original['usage'];seconds=original['seconds']
        else:
            d,usage,seconds=baseline(name)
        tracker=tracker_context(name)
        ordered=sorted(d.get('scores',{}).values(),reverse=True)
        margin=ordered[0]-ordered[1] if len(ordered)>1 else 0.
        review=not tracker.get('available') or d['target']!=tracker['final_candidate'] or d.get('uncertain') or margin<.2
        if review:tasks.append((name,d,usage,seconds))
        else:
            save(ROOT/output/name/'prediction.json',{'trial':name,'method':output,'answer':d['target'],'decision':d,'seconds':seconds,'usage':usage,'reviewed':False,'tracker_cost_not_included':True})
            print('CASCADE_AGREED',name,output,flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        futures={pool.submit(infer,n,method,d):(n,usage,seconds) for n,d,usage,seconds in tasks}
        for f in concurrent.futures.as_completed(futures):
            n,usage,seconds=futures[f]
            try:
                result=f.result();combined={k:usage.get(k,0)+result['usage'].get(k,0) for k in ('input_tokens','output_tokens')}
                save(ROOT/output/n/'prediction.json',{**result,'method':output,'seconds':seconds+result['seconds'],'usage':combined,'reviewed':True,'tracker_cost_not_included':True})
            except Exception as e:save(ROOT/output/n/'error.json',{'error':str(e)})


def score(names,label,recovered=False):
    """预测完成后才读取人工真值，失败和未知保留分母，按方法导出回归成绩。"""
    # ###wxt改，改动为：独立统计仅开头身份上下文方案，不混入带完整轨迹的成绩。
    methods=['compact64','event96','init96','sam96','sam64','sam32','sam192','cascade_cheap','cascade_full'];rows=[]
    for name in names:
        gt=read(TRIALS/name/'ground_truth.json')['target_before_grasp']
        d,u,t=baseline(name)
        row={'trial':name,'gt':gt,'baseline':{'answer':d['target'],'correct':d['target']==gt,'usage':u,'seconds':t}}
        for m in methods:
            f=ROOT/m/name/'prediction.json'
            # ###wxt改，改动为：格式恢复作为独立评分版本，保留原始严格解析成绩及全部响应。
            if recovered and not f.exists() and (ROOT/m/name/'prediction_recovered.json').exists():
                f=ROOT/m/name/'prediction_recovered.json'
            p=read(f) if f.exists() else {'answer':None,'error':'没有成功预测'}
            # ###wxt改，改动为：没有有效预测的已返回请求仍统计token和等待时间，避免低估失败成本。
            response_file=ROOT/m/name/'response.json'
            if not f.exists() and response_file.exists():
                audit=read(response_file)
                p.update(usage=audit['response'].get('usage',{}),seconds=audit['seconds'])
            row[m]={**p,'correct':p.get('answer')==gt}
        rows.append(row)
    summary={}
    for m in ['baseline']+methods:
        summary[m]={'correct':sum(r[m]['correct'] for r in rows),'n':len(rows),'input_tokens':sum(r[m].get('usage',{}).get('input_tokens',0) for r in rows),'output_tokens':sum(r[m].get('usage',{}).get('output_tokens',0) for r in rows),'successful_predictions':sum(r[m].get('answer') is not None for r in rows)}
    save(ROOT/(label+'_scores.json'),{'summary':summary,'rows':rows})
    print('SCORES',label,json.dumps(summary),flush=True)


def main():
    """固定开发与回归清单，只运行指定阶段；不载入机械臂控制组件。"""
    sys.stdout.reconfigure(encoding='utf-8')
    parser=argparse.ArgumentParser();parser.add_argument('--stage',choices=['dev','eval','score'],required=True);args=parser.parse_args()
    names=read(NEW/'selected.json');dev=names[::2];evaluation=names[1::2]
    old=['20261024_152616_ff8587','20261024_152900_3655d4','20261024_154506_0a70dd']
    protocol={'development':dev,'regression':evaluation,'old_regression':old,'methods':{'compact64':'uniform+opening anchors+ROI+task context','event96':'motion adaptive+opening anchors+ROI+task context','sam96':'event96+untrusted SAMURAI context','cascades':'disagreement OR uncertain OR margin<0.2 ->128frame raw review'},'notes':['现有样本答案此前已被查看，不能称为盲测','不得按正确答案路由','预测API仅使用交换录像与独立算法输出']}
    if not (ROOT/'protocol.json').exists():save(ROOT/'protocol.json',protocol)
    if args.stage=='dev':
        run(dev,['compact64','event96','sam96']);cascades(dev,False);cascades(dev,True);score(dev,'dev')
    elif args.stage=='eval':
        # ###wxt改，改动为：冲突复核在开发组被更便宜且更准确的方案支配，后续仅评测候选和必要消融对照。
        run(evaluation+old,['compact64','event96','init96','sam96']);score(evaluation,'eval');score(old,'old');score(names+old,'all15')
    else:
        score(dev,'dev');score(evaluation,'eval');score(old,'old');score(names+old,'all15')


if __name__=='__main__':
    main()
