"""隔离评测新录像：复用整段astra基线，开头独立识别后运行固定SAMURAI，最后才评分。"""
import base64
import concurrent.futures
import hashlib
import json
from pathlib import Path
import shlex
import sys
import time
import paramiko
from cup_mllm import api_json,load_config,response_text

LOCAL=Path('D:/tracking/research/samurai_validation_20261024_new12')
REMOTE='/root/shellgame/samurai_validation_20261024_new12'
TRIALS=Path('D:/tracking/vlm_trials')


def parse_initial(text):
    """解析开头图像的首帧杯标签；未知返回None，非法标签抛出异常。"""
    text=text.strip()
    if text.startswith('```'):text=text.split('\n',1)[1].rsplit('```',1)[0]
    label=json.loads(text).get('holder')
    if label is not None and (type(label) is not int or label not in range(3)):
        raise ValueError('首帧目标标签非法')
    return label


def connect():
    """使用已有本机密钥连接隔离云端工作目录，不读取或保存密码。"""
    sys.path.insert(0,'D:/vla/lingbot_so101_setup/tools')
    from ssh_handshake import open_ssh_socket
    host='cpod-1wo6tf5yk9o2-s3.podtcp.compshare.cn'
    c=paramiko.SSHClient();c.load_system_host_keys()
    c.connect(host,port=24232,username='root',key_filename='D:/vla/planner/pod_key',sock=open_ssh_socket(host,24232),look_for_keys=False,allow_agent=False,timeout=30)
    c.get_transport().set_keepalive(20)
    return c


def command(c,cmd):
    """执行隔离评测命令并转发进度；命令失败时中止，不更改其他任务。"""
    _,o,e=c.exec_command(cmd)
    for line in o:print(line.rstrip(),flush=True)
    error=e.read().decode(errors='replace')
    code=o.channel.recv_exit_status()
    if code:raise RuntimeError(f'远端命令退出{code}: {error[-2000:]}')


def initial_request(name,config):
    """只向API发送固定前八秒，询问瓶盖所属杯在首帧的标签，保存完整响应。"""
    out=LOCAL/name;info=json.loads((out/'prepared.json').read_text())
    if len(info['first_boxes'])!=3:
        return name,None,{'error':'首帧没有三个有效检测框'}
    content=[]
    for im in info['images']:
        content.extend([{'type':'input_text','text':f"frame={im['frame']},t={im['elapsed']:.3f}s"},
          {'type':'input_image','image_url':'data:image/jpeg;base64,'+base64.b64encode((out/im['file']).read_bytes()).decode(),'detail':'high'}])
    prompt='这些图片仅为三仙归洞开头八秒，按时间排列。第一张图片中的三个杯子按画面左中右标记0、1、2。请观察随后最初展示瓶盖、盖回瓶盖的物理杯，并反向追溯它在第一张图片中的杯标签。标签只画在第一张，不要回答八秒结束时的位置，不要猜最终游戏答案。标签指向物理杯，抬杯和手遮挡时需要保留身份。无法确认第一张对应关系返回null。仅输出JSON {"holder":0或1或2或null,"reason":"简短依据"}。'
    started=time.monotonic()
    response=api_json(config,'responses',{'model':config['model'],'instructions':prompt,'input':[{'role':'user','content':content}],'reasoning':{'effort':'medium'},'max_output_tokens':2000,'store':False})
    audit={'seconds':time.monotonic()-started,'images':info['images'],'response':response}
    (out/'initial_response.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding='utf-8')
    holder=parse_initial(response_text(response))
    (out/'initial_decision.json').write_text(json.dumps({'holder':holder,'seconds':audit['seconds']}))
    print('INITIAL',name,holder,round(audit['seconds'],2),flush=True)
    return name,holder,audit


def report(names):
    """在独立预测文件存在后读取人工真值，未知计失败，汇总历史基线和跟踪结果。"""
    rows=[]
    for name in names:
        trial=TRIALS/name;out=LOCAL/name
        # ###wxt改，改动为：中文审计JSON显式按UTF-8读取，避免Windows默认GBK使评分中断。
        g=json.loads((trial/'ground_truth.json').read_text(encoding='utf-8'))
        d=json.loads((trial/'mllm_decision.json').read_text(encoding='utf-8'))
        a=json.loads((trial/'mllm_response.json').read_text(encoding='utf-8'))
        s=json.loads((trial/'session.json').read_text(encoding='utf-8'))
        r=json.loads((out/'result.json').read_text(encoding='utf-8'))
        init=json.loads((out/'initial_response.json').read_text(encoding='utf-8')) if (out/'initial_response.json').exists() else {}
        gt=g['target_before_grasp'];answer=r.get('answer')
        rows.append({'trial':name,'duration_seconds':s['duration_seconds'],'frames':s['frames'],'ground_truth':gt,
          'astra':d['target'],'astra_correct':d['target']==gt,'astra_seconds':a['elapsed_seconds'],'astra_sampled_frames':a['frames'],'astra_usage':a['response'].get('usage',{}),
          'samurai':answer,'samurai_correct':answer==gt,'samurai_seconds':r.get('seconds'),'initial_seconds':init.get('seconds'),'initial_usage':init.get('response',{}).get('usage',{}),'error':r.get('error')})
    summary={'n':len(rows),'astra_correct':sum(r['astra_correct'] for r in rows),'samurai_correct':sum(r['samurai_correct'] for r in rows),'rows':rows,
      'protocol':{'samurai':'SAMURAI SAM2.1 Hiera Large 1024 BF16, frozen','initial':'independent first8seconds 3fps API; first-frame boxes, no final answer','selection':'new recordings after17:40 with verified human_reveal','limitations':['人工真值未经独立二次审核','快慢标签尚未人工对应，时长含展示与等待','首帧未知计失败','未接疑难局部复核','基线复用历史请求，费用仅以token比较，不含GPU费用']}}
    (LOCAL/'comparison.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    lines=['# 新录像离线对比',f"\n样本{len(rows)}；整段astra {summary['astra_correct']}/{len(rows)}；开头astra＋SAMURAI {summary['samurai_correct']}/{len(rows)}。",'\n|回合|时长秒|人工GT|整段astra|SAMURAI|','|---|---:|---|---|---|']
    lines.extend(f"|{r['trial']}|{r['duration_seconds']:.1f}|{r['ground_truth']}|{r['astra']} {'对' if r['astra_correct'] else '错'}|{r['samurai']} {'对' if r['samurai_correct'] else '错'}|" for r in rows)
    lines+=['\n配置固定为Large1024；所有原始帧参与跟踪。开头身份重新独立判断，只发前八秒，不读取最终GT。','\n不包含局部MLLM复核。快慢分组没有人工确认，暂不凭时长猜。未知计失败。准确率只描述这批录像，不能代表泛化成功率。']
    (LOCAL/'comparison.md').write_text('\n'.join(lines),encoding='utf-8')
    print('SUMMARY',summary['n'],summary['astra_correct'],summary['samurai_correct'],flush=True)


def main():
    """上传输入、缓存检测、并发获取独立开头提示，顺序运行GPU跟踪并下载审计文件。"""
    sys.stdout.reconfigure(encoding='utf-8')
    LOCAL.mkdir(parents=True,exist_ok=True)
    names=[]
    for p in sorted(TRIALS.glob('20261024_*')):
        if p.name<'20261024_174000':continue
        gt=p/'ground_truth.json'
        if gt.exists():
            g=json.loads(gt.read_text())
            if g.get('verified') is True and g.get('source')=='human_reveal' and g.get('target_before_grasp') in ('left','middle','right'):names.append(p.name)
    # ###wxt改，改动为：恢复评测沿用冻结清单和已核验输入，避免重复上传或混入新录像。
    resume='--resume' in sys.argv
    if resume:names=json.loads((LOCAL/'selected.json').read_text())
    else:(LOCAL/'selected.json').write_text(json.dumps(names))
    c=connect()
    _,o,_=c.exec_command('nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits')
    if int(o.read().decode().strip().splitlines()[0])<8000:raise RuntimeError('GPU余量不足8GB，未启动跟踪')
    command(c,f'mkdir -p {REMOTE}/input {REMOTE}/code {REMOTE}/output')
    sftp=c.open_sftp()
    for file in ('samurai_validation_prepare.py','samurai_gpu_compare.py','samurai_compare_offline.py','lazy_video_frames.py'):
        sftp.put('D:/tracking/'+file,REMOTE+'/code/'+file)
    sftp.put('D:/tracking/models/yolo11n.pt',REMOTE+'/input/yolo11n.pt')
    hashes=json.loads((LOCAL/'input_hashes.json').read_text()) if resume else []
    for name in ([] if resume else names):
        for source,dest in [('raw.avi',name+'.avi'),('frames.jsonl',name+'_frames.jsonl')]:
            path=TRIALS/name/source
            sftp.put(str(path),REMOTE+'/input/'+dest)
            hashes.append({'file':dest,'sha256':hashlib.sha256(path.read_bytes()).hexdigest()})
        print('UPLOADED',name,flush=True)
    inputs=LOCAL/'inputs.json';inputs.write_text(json.dumps([{'trial':n} for n in names]))
    sftp.put(str(inputs),REMOTE+'/input/inputs.json')
    h=LOCAL/'input_hashes.json';h.write_text(json.dumps(hashes));sftp.put(str(h),REMOTE+'/input/input_hashes.json')
    verify="import json,hashlib,pathlib; p=pathlib.Path('"+REMOTE+"/input'); v=json.loads((p/'input_hashes.json').read_text()); assert all(hashlib.sha256((p/x['file']).read_bytes()).hexdigest()==x['sha256'] for x in v); print('INPUT_SHA256_OK',len(v))"
    command(c,'/root/shellgame/venv/bin/python -c '+shlex.quote(verify))
    # ###wxt改，改动为：YOLO缺失依赖从实验私有目录加载，不改变现有VLA和SAMURAI环境。
    command(c,f'PYTHONPATH={REMOTE}/vendor /root/shellgame/venv/bin/python -u {REMOTE}/code/samurai_validation_prepare.py {REMOTE}/input')
    for name in names:
        out=LOCAL/name;out.mkdir(exist_ok=True)
        for f in sftp.listdir(REMOTE+'/input/prepared/'+name):
            sftp.get(REMOTE+'/input/prepared/'+name+'/'+f,str(out/f))
    config=load_config('D:/tracking/yuzapi_config.json')
    results={}
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        futures={pool.submit(initial_request,name,config):name for name in names}
        for f in concurrent.futures.as_completed(futures):
            name=futures[f]
            try:results[name]=f.result()[1]
            except Exception as e:
                results[name]=None
                (LOCAL/name/'initial_error.json').write_text(json.dumps({'error':str(e)},ensure_ascii=False),encoding='utf-8')
                print('INITIAL_ERROR',name,type(e).__name__,flush=True)
    for name in names:
        out=LOCAL/name;holder=results[name]
        if holder is None:
            (out/'result.json').write_text(json.dumps({'answer':None,'error':'独立开头身份未知或请求失败'}));continue
        prep=json.loads((out/'prepared.json').read_text())
        spec={'trial':name,'video':name+'.avi','stamps':name+'_frames.jsonl','detections':'prepared/'+name+'/detections.json','initial_box':prep['first_boxes'][holder],'initial_holder_label':holder,'initialization_source':'independent first8s astra -> first frame label; no GT'}
        m=LOCAL/'manifest.json';m.write_text(json.dumps([spec]));sftp.put(str(m),REMOTE+'/input/manifest.json')
        cmd=f'PYTHONPATH={REMOTE}/code /root/shellgame/venv/bin/python -u {REMOTE}/code/samurai_gpu_compare.py --root {REMOTE}/input --out {REMOTE}/output --variant sam2.1_hiera_l --size 1024 --checkpoint /root/shellgame/ckpt/sam2.1_hiera_large.pt --samurai-root /root/shellgame/samurai/sam2'
        try:
            command(c,cmd)
            for file in sftp.listdir(REMOTE+'/output/'+name):
                sftp.get(REMOTE+'/output/'+name+'/'+file,str(out/file))
        except Exception as e:
            (out/'result.json').write_text(json.dumps({'answer':None,'error':str(e)},ensure_ascii=False),encoding='utf-8')
    sftp.close();c.close()
    report(names)


if __name__=='__main__':
    main()
