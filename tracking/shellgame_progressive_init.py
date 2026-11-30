"""对既有未知起点渐进扩展到16或32秒，独立识别后只补跑该段SAMURAI。"""
import base64
import json
from pathlib import Path
import shlex
import sys
import cv2
from cup_mllm import api_json,load_config,response_text
from samurai_validation_run import connect,command,parse_initial,REMOTE
from shellgame_explore import ROOT,NEW,TRIALS,read,save
import time


def main():
    """延长输入只由初始化未知触发，不根据最终真值决定是否重跑。"""
    sys.stdout.reconfigure(encoding='utf-8')
    for name in read(NEW/'selected.json'):
        initial=NEW/name/'initial_decision.json'
        if initial.exists() and read(initial).get('holder') is not None:continue
        out=ROOT/'progressive_sam'/name
        if (out/'result.json').exists():continue
        stamps=[json.loads(s)['elapsed'] for s in (TRIALS/name/'frames.jsonl').read_text().splitlines()]
        info=read(NEW/name/'prepared.json');holder=None
        for seconds in (16,32):
            cap=cv2.VideoCapture(str(TRIALS/name/'raw.avi'));content=[];indices=[];next_t=0.
            for i,t in enumerate(stamps):
                if t>seconds:break
                ok,frame=cap.read()
                if not ok:raise ValueError('开头扩展片段解码失败')
                if t<next_t:continue
                next_t=t+1/3;indices.append(i)
                if i==0:
                    for k,b in enumerate(info['first_boxes']):
                        x,y,x2,y2=map(int,b);cv2.rectangle(frame,(x,y),(x2,y2),(0,255,0),2);cv2.putText(frame,str(k),(x,y),cv2.FONT_HERSHEY_SIMPLEX,.8,(0,0,255),2)
                ok,jpg=cv2.imencode('.jpg',frame)
                content.extend([{'type':'input_text','text':f'frame={i},t={t:.3f}s'},{'type':'input_image','image_url':'data:image/jpeg;base64,'+base64.b64encode(jpg).decode(),'detail':'high'}])
            cap.release();config=load_config('D:/tracking/yuzapi_config.json');tick=time.monotonic()
            payload={'model':config['model'],'instructions':'观察最初真正展示瓶盖并盖回的物理杯，反向追踪它在第一张图片中的标签0/1/2。第一张按画面左中右标记0/1/2。此前可能有无关抬杯，不能当成展示瓶盖。仅输出JSON {"holder":0或1或2或null,"reason":"证据"}，无法确认则null。禁止回答最后位置。','input':[{'role':'user','content':content}],'reasoning':{'effort':'medium'},'max_output_tokens':2000,'store':False}
            response=api_json(config,'responses',payload)
            save(out/f'initial_{seconds}s.json',{'seconds':time.monotonic()-tick,'indices':indices,'response':response})
            holder=parse_initial(response_text(response))
            print('PROGRESSIVE_INITIAL',name,seconds,holder,flush=True)
            if holder is not None:break
        if holder is None:
            save(out/'result.json',{'answer':None,'error':'渐进初始化仍未知'});continue
        remote='/root/shellgame/shellgame_explore_20261024'
        c=connect();command(c,f'mkdir -p {remote}/input {remote}/output')
        # 只链接交换输入及检测缓存，不链接GT、揭秘或历史完整MLLM答案。
        for file in (name+'.avi',name+'_frames.jsonl','prepared'):
            command(c,f'ln -sfn {REMOTE}/input/{file} {remote}/input/{file}')
        spec={'trial':name,'video':name+'.avi','stamps':name+'_frames.jsonl','detections':'prepared/'+name+'/detections.json','initial_box':info['first_boxes'][holder],'initial_holder_label':holder,'initialization_source':f'progressive initialization 8->16->32 until known, resolved at {seconds}s; no GT'}
        save(out/'manifest.json',[spec]);s=c.open_sftp();s.put(str(out/'manifest.json'),remote+'/input/manifest.json')
        cmd=f'PYTHONPATH={REMOTE}/code /root/shellgame/venv/bin/python -u {REMOTE}/code/samurai_gpu_compare.py --root {remote}/input --out {remote}/output --variant sam2.1_hiera_l --size 1024 --checkpoint /root/shellgame/ckpt/sam2.1_hiera_large.pt --samurai-root /root/shellgame/samurai/sam2'
        command(c,cmd)
        for file in s.listdir(remote+'/output/'+name):s.get(remote+'/output/'+name+'/'+file,str(out/file))
        s.close();c.close()


if __name__=='__main__':
    main()
