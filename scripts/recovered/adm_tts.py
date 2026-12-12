import json, os, re, sys, soundfile as sf, numpy as np, warnings; warnings.filterwarnings('ignore')
from misaki import espeak
class NoFB:
  def __init__(self,*a,**k): raise RuntimeError('no')
espeak.EspeakFallback=NoFB
from kokoro import KPipeline
P=KPipeline(lang_code='z', repo_id='hexgrad/Kokoro-82M-v1.1-zh')
VOICE=os.environ.get('VOICE','zm_010')
D='0123456789'; C='零一二三四五六七八九'
def cn(n):
  n=int(n)
  if n<10: return C[n]
  if n<20: return '十'+(C[n%10] if n%10 else '')
  if n<100: return C[n//10]+'十'+(C[n%10] if n%10 else '')
  if n<1000: return C[n//100]+'百'+(('零'+C[n%10]) if (n//10)%10==0 and n%10 else (cn(n%100) if n%100 else ''))
  return ''.join(C[int(c)] for c in str(n))
NAME={'BB':'战列舰','CR':'巡洋舰','DD':'驱逐舰','SS':'潜艇','SP':'补给船'}
def say(t):
  t=re.sub(r'\(\s*\d+\s*,\s*\d+\s*\)','',t)
  t=t.replace('Claude','克劳德')
  t=re.sub(r'(BB|CR|DD|SS|SP)(\d+)',lambda m:NAME[m.group(1)]+cn(m.group(2))+'号',t)
  t=re.sub(r'\b(BB|CR|DD|SS|SP)\b',lambda m:NAME[m.group(1)],t)
  t=re.sub(r'(\d+)%',lambda m:'百分之'+cn(m.group(1)),t)
  t=re.sub(r'\d+',lambda m:cn(m.group(0)),t)
  return t
log=json.load(open('log.json')); out=[]
for c in log['checkpoints']:
  for j,line in enumerate(c['radio']):
    s=say(line); a=np.concatenate([np.asarray(x) for _,_,x in P(s,voice=VOICE,speed=1.25)])
    nz=np.where(np.abs(a)>0.01)[0]; a=a[max(0,nz[0]-600):nz[-1]+1800]
    fn=f"vo/{c['k']:02d}_{j}.wav"; sf.write(fn,a,24000)
    out.append({'k':c['k'],'t':c['t'],'text':line,'say':s,'wav':fn,'dur':round(len(a)/24000,2)}); print(fn,out[-1]['dur'],s,flush=True)
json.dump(out,open('radio.json','w'),ensure_ascii=False,indent=1)
