import json,sys
AB={'battleship':'BB','cruiser':'CR','destroyer':'DD','submarine':'SS','supply':'SP'}
import os
FORM=[x[0] for x in json.loads(os.environ["FORMJ"])] if os.environ.get("FORMJ") else ["battleship","cruiser","cruiser","destroyer","destroyer","submarine","supply","supply"]
for f in sys.argv[1:]:
    r=json.load(open(f)); T=r['ticks']
    n=lambda a: (('蓝' if a[0]=='f' else '红')+AB[FORM[int(a[1:])]]+a[1:]) if a else '?'
    ev=[];lastw={}
    for t in T:
      for e in t.get('events',[]):
        if e.get('type')=='hit' and e.get('on'): lastw[e['on']]=e.get('weapon') or e.get('battery')
        if e.get('type') in ('nuke_launch','nuke_detonation'): ev.append(f"{round(t.get('t',0))}s {e['type']} {n(e.get('agent'))}")
        if e.get('type')=='sink': ev.append(f"{round(t.get('t',0))}s {n(e['agent'])}←{n(e.get('by'))}/{lastw.get(e['agent'])}")
    print(f.split('/')[-1], round(len(T)*0.1),'s', r.get('result',{}).get('winner'), '|', '; '.join(ev))
