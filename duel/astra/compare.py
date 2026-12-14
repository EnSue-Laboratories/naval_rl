"""Select on separate pools of game seeds. Never used at match time."""
from duel.arena import *
from pathlib import Path

def trial(env,s,b,seed,n):
    rows=[]
    for j in range(n):
        if limit()<100:sys.exit()
        r,c=play(env,s,b,seed+j//2,j%2)
        rows.append([r[0],r[1],r[3],c.get('torpedo',0)])
    x=np.array(rows)
    return [int((x[:,0]==q).sum()) for q in [1,0,-1]]+[round(float(z),3) for z in x[:,1:].mean(0)]

def screen(run,oldn,n,seed,models):
    torch.set_num_threads(1)
    env=environment()
    opps=[player(spec,'bb') for spec in ['0,0,0','old','15,.35,0','75,.7,0','115,.7,0']]
    best=[]
    for model in models:
        s=player(model,'sub')
        direct=trial(env,s,opps[0],seed,n)
        old=trial(env,s,opps[1],seed+30000,oldn)
        near=trial(env,s,opps[2],seed+40000,n//2)
        broad=[trial(env,s,b,seed+50000,n//4) for b in opps[3:]]
        score=(direct[0]+near[0]*.4)/n+.62*(old[0]+.2*old[1])/oldn+.05*sum(x[-1] for x in broad)-.2*direct[4]
        print(model,round(score,4),'straight',direct,'old',old,'near',near,'wide hits',[x[-1] for x in broad],'left',round(limit()),flush=True)
        best.append([score,model,direct,old,near,broad])
        Path('runs/'+run+'.json').write_text(json.dumps(sorted(best,reverse=True),indent=1))
    print('leaders',[(round(t[0],4),t[1]) for t in sorted(best,reverse=True)[:8]])
if __name__=='__main__':
    if sys.argv[1]=='screen':
        models=[f'runs/d{ix}_{ep}.pt' for ep in [13,11,9,7] for ix in [14,10,24,20,15,34,30,13]]
        screen('screen2',6,24,415222,models)
    else:
        screen(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),int(sys.argv[4]),sys.argv[5:])
