"""Rank checkpoints by average damage and tail risk on diverse opponents."""
from duel.react import *

def ranking():
    columns()
    torch.set_num_threads(1)
    env=environment()
    models=[f'runs/r{i}_{ep}.pt' for ep in range(12,2,-1) for i in [0,2,1,3]]
    extra=[stress(random.Random(seed+64677)) for seed in range(20)]
    ranked=[]
    for spec in models:
        b=player(spec,'bb')
        res=[]
        if limit()<180:break
        for i in range(86):
            s=scenario(i) if i<66 else stress(random.Random(i-66+64677))
            r,c=play(env,s,b,304930+i,i%2)
            res.append([r[0],r[1],r[3],c.get('torpedo',0)])
        x=np.asarray(res)
        loss=(x[:,0]!=-1).sum()
        dmg=1-x[:,2]
        score=.4*loss + dmg.mean()*10+np.quantile(dmg,.95)*.4 +.22*dmg.max()+.001*x[:,1].mean()
        print(spec,'score',round(score,5),'loss',loss,'dmg avg/max',round(dmg.mean(),4),round(dmg.max(),4),'time',round(x[:,1].mean(),2),'left',round(limit()),flush=True)
        ranked.append((float(score),spec))
    ranked.sort()
    print('top',ranked[:6])
    if limit()>180:
        for _,spec in ranked[:4]:gauntlet(spec,16,544490)
if __name__=='__main__':ranking()
