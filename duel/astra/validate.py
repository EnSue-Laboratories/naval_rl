from duel.search import *
from collections import Counter

def finalists(n,offset,nseeds):
    torch.set_num_threads(2)
    env=environment()
    counter=Counter()
    for j in range(n):
        for i,(_,p,metrics) in enumerate(json.load(open('runs/search%d.json'%j))[:10]):
            counter[Profile(*p)]+=10-i
    print('validation training teachers: win draw enemy_damage time')
    group=[]
    for p,_ in counter.most_common(10):
        for q in [p,p._replace(rise=120)]:
            if q in group: continue
            group.append(q)
            if limit()<160: return
            x=np.array([score(env,q,s+offset) for s in range(nseeds)])
            print(list(q),np.round([(x[:,0]==1).mean(), (x[:,0]==0).mean(),*x[:,1:].mean(0)],4),'left',round(limit()),flush=True)
if __name__=='__main__':finalists(*map(int,sys.argv[1:]))
