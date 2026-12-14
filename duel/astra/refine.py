"""Second evolutionary stage. Explore more flexible early steering with denser evaluation."""
from duel import search
from duel.search import *

class Variant(NamedTuple):
    wait:int
    length:int
    nextwait:int
    lead:int
    accel:int
    coast:int
    rise:int
    sign:int
    stop:int
    open1:int
    open2:int
    pause:int
    rot:int

base_teach=search.teach
def teacher(o,k,p):
    a=base_teach(o,k,p)
    # short turn and counterturn
    if k < 2*(p.open1+p.open2):
        t=p.rot
        if p.open1<=k<p.open1+p.open2*2:
            t=2-t
        a[1]=t
        a[0]=0
    if k<p.pause:a[5]=0
    return a

def sample(r):
    return Variant(r.randrange(16,29),r.randrange(9,17),r.randrange(36,43),r.randrange(-2,7),
                   r.choice([36,37,38,39,40,41,42,43,44,46,110]),r.randrange(2),r.randrange(67,73),
                   0,r.randrange(3,15),r.randrange(3),r.randrange(3),r.choice([0,0,0,0,1,2]),r.choice([0,2]))
def evolve(index):
    search.teach=teacher
    torch.set_num_threads(2)
    env=environment()
    r=random.Random(187+index)
    pool=[sample(r) for _ in range(26)]
    pool+=[Variant(24,15,39,3,38,1,69,0,12,first,second,0,rot)
           for first,second in [(0,0),(1,1),(1,0),(2,0),(1,2)] for rot in [0,2]]
    for gen in range(25):
        seeds=[r.randrange(10**7) for i in range(12 if gen<10 else 23)]
        res=[]
        for p in pool:
            if limit()<150: return
            x=np.array([search.score(env,p,seed) for seed in seeds])
            win,hp,t=x.mean(0)
            fitness=(win+1)/2+.7*hp
            res.append((fitness,p,[round(float(v),4) for v in ((win+1)/2,hp,t)]))
        res.sort(reverse=True)
        print(gen,'top',[(list(p),m) for _,p,m in res[:2]],'mean',round(np.mean([m[0] for _,p,m in res]),3),'left',round(limit()),flush=True)
        Path(f'runs/refine{index}_{gen}.json').write_text(json.dumps(res))
        top=[p for _,p,_ in res[:9]]
        pool=top.copy()
        while len(pool)<36:
            a,b=r.choice(top),r.choice(top)
            c=sample(r)
            child=Variant(*(r.choices([l,m,n],weights=[.60,.2,.20])[0] for l,m,n in zip(a,b,c)))
            if child not in pool:pool.append(child)
if __name__=='__main__':evolve(int(sys.argv[1]))
