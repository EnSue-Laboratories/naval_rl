"""Evolution of training teachers with common random numbers on the game simulator."""
from duel.imitation import *
from typing import NamedTuple

class Profile(NamedTuple):
    wait:int
    length:int
    nextwait:int
    lead:int
    accel:int
    coast:int
    rise:int
    sign:int
    stop:int

def teach(o,k,p):
    turn=1
    if p.wait<=k<p.wait+p.length:turn=p.sign
    if p.nextwait<=k<p.nextwait+p.stop:turn=2-p.sign if p.coast else p.sign
    c,s=o[5],o[4]
    effort=c*math.cos(.1*p.lead)-s*math.sin(.1*p.lead)*(1-turn)
    throttle=(0 if effort>=0 else 2)
    if k>=p.accel:throttle=2-throttle
    return [throttle,turn,1,4,int(k<p.rise),1,7]

def score(env,p,seed):
    reset(env,seed,False)
    world=env._world
    sub,bb=world.ships[S],world.ships[B]
    deaths=0
    opp=[2,1,1,2,0,0,6]
    for k in range(125):
        act=teach([0,0,0,0,math.sin(sub.heading),math.cos(sub.heading)],k,p)
        if not sub.submerged:
            opp[4]=1
            if bb.big_left[0]>0:opp[-1]=5
        acts={S:act,B:opp}
        for j in range(5):
            res=world.step(acts)
            if sub.dead or bb.dead:
                return int(bb.dead)-int(sub.dead),1-bb.hp/bb.max_hp,world.t
    return 0,1-bb.hp/bb.max_hp,world.t

def random_profile(r):
    return Profile(r.randrange(30),r.choice([10,11,12,12,13,14,15]),r.randrange(36,44),r.randrange(-2,7),
                   r.choice([38,40,43,47,110,110]),r.randrange(2),r.choice([68,69,70,71,72,73,120,120]),r.choice([0,2]),r.randrange(5,17))
def evolve():
    torch.set_num_threads(2)
    env=environment()
    r=random.Random(997)
    pool=[random_profile(r) for _ in range(40)]
    for gen in range(22):
        seeds=[r.randrange(10**7) for i in range(10 if gen<15 else 16)]
        res=[]
        for p in pool:
            if limit()<150: return
            x=np.array([score(env,p,seed) for seed in seeds])
            win,hp,t=x.mean(0)
            fitness=(win+1)/2+1.1*hp+.003*t
            res.append((fitness,p,[round(float(v),4) for v in ((win+1)/2,hp,t)]))
        res.sort(reverse=True)
        print(gen,'top5',[(list(p),m) for _,p,m in res[:5]],'left',round(limit()),flush=True)
        Path(f'runs/search{gen}.json').write_text(json.dumps(res))
        top=[p for _,p,_ in res[:10]]
        pool=top.copy()
        while len(pool)<40:
            a,b=r.choice(top),r.choice(top)
            c=random_profile(r)
            child=Profile(*(r.choices([l,m,n],weights=[.58,.2,.22])[0] for l,m,n in zip(a,b,c)))
            if child not in pool:pool.append(child)
if __name__=='__main__': evolve()
