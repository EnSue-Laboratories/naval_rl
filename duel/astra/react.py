"""Train battleship students using randomized submarine rollouts and label aggregation."""
from duel.gauntlet import *
from collections import deque

def columns():
    COLS['bb']=[0,1,2,3,4,5,7,12,13,14,19,20,21,108,127,232]+list(range(91,103))

def reactive(o,k,start,offset,yaw,prefer):
    a=battleship(o,k,(0,0,0))
    angle=math.atan2(o[4],o[5])
    goal=0.
    y=o[1]*1000-500
    if k>=55:
        goal=math.atan2(o[14],o[13]) if o[12] else math.atan2(.5-o[1],.8-o[0])
    elif k>=start:
        if abs(y)>5:
            side=math.copysign(1,y)
        elif abs(angle)>.1:
            side=math.copysign(1,angle)
        else:
            candidates=[(o[i+3]+o[3]) for i in [91,95,99] if o[i]>.1]
            v=sum(candidates)
            side=-math.copysign(1,v) if abs(v)>.05 else prefer
        if side*(y+20*o[3])<offset and k<38:
            goal=side*yaw
    a[1]=turn(wrap(goal-angle),.175)
    return a

def stress(rng):
    d=rng.choice([0,2])
    turns=rng.choice([0,0,1,1,9,10,11,12,20,21,22,31])
    mode=rng.randrange(4)
    cycle=rng.randrange(2,7)
    delay=rng.randrange(15)
    end=rng.choice([0,20,30,50,100,100])
    def policy(o,k):
        a=np.array([0 if o[5]>=0 else 2,0,d if k<turns else 1,4,int(k<end),int(k>=delay),7])
        if mode==0:a[2]=d if k%cycle==0 else 2-d if k%cycle==1 else 1
        if mode==1:a[2]=rng.randrange(3)
        return a
    return policy

def train_bb(ix,param):
    seed=1946+ix
    torch.manual_seed(seed)
    rng=random.Random(seed)
    env=environment()
    net=network('bb')
    opt=torch.optim.AdamW(net.parameters(),lr=.004)
    x,y=[],[]
    for epoch in range(13):
        if limit()<130:return
        res=[]
        for j in range(46):
            obs=reset(env,rng.randrange(10**7),j%2)
            sc=rng.randrange(66)
            opp=scenario(sc) if j<26 else stress(rng)
            for k in range(150):
                f=features(obs[B],k,'bb')
                label=reactive(obs[B],k,*param)
                copies=4 if abs(k-param[0])<2 else 1
                for _ in range(copies):
                    x.append(f); y.append(label)
                action=label if epoch==0 or j==1 else infer(net,f)
                if j%10==0 and rng.random()<.04:
                    action=action.copy();action[1]=rng.randrange(3)
                obs=env.step({B:action,S:opp(obs[S],k)})[0]
                if not env.agents: break
            res.append(game_result(env))
        if epoch==7:
            for g in opt.param_groups:g['lr']=.0015
        loss,acc=fit(net,opt,x,y,600 if epoch==0 else 300)
        if limit()<50:return
        name=f'runs/r{ix}_{epoch}.pt'
        torch.save(net.state_dict(),name)
        print(name,'N',len(x),'loss',loss,'acc',acc,'prior W',sum(r[0]<0 for r in res),'avg',np.mean(res,0).round(4),'left',round(limit()),flush=True)
if __name__=='__main__':
    columns()
    torch.set_num_threads(2)
    for ix,p in enumerate([(10,70,.7,-1),(13,83,1.05,1),(8,63,.7,1),(11,91,1.05,-1)]):
        print('start',ix,p)
        train_bb(ix,p)
