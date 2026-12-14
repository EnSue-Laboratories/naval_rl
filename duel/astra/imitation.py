"""Astra. Train categorical policies by online imitation in the duel simulator."""
import math, json, time, random, sys, os, dataclasses
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from naval.env import ACTION_SHAPE, NavalParallelEnv
from naval.config import MatchConfig
from naval.scripted import scripted_env
from train.train_ppo import ActorCritic, load_compatible

S,B = 'ship_0','ship_1'
CLS={S:'submarine',B:'battleship'}
# Raw observation columns. The last input is the decision counter / 60.
COLS={'sub':[0,1,2,3,4,5,6,8,9,12,13,14,19,20,21,88,89,90,125],
      'bb':[0,1,2,3,4,5,7,12,13,14,19,20,21,108,127,232]}
def network(role):
    return nn.Sequential(nn.Linear(len(COLS[role])+1,64), nn.Tanh(),
                         nn.Linear(64,64),nn.Tanh(),nn.Linear(64,sum(ACTION_SHAPE)))

def features(obs,k,role):
    return np.asarray([obs[i] for i in COLS[role]]+[k/60.],np.float32)

def infer(net,x):
    with torch.inference_mode():
        y=net(torch.from_numpy(x)).numpy()
    return np.array([y[i:j].argmax() for i,j in slices],np.int64)
slices=list(zip(np.cumsum((0,)+ACTION_SHAPE),np.cumsum(ACTION_SHAPE)))

def turn(delta,threshold):
    return 0 if delta>threshold else (2 if delta < -threshold else 1)
def wrap(a):
    return (a+math.pi)%(2*math.pi)-math.pi

# Teachers for rollouts and supervision only.
def battleship(o,k,p):
    # move laterally, then straighten and pursue
    offset,ang,start=p
    yaw=math.atan2(o[4],o[5])
    goal=0
    if k>=start:
        if o[1]*1000+20*o[3] < 500+offset and k<55:
            goal=ang
        if k>=60:
            goal=math.atan2(o[14],o[13]) if o[12] else math.atan2(0.5-o[1],.8-o[0])
    elif k<start:
        goal=0.
    helm=turn(wrap(goal-yaw),.175)
    error=math.atan2(o[19],o[20])
    gun=turn(error,.10)
    fire=int(o[12] and not o[127] and abs(error)<.15)
    return np.array([2,helm,gun,2,fire,0,6 if o[232] else 5],np.int64)

def submarine(o,k,p):
    delay,spin,style=p
    helm=1
    if style=='spin':
        helm=spin
    elif style=='retreat':
        if delay<=k<delay+11 or (k>=40 and o[88]>.01): helm=spin
    elif style=='row':
        if o[88]>.01: helm=spin
        elif abs(o[4])>.18: helm=spin
    elif style=='zig':
        helm=spin if (k//12)%2==0 else 2-spin
    throttle=0 if o[5]>=0 else 2
    launch=int(k>=delay) if style=='spin' else 1
    return np.array([throttle,helm,1,4,1,launch,7],np.int64)

def environment():
    return NavalParallelEnv(dataclasses.replace(MatchConfig(),shaping=False, action_repeat=5,
                              timeout_s=300.,timeout_hp_win=False),record_replays=False)
def reset(env,seed,swap):
    return env.reset(seed=int(seed),options={'classes':CLS,'swap_sides':bool(swap),'gap':600.})[0]

class Checkpoint:
    def __init__(self,name):
        self.net=ActorCritic()
        load_compatible(self.net,torch.load('start_ckpts/'+name+'.pt',map_location='cpu',weights_only=True)['policy'],verbose=False)
        self.net.eval()
    @torch.inference_mode()
    def __call__(self,o,k):
        return self.net.sample(torch.from_numpy(o[None]))[0][0].numpy()

def game_result(env):
    a,b=(env._world.ships[i] for i in (S,B))
    ah,bh=a.hp/a.max_hp,b.hp/b.max_hp
    res=0 if a.dead and b.dead else -1 if a.dead else 1 if b.dead else 0 if abs(ah-bh)<.01 else np.sign(ah-bh)
    return res,round(env._world.t,1),ah,bh

def fit(net,opt,x,y,n):
    xx=torch.from_numpy(np.asarray(x))
    yy=torch.from_numpy(np.asarray(y))
    for _ in range(n):
        ind=torch.randint(len(x),(256,))
        logits=net(xx[ind])
        target=yy[ind]
        loss=sum(F.cross_entropy(z,t) for z,t in zip(logits.split(ACTION_SHAPE,1),target.T))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    with torch.no_grad():
        labels=torch.stack([z.argmax(-1) for z in net(xx).split(ACTION_SHAPE,1)],1)
        acc=(labels==yy).all(-1).float().mean().item()
    return round(loss.item(),5),round(acc,4)

def limit():
    return json.load(open('DUEL_CLOCK.json'))['deadline']-time.time()

BB_POOL=[(0,.7,0),(112,.7,0),(135,1.05,0),(90,.7,7),(55,.35,0),(0,0,0)]
SUB_POOL=[(0,0,'spin'),(0,2,'retreat'),(4,0,'row'),(0,2,'zig'),(0,1,'none')]
def population(role):
    torch.set_num_threads(2)
    seed=879 if role=='sub' else 631
    torch.manual_seed(seed)
    rng=random.Random(seed)
    env=environment()
    me,opp=(S,B) if role=='sub' else (B,S)
    teacher=submarine if role=='sub' else battleship
    old=Checkpoint('battleship_iter_0070' if role=='sub' else 'submarine_iter_0040')
    params=([(0,0,'spin'),(0,2,'retreat'),(4,0,'retreat'),(0,0,'row'),(0,2,'zig'),(0,2,'spin'),
             (8,2,'retreat'),(0,0,'retreat')] if role=='sub' else
             [(115,.7,0),(130,1.05,0),(100,.7,5),(95,.7,0),(140,1.05,3),(120,.7,3)])
    for ix,p in enumerate(params):
        net=network(role)
        opt=torch.optim.AdamW(net.parameters(),lr=.004)
        x,y=[],[]
        for epoch in range(7):
            if limit()<120: return
            games=[]
            for j in range(12):
                obs=reset(env,rng.randrange(10**7),j%2)
                memo={}
                if role=='sub': q=rng.choice(BB_POOL)
                else: q=rng.choice(SUB_POOL)
                for k in range(180):
                    f=features(obs[me],k,role)
                    label=teacher(obs[me],k,p)
                    x.append(f); y.append(label)
                    pred=infer(net,f)
                    if epoch==0 or (epoch<3 and j>=9): pred=label
                    if j==11 and epoch<4 and rng.random()<.10:
                        pred=pred.copy()
                        pred[1]=rng.randrange(3)
                    if j in (0,1) or (role=='sub' and j in (2,3)):
                        act=old(obs[opp],k)
                    elif role=='bb' and j in (2,3):
                        act=scripted_env(env,S,memo)
                    elif role=='sub':
                        act=battleship(obs[B],k,q) if j>=7 else battleship(obs[B],k,(0,0,0))
                    elif j<9:
                        act=submarine(obs[S],k,q)
                    else:
                        act=np.array([rng.choice([0,2]),rng.randrange(3),rng.randrange(3),4,int(k<j*4-36),1,7])
                    obs=env.step({me:pred,opp:act})[0]
                    if not env.agents: break
                games.append(game_result(env))
            loss,acc=fit(net,opt,x,y,240 if epoch==0 else 150)
            if limit()<40:return
            name=f'runs/{role}{ix}_{epoch}.pt'
            torch.save(net.state_dict(),name)
            print(name,p,len(x),'CE',loss,'acc',acc,'prior rollout',np.mean(games,axis=0).round(4),
                  'left',round(limit()),flush=True)
if __name__=='__main__':
    population(sys.argv[1])
