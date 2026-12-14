"""Distill simulator-optimized teachers, using rollout aggregation for recovery."""
from duel.mentor import *
from collections import deque
import copy

EXTRA=Variant(28,15,42,1,38,0,69,0,12,1,1,0,2)
SHORT=Variant(24,14,39,3,38,1,69,0,12,1,1,0,2)
def guide(o,k,p,angle,late):
    a=mentor(o,k,p,angle,0)
    if late and k>=225:
        a[0]=1
        a[1]=0
        a[2]=2 if k<225+late else 1
    return a

def train(ix,p,angle=-1.,late=34,epochs=12):
    seed=13613+ix
    torch.manual_seed(seed)
    rng=random.Random(seed)
    net=network('sub')
    opt=torch.optim.AdamW(net.parameters(),lr=.005)
    env=environment()
    straight=player('0,0,0','bb')
    opponent=player('old','bb')
    X,Y,focus=[],[],[]
    def add(f,label,k):
        if k<85 or k%3==0 or 215<=k<270:
            X.append(f);Y.append(label)
            if k<6 or abs(k-p.wait)<2 or 36<=k<=47 or 65<=k<=72 or abs(k-225)<2 or abs(k-225-late)<2:
                focus.append(len(X)-1)
    # Cross-entropy optimization on a mixture of teacher and student rollouts
    for epoch in range(epochs):
        if limit()<120: return
        scores=[]
        for j in range(16):
            obs=reset(env,rng.randrange(10**7),j%2)
            if j==15:
                opp=opponent
            elif j in (12,13,14):
                opp=player(rng.choice(['115,.7,0','70,.7,2','135,1.05,0','45,.35,2']),'bb')
            elif j>=10:
                opp=lambda o,k:np.array([1,1,1,1,0,0,6])
            else:
                opp=straight
            for k in range(600):
                f=features(obs[S],k,'sub')
                label=guide(obs[S],k,p,angle,late)
                add(f,label,k)
                a=label if epoch==0 or (j==11 or j==9) else infer(net,f)
                if j==14 and rng.random()<.07:
                    a=a.copy();a[1]=rng.randrange(3)
                obs=env.step({S:a,B:opp(obs[B],k)})[0]
                if not env.agents: break
            scores.append(game_result(env))
        x=torch.from_numpy(np.asarray(X))
        y=torch.from_numpy(np.asarray(Y))
        idx=torch.tensor(focus)
        for g in opt.param_groups:g['lr']=.005 if epoch<5 else .002 if epoch<9 else .0008
        for step in range(850 if epoch==0 else 340):
            ind=torch.cat([idx[torch.randint(len(idx),(128,))],torch.randint(len(X),(128,))])
            logits=net(x[ind])
            loss=sum(F.cross_entropy(z,t) for z,t in zip(logits.split(ACTION_SHAPE,1),y[ind].T))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        with torch.no_grad():
            yp=torch.stack([z.argmax(-1) for z in net(x).split(ACTION_SHAPE,1)],1)
            acc=(yp==y).all(-1).float().mean().item()
        if limit()<50:return
        name=f'runs/d{ix}_{epoch}.pt'
        torch.save(net.state_dict(),name)
        print(name,'N',len(X),'CE',round(loss.item(),5),'acc',round(acc,4),
              'prior straight W',sum(s[0]>0 for s in scores[:9]),'/9 avg',np.round(np.mean(scores[:9],0),3),
              'old',np.round(scores[-1],3),'left',round(limit()),flush=True)
if __name__=='__main__':
    torch.set_num_threads(2)
    for i,p in enumerate([DEFAULT,EXTRA,PLAIN,SHORT]):
        print('training',i,p,flush=True)
        train(i,p)
