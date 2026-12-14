"""Local evaluation against reference opponents and stress tests."""
from duel.imitation import *
import argparse

def player(spec,role):
    if spec.startswith('runs/'):
        net=network(role)
        net.load_state_dict(torch.load(spec,map_location='cpu',weights_only=True))
        net.eval()
        return lambda o,k:infer(net,features(o,k,role))
    if spec=='old':
        return Checkpoint('battleship_iter_0070' if role=='bb' else 'submarine_iter_0040')
    if spec=='scripted':
        return None
    if role=='bb':
        p=tuple(map(float,spec.split(',')))
        return lambda o,k:battleship(o,k,p)
    d,t,style=spec.split(',')
    return lambda o,k:submarine(o,k,(int(d),int(t),style))

def play(env,s,b,seed,swap,trace=False):
    memo={}
    obs=reset(env,seed,swap)
    torch.manual_seed(2*seed+int(swap))
    count={}
    def collect(events):
        for event in events:
            typ=event['type']
            if typ=='hit':typ=event.get('weapon','gun')
            if typ in ('torpedo_launch','torpedo','asw_rocket','detonation','nuke_launch','missile','gun','decoy','att_kill'):
                count[typ]=count.get(typ,0)+1
                if trace and typ in ('torpedo','detonation','asw_rocket','decoy'):
                    print(round(env._world.t,1),typ,event)
    env._record_tick=collect
    for k in range(600):
        acts={S:s(obs[S],k) if s else scripted_env(env,S,memo),B:b(obs[B],k)}
        if trace and (k<15 or k%4==0):
            print(k,*(str(acts[a])+' '+str(np.round(obs[a][:2]*1000,1))+' '+str(round(float(obs[a][6]),3)) for a in (S,B)))
        obs=env.step(acts)[0]
        if not env.agents:break
    return game_result(env),count

def match(env,sub,bb,n,seed,trace):
    s,b=player(sub,'sub'),player(bb,'bb')
    rows=[]; stats=[]
    for i in range(n):
        if limit()<30:sys.exit()
        r,c=play(env,s,b,seed+i//2,i%2,trace)
        rows.append(r)
        stats.append([c.get(t,0) for t in ['torpedo_launch','torpedo','asw_rocket','detonation']])
    a=np.array(rows)
    print(sub,bb,'S/D/B',*(int(sum(a[:,0]==i)) for i in (1,0,-1)),'mean t hp',a[:,1:].mean(0).round(3),
          'launch hit asw det',np.mean(stats,axis=0).round(3),'left',round(limit()),flush=True)
if __name__=='__main__':
    torch.set_num_threads(1)
    ap=argparse.ArgumentParser()
    ap.add_argument('--sub',nargs='+',required=True)
    ap.add_argument('--bb',nargs='+',required=True)
    ap.add_argument('--n',type=int,default=16)
    ap.add_argument('--seed',type=int,default=23000)
    ap.add_argument('--trace',action='store_true')
    args=ap.parse_args()
    env=environment()
    for s in args.sub:
        for b in args.bb:
            match(env,s,b,args.n,args.seed,args.trace)
