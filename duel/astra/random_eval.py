"""Evaluate selected battleships on freshly randomized opponents."""
from duel.react import *
def test(spec,n,seed):
    b=player(spec,'bb')
    env=environment()
    data=[]
    for i in range(n):
        if limit()<100:return
        s=stress(random.Random(seed+i))
        r,c=play(env,s,b,seed+i,i%2)
        data.append([*r,c.get('torpedo',0)])
    data=np.asarray(data)
    print(spec,'sub/draw/bb',*(sum(data[:,0]==k) for k in (1,0,-1)),
          't hp hits',np.mean(data,0).round(5),'max t',data[:,1].max(),'left',round(limit()),flush=True)
if __name__=='__main__':
    torch.set_num_threads(1)
    columns()
    for spec in sys.argv[1:]:test(spec,1000,773200)
