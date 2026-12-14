"""Fixed reproducible in-window test against moving and static policies."""
from duel.arena import *

def screen(spec, n, seed):
    env=environment()
    s=player(spec,'sub')
    tests=['0,0,0','15,.35,0','35,.35,0','55,.35,3','70,.7,0','90,.7,0','115,.7,2','130,1.05,0']
    for cfg in tests:
        b=player(cfg,'bb')
        res=[]
        for j in range(n):
            if limit()<90:return
            # Flip the lateral course for half the seeds.
            def mirror(o,k):
                z=o.copy()
                z[1]=1-z[1]
                z[[3,4,8,14,16,17,19]]*=-1
                a=b(z,k)
                a[1:3]=2-a[1:3]
                return a
            r,c=play(env,s,mirror if j%4<2 else b,seed+j//2,j%2)
            res.append([r[0],r[1],r[3],c.get('torpedo',0)])
        x=np.array(res)
        print(spec,cfg,'sub W',sum(x[:,0]==1),'of',n,'t hpBB hits',x[:,1:].mean(0).round(3),'left',round(limit()),flush=True)
if __name__=='__main__':
    torch.set_num_threads(1)
    for spec in sys.argv[3:]:screen(spec,int(sys.argv[1]),int(sys.argv[2]))
