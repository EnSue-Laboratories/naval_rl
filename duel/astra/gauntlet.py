"""Test battleship robustness to a range of unseen submarine behaviors."""
from duel.distill import *

def scenario(k0):
    if k0==0:return lambda o,k:guide(o,k,DEFAULT,-1.,34)
    if k0==1:return lambda o,k:guide(o,k,EXTRA,-1.,34)
    if k0==2:return lambda o,k:np.array([0,1,1,4,1,1,7])
    if k0==3:return lambda o,k:np.array([2,1,1,4,0,1,7])
    if k0==4:return lambda o,k:np.array([0,1,1,4,0,1,7])
    if k0==5:return lambda o,k:np.array([2,0,1,4,int(k<34),1,7])
    if k0==6:return lambda o,k:np.array([0,0,1,4,int(k<25),1,7])
    if k0==7:return lambda o,k:np.array([0,0 if k<3 else 1,1,4,1,1,7])
    if k0==8:return lambda o,k:np.array([0,2 if k<3 else 1,1,4,1,1,7])
    if k0==9:return lambda o,k:np.array([0,0,0,4,1,1,7])
    if k0==10:return lambda o,k:np.array([0,2,2,4,1,1,7])
    if k0==11:return lambda o,k:np.array([0,0 if k<2 else 1,1,4,1,1,7])
    # alternate periscope turn and reverse to spread over the approach
    if k0<18:
        period=1+(k0-12)//2
        direction=0 if k0%2 else 2
        return lambda o,k:np.array([0,0 if k%5 else 1,direction if k%(period+1)==0 else 2-direction if k%(period+1)==1 else 1,4,1,1,7])
    # oblique advance, variable launch delays
    size=[1,9,10,11,12,20,21,22,31,32,41,42][(k0-18)//4]
    d=0 if k0%2 else 2
    return lambda o,k:np.array([0 if o[5]>.0 else 2,0,d if k<size else 1,4,1,int(k>=size or k0%4<2),7])

def gauntlet(spec,n,seed):
    b=player(spec,'bb')
    env=environment()
    total=[]
    for sc in range(66):
        if limit()<100: return
        s=scenario(sc)
        res=[]
        for i in range(n):
            r,c=play(env,s,b,seed+i//2,i%2)
            res.append([r[0],r[1],r[3],c.get('torpedo',0)])
        x=np.asarray(res)
        if np.any(x[:,0]>=0) or x[:,2].mean()<.949 or x[:,1].max()>60:
            print(spec,sc,'BBloss,draw,total',sum(x[:,0]==1),sum(x[:,0]==0),n,'mean t HP hits',x[:,1:].mean(0).round(4),flush=True)
        total+=res
    x=np.asarray(total)
    print(spec,'overall',sum(x[:,0]==1),sum(x[:,0]==0),len(total),'mean t hp hits',x[:,1:].mean(0).round(4),'max time',round(x[:,1].max(),1),'left',round(limit()),flush=True)
if __name__=='__main__':
    torch.set_num_threads(1)
    for spec in sys.argv[3:]:gauntlet(spec,int(sys.argv[1]),int(sys.argv[2]))
