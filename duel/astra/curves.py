"""Game-level learning curves with fixed evaluation samples across rounds."""
from duel.react import *
from duel.compare import trial

if __name__=='__main__':
    torch.set_num_threads(1)
    env=environment()
    if sys.argv[1]=='sub':
        for ep in [0,4,8,11]:
            model=player('runs/d10_%d.pt'%ep,'sub')
            direct=trial(env,model,player('0,0,0','bb'),451819,128)
            old=trial(env,model,player('old','bb'),731408,32)
            print(ep,'direct',direct,'old',old,'left',round(limit()),flush=True)
    else:
        columns()
        for ep in [0,4,8,12]:
            model=player('runs/r6_%d.pt'%ep,'bb')
            res=[]
            for sc in range(66):
                for j in range(8):
                    if limit()<90:sys.exit()
                    r,c=play(env,scenario(sc),model,867310+j//2,j%2)
                    res.append([r[0],r[1],r[3]])
            x=np.array(res)
            print(ep,'W/D/L',*(int(sum(x[:,0]==k)) for k in [-1,0,1]),'seconds remainingHP',x[:,1:].mean(0).round(5),'left',round(limit()),flush=True)
