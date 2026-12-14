"""Probe the tradeoff between coverage and head-on performance in the game."""
from duel.hybrid import *
from duel import distill

def varied(o,k,p,angle=-1.,late=34,start=40,direction=0,length=4):
    a=hybrid(o,k,p,angle,late,start=42)
    if o[6]>.8 and start<=k<start+length:
        a[2]=direction if (k-start)%4 in (0,3) else 2-direction
    return a
def compare():
    env=environment()
    for ix in [0,4,5]:
        for start,sz in [(50,0),(40,4),(41,4),(39,4)]:
            scores=[]
            for off in [0,15,40,60,80,100,120,140]:
                b=player(str(off)+',.7,0','bb')
                rows=[]
                for j in range(64 if off==0 else 16 if off==15 else 6):
                    if limit()<200:return
                    s=lambda o,k:varied(o,k,PROFILES[ix],start=start,direction=(j%2)*2,length=sz)
                    r,c=play(env,s,b,392301+j,False)
                    rows.append([r[0],r[3],c.get('torpedo',0)])
                x=np.array(rows)
                scores.append([int((x[:,0]>0).sum()),round(float(x[:,2].mean()),2)])
            print(ix,start,sz,scores,'left',round(limit()),flush=True)
if __name__=='__main__':
    torch.set_num_threads(2)
    if len(sys.argv)==1:compare()
    else:
        for ix,start,direction in zip([40,50,60,70],[40,40,41,41],[0,2,0,2]):
            distill.guide=functools.partial(varied,start=start,direction=direction)
            distill.train(ix,PROFILES[0],epochs=14)
