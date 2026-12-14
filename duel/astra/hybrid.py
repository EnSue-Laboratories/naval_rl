"""Combined teacher and multi-opponent validation for the submarine."""
from duel.distill import *
from duel import distill
import functools
V1=EXTRA._replace(lead=4,accel=40,coast=1,open1=1,open2=1,rot=0)
V2=EXTRA._replace(lead=4,accel=40,coast=1,open1=1,open2=1,rot=2)
V3=EXTRA._replace(lead=4,accel=40,coast=1,open1=1,open2=1,rot=2,rise=70)
PROFILES=[V1,V2,EXTRA,SHORT,DEFAULT,V3]

def hybrid(o,k,p,angle=-1.,late=34,sweep=0,start=41):
    a=teacher(o,k,p)
    if o[6]>.8 or k>=94:
        a[4]=1
        if k>=start:
            # escape on a diagonal, turning the shortest way
            yaw=math.atan2(o[4],o[5])
            dh=wrap(angle-yaw)
            if abs(dh)>math.pi/2:
                a[0]=2
                a[1]=turn(wrap(dh+math.pi),.25)
            else:
                a[0]=0
                a[1]=turn(dh,.25)
            if sweep and k<start+4:
                d=(k-start)%4
                a[2]=0 if d in (0,3) else 2
                if sweep<0:a[2]=2-a[2]
    if late and k>=225:
        a[0]=1
        a[1]=0
        a[2]=2 if k<225+late else 1
    return np.array(a)

def quicktest(n):
    env=environment()
    old=player('old','bb')
    straight=player('0,0,0','bb')
    for ix in [0,1,2,3,4,5]:
        p=PROFILES[ix]
        for sw,start in [(0,42),(1,41),(-1,41)]:
            for spec,b,N in [('direct',straight,n*3),('old',old,n)]:
                rows=[]
                for j in range(N):
                    if limit()<200:return
                    s=lambda o,k:hybrid(o,k,p,sweep=sw,start=start)
                    r,c=play(env,s,b,501557+j//2,j%2)
                    rows.append([*r,c.get('torpedo',0)])
                a=np.array(rows)
                print(ix,sw,start,spec,'W/D/L',*(sum(a[:,0]==i) for i in (1,0,-1)),
                      't hp hits',a[:,1:].mean(0).round(3),'left',round(limit()),flush=True)

def distill_more(idx,sw,start,late,angle=-1.):
    distill.guide=functools.partial(hybrid,sweep=sw,start=start)
    distill.train(idx,PROFILES[idx%10],angle=angle,late=late,epochs=14)
if __name__=='__main__':
    torch.set_num_threads(2)
    if len(sys.argv)==2:quicktest(int(sys.argv[1]))
    else:
        for arg in sys.argv[1:]:
            distill_more(*map(int,arg.split(',')))
