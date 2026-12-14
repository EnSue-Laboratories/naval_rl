"""Teacher comparison on stochastic and deterministic opponents."""
from duel.refine import Variant,teacher
from duel.arena import *
DEFAULT=Variant(24,15,39,3,43,1,69,0,12,1,1,0,0)
PLAIN=Variant(24,14,39,2,40,1,69,0,12,0,0,0,0)
def mentor(o,k,p=DEFAULT,angle=-1.,sweep=0):
    a=teacher(o,k,p)
    # Finish the close game after taking damage, stay down if unharmed.
    if o[6]>.80:a[4]=1
    if k>=45 and (o[6]>.8 or k>=85):
        yaw=math.atan2(o[4],o[5])
        a[0]=0
        a[1]=turn(wrap(angle-yaw),.25)
        if o[1]>.93 or k>245:
            a[1]=0
            a[0]=1
    if k>=45 and o[6]>.8:
        if sweep==1 and k<55:a[2]=0
        if sweep==2 and k<55:a[2]=2
        if sweep==3 and k<66:a[2]=0
        if sweep==4 and k<51:a[2]=2
        if sweep==5 and k<58:a[2]=2
    return np.asarray(a)
def tests(n):
    torch.set_num_threads(1)
    env=environment()
    old=player('old','bb')
    for p in [DEFAULT,PLAIN]:
        for angle,sweep in [(-1.,0),(-1.,1),(-1.,2),(-1.,3),(-1.,5),(-.5,0),(-1.5,0),(-1.5,1)]:
            rows=[]
            for i in range(n):
                if limit()<200:return
                s=lambda o,k:mentor(o,k,p,angle,sweep)
                r,c=play(env,s,old,46200+i//2,i%2)
                b=env._world.ships[B]
                rows.append([*r,c.get('torpedo',0),b.x if not i%2 else 1000-b.x,b.y])
            a=np.array(rows)
            print(p is DEFAULT,angle,sweep,'W/D/L',*(sum(a[:,0]==i) for i in (1,0,-1)),'t hp hits bbXY',a[:,1:].mean(0).round(3),'left',round(limit()),flush=True)
if __name__=='__main__':tests(int(sys.argv[1]))
