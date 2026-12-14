"""Follow-up experiment. Include a distance band in the teacher labels."""
from duel.react import *
from duel import react

def controller(o,k,start,offset,yaw,prefer):
    a=reactive(o,k,start,offset,yaw,prefer)
    if o[127] and o[12]:
        d=o[21]*450
        a[0]=0 if d<441 else 1 if d<467 else 2
    return a

if __name__=='__main__':
    torch.set_num_threads(2)
    columns()
    react.reactive=controller
    for ix,p in enumerate([(10,70,.7,-1),(9,64,.7,1),(11,73,.7,-1),(10,58,.7,1)],start=4):
        print('start',ix,p,flush=True)
        train_bb(ix,p)
