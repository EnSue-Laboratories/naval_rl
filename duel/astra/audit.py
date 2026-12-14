"""Local compliance and consistency checks before the deadline."""
from pathlib import Path
import hashlib, json, time
import numpy as np
import torch
from scripts.duel_match import load_side
from duel.imitation import features, infer, network, ACTION_SHAPE, limit
from duel.react import columns

def main():
    torch.set_num_threads(1)
    columns()
    assert limit()>0
    clock=json.load(open('DUEL_CLOCK.json'))
    for role,cls in [('sub','submarine'),('bb','battleship')]:
        rng=np.random.default_rng(459)
        weights=Path('models/astra_'+role)/'policy.pt'
        assert clock['start']<=weights.stat().st_mtime<=clock['deadline']
        assert weights.stat().st_size<20000000
        net=network(role)
        net.load_state_dict(torch.load(weights,weights_only=True,map_location='cpu'))
        net.eval()
        wrapper=load_side('duelists/astra_'+role+'.py',cls,rng)
        costs=[]
        for i in range(600):
            o=rng.standard_normal(245,dtype=np.float32)
            t=time.perf_counter()
            a=wrapper.act(o)
            costs.append((time.perf_counter()-t)*1000)
            assert a.shape==(7,) and a.dtype==np.int64
            assert np.all(a>=0) and np.all(a<np.array(ACTION_SHAPE))
            np.testing.assert_array_equal(a,infer(net,features(o,i,role)))
        print(cls,weights.stat().st_size,hashlib.sha256(weights.read_bytes()).hexdigest()[:16],
              'mean/p99 ms',np.mean(costs),np.percentile(costs,99))
if __name__=='__main__':main()
