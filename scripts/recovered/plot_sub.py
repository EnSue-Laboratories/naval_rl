import json, sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
rows=[]
for line in open(sys.argv[1]):
    line=line.strip()
    if line.startswith('{"iter"'):
        try: r=json.loads(line)
        except Exception: continue
        if "policy_win_rate" in r: rows.append(r)
it=[r["iter"] for r in rows]
def g(k): return [r.get(k) for r in rows]
ev=[r for r in rows if "vs_random_win_rate" in r]
fig,ax=plt.subplots(2,3,figsize=(15,8)); fig.suptitle(sys.argv[3], fontsize=14)
a=ax[0,0]; a.plot(it,g("policy_win_rate"),label="policy (training opponents)"); a.plot(it,g("opp_win_rate"),label="opponent"); a.plot([r["iter"] for r in ev],[r["vs_random_win_rate"] for r in ev],"o-",label="eval vs random"); a.set_title("win rate"); a.legend(fontsize=8); a.set_ylim(0,1.05)
a=ax[0,1]; a.plot(it,g("mean_ep_reward_policy"),label="policy"); a.plot(it,g("mean_ep_reward_opp"),label="opponent"); a.set_title("mean episode reward"); a.legend(fontsize=8)
a=ax[0,2]
if any(r.get("policy_win_rate_west") is not None for r in rows):
    import numpy as _np
    def sm(v, k=5):
        v=_np.array([x if x is not None else _np.nan for x in v],float); out=[]
        for i in range(len(v)): w=v[max(0,i-k+1):i+1]; out.append(_np.nanmean(w))
        return out
    a.plot(it,sm(g("policy_win_rate_west")),label="policy starts west (left)")
    a.plot(it,sm(g("policy_win_rate_east")),label="policy starts east (right)")
    a.set_title("win rate by starting side (5-iter mean)"); a.set_ylim(0,1.05); a.legend(fontsize=8)
else:
    a.plot(it,g("mean_ep_len")); a.set_title("mean episode length (env steps)")
a=ax[1,0]; a.plot(it,g("shots_per_ep_policy"),label="shells fired"); a.plot(it,g("hits_per_ep_policy"),label="shell hits"); a.set_title("gun shells per episode (all hits incl. missiles/torpedoes)"); a.legend(fontsize=8)
a=ax[1,1]; a.plot(it,g("missiles_per_ep_policy"),label="missiles"); a.plot(it,g("missile_hits_per_ep_policy"),label="missile hits"); a.plot(it,g("torps_per_ep_policy"),label="torpedoes"); a.set_title("missiles / torpedoes per episode"); a.legend(fontsize=8)
a=ax[1,2]; a.plot(it,g("kl"),label="KL"); a2=a.twinx(); a2.plot(it,g("val_loss"),color="tab:red",label="value loss"); a.set_title("KL (blue) / value loss (red)")
for a in ax.flat: a.set_xlabel("iter"); a.grid(alpha=.3)
plt.tight_layout(); plt.savefig(sys.argv[2],dpi=90)
print(len(rows),"rows")
