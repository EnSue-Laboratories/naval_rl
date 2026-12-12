import json, sys
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
runs = [(p.split(":")[0], p.split(":")[1]) for p in sys.argv[2:]]   # label:path
out = sys.argv[1]
def load(p):
    return [json.loads(l) for l in open(p) if l.startswith('{"iter"') and '"classes"' in l]
def sm(x, k=15):
    x = np.asarray(x, float)
    if len(x) < k: return x
    return np.convolve(x, np.ones(k) / k, mode="valid")
fig, ax = plt.subplots(2, 4, figsize=(20, 8.5))
fig.suptitle("Fleet-aware PPO: fleet (Goz BB + Little Goz + Corgi + Kibble + Kitty) vs 4 waves x 10 goz3 (friendly fire ON; 30% of episodes add 2 enemy subs; stochastic training policies)", fontsize=13)
panels = [("clear_rate", "wave clear rate (episodes ending this iter)"), ("kills", "enemy kills / episode"),
          ("friendly_fire", "friendly fire HP / episode"), ("healed", "HP healed / episode"),
          ("fleet_lost", "fleet ships lost / episode"), ("shots_per_kill", "shots per kill")]
for idx, (k, title) in enumerate(panels):
    a = ax.flat[idx]
    for lab, p in runs:
        rows = [r for r in load(p) if k in r]
        if not rows: continue
        it = [r["iter"] for r in rows]; v = [r[k] for r in rows]
        y = sm(v); a.plot(it[len(it) - len(y):], y, label=lab)
    a.set_title(title); a.grid(alpha=.3); a.set_xlabel("iter"); a.legend(fontsize=8)
a = ax.flat[6]
for lab, p in runs:
    rows = [r for r in load(p) if "bad_shell_share" in r]
    it = [r["iter"] for r in rows]; v = [r["bad_shell_share"].get("cruiser", 0.0) for r in rows]
    y = sm(v); a.plot(it[len(it) - len(y):], y, label=lab + " cruiser")
a.set_title("cruiser 76 mm shells aimed >80 px from any enemy (share; 0 = no wild shells)"); a.grid(alpha=.3); a.legend(fontsize=8); a.set_ylim(0, 1.05)
a = ax.flat[7]
lab, p = runs[0]
rows = load(p)
for c in ("battleship", "cruiser", "destroyer", "supply", "submarine"):
    rr = [r for r in rows if c in r["classes"]]
    if not rr: continue
    y = sm([r["classes"][c]["rew"] for r in rr]); it = [r["iter"] for r in rr]
    a.plot(it[len(it) - len(y):], y, label=c)
a.set_title(f"mean step reward per class ({lab})"); a.grid(alpha=.3); a.legend(fontsize=8)
plt.tight_layout(); plt.savefig(out, dpi=85); print("wrote", out)
