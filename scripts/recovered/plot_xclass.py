import json, sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
# usage: plot_xclass.py OUT.png log1 log2 ...
out, logs = sys.argv[1], sys.argv[2:]
fig, axes = plt.subplots(2, 3, figsize=(16, 9))
fig.suptitle("Mixed-opponent training (obs v7: enemy profiles + search), win rate by opponent class (10-iter mean)")
for ax, path in zip(axes.flat, logs):
    rows = [json.loads(l) for l in open(path) if l.startswith('{"iter"') and "win_by_opp" in l]
    name = path.split("train_x_")[-1].replace(".log", "")
    opps = sorted({k for r in rows for k in r["win_by_opp"]})
    def smooth(xs, k=10):
        return [sum(xs[max(0, i - k + 1):i + 1]) / len(xs[max(0, i - k + 1):i + 1]) for i in range(len(xs))]
    it = [r["iter"] for r in rows]
    for o in opps:
        ys = [r["win_by_opp"].get(o, float("nan")) for r in rows]
        ys = [y if y == y else 0.0 for y in ys]
        ax.plot(it, smooth(ys), label=o, lw=1.3)
    ax.plot(it, smooth([r["policy_win_rate_west"] for r in rows]), "k--", lw=0.8, label="west start")
    ax.plot(it, smooth([r["policy_win_rate_east"] for r in rows]), "k:", lw=0.8, label="east start")
    ax.set_title(f"{name} vs ...")
    ax.set_ylim(-0.02, 1.02); ax.grid(alpha=.3); ax.set_xlabel("iter")
    ax.legend(fontsize=7, ncol=2)
plt.tight_layout(); plt.savefig(out, dpi=85)
print("wrote", out)
