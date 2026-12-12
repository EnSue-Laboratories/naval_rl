import json, sys, statistics as st
d = sys.argv[1]
def rows(f):
    out = []
    for l in open(f):
        l = l.strip()
        if l.startswith("{"):
            out.append(json.loads(l))
    return out
for name in ("once40", "w4x10", "w10x10"):
    r = rows(f"{d}/{name}.txt")
    if not r: continue
    win = sum(x["winner"] == "team_0" for x in r)
    print(f"{name}: n={len(r)} win {win}/{len(r)} kills {st.mean(x['kills'] for x in r):.1f} "
          f"time {st.mean(x['time_s'] for x in r):.0f}s hp_lost {st.mean(x['fleet_hp_lost'] for x in r):.0f} "
          f"msl {st.mean(x['shots'].get('missile',0) for x in r):.1f} kbw {dict((k, sum(x['kills_by_weapon'].get(k,0) for x in r)) for k in ('main','secondary','missile','torpedo'))}")
r = rows(f"{d}/pir100.txt")
for l in open(f"{d}/pir100.txt"):
    if l.startswith("SUMMARY"): print("pir100", l[8:].strip()[:1500])
print("pir100 time", [x["time_s"] for x in r], "kills", [x["kills"] for x in r])
print("hp_end", [x.get("hp_end") for x in r]); print("cargo_left", [x.get("cargo_left") for x in r])
print("healed", [x["healed"] for x in r], "boardings", [x["boardings"] for x in r], "surv", [x["survived"] for x in r])
