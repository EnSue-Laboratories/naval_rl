import json, sys
keys = ["clear_rate", "kills", "s_per_kill", "shots_per_kill", "fleet_hp_lost", "friendly_fire", "healed", "fleet_lost", "boardings"]
for f in sys.argv[1:]:
    d = json.load(open(f)) if f.endswith(".json") else None
    s = d["summary"]
    rows = d["rows"]
    subk = [r["kills_by_class"].get("submarine", 0) for r in rows]
    subs = sum(r["survived"].get("submarine", False) for r in rows) / len(rows)
    print(f.split("/")[-1], {k: s.get(k) for k in keys}, "sub_kills", round(sum(subk)/len(subk), 2), "sub_surv", subs,
          "kbw", s.get("kills_by_weapon"), "ff_by", s.get("ff_by_class"), "esc", s.get("escort"), "out", s.get("outcomes"))
