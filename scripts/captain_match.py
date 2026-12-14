#!/usr/bin/env python
"""Fleet captain vs fleet captain (see CAPTAIN_SPEC.md).

    python scripts/captain_match.py --a captains.baseline --b captains/mine.py \\
        --seeds 4 --swap [--seed-base 90000] [--record] [--json out.json]

Each seed is one match; with ``--swap`` every seed is played twice, the
second time with the spawn sides (and processing order) swapped.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from naval.captain import load_captain_module, make_env, run_match  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--a", required=True, help="captain module (dotted name or .py path)")
    ap.add_argument("--b", required=True)
    ap.add_argument("--label-a", default=None)
    ap.add_argument("--label-b", default=None)
    ap.add_argument("--seeds", type=int, default=4)
    ap.add_argument("--seed-base", type=int, default=90000)
    ap.add_argument("--swap", action="store_true", help="play each seed from both sides")
    ap.add_argument("--timeout", type=float, default=None, help="override 600 s match clock")
    ap.add_argument("--record", action="store_true", help="save JSON replays")
    ap.add_argument("--replays-dir", default="replays/captains")
    ap.add_argument("--json", default=None, help="write all match rows here")
    args = ap.parse_args()

    def short(spec):
        return Path(spec).stem if spec.endswith(".py") else spec.split(".")[-1]

    la = args.label_a or short(args.a)
    lb = args.label_b or short(args.b)
    if la == lb:
        la, lb = la + "_A", lb + "_B"
    mod_a, mod_b = load_captain_module(args.a), load_captain_module(args.b)
    env = make_env(args.record, args.replays_dir)
    rows = []
    for i in range(args.seeds):
        for swap in ((False, True) if args.swap else (False,)):
            r = run_match(mod_a, mod_b, args.seed_base + i, swap=swap, env=env,
                          labels=(la, lb), timeout_s=args.timeout)
            rows.append(r)
            sa, sb = r["sides"][la], r["sides"][lb]
            print(f"seed {r['seed']} {'swap' if swap else 'norm'}: "
                  f"winner={r['winner'] or 'draw'} ({r['reason']}, {r['time_s']:.0f}s sim, "
                  f"{r['wall_s']:.0f}s wall) | "
                  + " | ".join(f"{lab}[{s['spawn']}] lost {s['lost']} score {s['score']:.2f} "
                               f"dmg {s['damage_dealt']:.0f} FF {s['friendly_fire']:.0f} "
                               f"{s['ms_per_step']:.2f}ms/step forfeits {s['forfeits']}"
                               for lab, s in ((la, sa), (lb, sb))), flush=True)
            for lab, s in ((la, sa), (lb, sb)):
                for inc in s["incidents"][:3]:
                    print(f"   [{lab}] step {inc['step']} {inc['kind']}: "
                          f"{inc['detail'][-200:]}", flush=True)
            if r["replay"]:
                print("   replay:", r["replay"])
    print("\nsummary:")
    for lab in (la, lb):
        w = sum(r["winner"] == lab for r in rows)
        d = sum(r["winner"] is None for r in rows)
        lost = sum(r["sides"][lab]["lost"] for r in rows)
        ff = sum(r["sides"][lab]["friendly_fire"] for r in rows)
        by_side = {sp: (sum(r["winner"] == lab for r in rows if r["sides"][lab]["spawn"] == sp),
                        sum(1 for r in rows if r["sides"][lab]["spawn"] == sp))
                   for sp in ("west", "east")}
        print(f"  {lab}: W {w} / D {d} / L {len(rows) - w - d}   "
              f"(west {by_side['west'][0]}/{by_side['west'][1]}, "
              f"east {by_side['east'][0]}/{by_side['east'][1]})   "
              f"ships lost {lost}  FF {ff:.0f}")
    if args.json:
        Path(args.json).write_text(json.dumps(rows, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
