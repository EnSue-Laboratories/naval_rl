#!/usr/bin/env python3
"""One entry point with sensible defaults, so you never type long commands.

    python naval.py train fleet2                 # train a general model (~15 min, 16 envs)
    python naval.py train goz --ship goz --from fleet1_best   # ship specialist
    python naval.py train kibble --class supply  # a supply-ship (狗粮袋子号) model
    python naval.py train cruiser3 --class cruiser   # 小狗子号: 76 mm, torpedoes, missiles
                                                     # (vs patrol boats unless --opp-class)
    python naval.py eval goz                   # 64 matches vs random, full map
    python naval.py duel goz fleet1_best       # model vs model, replays saved
    python naval.py watch goz                  # play one match and open the viewer
    python naval.py video goz                  # play one match, export an mp4
    python naval.py list                         # models you have

A MODEL is a name or a path: ``goz`` -> train/checkpoints/goz/final.pt,
or models/goz.pt, or any .pt path. Drop downloaded models into models/.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PY = sys.executable
CURRICULUM = "380,330,280,230,180,140,100"
# ships without radar see only 200 px: start inside visual range (gap 160)
CURRICULUM_NO_RADAR = "420,380,330,280,230,180,140,100"


def model_path(name: str) -> str:
    """Resolve a model name to a checkpoint file."""
    for p in (Path(name), ROOT / name,
              ROOT / "models" / name, ROOT / "models" / f"{name}.pt",
              ROOT / "train" / "checkpoints" / name / "final.pt"):
        if p.is_file():
            return str(p)
    sys.exit(f"model '{name}' not found (looked in models/ and train/checkpoints/{name}/). "
             f"Run: python naval.py list")


def run(cmd):
    print("$", " ".join(str(c) for c in cmd), flush=True)
    return subprocess.call([str(c) for c in cmd], cwd=ROOT)


def opponent(vs: str):
    return "random" if vs == "random" else model_path(vs)


def class_args(a) -> list:
    """--class / --opp-class overrides for eval_policy.py (default: from the checkpoints)."""
    out = []
    if getattr(a, "ship_class", None):
        out += ["--ship-class", a.ship_class]
    if getattr(a, "opp_class", None):
        out += ["--opp-class", a.opp_class]
    return out


def play_one(model, vs, seed, out_dir, extra=()):
    """Play one recorded match; return the replay path."""
    out_dir = ROOT / out_dir
    rc = run([PY, "scripts/eval_policy.py", "--ckpt", model_path(model), "--against", opponent(vs),
              "--matches", 1, "--seed-base", seed, "--record", "--replays-dir", out_dir,
              *extra])
    if rc:
        sys.exit(rc)
    return out_dir / f"naval_{seed}.json"


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    t = sub.add_parser("train", help="train a model (curriculum + target practice built in)")
    t.add_argument("name")
    t.add_argument("--ship", help="fixed ship loadout: preset (goz) or k=v,... (patrol only)")
    t.add_argument("--from", dest="init", metavar="MODEL",
                   help="start from an existing model (fine-tune; skips target practice)")
    t.add_argument("--iters", type=int, default=None,
                   help="iterations (default 400, or 200 with --from)")
    t.add_argument("--envs", type=int, default=16, help="parallel matches (CPU cores)")
    t.add_argument("--dry-run", action="store_true", help="print the command, do not train")

    e = sub.add_parser("eval", help="win rate vs random (or --vs MODEL)")
    e.add_argument("model")
    e.add_argument("--vs", default="random")
    e.add_argument("-n", type=int, default=64, help="matches")
    e.add_argument("--close", action="store_true", help="start close (gap 240)")

    d = sub.add_parser("duel", help="model A vs model B, replays saved")
    d.add_argument("a")
    d.add_argument("b")
    d.add_argument("-n", type=int, default=32)

    w = sub.add_parser("watch", help="play one match and open the viewer")
    w.add_argument("model")
    w.add_argument("--vs", default="random")
    w.add_argument("--seed", type=int, default=1)

    v = sub.add_parser("video", help="play one match and export an mp4 "
                                     "(needs: pip install imageio-ffmpeg)")
    v.add_argument("model")
    v.add_argument("--vs", default="random")
    v.add_argument("--seed", type=int, default=1)
    v.add_argument("--speed", type=float, default=3.0)
    v.add_argument("--out", default=None)

    sub.add_parser("list", help="models you have")
    for p_ in (t, e, d, w, v):
        p_.add_argument("--class", dest="ship_class", default=None,
                        help="ship class: patrol (default), supply (狗粮袋子号) "
                             "or cruiser (小狗子号)"
                             + ("" if p_ is t else "; default: the model's"))
        p_.add_argument("--opp-class", default=None,
                        help="opponent's ship class; default: " +
                             ("same as --class (cruiser: patrol, mirror cruiser "
                              "self-play degenerated)" if p_ is t
                              else "the opponent model's"))
    a = ap.parse_args()

    if a.cmd == "train":
        cmd = [PY, "train/train_ppo.py", "--name", a.name, "--n-envs", a.envs,
               "--eval-every", 10, "--eval-matches", 16, "--save-every", 50]
        if a.ship:
            cmd += ["--loadout", a.ship]
        if a.ship_class:
            cmd += ["--ship-class", a.ship_class]
        opp = a.opp_class
        if opp is None and (a.ship_class or "").strip().lower() == "cruiser":
            opp = "patrol"      # mirror cruiser self-play degenerated (both hid)
        if opp:
            cmd += ["--opp-class", opp]
        if a.init:
            cmd += ["--init", model_path(a.init), "--static-until", 0, "--aim-reward", 0,
                    "--iters", a.iters or 200]
        else:
            from naval.ships import get_class
            no_radar = not get_class(a.ship_class).has_radar
            cmd += ["--curriculum", CURRICULUM_NO_RADAR if no_radar else CURRICULUM,
                    "--iters", a.iters or 400]
        if a.dry_run:
            print("$", " ".join(str(c) for c in cmd))
            sys.exit(0)
        rc = run(cmd)
        if rc == 0:
            print(f"\ndone. next: python naval.py eval {a.name}   |   python naval.py watch {a.name}")
        sys.exit(rc)
    if a.cmd == "eval":
        cmd = [PY, "scripts/eval_policy.py", "--ckpt", model_path(a.model),
               "--against", opponent(a.vs), "--matches", a.n, *class_args(a)]
        if a.close:
            cmd += ["--spawn-margin", 380]
        sys.exit(run(cmd))
    if a.cmd == "duel":
        out = ROOT / "replays" / "duel" / f"{Path(a.a).stem}_vs_{Path(a.b).stem}"
        sys.exit(run([PY, "scripts/eval_policy.py", "--ckpt", model_path(a.a),
                      "--against", model_path(a.b), "--matches", a.n,
                      "--record", "--replays-dir", out, *class_args(a)]))
    if a.cmd == "watch":
        rep = play_one(a.model, a.vs, a.seed, "replays/watch", class_args(a))
        sys.exit(run([PY, "viewer/replay_viewer.py", rep]))
    if a.cmd == "video":
        rep = play_one(a.model, a.vs, a.seed, "replays/watch", class_args(a))
        out = a.out or f"{Path(a.model).stem}_vs_{Path(a.vs).stem}_{a.seed}.mp4"
        sys.exit(run([PY, "viewer/replay_viewer.py", rep, "--mp4", out, "--speed", a.speed]))
    if a.cmd == "list":
        found = sorted(ROOT.glob("models/*.pt")) + sorted(
            ROOT.glob("train/checkpoints/*/final.pt"))
        for p in found:
            name = p.stem if p.parent.name == "models" else p.parent.name
            print(f"{name:<20} {p.relative_to(ROOT)}")
        if not found:
            print("no models yet: python naval.py train fleet1")


if __name__ == "__main__":
    main()
