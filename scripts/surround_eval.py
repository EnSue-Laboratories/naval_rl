"""fleet_eval with a ring spawn: the fleet in the map centre, wave slots on a
circle around it facing inward (wpd: 被包围). Local demo hack, not committed."""
import math, os, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import naval.env as E

R = float(os.environ.get("RING_R", "450"))

def ring_spawns(cfg, agents, teams, swap=False):
    m = cfg.map_size; c = m / 2
    first = min(teams.values())
    fleet = [a for a in agents if teams[a] == first]
    foes = [a for a in agents if teams[a] != first]
    out = {}
    offs = [(0, 0), (-45, -35), (-45, 35), (-90, 0), (-90, -70), (-90, 70)]
    for a, (dx, dy) in zip(fleet, offs):
        out[a] = ((c - 1 + dx, c + dy), 0.0)   # x just west of centre: unmirrored
    n = len(foes)
    for i, a in enumerate(foes):
        th = 2 * math.pi * (i + 0.5) / n
        x, y = c + R * math.cos(th), c + R * math.sin(th)
        x = min(max(x, 5), m - 5); y = min(max(y, 5), m - 5)
        out[a] = ((x, y), math.atan2(c - y, c - x))
    return out

E.fleet_spawns = ring_spawns
import fleet_eval
fleet_eval.main()
