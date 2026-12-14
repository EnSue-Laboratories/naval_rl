"""捅海盗老窝 raid mode (wpd 2026-12-14): the lair, its skiff waves, win rule."""
import math

import numpy as np

from naval.config import MatchConfig
from naval.env import NavalParallelEnv
from naval.scripted import raid_fleet_env, scripted_env
from naval.ships import get_class

HOLD = np.array([1, 1, 1, 0, 0, 0, 0])


def _raid_env(skiffs=30, n=20, every=10.0, total=50, win_steam=False):
    sk = [f"k{i}" for i in range(skiffs)]
    agents = ["f0", "lair", "b0", "s0"] + sk
    classes = {"f0": "battleship", "lair": "lair", "b0": "steam", "s0": "smuggler",
               **{a: "skiff" for a in sk}}
    teams = {"f0": 0, **{a: 1 for a in agents[1:]}}
    spawns = {"f0": ((300.0, 1000.0), 0.0), "lair": ((1800.0, 1000.0), math.pi),
              "b0": ((1300.0, 1000.0), math.pi), "s0": ((1400.0, 600.0), math.pi)}
    for i, a in enumerate(sk):
        spawns[a] = ((1980.0, 20.0 + i), math.pi)
    cfg = MatchConfig(fire_chance=0.0, detonation_chance=0.0, part_damage=False,
                      map_size=2000.0, timeout_s=100.0)
    env = NavalParallelEnv(cfg, record_replays=False, agents=agents)
    env.reset(seed=3, options={
        "classes": classes, "teams": teams, "spawns": spawns,
        "smuggle": {"team": 1, "ships": {"s0": 0.0}, "skiffs": sk,
                    "zone": (1800.0, 1000.0, 0.0), "max_leaks": 999,
                    "launch_every": 1e9, "launch_on_detect": True, "priority": True,
                    "raid": {"lair": "lair", "steam": ["b0"], "launch_every": every,
                             "launch_n": n, "total": total, "win_steam": win_steam}}})
    return env


def test_lair_class_is_a_stationary_fort():
    st = get_class("lair").stats(MatchConfig())
    assert st["max_hp"] == 20000.0 and st["thrust"] == 0.0
    assert st["torpedo_armor"] == 0.0 and st["shell_armor"] == 0.7
    assert len(st["mg_mounts"]) == 10 and st["radar_range"] == 1000.0


def test_lair_pours_out_waves_into_free_slots_and_stays_put():
    env = _raid_env(skiffs=30, n=20, every=10.0, total=50)
    w = env._world
    env._tick({"f0": HOLD})
    sm = env._smuggle
    assert sm["raid"]["launched"] == 20
    for _ in range(100):                     # 10 s: the next wave, only 10 slots free
        env._tick({"f0": HOLD})
    assert sm["raid"]["launched"] == 30 and sm["no_slot"] == 10
    for k in sm["skiffs"][:30]:
        w.ships[k].dead = True               # free the slots
    for _ in range(300):
        env._tick({"f0": HOLD})
    assert sm["raid"]["launched"] == 50      # total reached: no more
    lair = w.ships["lair"]
    assert (lair.x, lair.y) == (1800.0, 1000.0)
    assert all(e["by"] == "lair" for e in w.event_log
               if e["type"] == "skiff_launch")


def test_raid_win_rule_lair_down_and_timeout():
    env = _raid_env()
    w = env._world
    env._tick({"f0": HOLD})
    assert not env._match_over()
    w.ships["lair"].hp, w.ships["lair"].dead = 0.0, True
    assert env._match_over()
    assert env._decide_winner() == ("team_0", "lair_destroyed")
    env2 = _raid_env(win_steam=True)
    env2._tick({"f0": HOLD})
    env2._world.ships["lair"].dead = True
    assert not env2._match_over()            # the steam BB still afloat
    env3 = _raid_env()
    assert env3._decide_winner() == ("team_1", "raid_timeout")


def test_raid_hint_prefers_steam_then_mothership_then_lair():
    env = _raid_env()
    w = env._world
    f = w.ships["f0"]
    f.x, f.y = 1000.0, 1000.0
    assert env._smuggle_hint("f0") == "b0"
    w.ships["b0"].dead = True
    assert env._smuggle_hint("f0") == "s0"
    w.ships["s0"].dead = True
    assert env._smuggle_hint("f0") == "lair"


def test_raid_captains_run():
    env = _raid_env()
    memo = {}
    for _ in range(5):
        acts = {a: (raid_fleet_env(env, a, memo.setdefault(a, {})) if a == "f0"
                    else scripted_env(env, a, memo.setdefault(a, {})))
                for a in env.possible_agents if not env._world.ships[a].dead}
        env.step(acts)
    assert env._world.ships["f0"].x > 300.0          # the guide advances on the lair


def test_multi_exit_launch_fans_out_round_the_bow():
    env = _raid_env(skiffs=30, n=10, total=10)
    env._smuggle["raid"].update(exits=5, arc=__import__("math").radians(60.0),
                                launched=0, waves=0)
    for k in env._smuggle["skiffs"]:
        env._world.ships[k].dead = True
    env._tick({"f0": HOLD})
    w = env._world
    lair = w.ships["lair"]
    bear = sorted(round(math.degrees(math.atan2(w.ships[k].y - lair.y, w.ships[k].x - lair.x)
                                     % (2 * math.pi)))
                  for k in env._smuggle["skiffs"] if not w.ships[k].dead)
    assert len(bear) == 10 and bear[0] <= 135 and bear[-1] >= 225   # +-60 deg round west


def test_raid_skiffs_draw_own_target_and_waypoint():
    from naval.scripted import skiff_captain_env
    env = _raid_env()
    env._tick({"f0": HOLD})
    k = next(a for a in env._smuggle["skiffs"] if not env._world.ships[a].dead)
    memo = {}
    skiff_captain_env(env, k, memo)
    assert memo["prey"] == "f0" and memo.get("via") is not None
