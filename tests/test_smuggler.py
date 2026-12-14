"""走私母船 + 缉私 mode (wpd 2026-12-12): leaks, skiff launches, win rule."""
import math

import numpy as np
import pytest

from naval.config import MatchConfig
from naval.env import NavalParallelEnv
from naval.scripted import scripted_env
from naval.ships import get_class

HOLD = np.array([1, 1, 1, 0, 0, 0, 0])


def _cfg(**kw):
    for k, v in dict(fire_chance=0.0, detonation_chance=0.0, part_damage=False,
                     ciws_surface_range=0.0, map_size=2000.0).items():
        kw.setdefault(k, v)
    return MatchConfig(**kw)


def _smuggle_env(arrivals, skiffs=3, zone=(300.0, 1000.0, 170.0), spawn_x=1500.0,
                 max_leaks=3, **spec):
    ships = list(arrivals)
    sk = [f"k{i}" for i in range(skiffs)]
    agents = ["f0"] + ships + sk
    classes = {"f0": "target", **{a: "smuggler" for a in ships}, **{a: "skiff" for a in sk}}
    teams = {"f0": 0, **{a: 1 for a in ships + sk}}
    spawns = {"f0": ((100.0, 100.0), 0.0)}
    for i, a in enumerate(ships):
        spawns[a] = ((spawn_x, 900.0 + 100.0 * i), math.pi)
    for i, a in enumerate(sk):
        spawns[a] = ((1980.0, 20.0 + i), math.pi)
    env = NavalParallelEnv(_cfg(), record_replays=False, agents=agents)
    env.reset(seed=5, options={"classes": classes, "teams": teams, "spawns": spawns,
                               "smuggle": {"team": 1, "ships": arrivals, "skiffs": sk,
                                           "zone": zone, "max_leaks": max_leaks, **spec}})
    return env


def test_smuggler_stats_and_armour():
    st = get_class("smuggler").stats(MatchConfig())
    assert st["max_hp"] == 2500.0 and st["radar_range"] == 0.0
    assert st["shell_armor"] == 0.7 and st["heavy_armor"] == 0.7
    assert st["torpedo_armor"] == 1.0 and st["mg_damage"] == 1.0
    assert len(st["mg_mounts"]) == 2 and st["detonation_mult"] == 0.0
    # other classes: torpedo armour follows heavy_armor, shells unchanged
    bb = get_class("battleship").stats(MatchConfig())
    assert bb["torpedo_armor"] == bb["heavy_armor"] and bb["shell_armor"] == 1.0


def test_late_arrival_waits_off_board_then_appears():
    env = _smuggle_env({"s0": 0.0, "s1": 5.0}, launch_every=1e9)
    w = env._world
    assert not w.ships["s0"].dead and w.ships["s1"].dead
    for _ in range(40):
        env._tick({"f0": HOLD})
    assert w.ships["s1"].dead
    for _ in range(20):
        env._tick({"f0": HOLD})
    assert not w.ships["s1"].dead and w.ships["s1"].hp == 2500.0
    assert any(e["type"] == "smuggler_arrive" and e["agent"] == "s1" for e in w.event_log)


def test_mothership_in_zone_is_a_leak_not_a_kill():
    env = _smuggle_env({"s0": 0.0}, launch_every=1e9)
    w = env._world
    s = w.ships["s0"]
    s.x, s.y = 350.0, 1000.0                      # inside the zone
    env._tick({"f0": HOLD})
    assert s.dead
    leaks = [e for e in w.event_log if e["type"] == "leak"]
    assert len(leaks) == 1 and leaks[0]["agent"] == "s0"
    assert not any(e["type"] == "sink" for e in w.event_log)
    mt = env.metrics()
    assert mt["smuggle"]["leaks"] == 1 and mt["kills"] == 0


def test_skiff_launches_every_interval_up_to_cap_and_slots():
    env = _smuggle_env({"s0": 0.0}, skiffs=4, launch_every=10.0, launch_n=3,
                       launch_cap=9)
    w = env._world
    env._tick({"f0": HOLD})                         # first launch at arrival
    live = [k for k in ("k0", "k1", "k2", "k3") if not w.ships[k].dead]
    assert len(live) == 3
    for k in live:
        assert math.hypot(w.ships[k].x - w.ships["s0"].x, w.ships[k].y - w.ships["s0"].y) < 40
    for _ in range(100):                            # 10 s later: 3 more, only 1 slot free
        env._tick({"f0": HOLD})
    sm = env.metrics()["smuggle"]
    assert sm["skiffs_launched"] == 4 and sm["no_slot"] == 2


def test_win_rule_more_than_max_leaks_loses():
    env = _smuggle_env({"s0": 0.0, "s1": 0.0}, launch_every=1e9, max_leaks=1)
    w = env._world
    for a in ("s0", "s1"):
        w.ships[a].x, w.ships[a].y = 300.0, 1000.0
    _, _, term, _, info = env.step({"f0": HOLD})
    assert term["f0"] and info["f0"]["winner"] == "team_1"
    assert info["f0"]["reason"] == "smuggled"


def test_win_rule_all_resolved_within_limit_wins():
    env = _smuggle_env({"s0": 0.0, "s1": 0.0}, launch_every=1e9, max_leaks=1)
    w = env._world
    w.ships["s0"].x, w.ships["s0"].y = 300.0, 1000.0      # one leak
    w.ships["s1"].hp = 1.0
    env._tick({"f0": HOLD})
    w.ships["s1"].hp = 0.0
    w.ships["s1"].dead = True                               # stand-in for a sink
    env._smuggle["resolved"].add("s1")
    assert env._match_over()
    assert env._decide_winner() == ("team_0", "intercepted")


def test_smuggler_captain_heads_for_the_zone():
    env = _smuggle_env({"s0": 0.0}, launch_every=1e9)
    w = env._world
    s = w.ships["s0"]
    d0 = math.hypot(s.x - 300.0, s.y - 1000.0)
    memo = {}
    for _ in range(300):                            # 30 s
        env._tick({"f0": HOLD, "s0": scripted_env(env, "s0", memo)})
    d1 = math.hypot(s.x - 300.0, s.y - 1000.0)
    assert d0 - d1 > 300.0                          # ~15.8 px/s, weaving


def test_target_hint_points_fleet_at_most_urgent_mothership():
    env = _smuggle_env({"s0": 0.0, "s1": 0.0}, launch_every=1e9, priority=True)
    w = env._world
    f = w.ships["f0"]
    f.x, f.y = 900.0, 1000.0
    f.radar_range = 1000.0
    w.ships["s0"].x, w.ships["s0"].y = 1200.0, 1000.0     # nearer to the fleet ship
    w.ships["s1"].x, w.ships["s1"].y = 700.0, 1400.0      # nearer to the zone
    w.invalidate()
    assert w.nearest_enemy("f0") == "s1"
    assert w.lock_target("f0") == "s1"


def test_obs_v10_zone_and_urgent_mothership_and_mirror():
    from naval.env import _SMG_BASE, OBS_DIM
    env = _smuggle_env({"s0": 0.0}, launch_every=1e9)
    w = env._world
    f = w.ships["f0"]
    f.x, f.y = 600.0, 1000.0
    f.radar_range = 1000.0
    w.ships["s0"].x, w.ships["s0"].y = 1000.0, 1100.0
    w.invalidate()
    o = env._observe("f0")
    assert o.shape == (OBS_DIM,)
    assert o[_SMG_BASE] == 1.0
    assert o[_SMG_BASE + 1] == pytest.approx(-0.3) and o[_SMG_BASE + 2] == pytest.approx(0.0)
    assert o[_SMG_BASE + 4] == 1.0
    assert o[_SMG_BASE + 5] == pytest.approx(0.4) and o[_SMG_BASE + 6] == pytest.approx(0.1)
    assert o[_SMG_BASE + 8] == pytest.approx(1.0)
    env._mirror["f0"] = True
    m = env._observe("f0")
    assert m[_SMG_BASE + 1] == pytest.approx(0.3) and m[_SMG_BASE + 5] == pytest.approx(-0.4)
    # smugglers themselves see zeros in the block
    assert not env._observe("s0")[_SMG_BASE:_SMG_BASE + 10].any()


def test_smuggle_forward_shaping_opt_in():
    """train_smuggle: forward-interception shaping (wpd 2026-12-13, 猫猫号) is
    off by default; when on, sub hits far from the zone pay more and
    loitering near the zone costs a little; other classes are unchanged."""
    import argparse
    import sys
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    for p in (root, root / "scripts"):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))
    from train.train_smuggle import FLEET, Episode, Shaping, step_rewards
    from smuggler_eval import build, options
    env = build(FLEET, 2000.0, 3, False, "replays/x", 600.0, n_ships=2)
    zone = (300.0, 1000.0, 170.0)
    eargs = argparse.Namespace(screen=250.0, launch_every=1e9, launch_n=3, launch_cap=9,
                               no_priority=True, motherships=2)
    env.reset(seed=3, options=options(env, FLEET, 3, zone, eargs))
    cls_of = {f"f{i}": c for i, c in enumerate(FLEET)}
    sub = next(a for a, c in cls_of.items() if c == "submarine")
    w = env._world
    far = w.ships["s0"]
    far.x, far.y = 1670.0, 1000.0              # 1200 px from the zone edge
    w.ships[sub].x, w.ships[sub].y = 500.0, 1000.0   # loitering at home

    def rew(shaping, by):
        ep = Episode()
        ep.ev_i = len(w.event_log)
        w.event_log.append({"type": "hit", "by": by, "on": "s0", "damage": 250.0})
        return step_rewards(env, ep, list(cls_of), cls_of, False, shaping)

    base = rew(None, sub)[sub]
    assert rew(Shaping(), sub)[sub] == pytest.approx(base)          # default = off
    on = Shaping(forward_bonus=0.5, loiter_penalty=0.01)
    assert rew(on, sub)[sub] == pytest.approx(base * 1.5 - 0.01)
    assert rew(on, "f0")["f0"] == pytest.approx(rew(None, "f0")["f0"])
    assert on.forward(zone, 400.0, 1000.0) == 1.0                  # inside the zone
    assert on.forward(zone, 970.0, 1000.0) == pytest.approx(1.25)
    w.ships[sub].x = 1100.0                                          # out of loiter radius
    assert rew(Shaping(loiter_penalty=0.01), "f0")[sub] == pytest.approx(0.0)


def test_agile_submarine_opt_in():
    """灵活猫猫号 (wpd 2026-12-13): opt-in buff; the stock class is the default."""
    from naval import ships
    from naval.config import DIVE_TIME
    stock = ships.get_class("submarine")
    assert stock.submerged_speed_kn == 15.0 and MatchConfig().dive_time == DIVE_TIME == 5.0
    try:
        ships.set_agile_submarine(True)
        ag = ships.get_class("submarine")
        assert ag.turn_rate == pytest.approx(stock.turn_rate * 1.5)
        assert ag.submerged_speed_kn == 15.0 and ag.top_speed_kn == stock.top_speed_kn
        assert ships.AGILE_SUB_DIVE_TIME == 3.0
    finally:
        ships.set_agile_submarine(False)
    assert ships.get_class("submarine") is stock


def test_submarine_refit_speed():
    """改装猫猫号 (wpd 2026-12-13): submerged 15 kn by default, 8 kn pre-refit."""
    from naval import ships
    assert ships.get_class("submarine").submerged_speed_kn == 15.0
    try:
        ships.set_refit(False)
        assert ships.get_class("submarine").submerged_speed_kn == 8.0
    finally:
        ships.set_refit(True)
    assert ships.get_class("submarine").submerged_speed_kn == 15.0


def test_far_sub_spawn_opt_in():
    """--sub-spawn far (wpd 2026-12-13): the sub starts >= 650 px from 狗子号
    at the same distance to the zone; the default layout is unchanged."""
    import argparse
    import sys
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    for p in (root, root / "scripts"):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))
    from train.train_smuggle import FLEET
    from smuggler_eval import build, options
    env = build(FLEET, 2000.0, 3, False, "replays/x", 600.0, n_ships=2)
    zone = (300.0, 1000.0, 170.0)
    sub = f"f{FLEET.index('submarine')}"
    out = {}
    for mode in ("default", "far"):
        a = argparse.Namespace(screen=250.0, launch_every=30.0, launch_n=3, launch_cap=9,
                               no_priority=False, motherships=2, sub_spawn=mode)
        out[mode] = options(env, FLEET, 1, zone, a)["spawns"]
    assert out["default"][sub][0] == (970.0, 1120.0)
    (bx, by), _ = out["far"]["f0"]
    (x, y), _ = out["far"][sub]
    assert math.hypot(x - bx, y - by) >= 650.0
    assert math.hypot(x - 300.0, y - 1000.0) == pytest.approx(math.hypot(670.0, 120.0))
    assert {k: v for k, v in out["far"].items() if k != sub} == \
        {k: v for k, v in out["default"].items() if k != sub}


def test_launch_on_detect_waits_for_contact():
    """Duel option (wpd 2026-12-13): skiffs launch only after the mothership
    detects an enemy, one every launch_every s up to launch_cap."""
    env = _smuggle_env({"s0": 0.0}, skiffs=4, launch_every=15.0, launch_n=1, launch_cap=12,
                       launch_on_detect=True)
    w = env._world
    sm = env._smuggle
    for _ in range(30):
        env._tick({})
    assert sm["skiffs_launched"] == 0                   # target far away: no contact
    f = w.ships["f0"]
    s0 = w.ships["s0"]
    f.x, f.y = s0.x - 150.0, s0.y
    w.invalidate()
    env._tick({})
    assert sm["skiffs_launched"] == 1
    for _ in range(int(15.0 / env.cfg.dt) + 2):
        env._tick({})
    assert sm["skiffs_launched"] == 2


def test_duel_mode_no_leaks_and_hunting_mothership():
    """Duel (wpd 2026-12-13): the zone does not count, the mothership steers
    at our ship, a sunk mothership wins, timeout is a draw."""
    from naval.scripted import scripted_env
    env = _smuggle_env({"s0": 0.0}, skiffs=2, spawn_x=420.0, launch_every=1e9, duel=True)
    w = env._world
    s0 = w.ships["s0"]
    s0.x, s0.y = 300.0, 1000.0                          # inside the zone
    env._tick({})
    assert not env._smuggle["leaks"] and env.agents
    f = w.ships["f0"]
    f.x, f.y = 300.0, 300.0                             # due north of it
    memo = {}
    a = scripted_env(env, "s0", memo)
    assert memo["hunt"] == (300.0, 300.0)
    s0.hp, s0.dead = 0.0, True                          # sunk
    env._step_smuggle({"events": [], "newly_dead": {"s0"}})
    assert env._match_over() and env._decide_winner() == ("team_0", "intercepted")


def test_burst_launch_and_duel_mutual_kill_is_a_draw():
    """wpd 2026-12-13: 20 skiffs at once, then 10 every 20 s up to 40; in a
    duel, both sides sunk = draw."""
    env = _smuggle_env({"s0": 0.0}, skiffs=40, launch_first=20, launch_n=10,
                       launch_every=20.0, launch_cap=40, duel=True)
    sm = env._smuggle
    env._tick({})
    assert sm["skiffs_launched"] == 20
    for _ in range(int(20.0 / env.cfg.dt) + 1):
        env._tick({})
    assert sm["skiffs_launched"] == 30
    w = env._world
    for a in ("s0", "f0"):
        w.ships[a].hp, w.ships[a].dead = 0.0, True
    env._step_smuggle({"events": [], "newly_dead": {"s0"}})
    assert env._decide_winner() == (None, "mutual_kill")
