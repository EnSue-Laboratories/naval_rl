import dataclasses
"""狗子号 v2 万金油 refit (wpd): medium VLS + big pair, smoke, CIWS 12, 6 x 152 mm,
towed sonar 500 + automatic ASW rockets, 1500 HP, heavy armour."""
import math

import numpy as np
import pytest

from naval.config import MatchConfig
from naval.env import NavalParallelEnv, _V2_BASE
from naval.ships import get_class

HOLD = np.array([1, 1, 1, 0, 0, 0, 0])


def _quiet(**kw):
    for k, v in dict(fire_chance=0.0, detonation_chance=0.0, part_damage=False,
                     ciws_surface_range=0.0).items():
        kw.setdefault(k, v)
    return MatchConfig(**kw)


def _duel(other, gap=600.0, cfg=None, seed=3, **opt):
    env = NavalParallelEnv(cfg or _quiet(), record_replays=False)
    o = {"classes": {"ship_0": "battleship", "ship_1": other}, "gap": gap}
    o.update(opt)
    obs, _ = env.reset(seed=seed, options=o)
    return env, obs


def test_v2_stats():
    st = get_class("battleship").stats(MatchConfig())
    assert st["max_hp"] == 1500.0 and st["vls_cells"] == 64 and st["ciws"] == 12
    assert st["sonar_range"] == 500.0 and st["auto_asw"] and st["smoke"] == 3
    assert st["big_launchers"] == 2 and st["big_missile_damage"] == 300.0
    assert st["missile_damage"] == MatchConfig().missile_damage == 150.0
    assert st["heavy_armor"] == pytest.approx(0.7)
    assert sorted(st["torpedo_tubes"]) == [-120.0, -105.0, -90.0, -75.0, -60.0,
                                           60.0, 75.0, 90.0, 105.0, 120.0]


def test_ten_tubes_fire_one_at_a_time_along_the_turret():
    env, _ = _duel("target", gap=700.0)
    w = env._world
    s = w.ships["ship_0"]
    s.turret = s.heading + math.radians(100.0)           # off the left beam
    env.step({"ship_0": np.array([1, 1, 1, 0, 0, 1, 0]), "ship_1": HOLD})
    launched = [k for k, t in enumerate(s.tube_left) if t > 0.0]
    assert len(launched) == 1 and s.torpedo_tubes[launched[0]] == pytest.approx(
        math.radians(105.0))


def test_head_1_to_5_fires_medium_salvos():
    env, _ = _duel("target")
    w = env._world
    env.step({"ship_0": np.array([1, 1, 1, 0, 0, 0, 4]), "ship_1": HOLD})   # 8-salvo
    s = w.ships["ship_0"]
    assert s.salvo_n == 8
    for _ in range(80):                                  # 0.8 s ripple
        env.step({"ship_0": HOLD, "ship_1": HOLD})
    launches = [e for e in w.event_log if e["type"] == "missile_launch"]
    assert len(launches) == 8 and not any(e.get("big") for e in launches)
    assert all(m.damage == 150.0 for m in w.missiles if m.kind == "missile")
    assert all(t == 0.0 for t in s.big_left)


def test_head_6_fires_the_big_pair_with_its_own_cooldown():
    env, obs = _duel("target")
    w = env._world
    assert obs["ship_0"][_V2_BASE] == 1.0
    big = np.array([1, 1, 1, 0, 0, 0, 6])
    env.step({"ship_0": big, "ship_1": HOLD})
    s = w.ships["ship_0"]
    ms = [m for m in w.missiles if m.kind == "missile"]
    assert len(ms) == 2 and all(m.damage == 300.0 for m in ms)
    assert s.vls_left == 0.0 and s.salvo_left == 0      # the medium cells are untouched
    assert all(t > 29.0 for t in s.big_left)
    env.step({"ship_0": big, "ship_1": HOLD})            # reloading: nothing more
    assert len([m for m in w.missiles if m.kind == "missile"]) == 2
    assert env._observe("ship_0")[_V2_BASE] == 0.0


def test_head_7_lays_smoke_that_blocks_sight_both_ways():
    env, obs = _duel("cruiser", gap=500.0)
    w = env._world
    assert w.can_see("ship_1", "ship_0") and w.can_see("ship_0", "ship_1")
    smoke = np.array([1, 1, 1, 0, 0, 0, 7])
    env.step({"ship_0": smoke, "ship_1": HOLD})
    s = w.ships["ship_0"]
    assert s.smoke_left == 2 and len(w.smokes) == 1
    assert not w.can_see("ship_1", "ship_0") and not w.can_see("ship_0", "ship_1")
    assert not w._lockable("ship_1", "ship_0")
    o = env._observe("ship_0")
    assert o[_V2_BASE + 1] == pytest.approx(2 / 3) and o[_V2_BASE + 2] == 1.0
    env.step({"ship_0": smoke, "ship_1": HOLD})       # within the 5 s gap: no second
    assert s.smoke_left == 2
    for _ in range(int(math.ceil(w.cfg.smoke_time / w.cfg.dt)) + 1):
        w._step_smokes(w.cfg.dt)
    assert not w.smokes
    assert w.can_see("ship_1", "ship_0")


def test_heavy_armour_cuts_missiles_and_torpedoes():
    env, _ = _duel("cruiser", gap=500.0)
    w = env._world
    hp0 = w.ships["ship_0"].hp
    dealt = {a: 0.0 for a in w.ships}
    taken = dict(dealt)
    from naval.world import Torpedo
    s = w.ships["ship_0"]
    tp = Torpedo(99, "ship_1", s.x - 5, s.y, 0.0, w.cfg.torpedo_speed)
    w.torpedoes.append(tp)
    w._step_torpedoes(0.01, [], dealt, taken, set())
    assert hp0 - s.hp == pytest.approx(w.cfg.torpedo_damage * 0.7)


def test_auto_asw_rockets_at_a_detected_submerged_sub():
    env, _ = _duel("submarine", gap=280.0, submerged={"ship_1": True})
    w = env._world
    assert w.can_see("ship_0", "ship_1")                 # towed sonar 500
    for _ in range(3):
        env.step({"ship_0": HOLD, "ship_1": np.array([1, 1, 1, 0, 1, 0, 0])})
    rk = [e for e in w.event_log if e["type"] == "asw_rocket" and e["agent"] == "ship_0"]
    assert len(rk) == 4                                   # wpd: 4 per salvo
    assert w.ships["ship_0"].rocket_cd > 14.0


def test_auto_asw_reaches_the_towed_sonar_range():
    env, _ = _duel("submarine", gap=450.0, submerged={"ship_1": True})
    w = env._world
    w.ships["ship_1"].quiet_speed = 0.0     # a loud sub (quiet running hides it at 300 px)
    assert w.ships["ship_1"].submerged and w.can_see("ship_0", "ship_1")
    env.step({"ship_0": HOLD, "ship_1": HOLD})
    rk = [e for e in w.event_log if e["type"] == "asw_rocket" and e["agent"] == "ship_0"]
    assert len(rk) == 4


def _incoming(env, d, offset=0.0):
    """Put one enemy torpedo d px east of ship_0, running west at it."""
    from naval.world import Torpedo
    w = env._world
    s = w.ships["ship_0"]
    w._torp_id += 1
    tp = Torpedo(w._torp_id, "ship_1", s.x + d, s.y + offset, math.pi, w.cfg.torpedo_speed)
    w.torpedoes.append(tp)
    return tp


def test_decoy_dropped_at_an_incoming_torpedo_and_can_take_it():
    cfg = dataclasses.replace(_quiet(), decoy_p=1.0, att_range=0.0)
    env, _ = _duel("target", gap=700.0, cfg=cfg)
    w = env._world
    tp = _incoming(env, 200.0)
    env.step({"ship_0": HOLD, "ship_1": HOLD})
    dec = [e for e in w.event_log if e["type"] == "decoy"]
    assert len(dec) == 1 and w.ships["ship_0"].decoys_left == 7
    for _ in range(120):
        env.step({"ship_0": HOLD, "ship_1": HOLD})
        if tp not in w.torpedoes:
            break
    ends = [e for e in w.event_log if e["type"] == "torpedo_end" and e["id"] == tp.id]
    assert ends and ends[0]["reason"] == "decoy"
    assert not [e for e in w.event_log if e["type"] == "torpedo_hit"]


def test_anti_torpedo_torpedo_kills_a_close_torpedo():
    cfg = dataclasses.replace(_quiet(), att_p=1.0, decoy_trigger=0.0)
    env, _ = _duel("target", gap=700.0, cfg=cfg)
    w = env._world
    tp = _incoming(env, 140.0)
    for _ in range(60):
        env.step({"ship_0": HOLD, "ship_1": HOLD})
        if tp not in w.torpedoes:
            break
    assert [e for e in w.event_log if e["type"] == "att_launch"]
    ends = [e for e in w.event_log if e["type"] == "torpedo_end" and e["id"] == tp.id]
    assert ends and ends[0]["reason"] == "att"


def test_no_defence_against_a_torpedo_that_misses():
    env, _ = _duel("target", gap=700.0)
    w = env._world
    _incoming(env, 140.0, offset=200.0)                  # passes well clear
    env.step({"ship_0": HOLD, "ship_1": HOLD})
    assert not [e for e in w.event_log if e["type"] in ("decoy", "att_launch")]


def test_no_auto_asw_at_a_surfaced_sub():
    env, _ = _duel("submarine", gap=280.0, submerged={"ship_1": False})
    w = env._world
    env.step({"ship_0": HOLD, "ship_1": HOLD})
    assert not [e for e in w.event_log if e["type"] == "asw_rocket"]
