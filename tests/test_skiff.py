import dataclasses
"""海盗快艇 (pirate skiff, wpd) + 狗子号 v2 heavy machine guns."""
import math

import numpy as np
import pytest

from naval.config import MatchConfig
from naval.env import NavalParallelEnv
from naval.ships import get_class

HOLD = np.array([1, 1, 1, 0, 0, 0, 0])


def _env(classes, teams, spawns, **cfg_kw):
    for k, v in dict(fire_chance=0.0, detonation_chance=0.0, part_damage=False,
                     ciws_surface_range=0.0).items():
        cfg_kw.setdefault(k, v)
    env = NavalParallelEnv(MatchConfig(**cfg_kw), record_replays=False, agents=list(classes))
    env.reset(seed=3, options={"classes": classes, "teams": teams, "spawns": spawns,
                               "wind": 0.0})
    return env


def _hold_all(env):
    return {a: HOLD for a in env._world.ships}


def test_skiff_stats():
    st = get_class("skiff").stats(MatchConfig())
    assert st["max_hp"] == 80.0 and not st["armor"] and st["boarding"]
    assert st["hull_half_len"] == 8.0 and st["hull_beam"] == 3.0
    assert st["calibre_mm"] == 12.7 and st["max_range"] == 150.0
    assert st["shell_damage"] == 3.0 and st["reload_s"] == 0.3
    assert st["telescope"] == 250.0 and st["radar_range"] == 0.0
    assert st["light_arms"]
    assert get_class("skiff").top_speed_kn == 55.0


def test_skiff_light_arms_ak_and_limited_rpgs_armour_halves():
    env = _env({"k": "skiff", "t": "target"}, {"k": 1, "t": 0},
               {"k": ((500.0, 500.0), 0.0), "t": ((500.0, 570.0), 0.0)})
    w = env._world
    k, t = w.ships["k"], w.ships["t"]
    t.armor = True                                    # armour test on the hulk
    assert k.rpg_left == 3
    for _ in range(400):                              # 40 s: AK + all 3 RPGs
        env._tick(_hold_all(env))
    fires = [e for e in w.event_log if e["type"] == "fire" and e["agent"] == "k"]
    rpg = [e for e in fires if e.get("battery") == "rpg"]
    ak = [e for e in fires if e.get("battery") == "ak"]
    assert len(rpg) == 3 and k.rpg_left == 0
    assert 79 <= len(ak) <= 81                       # every 0.5 s
    hits = [e for e in w.event_log if e["type"] == "hit" and e["by"] == "k"]
    assert any(e.get("battery") == "rpg" and e["damage"] == pytest.approx(12.5) for e in hits)
    assert all(e["damage"] == pytest.approx(0.5) for e in hits if e.get("battery") == "ak")


def test_skiff_light_arms_out_of_range_hold_fire():
    env = _env({"k": "skiff", "t": "target"}, {"k": 1, "t": 0},
               {"k": ((500.0, 500.0), 0.0), "t": ((500.0, 700.0), 0.0)})
    for _ in range(50):
        env._tick(_hold_all(env))
    assert not [e for e in env._world.event_log
                if e["type"] == "fire" and e.get("battery") in ("ak", "rpg")]


def test_ciws_can_shoot_down_an_rpg():
    env = _env({"k": "skiff", "c": "cruiser"}, {"k": 1, "c": 0},
               {"k": ((500.0, 500.0), 0.0), "c": ((500.0, 610.0), 0.0)}, ciws_p=1.0)
    w = env._world
    w.ships["k"].ak_t = -1e9                          # RPG only
    w.ships["k"].reload_t = -1e9
    for _ in range(20):
        env._tick(_hold_all(env))
    assert [e for e in w.event_log if e["type"] == "fire" and e.get("battery") == "rpg"]
    assert [e for e in w.event_log if e["type"] == "ciws_kill"]


def test_skiff_boards_a_crippled_ship():
    env = _env({"k": "skiff", "f": "freighter"}, {"k": 1, "f": 0},
               {"k": ((500.0, 500.0), 0.0), "f": ((500.0, 550.0), 0.0)})
    w = env._world
    f = w.ships["f"]
    f.hp = 0.2 * f.max_hp
    w.ships["k"].ak_t = w.ships["k"].rpg_t = -1e9     # no shooting: boarding only
    w.ships["k"].reload_t = -1e9
    for _ in range(51):
        env._tick(_hold_all(env))
    assert f.dead
    assert [e for e in w.event_log if e["type"] == "boarded" and e["agent"] == "f"]


def test_skiff_captain_goes_for_the_battleship_first_and_strafes():
    from naval.scripted import skiff_captain
    env = _env({"k": "skiff", "f": "freighter", "b": "battleship"},
               {"k": 1, "f": 0, "b": 0},
               {"k": ((500.0, 500.0), 0.0), "f": ((560.0, 520.0), 0.0),
                "b": ((800.0, 500.0), math.pi)})
    w = env._world
    memo = {}
    k = w.ships["k"]
    a = skiff_captain(w, "k", memo)
    assert a[0] == 2                                  # full speed, toward 狗子号 (east)
    k.heading = math.pi / 2
    assert skiff_captain(w, "k", memo)[1] == 2        # turn right (toward +x)
    f = w.ships["f"]
    f.hp = 0.2 * f.max_hp                             # a crippled ship 63 px away:
    k.heading = math.atan2(f.y - k.y, f.x - k.x)      # grab it (boarding)
    a = skiff_captain(w, "k", memo)
    assert a[1] == 1


def test_mixed_pirate_waves_respawn_skiffs():
    from train.train_fleet import reset_opts, make_env
    fleet = ["battleship", "supply"]
    env = make_env(fleet, 16)
    env.reset(seed=5, options=reset_opts(fleet, 16, 2, pirates=True, skiffs=12))
    w = env._world
    cls = [w.ships[f"w{i}"].ship_class for i in range(16)]
    assert cls.count("pirate") == 4 and cls.count("skiff") == 12
    for i in range(16):
        a = f"w{i}"
        w.ships[a].hp = 1.0
        w._apply_hit(a, "f0", 5.0, 0.0, 0.0, 0.0, [], {k: 0.0 for k in w.ships},
                     {k: 0.0 for k in w.ships}, set())
    env._tick({})
    assert env._waves["wave"] == 2
    assert [w.ships[f"w{i}"].ship_class for i in range(16)] == cls


def test_battleship_mgs_prefer_a_close_skiff_and_use_one_beam(prerefit):
    st = get_class("battleship").stats(MatchConfig())
    assert len(st["mg_mounts"]) == 8
    assert sum(1 for m in st["mg_mounts"] if m[1] > 0) == 4
    env = _env({"b": "battleship", "k": "skiff", "p": "supply"},
               {"b": 0, "k": 1, "p": 1},
               {"b": ((500.0, 500.0), 0.0), "k": ((520.0, 620.0), 0.0),
                "p": ((560.0, 440.0), 0.0)})
    w = env._world
    for a in ("k", "p"):                             # keep the pirates quiet
        w.ships[a].reload_t = -1e9
        w.ships[a].ak_t = w.ships[a].rpg_t = -1e9
    w.ships["b"].sec = None                          # MGs only
    env._tick(_hold_all(env))                        # loaded at the start
    mg = [e for e in w.event_log if e["type"] == "fire" and e.get("battery") == "mg"]
    assert len(mg) == 4                               # the 4 mounts on the left beam
    assert all(e["ty"] > 560.0 for e in mg)          # the skiff, not the nearer supply ship
    env._tick(_hold_all(env))
    assert len([e for e in w.event_log if e["type"] == "fire"
                and e.get("battery") == "mg"]) == 4  # 0.15 s reload
    env._tick(_hold_all(env))
    assert len([e for e in w.event_log if e["type"] == "fire"
                and e.get("battery") == "mg"]) == 8


def test_ciws_surface_spreads_over_targets_with_short_cooldown():
    """Surrounded: spare CIWS mounts split over the nearest enemies on both
    sides (skiffs first) and re-arm after ciws_surface_cooldown."""
    env = _env({"b": "battleship", "k1": "skiff", "k2": "skiff"},
               {"b": 0, "k1": 1, "k2": 1},
               {"b": ((500.0, 500.0), 0.0), "k1": ((500.0, 620.0), 0.0),
                "k2": ((500.0, 380.0), 0.0)}, ciws_surface_range=200.0)
    w = env._world
    for a in ("k1", "k2"):
        w.ships[a].reload_t = -1e9
        w.ships[a].ak_t = w.ships[a].rpg_t = -1e9
    w.ships["b"].sec = None
    w.ships["b"].mg_mounts = ()
    env._tick(_hold_all(env))
    cf = [e for e in w.event_log if e["type"] == "ciws_fire" and e.get("surface")]
    assert {e["owner"] for e in cf} == {"k1", "k2"}
    assert max(w.ships["b"].ciws_left) <= env.cfg.ciws_surface_cooldown + 1e-9


# ---------------------------------------------------------------------------
# refit 2026-12-13 (wpd): Gatlings, Phalanx, IFF on 狗子号 / 小狗子号 / 柯基号 / 狗粮袋子号
# ---------------------------------------------------------------------------
def _quiet(w, *agents):
    for a in agents:
        s = w.ships[a]
        s.reload_t = -1e9
        s.ak_t = s.rpg_t = -1e9


def _mg_fire(w):
    return [e for e in w.event_log if e["type"] == "fire" and e.get("battery") == "mg"]


def test_refit_stats_and_prerefit_switch():
    from naval import ships
    cfg = MatchConfig()
    bb = get_class("battleship").stats(cfg)
    assert len(bb["mg_mounts"]) == 16 and sum(1 for m in bb["mg_mounts"] if m[1] > 0) == 8
    assert bb["mg_damage"] == 6.0 and bb["ciws"] == 12 and bb["ciws_missile_p"] == 0.3
    assert cfg.mg_reload * bb["mg_reload_mult"] == pytest.approx(0.08)
    assert cfg.mg_range * bb["mg_range_mult"] == pytest.approx(250.0)
    assert cfg.ciws_p * bb["ciws_p_mult"] == pytest.approx(0.4)
    assert cfg.ciws_surface_range * bb["ciws_surface_mult"] == pytest.approx(300.0)
    assert cfg.ciws_surface_damage * bb["ciws_surface_dmg_mult"] == pytest.approx(10.0)
    assert bb["auto_iff"] and bb["torpedo_iff"]
    for c in ("cruiser", "destroyer"):
        st = get_class(c).stats(cfg)
        assert st["ciws"] == 2 and len(st["mg_mounts"]) == 4 and st["mg_damage"] == 6.0
        assert st["shell_damage"] == 15.0 or st["max_range"] > 0   # 76 mm kept
        assert st["auto_iff"] and st["ciws_missile_p"] == 0.3
    sp = get_class("supply").stats(cfg)
    assert sp["ciws"] == 2 and sp["gun_mounts"] == () and sp["auto_iff"]
    ships.set_refit(False)
    try:
        assert len(get_class("battleship").mg_mounts) == 8
        assert get_class("cruiser").ciws == 1 and get_class("supply").ciws == 0
        assert get_class("supply").gun.mounts == (16.0,)
    finally:
        ships.set_refit(True)
    assert get_class("battleship") == dataclasses.replace(
        ships.BATTLESHIP, **ships.REFIT2_EXTRAS["battleship"])   # refit2 adds SAMs on top


def test_gatlings_reach_250_and_reload_fast():
    env = _env({"b": "battleship", "k": "skiff"}, {"b": 0, "k": 1},
               {"b": ((500.0, 500.0), 0.0), "k": ((500.0, 735.0), 0.0)})
    w = env._world
    _quiet(w, "k")
    w.ships["b"].sec = None
    env._tick(_hold_all(env))
    assert len(_mg_fire(w)) == 8                          # one beam, 235 px away
    env._tick(_hold_all(env))                             # 0.1 s >= 0.08 s reload
    assert len(_mg_fire(w)) == 16


def test_iff_holds_auto_guns_with_a_friend_in_the_line():
    env = _env({"b": "battleship", "k": "skiff", "f": "supply"}, {"b": 0, "k": 1, "f": 0},
               {"b": ((500.0, 500.0), 0.0), "k": ((500.0, 700.0), 0.0),
                "f": ((500.0, 600.0), 0.0)}, ciws_surface_range=200.0)
    w = env._world
    _quiet(w, "k", "f")
    w.ships["b"].sec = None
    for _ in range(3):
        env._tick(_hold_all(env))
    assert not _mg_fire(w)
    assert not [e for e in w.event_log if e["type"] == "ciws_fire" and e["agent"] == "b"]
    w.ships["f"].x = 300.0                                # out of the way
    w.invalidate()
    env._tick(_hold_all(env))
    assert _mg_fire(w)


def test_phalanx_shoots_down_missiles_and_a_nuke_still_goes_off():
    from naval.world import Missile
    env = _env({"b": "battleship", "e": "cruiser"}, {"b": 0, "e": 1},
               {"b": ((500.0, 500.0), 0.0), "e": ((1500.0, 500.0), math.pi)},
               intercept_range=0.0)
    w = env._world
    b = w.ships["b"]
    b.ciws_missile_p = 1.0
    w.missiles.append(Missile(901, "e", "missile", 750.0, 500.0, math.pi, 190.0, 2.0, 10.0,
                              target="b"))
    env._tick(_hold_all(env))
    kills = [e for e in w.event_log if e["type"] == "ciws_kill" and e.get("missile") == 901]
    assert kills and not [m for m in w.missiles if m.id == 901]
    w.missiles.append(Missile(902, "e", "nuke", 760.0, 500.0, math.pi, 190.0, 2.0, 10.0,
                              target="b"))
    env._tick(_hold_all(env))
    det = [e for e in w.event_log if e["type"] == "nuke_detonation"]
    assert det and det[0]["how"] == "intercepted"


def test_torpedo_iff_holds_a_launch_at_a_friend():
    env = _env({"b": "battleship", "f": "supply", "e": "patrol"}, {"b": 0, "f": 0, "e": 1},
               {"b": ((500.0, 500.0), 0.0), "f": ((500.0, 800.0), 0.0),
                "e": ((1500.0, 1500.0), 0.0)})
    w = env._world
    _quiet(w, "f", "e")
    b = w.ships["b"]
    b.turret = math.pi / 2                                # tubes towards the friend (+y)
    act = {a: HOLD for a in w.ships}
    act["b"] = np.array([1, 1, 1, 0, 0, 1, 0])
    env._tick(act)
    assert not w.torpedoes
    assert [e for e in w.event_log if e["type"] == "torpedo_hold"]
    w.ships["f"].x = 100.0
    w.invalidate()
    env._tick(act)
    assert w.torpedoes
