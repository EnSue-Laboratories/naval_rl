"""Modernization round 2 ("refit2", wpd 2026-12-13): ship-to-air missiles on
狗子号 / 小狗子号 (area defence) / 柯基号, the 柯基号 ASW helicopter, the
鹈鹕号 torpedo-bomber and attack-plane loadouts, obs v13 and the
``ships.set_refit2`` switch (off = the classes exactly as before)."""
import dataclasses
import math

import numpy as np
import pytest

from naval import ships
from naval.config import MatchConfig
from naval.env import OBS_DIM, OBS_DIM_V12, NavalParallelEnv, _R2_BASE
from naval.ships import REFIT2_EXTRAS, get_class
from naval.world import Missile, Plane

HOLD = np.array([1, 1, 1, 0, 0, 0, 0])
DIVE = {"sub": np.array([1, 1, 1, 0, 1, 0, 0])}      # a submarine's fire = stay submerged


def _cfg(**kw):
    for k, v in dict(fire_chance=0.0, detonation_chance=0.0, part_damage=False,
                     shaping=False, map_size=4000.0, timeout_s=2000.0).items():
        kw.setdefault(k, v)
    return MatchConfig(**kw)


def _env(spec, cfg=None, seed=3):
    """``spec``: agent -> (class, team, x, y, heading)."""
    agents = list(spec)
    env = NavalParallelEnv(cfg or _cfg(), record_replays=False, agents=agents)
    env.reset(seed=seed, options={
        "classes": {a: v[0] for a, v in spec.items()},
        "teams": {a: v[1] for a, v in spec.items()},
        "spawns": {a: ((v[2], v[3]), v[4]) for a, v in spec.items()}})
    return env


def _step(env, n=1, acts=None):
    for _ in range(n):
        if not env.agents:
            break
        env.step({a: (acts or {}).get(a, HOLD) for a in env.agents})


def _ev(w, typ, **match):
    return [e for e in w.event_log if e["type"] == typ
            and all(e.get(k) == v for k, v in match.items())]


def _plane(w, owner, x, y, heading, kind="strike", loadout="antiship", target="",
           missiles=2, gun=0, speed=None):
    w._plane_id += 1
    p = Plane(w._plane_id, owner, kind, x, y, heading, speed or w.cfg.plane_speed,
              state="out", loadout=loadout, target=target, tx=x, ty=y, missiles=missiles,
              fuel=1e9, gun=gun)
    w.planes.append(p)
    return p


# ---------------------------------------------------------------- the switch
ADDED = {"sam_stock", "sam_range", "sam_launchers", "sam_area", "sam_name", "helo", "strike2"}


def test_refit2_stats():
    cfg = MatchConfig()
    bb = get_class("battleship").stats(cfg)
    assert (bb["sam_stock"], bb["sam_range"], bb["sam_launchers"]) == (32, 1200.0, 2)
    assert not bb["sam_area"] and bb["sam_name"] == "bb_sam"
    cr = get_class("cruiser").stats(cfg)
    assert (cr["sam_stock"], cr["sam_range"], cr["sam_area"]) == (64, 1500.0, True)
    assert cr["radar_range"] == 1000.0
    dd = get_class("destroyer").stats(cfg)
    assert (dd["sam_stock"], dd["sam_range"], dd["helo"]) == (16, 800.0, 1)
    assert get_class("carrier").stats(cfg)["strike2"]
    assert cfg.sam_speed == 400.0 and cfg.sam_p_air == 0.7 and cfg.sam_cooldown == 1.0


def test_refit2_only_adds_to_the_existing_kit():
    """wpd: SAMs / helo / loadouts are EXTRA. Every pre-existing stat of every
    class is unchanged by the switch, except the additions (and the
    cruiser's radar upgrade 1000 px); VLS cells, guns, tubes, ASW kit stay."""
    cfg = MatchConfig()
    on = {n: get_class(n).stats(cfg) for n in ships.SHIP_CLASSES if n != "patrol"}
    ships.set_refit2(False)
    try:
        off = {n: get_class(n).stats(cfg) for n in ships.SHIP_CLASSES if n != "patrol"}
    finally:
        ships.set_refit2(True)
    for n in on:
        changed = {k for k in on[n] if on[n][k] != off[n][k]}
        allowed = set(ADDED) | ({"radar_range"} if n == "cruiser" else set())
        assert changed <= allowed, (n, changed - allowed)
        for k in ADDED:                       # off: none of the additions
            assert not off[n][k] or k == "sam_name"
    cr, dd = on["cruiser"], on["destroyer"]
    assert cr["vls_cells"] == 90 and len(cr["torpedo_tubes"]) == 6 and cr["satellite"]
    assert dd["asw"] and dd["sonar_range"] == 600.0 and dd["decoys"] == 8 and dd["atts"] == 16
    assert dd["point_defense"] and dd["intercept_stock"] == 8 and len(dd["gun_mounts"]) == 2
    assert on["battleship"]["vls_cells"] == 64 and on["battleship"]["big_launchers"] == 2


def test_switch_off_restores_old_classes_and_keeps_refit_independent():
    ships.set_refit2(False)
    try:
        for n in ("battleship", "cruiser", "destroyer", "carrier"):
            c = get_class(n)
            assert c.sam_stock == 0 and c.helo == 0 and not c.strike2
        assert get_class("battleship") is ships.BATTLESHIP
        ships.set_refit(False)
        assert get_class("battleship") is ships.PRE_REFIT["battleship"]
        ships.set_refit(True)
    finally:
        ships.set_refit(True)
        ships.set_refit2(True)
    assert get_class("battleship") == dataclasses.replace(ships.BATTLESHIP,
                                                          **REFIT2_EXTRAS["battleship"])


def test_switch_off_carrier_cannot_pick_new_loadouts(prerefit2):
    env = _env({"cv": ("carrier", 0, 500, 2000, 0.0), "t": ("target", 1, 1500, 2000, 0.0)})
    w = env._world
    w._carrier_order(w.ships["cv"], 4, 1)
    assert w.ships["cv"].air_loadout == "antiship"
    _step(env, 30)
    assert not any(p.kind == "helo" for p in w.planes)


# ----------------------------------------------------------------------- SAM
def test_bb_sam_range_stock_and_launch_rate():
    env = _env({"bb": ("battleship", 0, 1000, 2000, 0.0),
                "cv": ("carrier", 1, 3500, 2000, math.pi)})
    w = env._world
    bb = w.ships["bb"]
    far = _plane(w, "cv", 1000 + 1250, 2000, math.pi, target="bb")
    _step(env, 1)
    assert not _ev(w, "sam_launch") and bb.sam_left == 32       # 1250 px: out of range
    w.planes.clear()
    for k in range(6):                                          # a raid inside 1200 px
        _plane(w, "cv", 1000 + 1100, 1900 + 40 * k, math.pi, target="bb", speed=1e-6)
    _step(env, 1)
    assert len(_ev(w, "sam_launch", weapon="bb_sam")) == 2      # 2 launchers ...
    _step(env, 9)                                               # ... then 1 s cooldown
    assert len(_ev(w, "sam_launch", weapon="bb_sam")) == 2
    _step(env, 1)
    assert len(_ev(w, "sam_launch", weapon="bb_sam")) == 4
    assert bb.sam_left == 28
    m = next(m for m in w.missiles if m.kind == "ssam")
    assert m.speed == 400.0 and m.p == 0.7


@pytest.mark.parametrize("p,kill", [(1.0, True), (0.0, False)])
def test_sam_kill_probability_vs_aircraft(p, kill):
    env = _env({"bb": ("battleship", 0, 1000, 2000, 0.0),
                "cv": ("carrier", 1, 3500, 2000, math.pi)}, cfg=_cfg(sam_p_air=p))
    w = env._world
    pl = _plane(w, "cv", 1700, 2000, math.pi, target="bb", missiles=0, speed=1e-6)
    _step(env, 25)
    shots = _ev(w, "aa_fire", weapon="bb_sam", plane=pl.id)
    assert shots and shots[0]["kill"] is kill
    assert (pl not in w.planes) is kill
    if kill:
        assert _ev(w, "plane_down", weapon="bb_sam") and w.ships["cv"].planes_lost == 1


def test_sam_aircraft_first_then_missiles_and_stock_runs_out():
    env = _env({"bb": ("battleship", 0, 1000, 2000, 0.0),
                "cv": ("carrier", 1, 3500, 2000, math.pi)},
               cfg=_cfg(sam_p_missile=1.0, intercept_range=0.0))
    w = env._world
    bb = w.ships["bb"]
    bb.sam_cd = [0.0]                       # one launcher: one launch per second
    w._missile_id += 1
    msl = Missile(w._missile_id, "cv", "missile", 1900, 2100, math.pi, 1e-6, 0.0, 99.0,
                  target="bb")
    w.missiles.append(msl)
    pl = _plane(w, "cv", 1900, 1900, math.pi, target="bb", speed=1e-6)
    _step(env, 1)
    first = _ev(w, "sam_launch")
    assert len(first) == 1 and first[0].get("plane") == pl.id     # aircraft first
    w.planes.clear()
    _step(env, 15)
    second = _ev(w, "sam_launch")[1]
    _step(env, 30)
    assert second.get("missile") == msl.id                          # then the missile
    _step(env, 10)
    assert _ev(w, "intercept_kill", weapon="bb_sam", missile=msl.id)
    bb.sam_left = 0
    _plane(w, "cv", 1900, 1900, math.pi, target="bb", speed=1e-6)
    n = len(_ev(w, "sam_launch"))
    _step(env, 30)
    assert len(_ev(w, "sam_launch")) == n                           # stock empty


def test_cruiser_area_defence_covers_allies_destroyer_does_not():
    """A plane / missile going for an ally ~1000 px away (not heading at the
    SAM ship): the cruiser's area SAM engages it, a self-defence SAM does not."""
    for cls, area in (("cruiser", True), ("destroyer", False), ("battleship", False)):
        env = _env({"esc": (cls, 0, 1000, 1000, 0.0),
                    "ally": ("target", 0, 1000, 2400, 0.0),
                    "cv": ("carrier", 1, 3800, 3800, math.pi)},
                   cfg=_cfg(intercept_range=0.0))
        w = env._world
        # 760 px from the escort (inside every SAM range), flying north at the ally
        _plane(w, "cv", 1700, 1300, math.pi / 2, target="ally", speed=1e-6)
        _step(env, 1)
        assert bool(_ev(w, "sam_launch")) is area, cls
        w.planes.clear()
        w._missile_id += 1
        w.missiles.append(Missile(w._missile_id, "cv", "missile", 1700, 1300, math.pi / 2,
                                  1e-6, 0.0, 99.0, target="ally"))
        mid = w._missile_id
        _step(env, 12)
        assert bool(_ev(w, "sam_launch", missile=mid)) is area, cls


def test_cruiser_radar_and_area_sam_name():
    env = _env({"cr": ("cruiser", 0, 1000, 2000, 0.0),
                "cv": ("carrier", 1, 3500, 2000, math.pi)})
    w = env._world
    assert w.ships["cr"].radar_range == 1000.0 and w.ships["cr"].sam_area
    _plane(w, "cv", 1000 + 1450, 2000, math.pi, target="cr", speed=1e-6)
    _step(env, 1)
    assert _ev(w, "sam_launch", weapon="area_sam")                  # 1450 < 1500


def test_destroyer_short_range_sam():
    env = _env({"dd": ("destroyer", 0, 1000, 2000, 0.0),
                "cv": ("carrier", 1, 3500, 2000, math.pi)})
    w = env._world
    w.planes[:] = [p for p in w.planes if p.kind != "helo"]
    _plane(w, "cv", 1000 + 850, 2000, math.pi, target="dd", speed=1e-6)
    _step(env, 1)
    assert not _ev(w, "sam_launch", weapon="sr_sam")               # 850 > 800
    w.planes[:] = [p for p in w.planes if p.kind != "strike"]
    _plane(w, "cv", 1000 + 750, 2000, math.pi, target="dd", speed=1e-6)
    _step(env, 1)
    assert _ev(w, "sam_launch", weapon="sr_sam")
    assert w.ships["dd"].sam_left == 15


# ----------------------------------------------------- torpedo bomber / attack
def test_torpedo_bomber_drop_distance_flooding_and_loadout_select():
    env = _env({"cv": ("carrier", 0, 600, 2000, 0.0),
                "t": ("target", 1, 1500, 2000, 0.0)}, cfg=_cfg(torpedo_seek_turn=1.0))
    w = env._world
    cv = w.ships["cv"]
    a = {"cv": np.array([1, 1, 1, 1, 0, 0, 4])}                    # head 4 + level 1
    _step(env, 1, a)
    assert cv.air_loadout == "torpedo"
    _step(env, 1, {"cv": np.array([1, 1, 1, 0, 0, 0, 1])})
    launch = _ev(w, "plane_launch")
    assert launch and launch[0]["loadout"] == "torpedo"
    _step(env, 600, {"cv": np.array([1, 1, 1, 0, 0, 0, 0])})
    drops = _ev(w, "torpedo_launch", air=True)
    assert drops
    t = w.ships["t"]
    for d in drops[:4]:
        assert math.hypot(d["x"] - t.x, d["y"] - t.y) <= 300.0 + 30.0   # target crawls 10 kn
    hits = [e for e in _ev(w, "hit") if e.get("weapon") == "air_torpedo"]
    assert hits and hits[0]["damage"] == pytest.approx(300.0)
    assert _ev(w, "part_damage", part="flooding")
    assert cv.air_launched.get("torpedo", 0) >= 4


def test_air_torpedo_floods_at_its_rate_and_decoys_can_stop_it():
    env = _env({"cv": ("carrier", 0, 300, 300, 0.0),
                "t": ("target", 1, 2000, 2000, 0.0)})
    w = env._world
    from naval.world import Torpedo
    w._torp_id += 1
    w.torpedoes.append(Torpedo(w._torp_id, "cv", 1900, 2000, 0.0, 30.0, homing=True,
                               damage=300.0, max_run=600.0, flood=30.0, src="plane"))
    _step(env, 40)
    t = w.ships["t"]
    assert t.parts["flooding"] > 0.0 and t.flood_rate == 4.0
    hp = t.hp
    _step(env, 10)
    assert hp - t.hp == pytest.approx(4.0, abs=0.3)              # 4 HP/s, not 1.5
    # a battleship's decoys take air-dropped torpedoes like any other
    env = _env({"cv": ("carrier", 0, 300, 300, 0.0),
                "bb": ("battleship", 1, 2000, 2000, math.pi / 2)},
               cfg=_cfg(decoy_p=1.0, att_p=0.0))
    w = env._world
    w._torp_id += 1
    w.torpedoes.append(Torpedo(w._torp_id, "cv", 1700, 2000, 0.0, 30.0, homing=True,
                               damage=300.0, max_run=600.0, flood=30.0, src="plane"))
    _step(env, 150)
    assert _ev(w, "decoy") and _ev(w, "torpedo_end", reason="decoy")
    assert not _ev(w, "ciws_fire")                                  # Phalanx can't


def test_attack_plane_strafes_bombs_hits_parts_and_makes_two_passes():
    cfg = _cfg(plane_part_mg_p=1.0, plane_part_ciws_p=1.0, plane_part_radar_p=1.0,
               plane_bomb_spread=0.0, sam_p_air=0.0, plane_ciws_p=0.0, plane_mg_p=0.0,
               plane_flak_p=0.0, intercept_p=0.0)
    env = _env({"cv": ("carrier", 0, 300, 300, 0.0),
                "bb": ("battleship", 1, 2000, 2000, 0.0)}, cfg=cfg)
    w = env._world
    bb = w.ships["bb"]
    bb.sam_left = 0
    p = _plane(w, "cv", 1500, 2000, 0.0, loadout="attack", target="bb", missiles=2,
               gun=cfg.plane_gun_bursts)
    p.fuel = 1e9
    hp0 = bb.hp
    passes = []
    for _ in range(400):
        _step(env, 1)
        if p not in w.planes or p.state == "home":
            break
        passes.append(p.passes)
    cannon = [e for e in _ev(w, "hit") if e.get("weapon") == "cannon"]
    assert cannon and all(e["damage"] == pytest.approx(4.0) for e in cannon)   # 8 x belt 0.5
    assert 20.0 <= sum(e["damage"] for e in cannon) <= 100.0     # two passes of ~40
    assert max(passes) == 1 and p.state == "home" and p.passes == 2
    bombs = [e for e in _ev(w, "hit") if e.get("weapon") == "bomb"]
    assert len(_ev(w, "bomb_drop")) == 2 and len(bombs) == 2
    assert bombs[0]["damage"] == pytest.approx(200.0 * bb.heavy_armor)
    assert any(t > 0 for t in bb.mg_down) and bb.parts["radar"] > 0.0
    assert any(t > 30.0 for t in bb.ciws_left)
    parts = {e["part"] for e in _ev(w, "part_damage")}
    assert {"gatling", "phalanx", "radar"} <= parts
    assert hp0 - bb.hp > 300.0


def test_attack_plane_is_deadly_to_small_boats():
    cfg = _cfg(sam_p_air=0.0, plane_ciws_p=0.0, plane_mg_p=0.0, plane_flak_p=0.0)
    env = _env({"cv": ("carrier", 0, 300, 300, 0.0),
                "sk": ("skiff", 1, 2000, 2000, 0.0)}, cfg=cfg)
    w = env._world
    _plane(w, "cv", 1500, 2000, 0.0, loadout="attack", target="sk", missiles=0,
           gun=cfg.plane_gun_bursts)
    _step(env, 30)
    assert 60.0 <= 80.0 - w.ships["sk"].hp                        # one pass: ~70 of 80 HP
    _step(env, 150)
    assert w.ships["sk"].dead                                     # the second pass sinks it


# ------------------------------------------------------------- ASW helicopter
def test_helo_search_attack_return_rearm_relaunch():
    cfg = _cfg(helo_rearm_s=5.0)
    env = _env({"dd": ("destroyer", 0, 1000, 2000, 0.0),
                "sub": ("submarine", 1, 1350, 2000, 0.0)}, cfg=cfg)
    w = env._world
    dd, sub = w.ships["dd"], w.ships["sub"]
    sub.submerged = True
    sub.atts_left = sub.decoys_left = 0
    _step(env, 1, DIVE)
    helo = [p for p in w.planes if p.kind == "helo"]
    assert len(helo) == 1 and dd.helo_up and _ev(w, "helo_launch")
    assert helo[0].speed == 60.0
    found = None
    for _ in range(400):
        _step(env, 1, DIVE)
        if _ev(w, "asw_contact", helo=True) and found is None:
            found = helo[0]
            d = math.hypot(found.x - sub.x, found.y - sub.y)
            assert d <= cfg.helo_detect + 10.0
            assert "sub" in w.air_spot.get(dd.team, {}) and w.can_see("dd", "sub")
        if _ev(w, "helo_land"):
            break
    drops = _ev(w, "torpedo_launch", helo=True)
    assert len(drops) == 2
    assert _ev(w, "helo_land") and not dd.helo_up
    hits = [e for e in _ev(w, "hit") if e.get("weapon") == "helo_torpedo"]
    assert hits and hits[0]["damage"] == pytest.approx(120.0)
    n = len(_ev(w, "helo_launch"))
    _step(env, 60, DIVE)
    assert len(_ev(w, "helo_launch")) == n + 1                    # rearmed, up again


def test_helo_can_be_shot_down_and_is_gone():
    env = _env({"dd": ("destroyer", 0, 1000, 2000, 0.0),
                "bb": ("battleship", 1, 1700, 2000, math.pi)}, cfg=_cfg(sam_p_air=1.0))
    w = env._world
    _step(env, 80)
    dd = w.ships["dd"]
    assert dd.helo_lost and not dd.helo_up
    assert any(e.get("kind") == "helo" for e in _ev(w, "plane_down"))
    assert w.ships["dd"].planes_lost == 0
    _step(env, 400)
    assert len(_ev(w, "helo_launch")) == 1


# ------------------------------------------------------------- obs / captain
def test_obs_v13_features():
    assert OBS_DIM == OBS_DIM_V12 + 6 == 265
    env = _env({"dd": ("destroyer", 0, 1000, 2000, 0.0),
                "cv": ("carrier", 1, 3500, 2000, math.pi)})
    obs, *_ = env.step({"dd": HOLD, "cv": np.array([1, 1, 1, 2, 0, 0, 4])})
    w = env._world
    assert obs["dd"][_R2_BASE] == 1.0 and obs["dd"][_R2_BASE + 1] == 1.0     # SAMs, helo up
    assert obs["cv"][_R2_BASE] == 0.0 and obs["cv"][_R2_BASE + 5] == 1.0     # attack loadout
    w.ships["dd"].sam_left = 8
    w.ships["dd"].helo_up, w.ships["dd"].helo_lost = False, True
    obs, *_ = env.step({"dd": HOLD, "cv": HOLD})
    assert obs["dd"][_R2_BASE] == pytest.approx(0.5) and obs["dd"][_R2_BASE + 3] == 1.0


def test_scripted_carrier_switches_to_torpedo_and_attack_when_sams_are_gone():
    from naval.scripted import carrier_air_choice, strike_variant
    env = _env({"cv": ("carrier", 0, 1000, 2000, 0.0),
                "bb": ("battleship", 1, 2000, 2000, math.pi),
                "dd": ("destroyer", 1, 2000, 2600, math.pi)})
    w = env._world
    cv = w.ships["cv"]
    _step(env, 2)
    assert strike_variant(w, "cv", cv) == "antiship"              # 32 SAMs up: missiles
    w.ships["bb"].sam_left = 0
    w.ships["dd"].sam_left = 0
    assert strike_variant(w, "cv", cv) == "torpedo"               # big ship: torpedoes
    assert carrier_air_choice(w, "cv", cv) == (4, 1)
    cv.air_launched = {"torpedo": 4}
    assert strike_variant(w, "cv", cv) == "attack"                # 2 : 1 mix
    w.ships["bb"].dead = True
    w.invalidate()
    assert strike_variant(w, "cv", cv) == "attack"                # small ship: attack planes
