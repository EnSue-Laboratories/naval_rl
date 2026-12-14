"""鹈鹕号 in 缉私 zone defence (wpd 2026-12-13): swarm-aware plane targeting
(attack planes on skiffs, anti-ship on the most urgent mothership), attack
planes' bomb IFF hold and opportunistic strafing, and the smuggle-mode
scripted carrier captain."""
import math

import numpy as np

from naval.config import MatchConfig
from naval.env import NavalParallelEnv
from naval.scripted import SMUG_CV_KEEP, SMUG_CV_X, scripted_env
from naval.world import Plane

HOLD = np.array([1, 1, 1, 0, 0, 0, 0])
ZONE = (300.0, 1000.0, 170.0)


def _cfg(**kw):
    for k, v in dict(fire_chance=0.0, detonation_chance=0.0, part_damage=False,
                     shaping=False, map_size=2000.0, sam_p_air=0.0, plane_ciws_p=0.0,
                     plane_mg_p=0.0, plane_flak_p=0.0).items():
        kw.setdefault(k, v)
    return MatchConfig(**kw)


def _env(spec, cfg=None, smuggle=None):
    """``spec``: agent -> (class, team, x, y, heading)."""
    agents = list(spec)
    env = NavalParallelEnv(cfg or _cfg(), record_replays=False, agents=agents)
    opt = {"classes": {a: v[0] for a, v in spec.items()},
           "teams": {a: v[1] for a, v in spec.items()},
           "spawns": {a: ((v[2], v[3]), v[4]) for a, v in spec.items()}}
    if smuggle:
        opt["smuggle"] = smuggle
    env.reset(seed=4, options=opt)
    return env


def _plane(w, owner, x, y, heading, loadout="attack", target="", missiles=2, gun=24):
    w._plane_id += 1
    p = Plane(w._plane_id, owner, "strike", x, y, heading, w.cfg.plane_speed,
              state="out", loadout=loadout, target=target, tx=x, ty=y,
              missiles=missiles, fuel=1e9, gun=gun)
    w.planes.append(p)
    return p


def _ev(w, typ):
    return [e for e in w.event_log if e["type"] == typ]


SPEC = {"cv": ("carrier", 0, 500.0, 1000.0, 0.0),
        "m_near_cv": ("smuggler", 1, 900.0, 1600.0, math.pi),   # nearest the carrier
        "m_urgent": ("smuggler", 1, 700.0, 1150.0, math.pi),    # nearest the zone
        "sk": ("skiff", 1, 1200.0, 1000.0, math.pi)}


def test_swarm_targeting_only_in_smuggle_mode():
    env = _env(SPEC)
    w = env._world
    assert w.smuggle_zone is None
    stock = w.air_target("cv", lo="attack")
    assert stock == "m_urgent"                      # stock: nearest to the carrier
    w.smuggle_zone = ZONE
    assert w.air_target("cv", lo="attack") == "sk"           # 30 mm: the skiff
    assert w.air_target("cv", lo="antiship") == "m_urgent"   # missiles: most urgent
    assert w.air_target("cv", lo="torpedo") == "m_urgent"
    w.ships["sk"].dead = True                       # no skiff: attack planes fall back
    assert w.air_target("cv", lo="attack") in ("m_urgent", "m_near_cv")


def test_env_sets_zone_in_smuggle_mode_but_not_in_duel():
    sp = {"cv": ("carrier", 0, 500.0, 1000.0, 0.0), "s0": ("smuggler", 1, 1500.0, 1000.0, 0.0)}
    sm = {"team": 1, "ships": {"s0": 0.0}, "skiffs": [], "zone": ZONE}
    assert _env(sp, smuggle=sm)._world.smuggle_zone == ZONE
    assert _env(sp, smuggle=dict(sm, duel=True))._world.smuggle_zone is None


def test_attack_plane_holds_bombs_near_a_friendly_hull_but_strafes():
    cfg = _cfg(intercept_p=0.0)
    env = _env({"cv": ("carrier", 0, 200.0, 200.0, 0.0),
                "bb": ("target", 0, 1000.0, 1000.0, math.pi / 2),   # unarmed friendly
                "sk": ("skiff", 1, 1030.0, 1000.0, math.pi / 2)}, cfg=cfg)
    w = env._world
    w.smuggle_zone = ZONE
    p = _plane(w, "cv", 600.0, 1000.0, 0.0, target="sk")
    for _ in range(80):
        w.ships["sk"].vx = w.ships["sk"].vy = 0.0
        env.step({a: HOLD for a in env.agents})
        if p not in w.planes:
            break
    assert _ev(w, "bomb_iff_hold") and not _ev(w, "bomb_drop")
    assert [e for e in _ev(w, "strafe") if e["on"] == "sk"]
    assert not [e for e in _ev(w, "hit") if e.get("by") == "cv" and e.get("on") == "bb"]


def test_attack_plane_keeps_strafing_the_swarm():
    env = _env({"cv": ("carrier", 0, 600.0, 1000.0, 0.0),      # skiffs on its radar
                **{f"k{i}": ("skiff", 1, 1200.0 + 70.0 * (i % 3), 900.0 + 90.0 * i, math.pi)
                   for i in range(5)}})
    w = env._world
    w.smuggle_zone = ZONE
    p = _plane(w, "cv", 700.0, 1000.0, 0.0, target="k0", missiles=0)
    for _ in range(700):
        env.step({a: HOLD for a in env.agents})
        if p.state == "home" or p not in w.planes:
            break
    hit = {e["on"] for e in _ev(w, "strafe")}
    dead = [k for k in w.ships if k.startswith("k") and w.ships[k].dead]
    assert len(hit) >= 2 and len(dead) >= 2        # more than one skiff per sortie
    assert p.passes <= w.SMUGGLE_MAX_PASSES


def test_smuggle_carrier_captain_stays_back_and_picks_loadouts():
    sp = {"f0": ("carrier", 0, 300.0, 1000.0, 0.0),
          "s0": ("smuggler", 1, 1500.0, 1000.0, math.pi),
          "k0": ("skiff", 1, 1980.0, 20.0, math.pi)}
    # the mothership puts its skiff out at once (first launch), then no more
    # (old 8 s catapult cadence: with 2 s the mothership is sunk in the first
    # 20 s, before the close-aboard check below)
    env = _env(sp, cfg=_cfg(action_repeat=5, plane_launch_s=8.0),
               smuggle={"team": 1, "ships": {"s0": 0.0}, "skiffs": ["k0"],
                        "zone": ZONE, "launch_every": 1e9, "launch_n": 1})
    w = env._world
    memo = {}
    cv = w.ships["f0"]
    hold = {"s0": HOLD, "k0": HOLD}
    for _ in range(40):                                  # 20 s
        env.step({"f0": scripted_env(env, "f0", memo), **hold})
    # attack planes for the skiff, anti-ship missiles for the mothership
    assert cv.air_launched.get("attack", 0) >= 4 and cv.air_launched.get("antiship", 0) >= 4
    for p in w.planes:
        if p.kind == "strike" and p.loadout == "antiship":
            assert p.target == "s0"
        elif p.kind == "strike" and p.state == "out" and not w.ships["k0"].dead:
            assert p.target == "k0"
    assert SMUG_CV_X[0] - 20.0 <= cv.x <= SMUG_CV_X[1] + 20.0
    # an enemy close aboard (held in place, made unsinkable): the carrier
    # leaves its forward station and opens the range
    s = w.ships["s0"]
    s.hp = s.max_hp = 1e9
    ex, ey = cv.x + 250.0, cv.y
    d0 = 250.0
    for _ in range(40):                                  # 20 s
        s.x, s.y, s.vx, s.vy = ex, ey, 0.0, 0.0
        env.step({"f0": scripted_env(env, "f0", memo), **hold})
    assert memo["station"][0] < ex - SMUG_CV_KEEP + 60.0
    assert math.hypot(ex - cv.x, ey - cv.y) > d0 + 80.0
