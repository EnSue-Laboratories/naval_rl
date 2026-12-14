"""鹈鹕号 aircraft carrier (wpd 2026-12-13): hull stats, scripted 小鹈鹕 strike
planes (launch cadence, standoff release, return + rearm, bingo fuel, recall),
anti-air (planes shot down are gone), the AEW plane's full-map sight, obs v12
and the scripted carrier captain."""
import math

import numpy as np
import pytest

from naval.config import MatchConfig
from naval.env import OBS_DIM, OBS_DIM_V11, OBS_DIM_V12, NavalParallelEnv, _AIR_BASE
from naval.ships import get_class, knots_to_px
from naval.world import Plane

HOLD = np.array([1, 1, 1, 0, 0, 0, 0])
STRIKE = np.array([1, 1, 1, 0, 0, 0, 1])
RECALL = np.array([1, 1, 1, 0, 0, 0, 2])


def _cfg(**kw):
    for k, v in dict(fire_chance=0.0, detonation_chance=0.0, part_damage=False,
                     shaping=False, map_size=3000.0, timeout_s=2000.0).items():
        kw.setdefault(k, v)
    return MatchConfig(**kw)


def _env(other="target", gap=1200.0, cfg=None, seed=5, **opt):
    """ship_0 = 鹈鹕号 (west), ship_1 = ``other`` (east), ``gap`` px apart."""
    env = NavalParallelEnv(cfg or _cfg(), record_replays=False)
    o = {"classes": {"ship_0": "carrier", "ship_1": other}, "gap": gap}
    o.update(opt)
    env.reset(seed=seed, options=o)
    return env


def _run(env, n, a0=HOLD, a1=HOLD):
    for _ in range(n):
        if not env.agents:
            break
        env.step({"ship_0": a0, "ship_1": a1})


def _ev(env, typ):
    return [e for e in env._world.event_log if e["type"] == typ]


def _book(s, w, a="ship_0"):
    """deck ready + rearming + strike planes airborne + lost (= the air wing)."""
    up = sum(1 for p in w.planes if p.owner == a and p.kind == "strike")
    return s.deck_ready + len(s.rearm) + up + s.planes_lost


def test_carrier_stats():
    sc = get_class("carrier")
    st = sc.stats(MatchConfig())
    assert sc.display_name == "鹈鹕号" and sc.en_name == "Pelican"
    assert st["max_hp"] == 1800.0 and st["turn_rate"] == 0.5
    assert st["thrust"] / MatchConfig().drag == pytest.approx(knots_to_px(30.0))
    assert st["hull_half_len"] == 75.0 > get_class("battleship").hull_half_len
    assert st["hull_beam"] == 20.0 and st["radar_range"] == 900.0
    assert st["gun_mounts"] == () and st["vls_cells"] == 0 and not st["torpedo_tubes"]
    assert st["ciws"] == 4 and st["ciws_missile_p"] == 0.3 and len(st["mg_mounts"]) == 8
    assert st["air_wing"] == 240 and st["catapults"] == 4 and st["aew"]
    for other in ("battleship", "cruiser", "submarine", "destroyer", "supply", "patrol"):
        c = get_class(other)
        assert c.air_wing == 0 and not c.aew


def test_aew_full_map_surface_sight_and_relaunch():
    env = _env("battleship", gap=1800.0)
    w = env._world
    cv = w.ships["ship_0"]
    assert not w.can_see("ship_0", "ship_1")          # 1800 px: beyond the 900 radar
    _run(env, 1)
    aew = [p for p in w.planes if p.kind == "aew"]
    assert len(aew) == 1 and cv.aew_up and _ev(env, "aew_launch")
    assert w.can_see("ship_0", "ship_1")              # the AEW link sees it
    obs, *_ = env.step({"ship_0": HOLD, "ship_1": HOLD})
    assert obs["ship_0"][12] == 1.0 and obs["ship_0"][_AIR_BASE + 5] == 1.0
    _run(env, 20)
    p = aew[0]
    assert math.hypot(p.x - cv.x, p.y - cv.y) < w.cfg.aew_orbit_r + 60.0   # orbits close
    # shot down -> radar only, a new AEW 120 s later
    w._plane_lost(p, "shot", "ship_1", "sam", [])
    w.planes.remove(p)
    w.invalidate()
    assert not cv.aew_up and not w.can_see("ship_0", "ship_1")
    _run(env, int(w.cfg.aew_relaunch_s * 10) - 5)
    assert not cv.aew_up
    _run(env, 10)
    assert cv.aew_up and len(_ev(env, "aew_launch")) == 2


def test_aew_does_not_see_a_submerged_sub():
    env = _env("submarine", gap=1500.0, submerged={"ship_1": True})
    _run(env, 2, HOLD, np.array([1, 1, 1, 0, 1, 0, 0]))     # fire = 1: stay submerged
    w = env._world
    assert w.ships["ship_0"].aew_up and w.ships["ship_1"].submerged
    assert not w.can_see("ship_0", "ship_1")
    w.ships["ship_1"].submerged = False
    w.invalidate()
    assert w.can_see("ship_0", "ship_1")


def test_launch_cadence_four_catapults_every_2s():
    """wpd 2026-12-13: catapult interval 8 -> 2 s (4 planes per 2 s)."""
    env = _env("target", gap=1200.0)
    w = env._world
    cv = w.ships["ship_0"]
    assert w.cfg.plane_launch_s == 2.0
    _run(env, 5, STRIKE)
    assert sum(len(e["planes"]) for e in _ev(env, "plane_launch")) == 4
    assert cv.deck_ready == 236
    _run(env, 10, STRIKE)                              # 1.5 s after the first: still 4
    assert len(_ev(env, "plane_launch")) == 1
    _run(env, 10, STRIKE)                              # 2 s after the first: 4 more
    assert len(_ev(env, "plane_launch")) == 2 and cv.deck_ready == 232
    _run(env, 40, STRIKE)                              # 4 and 6 s after the first: 8 more
    assert len(_ev(env, "plane_launch")) == 4 and cv.deck_ready == 224
    assert _book(cv, w) == 240


def test_launch_cadence_old_8s_interval_still_configurable():
    env = _env("target", gap=1200.0, cfg=_cfg(plane_launch_s=8.0))
    w = env._world
    cv = w.ships["ship_0"]
    _run(env, 5, STRIKE)
    assert sum(len(e["planes"]) for e in _ev(env, "plane_launch")) == 4
    _run(env, 70, STRIKE)                              # 7.5 s: still 4
    assert len(_ev(env, "plane_launch")) == 1
    _run(env, 10, STRIKE)                              # 8 s after the first: 4 more
    assert len(_ev(env, "plane_launch")) == 2 and cv.deck_ready == 232
    assert _book(cv, w) == 240


def test_launch_interval_env_override(monkeypatch):
    monkeypatch.setenv("NAVAL_PLANE_LAUNCH_S", "4")
    assert MatchConfig().plane_launch_s == 4.0
    monkeypatch.delenv("NAVAL_PLANE_LAUNCH_S")
    assert MatchConfig().plane_launch_s == 2.0


def test_no_launch_on_hold_or_out_of_strike_radius():
    env = _env("target", gap=1200.0)
    _run(env, 30, HOLD)
    assert not _ev(env, "plane_launch")
    env = _env("target", gap=2200.0)                   # beyond the ~1240 px strike radius
    w = env._world
    assert w.strike_radius() < 2200.0
    _run(env, 30, STRIKE)
    assert w.can_see("ship_0", "ship_1") and not _ev(env, "plane_launch")


def test_release_at_standoff_return_land_and_rearm():
    cfg = _cfg()
    env = _env("target", gap=1200.0, cfg=cfg)
    w = env._world
    cv = w.ships["ship_0"]
    _run(env, 1, STRIKE)
    first = set(_ev(env, "plane_launch")[0]["planes"])
    _run(env, 300, HOLD)                               # no more launches
    rel = [e for e in _ev(env, "missile_launch") if e.get("plane") in first]
    assert len(rel) == 4 * cfg.plane_missiles          # 2 missiles per plane
    t = w.ships["ship_1"]
    for e in rel:
        d = math.hypot(e["x"] - t.x, e["y"] - t.y)
        assert 300.0 < d <= cfg.plane_standoff + 5.0   # outside the Phalanx's 300 px
    hits = [e for e in _ev(env, "hit") if e.get("weapon") == "air_missile"]
    assert hits and all(e["by"] == "ship_0" for e in hits)
    landed = {e["plane"] for e in _ev(env, "plane_land")}
    assert first <= landed and cv.planes_lost == 0
    assert len(cv.rearm) + cv.deck_ready == 240
    assert all(p.kind == "aew" for p in w.planes)
    _run(env, int(cfg.plane_rearm_s * 10) + 5, HOLD)
    assert cv.deck_ready == 240 and not cv.rearm


def test_bingo_fuel_turns_home_without_release():
    cfg = _cfg(plane_range=1600.0)
    env = _env("target", gap=1000.0, cfg=cfg)
    w = env._world
    assert w.strike_radius() > 1000.0                  # launch allowed ...
    _run(env, 1, STRIKE)
    w.ships["ship_1"].x += 700.0                       # ... then the target is far away
    w.invalidate()
    _run(env, 250, HOLD)
    assert _ev(env, "plane_bingo")
    assert not [e for e in _ev(env, "missile_launch") if "plane" in e]
    assert not _ev(env, "plane_lost") and w.ships["ship_0"].planes_lost == 0
    assert len(_ev(env, "plane_land")) == 4


def test_recall_brings_strike_planes_home_armed():
    env = _env("target", gap=1150.0, cfg=_cfg(plane_launch_s=8.0))   # one launch in 3 s
    w = env._world
    _run(env, 30, STRIKE)
    _run(env, 2, RECALL)
    assert all(p.state == "home" for p in w.planes if p.kind == "strike")
    _run(env, 200, RECALL)
    assert not [e for e in _ev(env, "missile_launch") if "plane" in e]
    assert len(_ev(env, "plane_land")) == 4 and not _ev(env, "plane_launch")[1:]


def test_planes_shot_down_are_lost_for_the_match(prerefit2):
    env = _env("battleship", gap=1200.0)
    w = env._world
    cv, bb = w.ships["ship_0"], w.ships["ship_1"]
    # 20 strike planes parked right over the battleship (Phalanx / Gatlings / SAM range)
    for k in range(20):
        w._plane_id += 1
        w.planes.append(Plane(w._plane_id, "ship_0", "strike", bb.x - 150.0 + 5 * k,
                              bb.y + 100.0, 0.0, 150.0, state="home", missiles=0))
        cv.deck_ready -= 1
    _run(env, 30, HOLD)
    down = _ev(env, "plane_down")
    assert down and cv.planes_lost == len([e for e in down if e["kind"] == "strike"])
    assert {e["weapon"] for e in down} <= {"ciws", "mg", "flak", "sam"}
    assert {e["weapon"] for e in down}
    gone = {e["plane"] for e in down}
    assert not gone & {p.id for p in w.planes}
    _run(env, 400, HOLD)
    assert not gone & {e["plane"] for e in _ev(env, "plane_land")}
    assert _book(cv, w) == 240 and cv.deck_ready + len(cv.rearm) == 240 - cv.planes_lost


def test_planes_lost_when_the_carrier_sinks():
    env = _env("target", gap=1200.0)
    w = env._world
    _run(env, 20, STRIKE)
    cv = w.ships["ship_0"]
    up = sum(1 for p in w.planes if p.kind == "strike")
    assert up == 4
    cv.hp, cv.dead = 0.0, True
    w.step({"ship_0": HOLD, "ship_1": HOLD})
    assert not w.planes and cv.planes_lost == 4 and len(_ev(env, "plane_lost")) == 5


def test_obs_v12_carrier_features_and_compat(prerefit2):
    assert OBS_DIM_V12 == OBS_DIM_V11 + 12 == 259 and OBS_DIM == OBS_DIM_V12 + 6 == 265
    env = _env("battleship", gap=1200.0)
    obs, *_ = env.step({"ship_0": STRIKE, "ship_1": HOLD})
    o0, o1 = obs["ship_0"], obs["ship_1"]
    assert o0.shape == (OBS_DIM,)
    assert o0[_AIR_BASE] == 1.0 and o0[_AIR_BASE + 1] == pytest.approx(236 / 240)
    assert o0[_AIR_BASE + 3] == pytest.approx(4 / 240) and o0[_AIR_BASE + 4] == 0.0
    assert o0[_AIR_BASE + 5] == 1.0 and o0[_AIR_BASE + 6] > 0.9
    assert o0[_AIR_BASE + 9] == 1.0 and o0[_AIR_BASE + 10] == o0[_AIR_BASE + 11] == 0.0
    assert np.all(o1[_AIR_BASE:_AIR_BASE + 7] == 0.0)   # the battleship has no air wing
    assert np.all(o1[_AIR_BASE + 9:OBS_DIM_V12] == 0.0)
    _run(env, 60, STRIKE)
    obs, *_ = env.step({"ship_0": STRIKE, "ship_1": HOLD})
    assert obs["ship_1"][_AIR_BASE + 7] > 0.0 and obs["ship_1"][_AIR_BASE + 8] > 0.0
    torch = pytest.importorskip("torch")
    from train.train_ppo import ActorCritic, adapt_state_dict
    new = ActorCritic()
    dst = new.state_dict()
    old = {k: v.clone() for k, v in dst.items()}
    for k in ("trunk.0.weight", "v_trunk.0.weight"):
        old[k] = torch.randn(256, OBS_DIM_V11)           # a 247-input (v11) checkpoint
    fitted, _ = adapt_state_dict(old, dst)
    new.load_state_dict(fitted)
    assert torch.equal(fitted["trunk.0.weight"][:, :OBS_DIM_V11], old["trunk.0.weight"])
    assert torch.all(fitted["trunk.0.weight"][:, OBS_DIM_V11:] == 0)


def test_replay_records_planes_and_air_state(tmp_path):
    env = NavalParallelEnv(_cfg(timeout_s=12.0, plane_launch_s=8.0), record_replays=True,
                           replays_dir=str(tmp_path))
    env.reset(seed=1, options={"classes": {"ship_0": "carrier", "ship_1": "target"},
                               "gap": 1200.0})
    _run(env, 200, STRIKE)
    import json
    rep = json.loads(open(env.last_replay_path).read())
    tk = rep["ticks"][50]
    assert tk["planes"] and {pl[2] for pl in tk["planes"]} == {"a", "s"}
    air = next(s for s in tk["ships"] if s["agent"] == "ship_0")["air"]
    assert air[0] == 236 and air[3] == 1
    assert rep["agents"]["ship_0"]["class"] == "carrier"


def test_scripted_carrier_kites_and_strikes_a_hunting_battleship(prerefit2):
    from naval.scripted import bb_hunter_env, carrier_captain_env
    cfg = _cfg(fire_chance=0.25, detonation_chance=0.03, part_damage=True)
    env = _env("battleship", gap=1800.0, cfg=cfg, seed=11)
    w = env._world
    memo = ({}, {})
    dmin = 1e9
    for k in range(900):
        if not env.agents:
            break
        if k % 5 == 0:
            a0 = carrier_captain_env(env, "ship_0", memo[0])
            a1 = bb_hunter_env(env, "ship_1", memo[1])
        env.step({"ship_0": a0, "ship_1": a1})
        s0, s1 = w.ships["ship_0"], w.ships["ship_1"]
        dmin = min(dmin, math.hypot(s0.x - s1.x, s0.y - s1.y))
    assert dmin > 1000.0                               # never inside the BB's 800 px reach
    assert w.ships["ship_1"].hp < w.ships["ship_1"].max_hp
    assert w.ships["ship_0"].hp == w.ships["ship_0"].max_hp


def test_viewer_draws_carrier_and_planes(tmp_path):
    pygame = pytest.importorskip("pygame")
    import json
    import os
    import sys
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    env = NavalParallelEnv(_cfg(timeout_s=10.0), record_replays=True, replays_dir=str(tmp_path))
    env.reset(seed=1, options={"classes": {"ship_0": "carrier", "ship_1": "battleship"},
                               "gap": 1200.0})
    _run(env, 200, STRIKE)
    rep = json.loads(open(env.last_replay_path).read())
    sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1] / "viewer"))
    import replay_viewer
    pygame.init()
    screen = pygame.display.set_mode((replay_viewer.WIN_W, replay_viewer.WIN_H))
    v = replay_viewer.Viewer(rep)
    v.i = 60
    v.cam = (800.0, 800.0)
    v.draw(screen, replay_viewer.WIN_W / 1500.0)
    assert v.plane_hist


# ---------------------------------------------------------------------------
# phase 2: anti-sub and fighter loadouts
# ---------------------------------------------------------------------------
ASW_SEL = np.array([1, 1, 1, 0, 0, 0, 5])
FTR_SEL = np.array([1, 1, 1, 0, 0, 0, 6])
SUB_DOWN = np.array([1, 1, 1, 0, 1, 0, 0])      # submarine: fire = 1 = stay submerged


def test_loadout_select_and_obs_one_hot():
    env = _env("target", gap=1200.0)
    w = env._world
    cv = w.ships["ship_0"]
    obs, *_ = env.step({"ship_0": ASW_SEL, "ship_1": HOLD})
    assert cv.air_loadout == "asw" and not _ev(env, "plane_launch")   # selecting is not launching
    assert obs["ship_0"][_AIR_BASE + 10] == 1.0 and obs["ship_0"][_AIR_BASE + 9] == 0.0
    env.step({"ship_0": STRIKE, "ship_1": HOLD})
    ev = _ev(env, "plane_launch")
    assert ev and ev[0]["loadout"] == "asw" and len(ev[0]["planes"]) == 4
    assert all(p.missiles == w.cfg.plane_asw_charges and p.fuel == w.cfg.plane_asw_range
               for p in w.planes if p.kind == "strike")
    obs, *_ = env.step({"ship_0": FTR_SEL, "ship_1": HOLD})
    assert cv.air_loadout == "fighter" and obs["ship_0"][_AIR_BASE + 11] == 1.0


def test_asw_planes_find_share_and_bomb_a_submerged_sub():
    env = _env("submarine", gap=700.0, submerged={"ship_1": True})
    w = env._world
    sub = w.ships["ship_1"]
    sub.quiet_speed = 0.0
    assert not w.can_see("ship_0", "ship_1")       # 700 px: beyond the carrier's 300 sonar
    env.step({"ship_0": ASW_SEL, "ship_1": SUB_DOWN})
    hp0 = sub.hp
    for _ in range(900):
        if not env.agents:
            break
        env.step({"ship_0": STRIKE, "ship_1": SUB_DOWN})
        if _ev(env, "air_dc_burst"):
            break
    con = _ev(env, "asw_contact")
    assert con and con[0]["on"] == "ship_1"
    assert _ev(env, "air_dc")
    _run(env, 30, STRIKE, SUB_DOWN)
    assert sub.hp < hp0 or sub.dead
    hits = [e for e in _ev(env, "hit") if e.get("weapon") == "air_dc"]
    assert hits and hits[0]["by"] == "ship_0"


def test_asw_contact_lets_the_carrier_see_the_sub_then_ages_out():
    env = _env("submarine", gap=1200.0, submerged={"ship_1": True})
    w = env._world
    _run(env, 2, HOLD, SUB_DOWN)
    assert not w.can_see("ship_0", "ship_1")
    w.air_spot[0] = {"ship_1": w.t + 3.0}
    assert w.can_see("ship_0", "ship_1")
    assert not w.can_see("ship_1", "ship_0") or w.ships["ship_1"].sonar_range >= 1200.0
    _run(env, 40, HOLD, SUB_DOWN)
    assert not w.can_see("ship_0", "ship_1") and not w.air_spot.get(0)


def test_torpedo_datum_backtracks_to_the_launch_point():
    from naval.world import Torpedo
    env = _env("submarine", gap=1500.0, submerged={"ship_1": True})
    w = env._world
    cv = w.ships["ship_0"]
    w._torp_id += 1
    tp = Torpedo(w._torp_id, "ship_1", cv.x + 250.0, cv.y, math.pi, 30.0, run=900.0)
    w.torpedoes.append(tp)
    env.step({"ship_0": HOLD, "ship_1": SUB_DOWN})
    dx, dy, _ = w.sub_datum[0]
    assert dx == pytest.approx(cv.x + 250.0 - 30.0 * 0.1 + 900.0 + 3.0, abs=8.0)
    assert dy == pytest.approx(cv.y, abs=1.0)
    x, y = w._asw_station("ship_0", cv)                  # anti-sub planes go there
    assert math.hypot(x - dx, y - dy) <= 151.0


def test_fighters_shoot_down_enemy_strike_planes():
    cfg = _cfg()
    env = NavalParallelEnv(cfg, record_replays=False)
    env.reset(seed=4, options={"classes": {"ship_0": "carrier", "ship_1": "carrier"},
                               "gap": 1150.0})
    w = env._world
    env.step({"ship_0": FTR_SEL, "ship_1": HOLD})
    for _ in range(140):
        env.step({"ship_0": STRIKE, "ship_1": STRIKE if w.t > 4.0 else HOLD})
    aam = [e for e in _ev(env, "aa_fire") if e["weapon"] == "aam"]
    assert aam and all(e["agent"] == "ship_0" for e in aam)
    downs = [e for e in _ev(env, "plane_down") if e.get("weapon") == "aam"]
    assert downs and all(e["agent"] == "ship_1" and e["by"] == "ship_0" for e in downs)
    assert w.ships["ship_1"].planes_lost == len([e for e in downs if e["kind"] == "strike"])
    for p in w.planes:
        if p.loadout == "fighter":
            assert p.missiles >= 0


def test_scripted_carrier_switches_to_asw_against_a_sub():
    from naval.scripted import carrier_captain_env
    env = _env("submarine", gap=1500.0, submerged={"ship_1": True})
    memo = {}
    acts = []
    for k in range(40):
        a = carrier_captain_env(env, "ship_0", memo)
        acts.append(int(a[6]))
        env.step({"ship_0": a, "ship_1": SUB_DOWN})
    assert acts[0] == 5 and 1 in acts                       # select anti-sub, then launch
    assert all(e["loadout"] == "asw" for e in _ev(env, "plane_launch"))
