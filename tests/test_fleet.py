"""Multi-ship melee (fleet mode) and wave mode tests."""
import dataclasses
import math

import numpy as np
import pytest

from naval.config import MatchConfig
from naval.env import (ACTION_SHAPE, FLEET_SLOTS, OBS_DIM, NavalParallelEnv, _DIM_FLEET,
                       _FLEET_BASE)
from naval.world import Shell

HOLD = np.array([1, 1, 1, 0, 0, 0, 0])
N_ACT = len(ACTION_SHAPE)


def _quiet(**kw):
    kw.setdefault("fire_chance", 0.0)
    kw.setdefault("detonation_chance", 0.0)
    kw.setdefault("part_damage", False)
    kw.setdefault("ciws_surface_range", 0.0)
    return MatchConfig(**kw)


def _fleet(agents, classes, teams, cfg=None, spawns=None, waves=None, seed=1, **opt):
    env = NavalParallelEnv(cfg or _quiet(), record_replays=False, agents=agents)
    opts = {"classes": classes, "teams": teams}
    if spawns:
        opts["spawns"] = spawns
    if waves:
        opts["waves"] = waves
    opts.update(opt)
    obs, _ = env.reset(seed=seed, options=opts)
    return env, obs


def _kill(env, a):
    s = env._world.ships[a]
    s.hp, s.dead = 0.0, True
    env._world.invalidate()


def test_fleet_reset_spawns_obs_and_mirrored_fleet_block():
    agents = ["f0", "f1", "f2", "e0", "e1"]
    teams = {"f0": 0, "f1": 0, "f2": 0, "e0": 1, "e1": 1}
    classes = {"f0": "battleship", "f1": "cruiser", "f2": "supply",
               "e0": "patrol", "e1": "patrol"}
    env, obs = _fleet(agents, classes, teams)
    assert set(obs) == set(agents) and all(o.shape == (OBS_DIM,) for o in obs.values())
    w = env._world
    for a in agents:      # team 0 west, team 1 east; east ships see a mirrored world
        assert (w.ships[a].x < 500) == (teams[a] == 0)
        assert env._mirror[a] == (teams[a] == 1)
    # every ship has some ally / enemy in its fleet block
    o = obs["f0"]
    present = [o[_FLEET_BASE + _DIM_FLEET * k] for k in range(FLEET_SLOTS)]
    allies = [o[_FLEET_BASE + _DIM_FLEET * k + 1] for k in range(FLEET_SLOTS)]
    assert sum(present) >= 2 and sum(allies) == 2          # f1, f2 (always known)
    # mirroring: a west ally to the east-side e0 (its ally e1 north/south of it)
    oe = obs["e0"]
    b = _FLEET_BASE
    assert oe[b] == 1.0 and oe[b + 1] == 1.0                # e1, its ally
    assert abs(oe[b + 2]) < 1e-6                            # same x -> dx 0 either way


def test_1v1_obs_fleet_block_is_zero():
    env = NavalParallelEnv(_quiet(), record_replays=False)
    obs, _ = env.reset(seed=3)
    for o in obs.values():
        assert np.all(o[_FLEET_BASE:_FLEET_BASE + 28] == 0.0)


def test_primary_enemy_is_nearest_live_and_match_ends_only_when_a_team_is_gone():
    agents = ["f0", "f1", "e0", "e1"]
    teams = {"f0": 0, "f1": 0, "e0": 1, "e1": 1}
    classes = {a: "cruiser" for a in agents}
    sp = {"f0": ((200, 500), 0.0), "f1": ((200, 300), 0.0),
          "e0": ((600, 500), math.pi), "e1": ((900, 500), math.pi)}
    env, _ = _fleet(agents, classes, teams, spawns=sp)
    assert env._enemy_of("f0") == "e0"
    _kill(env, "e0")
    assert env._enemy_of("f0") == "e1"
    env.step({a: HOLD for a in agents})
    assert env.agents, "one enemy left: the match goes on"
    _kill(env, "e1")
    _, _, terms, _, info = env.step({a: HOLD for a in agents})
    assert all(terms.values())
    assert info["f0"]["winner"] == "team_0" and info["e0"]["winner"] == "team_0"


def test_missile_salvos_spread_over_enemies():
    agents = ["f0", "f1", "e0", "e1"]
    teams = {"f0": 0, "f1": 0, "e0": 1, "e1": 1}
    classes = {"f0": "cruiser", "f1": "cruiser", "e0": "patrol", "e1": "patrol"}
    sp = {"f0": ((100, 400), 0.0), "f1": ((100, 420), 0.0),
          "e0": ((800, 450), math.pi), "e1": ((800, 560), math.pi)}
    env, _ = _fleet(agents, classes, teams, spawns=sp)
    w = env._world
    one = np.array([1, 1, 1, 0, 0, 0, 1])       # missile option 1 = a single missile
    assert w.missile_target("f1") == "e0"       # nearest for both cruisers
    env.step({"f0": one, "f1": HOLD, "e0": HOLD, "e1": HOLD})
    assert w.missiles[0].target == "e0"
    assert w.missile_target("f1") == "e1"       # e0 already has one inbound
    env.step({"f0": HOLD, "f1": one, "e0": HOLD, "e1": HOLD})
    assert {m.target for m in w.missiles if m.kind == "missile"} == {"e0", "e1"}


def test_battleship_splits_fire_over_two_targets():
    agents = ["f0", "e0", "e1"]
    teams = {"f0": 0, "e0": 1, "e1": 1}
    classes = {"f0": "battleship", "e0": "patrol", "e1": "patrol"}
    sp = {"f0": ((500, 500), 0.0), "e0": ((800, 500), math.pi),
          "e1": ((500, 780), -math.pi / 2)}
    env, _ = _fleet(agents, classes, teams, spawns=sp)
    w = env._world
    s = w.ships["f0"]
    s.reload_t = s.reload_time
    fire = np.array([1, 1, 1, 4, 1, 0, 0])
    env.step({"f0": fire, "e0": HOLD, "e1": HOLD})
    shots = [e for e in w.event_log if e["type"] == "fire" and e["agent"] == "f0"
             and "battery" not in e]
    near0 = [e for e in shots if math.hypot(e["tx"] - 800, e["ty"] - 500) < 120]
    near1 = [e for e in shots if math.hypot(e["tx"] - 500, e["ty"] - 780) < 120]
    assert near0 and near1 and len(near0) + len(near1) == len(shots)


def test_1v1_battleship_never_splits():
    env = NavalParallelEnv(_quiet(), record_replays=False)
    env.reset(seed=2, options={"classes": {"ship_0": "battleship", "ship_1": "patrol"}})
    w = env._world
    assert w._split_target("ship_0", w.ships["ship_0"]) is None


def test_supply_heals_allies_not_enemies():
    agents = ["f0", "f1", "e0"]
    teams = {"f0": 0, "f1": 0, "e0": 1}
    classes = {"f0": "supply", "f1": "cruiser", "e0": "patrol"}
    sp = {"f0": ((500, 500), 0.0), "f1": ((500, 560), 0.0), "e0": ((500, 420), 0.0)}
    env, _ = _fleet(agents, classes, teams, spawns=sp)
    w = env._world
    w.ships["f1"].hp -= 100.0
    w.ships["e0"].hp -= 100.0
    hp_f1, hp_e0 = w.ships["f1"].hp, w.ships["e0"].hp
    for _ in range(3):
        env.step({a: HOLD for a in agents})
    assert w.ships["f1"].hp > hp_f1
    assert w.ships["e0"].hp == pytest.approx(hp_e0)
    assert env.metrics()["fleet_healed"] > 0.0


def test_ciws_covers_an_ally():
    agents = ["f0", "f1", "e0"]
    teams = {"f0": 0, "f1": 0, "e0": 1}
    classes = {"f0": "cruiser", "f1": "supply", "e0": "patrol"}
    sp = {"f0": ((500, 500), 0.0), "f1": ((610, 500), 0.0), "e0": ((100, 100), 0.0)}
    env, _ = _fleet(agents, classes, teams, spawns=sp)
    w = env._world
    # an enemy shell flying along y=500 past the cruiser, to land on the supply ship
    sh = Shell("e0", 300.0, 500.0, 500.0, 0.0, 610.0, 500.0, 0.62)
    w.shells.append(sh)
    for _ in range(4):
        w.step({a: HOLD for a in agents})
    assert any(e["type"] == "ciws_fire" and e["agent"] == "f0" for e in w.event_log)


def test_friendly_fire_switch():
    agents = ["f0", "f1", "e0"]
    teams = {"f0": 0, "f1": 0, "e0": 1}
    classes = {"f0": "patrol", "f1": "cruiser", "e0": "patrol"}
    sp = {"f0": ((200, 200), 0.0), "f1": ((500, 500), 0.0), "e0": ((900, 900), 0.0)}
    for ff, hurt in ((True, True), (False, False)):
        env, _ = _fleet(agents, classes, teams, cfg=_quiet(friendly_fire=ff), spawns=sp)
        w = env._world
        hp = w.ships["f1"].hp
        w.shells.append(Shell("f0", 500.0, 500.0, 0.0, 0.0, 500.0, 500.0, 0.05,
                              damage=30.0))
        w.step({a: HOLD for a in agents})
        assert (w.ships["f1"].hp < hp) == hurt


@pytest.mark.parametrize("mode", ["wave", "rolling"])
def test_waves_respawn_until_all_are_sunk(mode):
    agents = ["f0", "w0", "w1", "w2"]
    teams = {"f0": 0, "w0": 1, "w1": 1, "w2": 1}
    classes = {"f0": "battleship", "w0": "patrol", "w1": "patrol", "w2": "patrol"}
    env, _ = _fleet(agents, classes, teams,
                    waves={"team": 1, "size": 3, "count": 3, "mode": mode})
    w = env._world
    kills = 0
    for wave in range(3):
        for a in ("w0", "w1", "w2"):
            assert not w.ships[a].dead
            _kill(env, a)
            # the sink happens outside world.step: report it like a real one
            env._waves["killed"] += 1
            env._metrics["kills"] += 1
            kills += 1
            if mode == "rolling" and kills <= 6:     # 3 start + 6 replacements = 9
                env._step_waves({"newly_dead": set(), "events": []})
                assert not w.ships[a].dead           # replaced at once
        _, _, terms, _, info = env.step({a: HOLD for a in agents})
        if wave < 2:
            assert not any(terms.values())
            if mode == "wave":
                assert env._waves["wave"] == wave + 2
    assert all(terms.values()) and info["f0"]["winner"] == "team_0"
    m = env.metrics()
    assert m["waves"]["spawned"] == 9 and m["waves"]["cleared"]


def test_wave_metrics_count_real_kills_by_weapon():
    agents = ["f0", "w0"]
    teams = {"f0": 0, "w0": 1}
    classes = {"f0": "patrol", "w0": "patrol"}
    sp = {"f0": ((300, 500), 0.0), "w0": ((520, 500), math.pi)}
    env, _ = _fleet(agents, classes, teams, spawns=sp,
                    waves={"team": 1, "size": 1, "count": 2})
    w = env._world
    for _ in range(2):
        t = w.ships["w0"]
        t.hp = 1.0
        w.shells.append(Shell("f0", t.x, t.y, 0.0, 0.0, t.x, t.y, 0.05, damage=30.0))
        env.step({a: HOLD for a in agents})
    m = env.metrics()
    assert m["kills"] == 2 and m["kills_by_weapon"] == {"main": 2}
    assert m["waves"]["cleared"] and not env.agents


def test_scripted_captains_pick_the_nearest_enemy_in_a_fleet():
    from naval.scripted import scripted_env
    agents = ["f0", "e0", "e1"]
    teams = {"f0": 0, "e0": 1, "e1": 1}
    classes = {"f0": "destroyer", "e0": "patrol", "e1": "patrol"}
    sp = {"f0": ((500, 500), 0.0), "e0": ((900, 900), 0.0), "e1": ((600, 500), 0.0)}
    env, _ = _fleet(agents, classes, teams, spawns=sp)
    act = scripted_env(env, "f0", {})
    assert act.shape == (N_ACT,)
    assert env._world.nearest_enemy("f0") == "e1"


def test_multi_target_salvo_spreads_and_caps_overkill():
    """wpd: 导弹锁定多个目标 — each rippled missile re-picks the locked enemy
    with the most unmet need; non-VLS 220-HP boats get ~2 x 150 each, then
    the salvo stops (cells refunded)."""
    agents = ["f0", "e0", "e1", "e2"]
    teams = {"f0": 0, "e0": 1, "e1": 1, "e2": 1}
    classes = {"f0": "cruiser", "e0": "patrol", "e1": "patrol", "e2": "patrol"}
    spawns = {"f0": ((200.0, 500.0), 0.0), "e0": ((700.0, 300.0), math.pi),
              "e1": ((700.0, 500.0), math.pi), "e2": ((700.0, 700.0), math.pi)}
    cfg = _quiet(salvo_ripple=0.1)
    env, _ = _fleet(agents, classes, teams, cfg=cfg, spawns=spawns)
    w = env._world
    msl8 = np.array([1, 1, 1, 0, 0, 0, 4])          # salvo option 4 -> 8 missiles
    for k in range(40):
        acts = {a: HOLD for a in agents}
        acts["f0"] = msl8 if k == 0 else HOLD
        env._tick(acts)
        if w.ships["f0"].salvo_left == 0 and k > 0:
            break
    launched = [e["target"] for e in w.event_log if e["type"] == "missile_launch"]
    assert set(launched) == {"e0", "e1", "e2"}          # spread over all three
    assert max(launched.count(t) for t in set(launched)) <= 2   # no 8 x 150 at one boat
    assert len(launched) < 8                             # the rest was not fired


def test_single_target_salvo_unchanged():
    """1v1 / one locked enemy: the whole salvo still goes at it."""
    agents = ["f0", "e0"]
    teams = {"f0": 0, "e0": 1}
    classes = {"f0": "cruiser", "e0": "patrol"}
    cfg = _quiet(salvo_ripple=0.1)
    env, _ = _fleet(agents, classes, teams, cfg=cfg,
                    spawns={"f0": ((200.0, 500.0), 0.0), "e0": ((700.0, 500.0), math.pi)})
    w = env._world
    msl4 = np.array([1, 1, 1, 0, 0, 0, 3])          # salvo option 3 -> 4 missiles
    env._tick({"f0": msl4, "e0": HOLD})
    for _ in range(10):
        env._tick({"f0": HOLD, "e0": HOLD})
    launched = [e["target"] for e in w.event_log if e["type"] == "missile_launch"]
    assert launched == ["e0"] * 4


def test_fleet_voice_lines_callsigns_one_at_a_time(tmp_path):
    """wpd: 语音怎么没了 — fleet replays get crew lines with call signs, never
    two at once."""
    import json
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "viewer"))
    import sfx
    agents = ["f0", "f1", "w0", "w1"]
    teams = {"f0": 0, "f1": 0, "w0": 1, "w1": 1}
    classes = {"f0": "battleship", "f1": "cruiser", "w0": "patrol", "w1": "patrol"}
    env = NavalParallelEnv(_quiet(), record_replays=True, replays_dir=str(tmp_path),
                           agents=agents)
    env.reset(seed=3, options={"classes": classes, "teams": teams})
    fire = np.array([1, 1, 1, 2, 1, 0, 0])
    for _ in range(300):
        env.step({"f0": fire, "f1": fire, "w0": fire, "w1": fire})
        if not env.agents:
            break
    while env.agents:
        env.step({})
    rep = json.loads(Path(env.last_replay_path).read_text())
    lines = sfx.voice_lines(rep, 2.0)
    assert lines and all(a in ("f0", "f1") for _, a, _, _, _ in lines)
    assert all(lbl.split(":")[0] in ("Goz", "Little Goz") for *_, lbl in lines)
    voices = sfx.load_voices()
    dt = rep["config"]["dt"]
    ends = []
    for i, a, vdir, key, _ in lines:        # no overlap in real (video) time
        t0 = i * dt / 2.0
        assert not ends or t0 >= ends[-1] - 1e-6
        ends.append(t0 + sfx._voice_len(voices, vdir, key))


def test_fleet_trainer_smoke(tmp_path):
    """train/train_fleet.py: rewards and one tiny PPO iteration run."""
    import subprocess
    import sys
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    from train.train_fleet import Episode, make_env, reset_opts, step_rewards
    fleet = ["battleship", "cruiser", "destroyer", "supply", "submarine"]
    env = make_env(fleet, 4)
    env.reset(seed=1, options=reset_opts(fleet, 4, 2, enemy_subs=1))
    ep = Episode()
    cls_of = {f"f{i}": c for i, c in enumerate(fleet)}
    fire = np.array([1, 1, 1, 2, 1, 0, 0])
    for _ in range(20):
        env.step({a: fire for a in env.possible_agents})
        r = step_rewards(env, ep, list(cls_of), cls_of, not env.agents)
        assert set(r) == set(cls_of) and all(np.isfinite(v) for v in r.values())
        if not env.agents:
            break
    assert sum(ep.shells.values()) > 0
    # friendly fire is penalised for the shooter
    w = env._world
    ep2 = Episode()
    ep2.ev_i = len(w.event_log)
    w.event_log.append({"type": "hit", "by": "f1", "on": "f0", "damage": 100.0})
    r = step_rewards(env, ep2, list(cls_of), cls_of, False)
    assert r["f1"] <= -2.9


# ---------------------------------------------------------------------------
# obs v7: enemy profiles + search memory (wpd: 所有船都要会)
# ---------------------------------------------------------------------------
def test_profile_obs_classes_identification_and_mirror():
    from naval.env import (_PROF_ENEMY, _PROF_OWN, _PROF_LAST, _N_CLS, PROFILE_CLASSES)
    env = NavalParallelEnv(MatchConfig(), record_replays=False)
    obs, _ = env.reset(seed=1, options={"classes": {"ship_0": "battleship", "ship_1": "cruiser"},
                                        "gap": 400.0})
    o0, o1 = obs["ship_0"], obs["ship_1"]
    assert o0[_PROF_OWN + PROFILE_CLASSES.index("battleship")] == 1.0
    assert o1[_PROF_OWN + PROFILE_CLASSES.index("cruiser")] == 1.0
    # the cruiser (satellite) sees the battleship at once; 400 px is inside radar too
    assert o0[_PROF_ENEMY + PROFILE_CLASSES.index("cruiser")] == 1.0
    assert o0[_PROF_ENEMY + _N_CLS] == 1.0                       # identified
    assert o1[_PROF_ENEMY + PROFILE_CLASSES.index("battleship")] == 1.0
    # last known enemy: east of ship_0; ship_1 is mirrored, so also "east"
    assert o0[_PROF_LAST] == 1.0 and o0[_PROF_LAST + 1] > 0.0
    assert o1[_PROF_LAST] == 1.0 and o1[_PROF_LAST + 1] > 0.0
    # gap option: ships 400 px apart
    s0, s1 = env._world.ships["ship_0"], env._world.ships["ship_1"]
    assert abs((s1.x - s0.x) - 400.0) < 1e-6


def test_submerged_sub_is_unidentified_until_heard():
    from naval.env import _PROF_ENEMY, _N_CLS, PROFILE_CLASSES
    env = NavalParallelEnv(MatchConfig(), record_replays=False)
    obs, _ = env.reset(seed=2, options={"classes": {"ship_0": "patrol", "ship_1": "submarine"},
                                        "gap": 800.0})
    o0 = obs["ship_0"]
    assert o0[_PROF_ENEMY + _N_CLS] == 0.0                       # never seen: unknown
    assert o0[_PROF_ENEMY:_PROF_ENEMY + _N_CLS].sum() == 0.0
    assert obs["ship_1"][_PROF_ENEMY + PROFILE_CLASSES.index("patrol")] == 0.0  # 800 > sonar


def test_search_shaping_rewards_new_cells_only_without_contact():
    from naval.env import SEARCH_GRID
    cfg = MatchConfig(shaping=True, approach_reward=0.0, aim_reward=0.0, near_miss_reward=0.0,
                      hit_reward_per_damage=0.0, search_reward=1.0, idle_penalty=0.5)
    env = NavalParallelEnv(cfg, record_replays=False)
    env.reset(seed=3, options={"classes": {"ship_0": "submarine", "ship_1": "submarine"},
                               "gap": 800.0})
    hold = np.array([1, 1, 1, 0, 1, 0, 0])               # stay submerged, no throttle
    _, r, *_ = env.step({"ship_0": hold, "ship_1": hold})
    assert r["ship_0"] == -0.5                            # idle, nothing in sight
    w = env._world
    s = w.ships["ship_0"]
    s.x += cfg.map_size / SEARCH_GRID                     # jump into a fresh cell
    w.invalidate()
    _, r, *_ = env.step({"ship_0": hold, "ship_1": hold})
    assert r["ship_0"] >= 0.5                             # +1 new cell (and maybe idle)
    assert env._visited["ship_0"].sum() == 2


def test_adaptive_sub_surfaces_only_beyond_what_can_see_and_hit_her():
    """wpd: surface when the distance exceeds the enemy's sight / weapon
    reach and it has no radar + missiles; stay down vs missile ships and
    inside an enemy's reach."""
    from naval.scripted import adaptive_sub_env, threat_range
    cfg = MatchConfig()
    cases = (("patrol", 650.0, True), ("destroyer", 660.0, True),
             ("battleship", 650.0, False), ("patrol", 300.0, False),
             ("destroyer", 300.0, False))
    for enemy, gap, surfaces in cases:
        env = NavalParallelEnv(cfg, record_replays=False)
        env.reset(seed=5, options={"classes": {"ship_0": "submarine", "ship_1": enemy},
                                   "gap": gap, "submerged": {"ship_0": False}})
        if gap <= 400.0:
            env._world.ships["ship_0"].submerged = True
        w = env._world
        if enemy == "destroyer":
            assert threat_range(w, w.ships["ship_1"]) == 600.0
        memo = {}
        dive = []
        for _ in range(6):
            a = adaptive_sub_env(env, "ship_0", memo)
            dive.append(int(a[4]))
            env.step({"ship_0": a, "ship_1": np.array([1, 1, 1, 0, 0, 0, 0])})
            if not env.agents:
                break
        assert (0 in dive) == surfaces, (enemy, gap, dive)



# ---------------------------------------------------------------------------
# pirates (骷髅狗号) + gold freighter (金饭碗号)
# ---------------------------------------------------------------------------
def _pirate_env(classes, teams, spawns, **opts):
    agents = list(classes)
    env = NavalParallelEnv(MatchConfig(fire_chance=0.0, detonation_chance=0.0,
                                       part_damage=False),
                           record_replays=False, agents=agents)
    o = {"classes": classes, "teams": teams, "spawns": spawns}
    o.update(opts)
    env.reset(seed=3, options=o)
    return env


def test_sail_polar_curve():
    from naval.world import sail_factor
    cfg = MatchConfig()
    wind = 0.0                                    # blowing toward +x
    assert sail_factor(cfg, 0.0, wind) == 1.0     # running
    assert sail_factor(cfg, math.radians(90), wind) == 1.0   # beam reach
    assert sail_factor(cfg, math.radians(140), wind) == pytest.approx(0.30)   # close-hauled
    assert sail_factor(cfg, math.pi, wind) == pytest.approx(0.20)   # head to wind: no-go
    assert sail_factor(cfg, math.radians(-160), wind) == pytest.approx(0.20)
    mid = sail_factor(cfg, math.radians(120), wind)
    assert 0.30 < mid < 1.0
    # top speed actually follows it: downwind ~ 20 kn, upwind ~ 4 kn
    from naval.ships import knots_to_px
    speeds = {}
    for name, head in (("down", math.pi), ("up", 0.0)):
        env = _pirate_env({"p": "pirate", "x": "target"}, {"p": 1, "x": 0},
                          {"p": ((500.0, 500.0), head), "x": ((100.0, 100.0), 0.0)},
                          wind=math.pi)
        for _ in range(40):
            env.step({"p": np.array([2, 1, 1, 0, 0, 0, 0])})
        s = env._world.ships["p"]
        speeds[name] = math.hypot(s.vx, s.vy)
    assert speeds["down"] == pytest.approx(knots_to_px(20.0), rel=0.05)
    assert speeds["up"] == pytest.approx(knots_to_px(4.0), rel=0.1)


def test_broadside_fires_only_on_a_beam_within_the_arc_and_reloads():
    env = _pirate_env({"p": "pirate", "x": "target"}, {"p": 1, "x": 0},
                      {"p": ((500.0, 500.0), 0.0), "x": ((500.0, 700.0), 0.0)}, wind=0.0)
    w = env._world
    p = w.ships["p"]
    p.turret = 0.0                                 # along the bow: no side bears
    env._tick({"p": np.array([1, 1, 1, 4, 1, 0, 0])})
    assert not [e for e in w.event_log if e["type"] == "broadside"]
    p.turret = math.pi / 2 + math.radians(20)      # port beam (+90) within 25 deg
    env._tick({"p": np.array([1, 1, 1, 4, 1, 0, 0])})
    bs = [e for e in w.event_log if e["type"] == "broadside"]
    assert len(bs) == 1 and bs[0]["side"] == "port"
    fires = [e for e in w.event_log if e["type"] == "fire" and e.get("battery") == "broadside"]
    assert len(fires) == 10
    assert p.bs_left[0] == pytest.approx(20.0) and p.bs_left[1] == 0.0
    env._tick({"p": np.array([1, 1, 1, 4, 1, 0, 0])})   # port is reloading: nothing
    assert len([e for e in w.event_log if e["type"] == "broadside"]) == 1
    p.turret = -math.pi / 2                         # starboard still loaded
    env._tick({"p": np.array([1, 1, 1, 4, 1, 0, 0])})
    bs = [e for e in w.event_log if e["type"] == "broadside"]
    assert len(bs) == 2 and bs[1]["side"] == "starboard"


def test_boarding_needs_a_crippled_prize_alongside_for_5_s():
    env = _pirate_env({"p": "pirate", "f": "freighter", "b": "battleship"},
                      {"p": 1, "f": 0, "b": 0},
                      {"p": ((500.0, 500.0), 0.0), "f": ((500.0, 560.0), 0.0),
                       "b": ((100.0, 100.0), 0.0)},
                      wind=0.0, escort={"freighter": "f"})
    w = env._world
    f = w.ships["f"]
    hold = {"p": np.array([1, 1, 1, 0, 0, 0, 0]), "f": np.array([1, 1, 1, 0, 0, 0, 0]),
            "b": np.array([1, 1, 1, 0, 0, 0, 0])}
    for _ in range(60):                           # healthy prize: no boarding
        env._tick(hold)
    assert not f.dead and not w.ships["p"].board_t
    f.hp = 0.25 * f.max_hp                        # crippled, 60 px apart (gap 24 <= 30)
    for k in range(49):
        env._tick(hold)
        assert not f.dead, k
    env._tick(hold)                               # 50 ticks = 5 s
    assert f.dead
    assert [e for e in w.event_log if e["type"] == "boarded" and e["agent"] == "f"]
    assert env._result["reason"] == "freighter_boarded"
    assert env._result["winner"] == "team_1"
    assert env.metrics()["boardings"] == 1


def test_boarding_timer_resets_and_subs_cannot_be_boarded():
    env = _pirate_env({"p": "pirate", "s": "submarine", "x": "target"},
                      {"p": 1, "s": 0, "x": 0},
                      {"p": ((500.0, 500.0), 0.0), "s": ((500.0, 560.0), 0.0),
                       "x": ((100.0, 100.0), 0.0)}, wind=0.0)
    w = env._world
    sub = w.ships["s"]
    sub.hp = 0.1 * sub.max_hp
    sub.submerged = True
    down = {"s": np.array([1, 1, 1, 0, 1, 0, 0])}       # "fire" = stay submerged
    for _ in range(80):
        env._tick(down)
    assert not sub.dead and not w.ships["p"].board_t      # submerged: out of reach
    sub.submerged = False
    up = {"s": np.array([1, 1, 1, 0, 0, 0, 0])}
    for _ in range(30):
        env._tick(up)
    assert w.ships["p"].board_t["s"] == pytest.approx(3.0, abs=0.11)
    sub.hp = 0.5 * sub.max_hp                              # patched up: timer resets
    env._tick(up)
    assert "s" not in w.ships["p"].board_t


def test_freighter_reaching_port_wins_the_escort():
    env = _pirate_env({"f": "freighter", "p": "pirate"}, {"f": 0, "p": 1},
                      {"f": ((900.0, 500.0), 0.0), "p": ((100.0, 900.0), 0.0)},
                      wind=0.0, escort={"freighter": "f", "port": [950.0, 300.0, 1000.0, 700.0]})
    for _ in range(200):
        env.step({"f": np.array([2, 1, 1, 0, 0, 0, 0])})
        if not env.agents:
            break
    assert env._result["reason"] == "port" and env._result["winner"] == "team_0"
    assert env.metrics()["escort"]["arrived"]


def test_pirate_waves_respawn_as_pirates_and_scripted_captain_plays_mirrored():
    from naval.scripted import scripted_env
    from train.train_fleet import reset_opts, make_env
    fleet = ["battleship", "supply"]
    env = make_env(fleet, 3)
    opts = reset_opts(fleet, 3, 2, pirates=True)
    env.reset(seed=11, options=opts)
    w = env._world
    assert all(w.ships[f"w{i}"].ship_class == "pirate" for i in range(3))
    # the wind blows from the pirates' (east) side, +-60 deg
    assert abs(math.atan2(math.sin(w.wind - math.pi), math.cos(w.wind - math.pi))) \
        <= math.radians(60.0) + 1e-9
    for a in ("w0", "w1", "w2"):                  # kill the first wave by hand
        w.ships[a].hp = 1.0
        w._apply_hit(a, "f0", 5.0, 0.0, 0.0, 0.0, [], {k: 0.0 for k in w.ships},
                     {k: 0.0 for k in w.ships}, set())
    env._tick({})
    assert env._waves["wave"] == 2
    assert all(w.ships[f"w{i}"].ship_class == "pirate" and not w.ships[f"w{i}"].dead
               for i in range(3))
    memo = {}
    a = scripted_env(env, "w0", memo)              # east-side ship: inputs pre-flipped
    assert len(a) == 7 and a[0] == 2



def test_destroyer_point_defense_intercepts_with_a_limited_stock(prerefit2):
    """wpd: 柯基号 gets 8 self-defence interceptors (no VLS, no anti-ship
    missiles), auto-fired under the cruiser's rules."""
    from naval.ships import get_class
    st = get_class("destroyer").stats(MatchConfig())
    assert st["point_defense"] and st["intercept_stock"] == 8 and st["vls_cells"] == 0
    env = NavalParallelEnv(MatchConfig(intercept_p=1.0, part_damage=False),
                           record_replays=False)
    env.reset(seed=2, options={"classes": {"ship_0": "submarine", "ship_1": "destroyer"},
                               "gap": 650.0, "submerged": {"ship_0": False}})
    w = env._world
    d = w.ships["ship_1"]
    assert d.interceptors_left == 8
    fire = np.array([1, 1, 1, 0, 0, 0, 4])           # the sub: an 8-missile salvo
    hold = np.array([1, 1, 1, 0, 0, 0, 0])
    for _ in range(40):
        env.step({"ship_0": fire, "ship_1": hold})
        if not env.agents:
            break
    launches = [e for e in w.event_log if e["type"] == "intercept_launch"
                and e["agent"] == "ship_1"]
    assert 1 <= len(launches) <= 8
    assert d.interceptors_left == 8 - len(launches)
    assert [e for e in w.event_log if e["type"] == "intercept_kill" and e["agent"] == "ship_1"]


def test_obs_v8_threat_range_of_the_primary_enemy():
    from naval.env import _THREAT_BASE
    env = NavalParallelEnv(MatchConfig(), record_replays=False)
    obs, _ = env.reset(seed=4, options={"classes": {"ship_0": "submarine",
                                                    "ship_1": "destroyer"},
                                        "gap": 500.0, "submerged": {"ship_0": False}})
    R = env.cfg.radar_range
    o = obs["ship_0"]
    assert o[_THREAT_BASE] == pytest.approx(600.0 / R, abs=1e-4)      # its radar
    assert o[_THREAT_BASE + 1] == pytest.approx((500.0 - 600.0) / R, abs=1e-3)
    assert o[_THREAT_BASE + 2] == 0.0                                 # no VLS
    env.reset(seed=4, options={"classes": {"ship_0": "submarine", "ship_1": "pirate"},
                               "gap": 500.0, "submerged": {"ship_0": False}})
    o = env._observe("ship_0")
    assert o[_THREAT_BASE] == pytest.approx(300.0 / R, abs=1e-4)      # lookouts 300
