"""Environment smoke tests: spaces, match completion, replay, determinism."""
import json
import math

import numpy as np
import pytest

from naval.config import MatchConfig, VEL_NORM
from naval.env import ACTION_SHAPE, OBS_DIM, NavalParallelEnv
from naval.loadout import Loadout


def _random_actions(rng, env):
    return {a: rng.integers(0, ACTION_SHAPE, size=len(ACTION_SHAPE), dtype=np.int64)
            for a in env.possible_agents}


def run_random(env, seed, action_seed=None):
    env.reset(seed=seed)
    rng = np.random.default_rng(action_seed if action_seed is not None else seed)
    last_info = None
    steps = 0
    while env.agents:
        _, rew, term, trunc, info = env.step(_random_actions(rng, env))
        last_info = info
        steps += 1
    return last_info, steps


def test_obs_and_action_spaces():
    env = NavalParallelEnv(record_replays=False)
    obs, info = env.reset(seed=1)
    assert set(obs) == set(env.possible_agents) == {"ship_0", "ship_1"}
    for a in env.possible_agents:
        o = env.observation_space(a)
        assert o.shape == (OBS_DIM,)
        assert obs[a].shape == (OBS_DIM,)
        assert np.isfinite(obs[a]).all()
        assert o.contains(obs[a])
        a_space = env.action_space(a)
        assert tuple(a_space.nvec) == ACTION_SHAPE
        assert a_space.sample().shape == (len(ACTION_SHAPE),)
    assert env.state().shape == (2 * OBS_DIM,)
    for a in env.possible_agents:
        Loadout.validate(**info[a]["loadout"])


def test_match_completes_and_writes_replay(tmp_path):
    env = NavalParallelEnv(record_replays=True, replays_dir=str(tmp_path))
    info, steps = run_random(env, seed=7)
    assert steps <= 1200
    assert info["ship_0"]["winner"] in {"ship_0", "ship_1", None}
    assert info["ship_0"]["reason"] in {"sink", "timeout", "draw_sunk", "draw_timeout"}
    files = list(tmp_path.glob("*.json"))
    assert len(files) == 1
    rep = json.loads(files[0].read_text())
    assert rep["seed"] == 7
    assert len(rep["ticks"]) == steps + 1          # tick 0 at reset + one per step
    assert rep["result"]["steps"] == steps
    assert rep["result"]["reason"] == info["ship_0"]["reason"]
    assert env.last_replay_path == str(files[0])


def test_deterministic_seed():
    results = []
    for _ in range(2):
        env = NavalParallelEnv(record_replays=False)
        info, steps = run_random(env, seed=99, action_seed=1234)
        results.append((info["ship_0"]["winner"], steps,
                        round(info["ship_0"].get("terminal_reward", 0.0), 6)))
    assert results[0] == results[1]


def test_timeout_rule_and_rewards(tmp_path):
    # hold everything: no damage anywhere -> equal HP ratio -> timeout draw
    env = NavalParallelEnv(MatchConfig(timeout_s=2.0, shaping=False),
                           record_replays=False)
    env.reset(seed=3)
    holds = {a: np.array([1, 1, 1, 0, 0], dtype=np.int64)
             for a in env.possible_agents}
    total = {a: 0.0 for a in env.possible_agents}
    for _ in range(40):
        _, rew, term, trunc, info = env.step(holds)
        for a in total:
            total[a] += rew[a]
        if term["ship_0"] and term["ship_1"]:
            assert info["ship_0"]["reason"] == "draw_timeout"
            assert info["ship_0"]["winner"] is None
            assert total["ship_0"] == 0.0 and total["ship_1"] == 0.0
            assert not trunc["ship_0"] and not trunc["ship_1"]
            break
    else:
        pytest.fail("match did not end on timeout")


def test_shaping_off_gives_pure_terminal_reward(tmp_path):
    env = NavalParallelEnv(MatchConfig(shaping=False), record_replays=False)
    env.reset(seed=42)
    rng = np.random.default_rng(0)
    total = {a: 0.0 for a in env.possible_agents}
    terminal = None
    while env.agents:
        _, rew, term, trunc, info = env.step(_random_actions(rng, env))
        for a in total:
            total[a] += rew[a]
        if term["ship_0"] and term["ship_1"]:
            terminal = {b: total[b] for b in total}
            break
    assert terminal is not None
    w = info["ship_0"]["winner"]
    if w is None:
        assert terminal["ship_0"] == 0.0 and terminal["ship_1"] == 0.0
    else:
        o = "ship_1" if w == "ship_0" else "ship_0"
        assert terminal[w] == 50.0 and terminal[o] == -50.0


def test_loadout_validation():
    lo = Loadout.validate(armor=20, speed=20, turret=20, range=20, reload=20)
    st = lo.stats(MatchConfig())
    assert set(st) == {"max_hp", "thrust", "turret_rate", "max_range", "shell_ranges",
                       "reload_s"}
    assert st["max_range"] == 450.0
    assert st["shell_ranges"][-1] == st["max_range"]
    with pytest.raises(ValueError):
        Loadout.validate(armor=30, speed=30, turret=30, range=30, reload=30)  # 150 pts
    with pytest.raises(ValueError):
        Loadout.validate(armor=5, speed=20, turret=20, range=20, reload=35)
    for s in range(25):
        r = Loadout.random(np.random.default_rng(s))
        Loadout.validate(**r.as_dict())
        assert sum(r.as_dict().values()) == 100


PINNED = {"ship_0": dict(armor=20, speed=20, turret=20, range=20, reload=20),
          "ship_1": dict(armor=20, speed=20, turret=20, range=20, reload=20)}


def test_sink_terminates_match(tmp_path):
    """Both ships hold position facing each other at exactly the level-2 aim
    distance (0.75 x 450 = 337.5) and keep firing: shells land on the enemy
    and the match ends in a sink."""
    gap = 0.75 * 450.0
    cfg = MatchConfig(shaping=False, spawn_margin=(1000.0 - gap) / 2.0)
    env = NavalParallelEnv(cfg, record_replays=True, replays_dir=str(tmp_path))
    env.reset(seed=106, options={"loadouts": PINNED})
    act = np.array([1, 1, 1, 2, 1], dtype=np.int64)  # hold position, fire L2
    total = {a: 0.0 for a in env.possible_agents}
    info = {}
    while env.agents:
        _, rew, term, trunc, info = env.step({a: act for a in env.possible_agents})
        for a in total:
            total[a] += rew[a]
    assert info["ship_0"]["reason"] in {"sink", "draw_sunk"}
    assert info["ship_0"]["steps"] < 1200
    w = info["ship_0"]["winner"]
    if w is not None:
        o = "ship_1" if w == "ship_0" else "ship_0"
        assert total[w] == 50.0 and total[o] == -50.0   # pure terminal
    rep = json.loads((tmp_path / "naval_106.json").read_text())
    assert rep["version"] == 2
    assert any(e["type"] == "sink" for e in rep["ticks"][-1]["events"])


def _world_env(gap, seed=0, **cfg_kw):
    cfg_kw.setdefault("shaping", False)
    cfg = MatchConfig(spawn_margin=(1000.0 - gap) / 2.0, **cfg_kw)
    env = NavalParallelEnv(cfg, record_replays=False)
    env.reset(seed=seed, options={"loadouts": PINNED})
    for sh in env._world.ships.values():   # guns loaded at t=0 for these unit tests
        sh.reload_t = sh.reload_time
    return env


def test_shell_lands_at_aimed_distance_not_on_contact():
    """A shell aimed far past the enemy flies over it and misses; shells only
    explode at their impact point."""
    gap = 200.0                       # enemy at 200, level 4 aims at 450
    env = _world_env(gap, base_spread=0.0, spread_per_px=0.0, range_spread_frac=0.0)
    fire = np.array([1, 1, 1, 4, 1], dtype=np.int64)
    hold = np.array([1, 1, 1, 0, 0], dtype=np.int64)
    env.step({"ship_0": fire, "ship_1": hold})
    sh = env._world.shells[0]
    assert abs(math.hypot(sh.tx - 400.0, sh.ty - 500.0) - 450.0) < 1e-6
    hits = 0
    for _ in range(40):
        env.step({"ship_0": hold, "ship_1": hold})
        hits += sum(e["type"] == "hit" for e in env._world.event_log)
    assert hits == 0
    assert any(e["type"] == "miss" for e in env._world.event_log)


def test_salvo_fires_two_shells_at_one_aim_point():
    env = _world_env(450.0, base_spread=0.0, spread_per_px=0.0, range_spread_frac=0.0)
    env.step({"ship_0": np.array([1, 1, 1, 4, 1]), "ship_1": np.array([1, 1, 1, 0, 0])})
    shells = env._world.shells
    assert len(shells) == 2
    assert abs(shells[0].tx - shells[1].tx) < 1e-6 and abs(shells[0].ty - shells[1].ty) < 1e-6
    assert shells[0].x != shells[1].x   # fired from the fore and aft turrets


def test_hull_hitbox_is_long_along_the_bow():
    from naval.world import _hull_dist
    env = _world_env(450.0)
    s = env._world.ships["ship_1"]   # heading pi: bow points to -x
    cfg = env.cfg
    reach = cfg.hull_beam + cfg.splash_radius
    assert _hull_dist(s, s.x - 50.0, s.y, cfg) <= reach        # off the bow: hit
    assert _hull_dist(s, s.x, s.y + 50.0, cfg) > reach         # same distance abeam: miss


def test_shell_hits_when_distance_matches():
    gap = 450.0
    env = _world_env(gap, base_spread=0.0, spread_per_px=0.0, range_spread_frac=0.0)
    fire = np.array([1, 1, 1, 4, 1], dtype=np.int64)
    hold = np.array([1, 1, 1, 0, 0], dtype=np.int64)
    env.step({"ship_0": fire, "ship_1": hold})
    for _ in range(40):
        env.step({"ship_0": hold, "ship_1": hold})
    assert any(e["type"] == "hit" and e["by"] == "ship_0" for e in env._world.event_log)


def test_spread_does_not_depend_on_enemy_position():
    """Same seed + same actions => same shot error, wherever the enemy is."""
    errs = []
    for gap in (200.0, 800.0):
        env = _world_env(gap, seed=11)
        env.step({"ship_0": np.array([1, 1, 1, 3, 1]), "ship_1": np.array([1, 1, 1, 0, 0])})
        ev = next(e for e in env._world.event_log if e["type"] == "fire")
        errs.append((ev["spread"], ev["err"], ev["derr"]))
    assert errs[0] == errs[1]


def test_turn_left_is_counter_clockwise():
    env = _world_env(600.0)
    h0 = env._world.ships["ship_0"].heading
    env.step({"ship_0": np.array([1, 0, 0, 0, 0]), "ship_1": np.array([1, 1, 1, 0, 0])})
    s = env._world.ships["ship_0"]
    assert s.heading > h0 and s.turret > h0   # +angle = CCW in y-up world = left


def test_relative_enemy_velocity_and_enemy_shells_observed():
    env = _world_env(300.0, base_spread=0.0, spread_per_px=0.0, range_spread_frac=0.0)
    for _ in range(2):   # ship_0 accelerates, ship_1 fires (shell still in flight)
        obs, *_ = env.step({"ship_0": np.array([2, 1, 1, 0, 0]),
                            "ship_1": np.array([1, 1, 1, 0, 1])})
    w = env._world
    s0, s1 = w.ships["ship_0"], w.ships["ship_1"]
    o = obs["ship_0"]
    assert o[12] == 1.0
    assert abs(o[15] - (s1.vx - s0.vx) / VEL_NORM) < 1e-5
    # aim helpers: ship_1 is dead ahead of ship_0's turret (both face each other)
    assert abs(o[19]) < 1e-3 and o[20] > 0.999
    d = math.hypot(s1.x - s0.x, s1.y - s0.y)
    assert abs(o[21] - d / 450.0) < 1e-5
    from naval.config import MAX_SHELL_SLOTS
    enemy_slot = 23 + 5 * MAX_SHELL_SLOTS
    assert o[enemy_slot + 4] > 0.0, "incoming enemy shell should be visible"
    assert obs["ship_1"][23 + 4] > 0.0, "own shell visible to its owner"


def test_ships_cannot_overlap():
    env = _world_env(100.0)
    ahead = np.array([2, 1, 1, 0, 0])
    for _ in range(60):
        env.step({"ship_0": ahead, "ship_1": ahead})
        w = env._world
        a, b = w.ships["ship_0"], w.ships["ship_1"]
        assert math.hypot(a.x - b.x, a.y - b.y) >= 2 * env.cfg.ship_radius - 1e-6


def test_islands_block_shells(tmp_path):
    cfg = MatchConfig(islands=((500.0, 500.0, 300.0),), shaping=False)
    env = NavalParallelEnv(cfg, record_replays=False)
    env.reset(seed=5)
    # ship_0 aims straight at the central island and fires full range
    acts = {
        "ship_0": np.array([1, 1, 1, 3, 1], dtype=np.int64),
        "ship_1": np.array([1, 1, 1, 0, 0], dtype=np.int64),
    }
    splashed = False
    for _ in range(60):
        _, rew, term, trunc, info = env.step(acts)
        if any(e["type"] == "splash" for e in env._world.event_log):
            splashed = True
        if not env.agents:
            break
    assert splashed, "shell aimed at the island should splash on it"


def test_pinned_loadouts_via_reset_options():
    env = NavalParallelEnv(record_replays=False)
    obs, info = env.reset(seed=1, options={
        "loadouts": {"ship_0": dict(armor=30, speed=20, turret=20, range=15, reload=15),
                     "ship_1": dict(armor=10, speed=30, turret=25, range=25, reload=10)}})
    assert info["ship_0"]["loadout"]["armor"] == 30
    assert info["ship_1"]["loadout"]["speed"] == 30


def test_action_repeat_advances_several_ticks():
    env = NavalParallelEnv(MatchConfig(action_repeat=5), record_replays=False)
    env.reset(seed=1)
    env.step({a: np.array([1, 1, 1, 0, 0]) for a in env.possible_agents})
    assert env._step_count == 5


def test_timeout_is_draw_unless_hp_rule_enabled():
    for hp_rule, expect in ((False, None), (True, "ship_0")):
        env = NavalParallelEnv(MatchConfig(timeout_s=1.0, timeout_hp_win=hp_rule),
                               record_replays=False)
        env.reset(seed=1)
        env._world.ships["ship_1"].hp -= 30.0
        info = {}
        while env.agents:
            _, _, _, _, info = env.step({a: np.array([1, 1, 1, 0, 0])
                                         for a in env.possible_agents})
        assert info["ship_0"]["winner"] == expect


def test_approach_reward_is_potential_based_and_flat_when_engaged():
    """Closing in from far away pays the potential change; inside engage_dist
    (or when nothing moves) it pays nothing, so it cannot be farmed."""
    kw = dict(shaping=True, aim_reward=0.0, near_miss_reward=0.0,
              hit_reward_per_damage=0.0, approach_reward=1.0, engage_dist=300.0)
    far = _world_env(800.0, **kw)
    p0 = far._approach_potential("ship_0")
    total = 0.0
    for _ in range(30):   # ship_0 accelerates towards ship_1, which holds
        _, r, *_ = far.step({"ship_0": np.array([2, 1, 1, 0, 0]),
                             "ship_1": np.array([1, 1, 1, 0, 0])})
        total += r["ship_0"]
    assert total > 0.0
    assert abs(total - (far._approach_potential("ship_0") - p0)) < 1e-9
    near = _world_env(200.0, **kw)
    _, r, *_ = near.step({"ship_0": np.array([2, 1, 1, 0, 0]),
                          "ship_1": np.array([1, 1, 1, 0, 0])})
    assert r["ship_0"] == 0.0


def _one_hit(**kw):
    env = _world_env(450.0, base_spread=0.0, spread_per_px=0.0, range_spread_frac=0.0, **kw)
    fire = np.array([1, 1, 1, 4, 1], dtype=np.int64)
    hold = np.array([1, 1, 1, 0, 0], dtype=np.int64)
    env.step({"ship_0": fire, "ship_1": hold})
    while not any(e["type"] == "hit" for e in env._world.event_log):
        env.step({"ship_0": hold, "ship_1": hold})
    while env.agents and env._world.shells:   # let the rest of the salvo land
        env.step({"ship_0": hold, "ship_1": hold})
    return env, hold


def test_fire_burns_and_credits_the_shooter():
    env, hold = _one_hit(fire_chance=1.0, detonation_chance=0.0, fire_duration=5.0,
                         fire_dps=2.0)
    s1 = env._world.ships["ship_1"]
    assert s1.burn_t > 0 and s1.burn_by == "ship_0"
    assert any(e["type"] == "ignite" for e in env._world.event_log)
    hp, left = s1.hp, s1.burn_t
    for _ in range(60):   # 6 s: burns out within 5 s
        env.step({"ship_0": hold, "ship_1": hold})
    assert abs((hp - s1.hp) - 2.0 * left) < 0.25
    assert s1.burn_t == 0.0
    assert any(e["type"] == "extinguish" for e in env._world.event_log)


def test_magazine_detonation_sinks_at_once():
    env, _ = _one_hit(detonation_chance=1.0)
    s1 = env._world.ships["ship_1"]
    assert s1.dead and s1.hp == 0.0
    assert any(e["type"] == "detonation" for e in env._world.event_log)
    assert not env.agents   # match over: a sink wins


def test_loadout_presets_and_names_reach_the_replay(tmp_path):
    from naval.loadout import parse_loadout
    name, pts = parse_loadout("goz")
    assert name == "Goz" and pts["armor"] == 40 and sum(pts.values()) == 100
    assert parse_loadout("armor=40,speed=10,turret=10,range=30,reload=10") == (None, pts)
    with pytest.raises(ValueError):
        parse_loadout("armor=40,speed=40,turret=10,range=5,reload=5")
    env = NavalParallelEnv(MatchConfig(timeout_s=0.3), record_replays=True,
                           replays_dir=str(tmp_path))
    env.reset(seed=1, options={"loadouts": {"ship_0": pts}, "names": {"ship_0": name}})
    assert env._world.ships["ship_0"].max_hp == 220
    while env.agents:
        env.step({})
    rep = json.loads(open(env.last_replay_path).read())
    assert rep["agents"]["ship_0"]["name"] == "Goz"
    assert rep["agents"]["ship_1"]["name"] is None


HEAVY = dict(armor=40, speed=10, turret=10, range=30, reload=10)   # 220 HP > 200


def test_damage_control_repairs_after_quiet_period_up_to_cap():
    env = _world_env(450.0, base_spread=0.0, spread_per_px=0.0, range_spread_frac=0.0,
                     fire_chance=0.0, detonation_chance=0.0)
    env.reset(seed=0, options={"loadouts": {"ship_0": PINNED["ship_0"], "ship_1": HEAVY}})
    for sh in env._world.ships.values():
        sh.reload_t = sh.reload_time
    s1 = env._world.ships["ship_1"]
    assert s1.damage_control and not env._world.ships["ship_0"].damage_control
    s1.hp = 100.0
    s1.last_hit_t = env._world.t          # just hit
    hold = np.array([1, 1, 1, 0, 0])
    for _ in range(95):                   # 9.5 s: still waiting
        env.step({"ship_0": hold, "ship_1": hold})
    assert s1.hp == 100.0 and not s1.repairing
    for _ in range(105):                  # repairs at 1 HP/s
        env.step({"ship_0": hold, "ship_1": hold})
    assert s1.repairing and 109.0 < s1.hp < 111.0
    s1.hp = 0.8 * s1.max_hp - 0.05
    for _ in range(20):
        env.step({"ship_0": hold, "ship_1": hold})
    assert s1.hp == pytest.approx(0.8 * s1.max_hp)


def test_damage_control_halves_fire_duration():
    env = _world_env(450.0, base_spread=0.0, spread_per_px=0.0, range_spread_frac=0.0,
                     fire_chance=1.0, detonation_chance=0.0, fire_duration=10.0)
    env.reset(seed=0, options={"loadouts": {"ship_0": PINNED["ship_0"], "ship_1": HEAVY}})
    for sh in env._world.ships.values():
        sh.reload_t = sh.reload_time
    env.step({"ship_0": np.array([1, 1, 1, 4, 1]), "ship_1": np.array([1, 1, 1, 0, 0])})
    while not any(e["type"] == "ignite" for e in env._world.event_log):
        env.step({})
    assert env._world.ships["ship_1"].burn_t <= 5.0 + 1e-9


def test_part_damage_effects_and_repair():
    from naval.env import OBS_DIM
    assert OBS_DIM == 88
    env = _world_env(450.0, fire_chance=0.0, detonation_chance=0.0)
    s0 = env._world.ships["ship_0"]
    hold = np.array([1, 1, 1, 0, 0])
    # rudder + turret jammed: turn inputs are ignored
    s0.parts["rudder"] = 1.0
    s0.parts["turret"] = 1.0
    h, tu = s0.heading, s0.turret
    obs, *_ = env.step({"ship_0": np.array([1, 0, 0, 0, 0]), "ship_1": hold})
    assert s0.heading == h and s0.turret == tu
    assert obs["ship_0"][83 + 1] > 0 and obs["ship_0"][83 + 2] > 0
    # radar down: enemy at 450 is outside the visual range
    s0.parts["radar"] = 5.0
    obs, *_ = env.step({"ship_0": hold, "ship_1": hold})
    assert obs["ship_0"][12] == 0.0
    s0.parts["radar"] = 0.0
    obs, *_ = env.step({"ship_0": hold, "ship_1": hold})
    assert obs["ship_0"][12] == 1.0
    # engine: half thrust
    assert s0.thrust_now() == s0.thrust
    s0.parts["engine"] = 3.0
    assert s0.thrust_now() == 0.5 * s0.thrust
    # flooding drains HP and is fixed after its timer
    s0.parts["flooding"] = 2.0
    s0.flood_by = "ship_1"
    hp = s0.hp
    for _ in range(30):
        env.step({"ship_0": hold, "ship_1": hold})
    assert abs((hp - s0.hp) - 1.5 * 2.0) < 0.2
    assert all(t == 0.0 for t in s0.parts.values())
    assert any(e["type"] == "part_fixed" for e in env._world.event_log)


def test_hits_can_damage_parts():
    env = _world_env(450.0, base_spread=0.0, spread_per_px=0.0, range_spread_frac=0.0,
                     fire_chance=0.0, detonation_chance=0.0)
    import naval.world as W
    old = dict(W.PART_CHANCE)
    try:
        for k in W.PART_CHANCE:
            W.PART_CHANCE[k] = 1.0
        env.step({"ship_0": np.array([1, 1, 1, 4, 1]), "ship_1": np.array([1, 1, 1, 0, 0])})
        while not any(e["type"] == "hit" for e in env._world.event_log):
            env.step({})
        s1 = env._world.ships["ship_1"]
        assert all(t > 0 for t in s1.parts.values())
        assert sum(e["type"] == "part_damage" for e in env._world.event_log) == 5
    finally:
        W.PART_CHANCE.update(old)


def test_blind_fire_penalty_only_without_a_target():
    kw = dict(shaping=True, aim_reward=0.0, near_miss_reward=0.0, hit_reward_per_damage=0.0,
              approach_reward=0.0, blind_fire_penalty=0.5, part_damage=False,
              fire_chance=0.0, detonation_chance=0.0)
    fire, hold = np.array([1, 1, 1, 0, 1]), np.array([1, 1, 1, 0, 0])
    far = _world_env(800.0, **kw)          # enemy beyond radar
    _, r, *_ = far.step({"ship_0": fire, "ship_1": hold})
    assert r["ship_0"] == -0.5 and r["ship_1"] == 0.0
    near = _world_env(300.0, **kw)         # enemy on radar: no penalty
    _, r, *_ = near.step({"ship_0": fire, "ship_1": hold})
    assert r["ship_0"] == 0.0


def test_draw_penalty_on_timeout():
    env = _world_env(800.0, shaping=True, aim_reward=0.0, approach_reward=0.0,
                     draw_penalty=5.0, timeout_s=0.3)
    total = {"ship_0": 0.0, "ship_1": 0.0}
    while env.agents:
        _, r, *_ = env.step({})
        for a in total:
            total[a] += r[a]
    assert total == {"ship_0": -5.0, "ship_1": -5.0}


# ---------------------------------------------------------------------------
# ship classes
# ---------------------------------------------------------------------------
def _class_env(gap, classes, seed=0, teams=None, **cfg_kw):
    cfg_kw.setdefault("shaping", False)
    cfg = MatchConfig(spawn_margin=(1000.0 - gap) / 2.0, **cfg_kw)
    env = NavalParallelEnv(cfg, record_replays=False)
    opts = {"classes": classes, "loadouts": PINNED}
    if teams:
        opts["teams"] = teams
    env.reset(seed=seed, options=opts)
    for sh in env._world.ships.values():
        sh.reload_t = sh.reload_time
    return env


def test_ship_class_registry():
    from naval.ships import SHIP_CLASSES, get_class
    assert {"patrol", "supply"} <= set(SHIP_CLASSES)
    assert get_class(None).name == "patrol" and get_class("Supply").name == "supply"
    with pytest.raises(ValueError):
        get_class("battleship")
    sup = get_class("supply")
    st = sup.stats(MatchConfig())
    assert st["max_hp"] == 300.0 and st["radar_range"] == 0.0 and st["barrels"] == 2
    assert st["max_range"] == 250.0 and st["shell_ranges"][-1] == 250.0
    assert len(st["shell_ranges"]) == 5
    with pytest.raises(ValueError):
        get_class("patrol").stats(MatchConfig())   # patrol needs a loadout


def test_patrol_default_is_unchanged():
    """Same seed + actions: no class option == explicit patrol, tick for tick."""
    finals = []
    for opts in ({}, {"classes": {"ship_0": "patrol", "ship_1": "patrol"}}):
        env = NavalParallelEnv(MatchConfig(spawn_margin=330.0), record_replays=False)
        env.reset(seed=5, options=opts)
        rng = np.random.default_rng(77)
        while env.agents:
            env.step(_random_actions(rng, env))
        w = env._world
        finals.append((env._step_count, len(w.event_log),
                       [(s.x, s.y, s.hp, s.heading, s.turret) for s in w.ships.values()],
                       env._observe("ship_0").tolist()))
    assert finals[0] == finals[1]


def test_supply_stats_and_visual_only_sight():
    env = _class_env(300.0, {"ship_0": "supply", "ship_1": "patrol"})
    s0 = env._world.ships["ship_0"]
    assert s0.max_hp == 300.0 and s0.hp == 300.0 and s0.damage_control
    assert s0.radar_range == 0.0 and s0.sight(env.cfg) == env.cfg.visual_range
    assert env._loadouts["ship_0"] is None and env._loadouts["ship_1"] is not None
    hold = np.array([1, 1, 1, 0, 0])
    obs, *_ = env.step({"ship_0": hold, "ship_1": hold})
    assert obs["ship_0"][12] == 0.0          # enemy at 300 px: not seen without radar
    assert obs["ship_1"][12] == 1.0          # the patrol boat's radar sees it
    assert obs["ship_0"][11] == pytest.approx(250.0 / env.cfg.radar_range)
    near = _class_env(150.0, {"ship_0": "supply", "ship_1": "patrol"})
    obs, *_ = near.step({"ship_0": hold, "ship_1": hold})
    assert obs["ship_0"][12] == 1.0          # 150 px: by eye


def test_supply_30mm_salvo_and_reload():
    env = _class_env(600.0, {"ship_0": "supply", "ship_1": "supply"},
                     part_damage=False)
    s0 = env._world.ships["ship_0"]
    assert s0.reload_time == 0.25
    fire = np.array([1, 1, 1, 4, 1])
    hold = np.array([1, 1, 1, 0, 0])
    env.step({"ship_0": fire, "ship_1": hold})
    shells = env._world.shells
    assert len(shells) == 2 and all(sh.damage == 8.0 for sh in shells)
    assert all(abs(math.hypot(sh.vx, sh.vy) - 770.0) < 1e-6 for sh in shells)
    per_tick = []
    for _ in range(40):                       # 4 s of holding the trigger
        n = len(env._world.event_log)
        env.step({"ship_0": fire, "ship_1": hold})
        per_tick.append(sum(e["type"] == "fire" for e in env._world.event_log[n:]))
    assert set(per_tick) == {0, 2}             # 2 shells per salvo
    salvos = [i for i, k in enumerate(per_tick) if k]
    gaps = np.diff(salvos)
    assert set(gaps) <= {2, 3}                 # 0.2 / 0.3 s at dt 0.1 ...
    assert np.mean(gaps) * env.cfg.dt == pytest.approx(0.25, abs=0.01)   # ... 0.25 s avg
    # a hit takes 8 HP
    env = _class_env(200.0, {"ship_0": "supply", "ship_1": "patrol"},
                     base_spread=0.0, fire_chance=0.0, detonation_chance=0.0,
                     part_damage=False)
    s0 = env._world.ships["ship_0"]
    s0.base_spread = s0.spread_per_px = s0.range_spread_frac = 0.0
    s1 = env._world.ships["ship_1"]
    hp = s1.hp
    env.step({"ship_0": np.array([1, 1, 1, 3, 1]), "ship_1": hold})   # aims 218.75
    for _ in range(5):
        env.step({"ship_0": hold, "ship_1": hold})
    hits = [e for e in env._world.event_log if e["type"] == "hit"]
    assert len(hits) == 2 and all(e["damage"] == 8.0 for e in hits)
    assert s1.hp == hp - 16.0


def test_supply_speed_depends_on_cargo():
    from naval.ships import knots_to_px
    env = _class_env(600.0, {"ship_0": "supply", "ship_1": "patrol"})
    s0 = env._world.ships["ship_0"]
    assert s0.thrust / env.cfg.drag == pytest.approx(knots_to_px(25.0))
    s0.cargo = 1000.0
    s0.update_cargo_speed()
    assert s0.thrust / env.cfg.drag == pytest.approx(knots_to_px(32.5))
    s0.cargo = 0.0
    s0.update_cargo_speed()
    assert s0.thrust / env.cfg.drag == pytest.approx(knots_to_px(40.0))
    full = 0.0
    for _ in range(150):                      # 15 s flat out: near top speed
        env.step({"ship_0": np.array([2, 1, 1, 0, 0]), "ship_1": np.array([1, 1, 1, 0, 0])})
        full = math.hypot(s0.vx, s0.vy)
    assert full == pytest.approx(knots_to_px(40.0), rel=0.01)


def test_supply_heals_allies_in_radius_not_itself():
    env = _class_env(120.0, {"ship_0": "supply", "ship_1": "patrol"},
                     teams={"ship_0": 0, "ship_1": 0})
    s0, s1 = env._world.ships["ship_0"], env._world.ships["ship_1"]
    s0.hp = 250.0                             # above the damage-control cap (240)
    s1.hp = 50.0
    hold = np.array([1, 1, 1, 0, 0])
    for _ in range(10):                       # 1 s
        env.step({"ship_0": hold, "ship_1": hold})
    assert s1.hp == pytest.approx(55.0)
    assert s0.hp == 250.0                     # never heals itself
    assert s0.cargo == pytest.approx(1995.0)
    v_full = s0.thrust
    s1.hp = s1.max_hp - 0.2                   # tops up to max, pays only what it uses
    env.step({"ship_0": hold, "ship_1": hold})
    assert s1.hp == s1.max_hp and s0.cargo == pytest.approx(1994.8)
    assert s0.thrust > v_full                  # lighter -> faster
    # enemies and ships out of range get nothing
    enemy = _class_env(120.0, {"ship_0": "supply", "ship_1": "patrol"})
    enemy._world.ships["ship_1"].hp = 50.0
    enemy.step({"ship_0": hold, "ship_1": hold})
    assert enemy._world.ships["ship_1"].hp == 50.0
    far = _class_env(400.0, {"ship_0": "supply", "ship_1": "patrol"},
                     teams={"ship_0": 0, "ship_1": 0})
    far._world.ships["ship_1"].hp = 50.0
    far.step({"ship_0": hold, "ship_1": hold})
    assert far._world.ships["ship_1"].hp == 50.0
    # an empty hold heals nothing
    env._world.ships["ship_0"].cargo = 0.0
    s1.hp = 50.0
    env.step({"ship_0": hold, "ship_1": hold})
    assert s1.hp == 50.0


def test_class_and_cargo_reach_the_replay(tmp_path):
    env = NavalParallelEnv(MatchConfig(timeout_s=0.3), record_replays=True,
                           replays_dir=str(tmp_path))
    env.reset(seed=2, options={"classes": {"ship_0": "supply"}})
    while env.agents:
        env.step({})
    rep = json.loads(open(env.last_replay_path).read())
    assert rep["version"] == 2
    a0, a1 = rep["agents"]["ship_0"], rep["agents"]["ship_1"]
    assert a0["class"] == "supply" and a0["loadout"] is None
    assert a0["stats"]["max_hp"] == 300.0 and a0["stats"]["cargo"] == 2000.0
    assert a1["class"] == "patrol" and a1["loadout"] is not None
    s0, s1 = rep["ticks"][-1]["ships"]
    assert s0["cargo"] == 2000.0 and "cargo" not in s1


def test_30mm_uses_the_small_gun_sound():
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "viewer"))
    import sfx
    tick = {"events": [{"type": "fire", "agent": "ship_0"}]}
    assert sfx.tick_sounds(tick) == ["gun"]                       # old replays
    assert sfx.tick_sounds(tick, {"ship_0"}) == ["gun_small"]
    rep = {"agents": {"ship_0": {"class": "supply"}, "ship_1": {"class": "patrol"}}}
    assert sfx.small_gun_agents(rep) == {"ship_0"}
    assert len(sfx.SOUNDS["gun_small"]) < len(sfx.SOUNDS["gun"])


def test_swap_sides_spawns():
    env = NavalParallelEnv(MatchConfig(), record_replays=False)
    env.reset(seed=1)
    w0 = env._world.ships["ship_0"].x
    env.reset(seed=1, options={"swap_sides": True})
    s0, s1 = env._world.ships["ship_0"], env._world.ships["ship_1"]
    assert s0.x > s1.x and s0.x != w0
    assert abs(s0.heading - math.pi) < 1e-9


def test_east_side_sees_a_mirrored_world():
    """With identical loadouts the two ships see the same observation at the
    start and after mirrored-equal actions (both turn 'left' in their own
    frame), so one policy plays both sides the same way."""
    lo = dict(armor=20, speed=20, turret=20, range=20, reload=20)
    env = NavalParallelEnv(MatchConfig(fire_chance=0.0, detonation_chance=0.0),
                           record_replays=False)
    obs, _ = env.reset(seed=3, options={"loadouts": {"ship_0": lo, "ship_1": lo}})
    assert np.allclose(obs["ship_0"], obs["ship_1"], atol=1e-5)
    act = np.array([2, 0, 0, 2, 0])          # accelerate, turn left, turret left
    for _ in range(15):
        obs, *_ = env.step({"ship_0": act, "ship_1": act})
    assert np.allclose(obs["ship_0"], obs["ship_1"], atol=1e-4)
    s0, s1 = env._world.ships["ship_0"], env._world.ships["ship_1"]
    assert abs(s0.y - s1.y) < 1e-6 and abs((s0.x - 500) + (s1.x - 500)) < 1e-6
