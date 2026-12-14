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
    assert OBS_DIM == 265      # v13: + 6 refit2 SAM / helo / loadout features (v12 = 259)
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
        get_class("zeppelin")      # (was "carrier": 鹈鹕号 exists since 2026-12-13)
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


def test_supply_30mm_salvo_and_reload(prerefit):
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


def test_mirror_symmetry_holds_with_torpedoes_and_missiles(prerefit):
    """Two cruisers, mirrored-equal actions incl. torpedo and missile
    launches: both see the same observation (own torpedoes / missiles,
    each other's missiles at once, torpedoes up close). Interceptors always
    kill here (p = 1) so no one-sided random roll breaks the symmetry."""
    cfg = MatchConfig(fire_chance=0.0, detonation_chance=0.0, part_damage=False, 
                      spawn_margin=380.0, intercept_p=1.0,  # 240 px apart
                      missile_min_range=0.0)
    env = NavalParallelEnv(cfg, record_replays=False)
    classes = {"ship_0": "cruiser", "ship_1": "cruiser"}
    obs, _ = env.reset(seed=3, options={"classes": classes})
    assert np.allclose(obs["ship_0"], obs["ship_1"], atol=1e-5)
    launch = np.array([1, 0, 0, 0, 0, 1, 1])     # turret left, torpedo + missile
    hold = np.array([1, 1, 1, 0, 0, 0, 0])
    obs, *_ = env.step({"ship_0": launch, "ship_1": launch})
    assert len(env._world.torpedoes) == 2
    from naval.env import _EMSL_BASE, _ETORP_BASE, _OMSL_BASE, _OTORP_BASE, _VLS_BASE
    assert obs["ship_0"][_EMSL_BASE] != 0.0 and obs["ship_0"][_OMSL_BASE] != 0.0
    # both frames: "the enemy (missile) is to the east", own missile likewise
    assert obs["ship_0"][_EMSL_BASE] > 0.0 and obs["ship_1"][_OMSL_BASE] > 0.0
    assert obs["ship_0"][_VLS_BASE] > 0.0
    seen = False
    for _ in range(80):
        obs, *_ = env.step({"ship_0": hold, "ship_1": hold})
        assert np.allclose(obs["ship_0"], obs["ship_1"], atol=1e-4)
        if not env.agents:
            break
        seen = seen or obs["ship_0"][91] != 0.0
    assert _ETORP_BASE == 91 and _OTORP_BASE == 103
    assert (_VLS_BASE, _EMSL_BASE, _OMSL_BASE) == (107, 109, 121)
    assert seen, "the enemy torpedo should come within detection range"
    kills = [e for e in env._world.event_log if e["type"] == "intercept_kill"]
    assert len(kills) == 2 and {e["agent"] for e in kills} == {"ship_0", "ship_1"}


# ---------------------------------------------------------------------------
# torpedoes + cruiser (小狗子号)
# ---------------------------------------------------------------------------
LAUNCH = np.array([1, 1, 1, 0, 0, 1])
HOLD6 = np.array([1, 1, 1, 0, 0, 0])


def _cruiser_env(gap, opp="patrol", **cfg_kw):
    # unit tests below exercise single missiles; salvos are tested separately
    cfg_kw.setdefault("vls_per_missile", 2.5)
    cfg_kw.setdefault("intercept_cooldown", 1.5)
    cfg_kw.setdefault("part_damage", False)
    cfg_kw.setdefault("ciws_surface_range", 0.0)   # tested on its own below
    cfg_kw.setdefault("fire_chance", 0.0)
    cfg_kw.setdefault("detonation_chance", 0.0)
    return _class_env(gap, {"ship_0": "cruiser", "ship_1": opp}, **cfg_kw)


def test_action_shape_has_launch_dim():
    from naval.world import HOLD_ACTION, _norm_action
    assert ACTION_SHAPE == (3, 3, 3, 5, 2, 2, 8)
    assert HOLD_ACTION == (1, 1, 1, 0, 0, 0, 0)
    assert _norm_action([1, 1, 1, 0, 1]) == (1, 1, 1, 0, 1, 0, 0)   # old 5-int actions
    assert _norm_action([1, 1, 1, 0, 0, 7]) == (1, 1, 1, 0, 0, 1, 0)   # old 6-int actions
    assert _norm_action([1, 1, 1, 0, 0, 0, 99]) == (1, 1, 1, 0, 0, 0, 7)


def test_cruiser_class_stats():
    from naval.ships import get_class, knots_to_px
    st = get_class("cruiser").stats(MatchConfig())
    assert st["max_hp"] == 450.0 and st["thrust"] == pytest.approx(knots_to_px(30.0))
    assert st["gun_mounts"] == (18.0,) and st["barrels"] == 1
    assert st["shell_damage"] == 30.0 and st["reload_s"] == pytest.approx(0.5)
    assert st["max_range"] == 450.0 and st["shell_speed"] == MatchConfig().shell_speed
    assert sorted(st["torpedo_tubes"]) == [-120.0, -60.0, 0.0, 60.0, 120.0, 180.0]
    assert st["satellite"] and st["hull_half_len"] == 30.0 and st["hull_beam"] == 10.0
    assert get_class("cruiser").display_name == "小狗子号"
    env = _cruiser_env(800.0)
    s0 = env._world.ships["ship_0"]
    assert s0.damage_control and s0.detonation_mult == 1.0
    assert s0.sight(env.cfg) >= math.hypot(1000.0, 1000.0)
    s0.parts["radar"] = 5.0                     # the satellite link does not need radar
    obs, *_ = env.step({"ship_0": HOLD6, "ship_1": HOLD6})
    assert obs["ship_0"][12] == 1.0 and obs["ship_0"][21] == pytest.approx(800 / 450, rel=1e-3)
    assert obs["ship_1"][12] == 0.0             # the patrol boat's radar: 450 px
    assert obs["ship_0"][88] == 1.0             # all 6 tubes loaded
    assert obs["ship_1"][88] == 0.0 and obs["ship_1"][89] == 0.0   # no tubes
    env.step({"ship_0": np.array([1, 1, 1, 4, 1, 0]), "ship_1": HOLD6})
    assert len(env._world.shells) == 1          # one single 76 mm mount


def test_patrol_ignores_launch():
    env = _world_env(400.0)
    env.step({"ship_0": LAUNCH, "ship_1": LAUNCH})
    assert env._world.torpedoes == []


def test_torpedo_kinematics_speed_and_max_run():
    from naval.config import TORPEDO_MAX_RUN
    assert TORPEDO_MAX_RUN == pytest.approx(1500.0)          # default: crosses the map
    env = _cruiser_env(800.0, torpedo_max_run=600.0)           # short run for the test
    w = env._world
    env.step({"ship_0": LAUNCH, "ship_1": HOLD6})
    (tp,) = w.torpedoes
    s0 = w.ships["ship_0"]
    assert tp.owner == "ship_0" and tp.heading == pytest.approx(s0.turret)
    x0 = tp.x
    for _ in range(10):
        env.step({"ship_0": HOLD6, "ship_1": HOLD6})
    assert tp.x - x0 == pytest.approx(env.cfg.torpedo_speed * 1.0)   # 20 px/s, straight
    assert env.cfg.torpedo_speed == pytest.approx(20.0)
    # turn ship_1 away so the torpedo misses, then it sinks after 600 px
    w.ships["ship_1"].y += 200.0
    n = 0
    while w.torpedoes:
        env.step({"ship_0": HOLD6, "ship_1": HOLD6})
        n += 1
    end = next(e for e in w.event_log if e["type"] == "torpedo_end")
    assert end["reason"] == "spent" and end["id"] == tp.id
    assert tp.run == pytest.approx(600.0)
    assert 11 + n == pytest.approx(300, abs=1)       # 600 px / 20 px/s = 30 s


def test_launch_needs_an_aligned_loaded_tube_and_tubes_reload_alone():
    env = _cruiser_env(800.0)
    w = env._world
    s0 = w.ships["ship_0"]
    env.step({"ship_0": LAUNCH, "ship_1": HOLD6})
    assert len(w.torpedoes) == 1 and s0.tube_left[0] > 0      # bow tube fired
    env.step({"ship_0": LAUNCH, "ship_1": HOLD6})              # bow empty, +-60 too far
    assert len(w.torpedoes) == 1
    s0.turret = s0.heading + math.radians(40.0)                # within 35 of the +60 tube
    env.step({"ship_0": LAUNCH, "ship_1": HOLD6})
    assert len(w.torpedoes) == 2 and s0.tube_left[1] > 0
    assert w.torpedoes[1].heading == pytest.approx(s0.turret)  # runs on the turret bearing
    tl = w.event_log[-1] if w.event_log[-1]["type"] == "torpedo_launch" else next(
        e for e in reversed(w.event_log) if e["type"] == "torpedo_launch")
    assert tl["tube"] == 1
    # a tube far from the bearing never fires: only 4 tubes (+-120, 180, -60)
    # are left, and 90 deg is 30 deg from +120 -> fires that one
    s0.turret = s0.heading + math.radians(90.0)
    env.step({"ship_0": LAUNCH, "ship_1": HOLD6})
    assert s0.tube_left[3] > 0
    for k in (2, 4, 5):
        assert s0.tube_left[k] == 0.0
    # each tube reloads on its own: the bow tube after 20 s, not before
    while s0.tube_left[0] > 0.25:
        env.step({"ship_0": HOLD6, "ship_1": HOLD6})
    assert s0.tube_left[1] > 0.0 and s0.tube_left[3] > 0.0
    s0.turret = s0.heading
    n = len(w.event_log)
    env.step({"ship_0": LAUNCH, "ship_1": HOLD6})              # 0.1 s left: not yet
    assert s0.tube_left[0] == pytest.approx(0.1)
    assert not any(e["type"] == "torpedo_launch" for e in w.event_log[n:])
    env.step({"ship_0": LAUNCH, "ship_1": HOLD6})
    assert any(e["type"] == "torpedo_launch" for e in w.event_log[n:])
    from naval.env import _TORP_BASE
    o = env._observe("ship_0")
    assert o[_TORP_BASE] == pytest.approx(3 / 6)


def test_launch_only_within_the_arc():
    """With a single tube (bow only), a bearing 40 deg off does not launch."""
    env = _cruiser_env(800.0)
    s0 = env._world.ships["ship_0"]
    s0.torpedo_tubes = (0.0,)
    s0.tube_left = [0.0]
    s0.turret = s0.heading + math.radians(40.0)
    env.step({"ship_0": LAUNCH, "ship_1": HOLD6})
    assert env._world.torpedoes == []
    s0.turret = s0.heading + math.radians(30.0)
    env.step({"ship_0": LAUNCH, "ship_1": HOLD6})
    assert len(env._world.torpedoes) == 1


def test_torpedo_hits_the_hull_damages_and_credits_the_launcher(prerefit):
    env = _cruiser_env(200.0, shaping=True, aim_reward=0.0, near_miss_reward=0.0,
                       approach_reward=0.0, hit_reward_per_damage=0.05)
    w = env._world
    s1 = w.ships["ship_1"]
    s1.max_hp = s1.hp = 300.0
    env.step({"ship_0": LAUNCH, "ship_1": HOLD6})
    total = 0.0
    for _ in range(150):
        _, r, *_ = env.step({"ship_0": HOLD6, "ship_1": HOLD6})
        total += r["ship_0"]
        if any(e["type"] == "torpedo_hit" for e in w.event_log):
            break
    th = next(e for e in w.event_log if e["type"] == "torpedo_hit")
    assert th["agent"] == "ship_0" and th["on"] == "ship_1"
    hit = next(e for e in w.event_log if e["type"] == "hit")
    assert hit["by"] == "ship_0" and hit["damage"] == 120.0 and hit["weapon"] == "torpedo"
    assert s1.hp == pytest.approx(180.0)
    assert total == pytest.approx(0.05 * 120.0)               # shaping counts it like a hit
    assert w.torpedoes == []
    # it touched the capsule: within hull_beam + pad of the centre line
    from naval.world import _hull_dist
    assert _hull_dist(s1, th["x"], th["y"], env.cfg) <= s1.hull_beam + env.cfg.torpedo_hit_pad
    # the bow of ship_1 is at x = 600 - 24: the hit is right in front of it
    assert th["x"] < s1.x - s1.hull_half_len + 0.1 and th["x"] > s1.x - 24 - 14


def test_torpedo_effects_scale_and_detonation_cap(prerefit):
    env = _cruiser_env(200.0, detonation_chance=1.0)
    w = env._world
    w.ships["ship_1"].max_hp = w.ships["ship_1"].hp = 300.0
    import naval.world as W
    old = W.World._apply_hit
    seen = {}

    def spy(self, *a, **k):
        seen.update(effect=a[3], cap=k.get("det_cap"))
        return old(self, *a, **k)
    W.World._apply_hit = spy
    try:
        env.step({"ship_0": LAUNCH, "ship_1": HOLD6})
        for _ in range(150):
            env.step({"ship_0": HOLD6, "ship_1": HOLD6})
            if seen:
                break
    finally:
        W.World._apply_hit = old
    assert seen == {"effect": 1.5, "cap": env.cfg.torpedo_det_cap}


def test_torpedo_friendly_fire_but_never_the_launcher():
    env = _cruiser_env(200.0, opp="cruiser")
    w = env._world
    s0, s1 = w.ships["ship_0"], w.ships["ship_1"]
    # ship_1 launches towards ship_0 ... and a torpedo of ship_0's own is
    # placed right on ship_0's hull: it must not hit its launcher
    from naval.world import Torpedo
    w.torpedoes.append(Torpedo(99, "ship_0", s0.x, s0.y, 0.0, 20.0))
    env.step({"ship_0": HOLD6, "ship_1": HOLD6})
    assert not any(e["type"] == "torpedo_hit" for e in w.event_log)
    # a third ship on ship_0's team in the path: friendly fire hits it
    env2 = _cruiser_env(400.0, opp="cruiser", )
    w2 = env2._world
    a, b = w2.ships["ship_0"], w2.ships["ship_1"]
    b.team = a.team                       # allies now
    env2.step({"ship_0": LAUNCH, "ship_1": HOLD6})
    for _ in range(300):
        env2.step({"ship_0": HOLD6, "ship_1": HOLD6})
        if any(e["type"] == "torpedo_hit" for e in w2.event_log):
            break
    th = next(e for e in w2.event_log if e["type"] == "torpedo_hit")
    assert th["agent"] == "ship_0" and th["on"] == "ship_1"
    assert b.hp == pytest.approx(450.0 - 120.0)


def test_enemy_torpedo_detection_radius():
    """Eyes see enemy torpedoes within 100 px; the cruiser's sonar 300 px.
    Offsets are normalized by the fixed TORPEDO_OBS_NORM (300 px)."""
    from naval.world import Torpedo
    from naval.env import _ETORP_BASE, _OTORP_BASE
    from naval.config import TORPEDO_OBS_NORM
    assert TORPEDO_OBS_NORM == 300.0
    # patrol boat (no sonar) watched by a cruiser's torpedo
    env = _cruiser_env(800.0, opp="patrol")
    w = env._world
    s1 = w.ships["ship_1"]
    assert s1.sonar_range == 0.0 and s1.torpedo_detect(env.cfg) == 100.0
    tp = Torpedo(1, "ship_0", s1.x - 150.0, s1.y, 0.0, 20.0)
    w.torpedoes.append(tp)
    o = env._observe("ship_1")
    assert np.all(o[_ETORP_BASE:_OTORP_BASE] == 0.0)          # 150 px: unseen by eye
    assert env._observe("ship_0")[_OTORP_BASE] != 0.0          # its owner knows
    tp.x = s1.x - 80.0
    o = env._observe("ship_1")      # ship_1 starts east: mirrored, dx -> +80 / 300
    assert o[_ETORP_BASE] == pytest.approx(80.0 / 300.0)
    assert o[_ETORP_BASE + 2] == pytest.approx(-1.0)           # closing at 20 px/s
    # cruiser: sonar 300 px
    env = _cruiser_env(800.0, opp="cruiser")
    w = env._world
    s0 = w.ships["ship_0"]
    assert s0.sonar_range == 300.0 and s0.torpedo_detect(env.cfg) == 300.0
    tp = Torpedo(1, "ship_1", s0.x + 250.0, s0.y, math.pi, 20.0)
    w.torpedoes.append(tp)
    o = env._observe("ship_0")
    assert o[_ETORP_BASE] == pytest.approx(250.0 / 300.0)      # in range, stays <= 1
    assert o[_ETORP_BASE + 2] == pytest.approx(-1.0)
    tp.x = s0.x + 320.0
    assert np.all(env._observe("ship_0")[_ETORP_BASE:_OTORP_BASE] == 0.0)   # beyond sonar
    # the satellite does not see torpedoes; radar does not either
    assert s0.sight(env.cfg) > 320.0


def test_sonar_range_per_class(prerefit):
    from naval.ships import get_class
    assert get_class("patrol").sonar_range == 0.0
    assert get_class("supply").sonar_range == 0.0
    assert get_class("cruiser").sonar_range == 300.0
    st = get_class("cruiser").stats(MatchConfig())
    assert st["sonar_range"] == 300.0 and st["ciws"] == 1


def test_blind_launch_is_penalized():
    kw = dict(shaping=True, aim_reward=0.0, near_miss_reward=0.0, hit_reward_per_damage=0.0,
              approach_reward=0.0, blind_fire_penalty=0.5)
    env = _cruiser_env(800.0, **kw)
    env._world.ships["ship_0"].satellite = False
    env._world.ships["ship_0"].radar_range = 100.0
    _, r, *_ = env.step({"ship_0": LAUNCH, "ship_1": HOLD6})
    assert r["ship_0"] == -0.5
    seen = _cruiser_env(800.0, **kw)          # satellite: the enemy is always in sight
    _, r, *_ = seen.step({"ship_0": LAUNCH, "ship_1": HOLD6})
    assert r["ship_0"] == 0.0


def test_torpedoes_reach_the_replay(tmp_path):
    cfg = MatchConfig(timeout_s=1.0, spawn_margin=380.0)
    env = NavalParallelEnv(cfg, record_replays=True, replays_dir=str(tmp_path))
    env.reset(seed=4, options={"classes": {"ship_0": "cruiser", "ship_1": "patrol"}})
    while env.agents:
        env.step({"ship_0": LAUNCH, "ship_1": HOLD6})
    rep = json.loads(open(env.last_replay_path).read())
    assert rep["agents"]["ship_0"]["class"] == "cruiser"
    assert rep["agents"]["ship_0"]["class_name"] == "小狗子号"
    last = rep["ticks"][-1]
    assert last["torpedoes"] and {"id", "owner", "x", "y", "heading"} <= set(last["torpedoes"][0])
    assert any(e["type"] == "torpedo_launch" for t in rep["ticks"] for e in t["events"])
    assert "tubes" in last["ships"][0] and "tubes" not in last["ships"][1]


def test_init_adapter_pads_inputs_and_adds_a_hold_biased_launch_head():
    torch = pytest.importorskip("torch")
    import torch.nn as nn
    from train.train_ppo import ActorCritic, adapt_state_dict
    new = ActorCritic()
    dst = new.state_dict()
    # an "old" checkpoint: 88 inputs, 5 heads (before torpedoes and missiles)
    old = {k: v.clone() for k, v in dst.items()
           if not k.startswith(("policy_heads.5.", "policy_heads.6."))}
    for k in ("trunk.0.weight", "v_trunk.0.weight"):
        old[k] = torch.randn(256, 88)
    fitted, notes = adapt_state_dict(old, dst)
    new.load_state_dict(fitted)
    assert fitted["trunk.0.weight"].shape == (256, OBS_DIM)
    assert torch.equal(fitted["trunk.0.weight"][:, :88], old["trunk.0.weight"])
    assert torch.all(fitted["trunk.0.weight"][:, 88:] == 0)
    for h in (5, 6):
        b = fitted[f"policy_heads.{h}.bias"].tolist()
        assert b[0] == 2.0 and all(x <= -2.0 for x in b[1:])     # starts on "hold"
        assert torch.all(fitted[f"policy_heads.{h}.weight"] == 0)
    assert len(notes) == 4
    obs = torch.zeros(4, OBS_DIM)
    for h in (5, 6):
        probs = torch.softmax(new.policy_heads[h](new.trunk(obs)), -1)
        assert torch.all(probs[:, 0] > 0.97)
    # anything else missing is still an error
    bad = dict(old)
    del bad["value_head.bias"]
    with pytest.raises(ValueError):
        adapt_state_dict(bad, dst)


def test_torpedo_sounds_and_crew_lines(tmp_path, prerefit):
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "viewer"))
    import sfx
    tick = {"events": [{"type": "torpedo_launch", "agent": "ship_0"}]}
    assert sfx.tick_sounds(tick) == ["launch"]
    tick = {"events": [{"type": "torpedo_hit", "agent": "ship_0", "on": "ship_1"},
                       {"type": "hit", "by": "ship_0", "on": "ship_1", "weapon": "torpedo"}]}
    assert sfx.tick_sounds(tick) == ["torpedo"]       # the deep boom, not a shell hit
    assert len(sfx.SOUNDS["torpedo"]) > len(sfx.SOUNDS["hit"])
    voices = sfx.load_voices()
    for side in ("blue", "red"):
        for key in ("torpedo_warn", "torpedo_away"):
            assert (side, key) in voices and key in sfx.LINE_TEXT
    # a replay: ship_0 launches; ship_1 calls out the torpedo once it is within 100 px
    env = NavalParallelEnv(MatchConfig(timeout_s=20.0, spawn_margin=380.0, fire_chance=0.0,
                                       part_damage=False), record_replays=True,
                           replays_dir=str(tmp_path))
    env.reset(seed=4, options={"classes": {"ship_0": "cruiser", "ship_1": "patrol"}})
    t = 0
    while env.agents:
        # launch after "Enemy contact!" (tick 0) and the 3 s gap between lines
        env.step({"ship_0": LAUNCH if t == 35 else HOLD6, "ship_1": HOLD6})
        t += 1
    rep = json.loads(open(env.last_replay_path).read())
    sched = sfx.voice_schedule(rep)
    away = [(i, s) for i, s, k in sched if k == "torpedo_away"]
    warn = [(i, s) for i, s, k in sched if k == "torpedo_warn"]
    assert away == [(36, "blue")]
    assert len(warn) == 1 and warn[0][1] == "red"
    i = warn[0][0]
    tp = rep["ticks"][i]["torpedoes"][0]
    s1 = rep["ticks"][i]["ships"][1]
    assert math.hypot(tp["x"] - s1["x"], tp["y"] - s1["y"]) <= 100.0


# ---------------------------------------------------------------------------
# missiles (VLS on the cruiser 小狗子号)
# ---------------------------------------------------------------------------
MSL = np.array([1, 1, 1, 0, 0, 0, 1])
HOLD7 = np.array([1, 1, 1, 0, 0, 0, 0])


def test_cruiser_has_a_vls_and_patrol_does_not():
    from naval.ships import get_class
    assert get_class("cruiser").stats(MatchConfig())["vls_cells"] == 90
    for c in ("patrol", "supply"):
        assert get_class(c).vls_cells == 0
    cfg = MatchConfig()
    assert cfg.missile_speed == pytest.approx(190.0) and cfg.missile_damage == 150.0
    assert (cfg.vls_per_missile == 2.5 and cfg.salvo_options == (1, 2, 4, 8, 16, 32, 90)
            and cfg.salvo_ripple == 0.8
            and cfg.intercept_cooldown == 0.8 and cfg.intercept_range == 400.0)
    assert cfg.intercept_p == 0.7


def test_missile_kinematics_and_homing():
    env = _cruiser_env(800.0)
    w = env._world
    s0, s1 = w.ships["ship_0"], w.ships["ship_1"]
    env.step({"ship_0": MSL, "ship_1": HOLD7})
    (m,) = w.missiles
    assert m.kind == "missile" and m.target == "ship_1" and m.owner == "ship_0"
    assert m.heading == pytest.approx(0.0, abs=1e-9)          # launched at the target
    assert m.x - s0.x == pytest.approx(19.0)                  # 190 px/s
    # the target jumps 300 px north: the missile turns towards it, at most
    # 1.2 rad/s, and flies at constant speed
    s1.y += 300.0
    turns = []
    for _ in range(10):
        h, x, y = m.heading, m.x, m.y
        env.step({"ship_0": HOLD7, "ship_1": HOLD7})
        turns.append(m.heading - h)
        assert -1e-9 <= m.heading - h <= 1.2 * 0.1 + 1e-9      # turns left (towards it)
        assert math.hypot(m.x - x, m.y - y) == pytest.approx(19.0, rel=1e-3)
    assert turns[0] == pytest.approx(0.12)                    # rate-limited at first ...
    bearing = math.atan2(s1.y - m.y, s1.x - m.x)
    assert m.heading == pytest.approx(bearing, abs=0.02)      # ... then on the bearing
    for _ in range(100):
        env.step({"ship_0": HOLD7, "ship_1": HOLD7})
        if not w.missiles:
            break
    assert any(e["type"] == "missile_hit" for e in w.event_log), "homing should still hit"


def test_missile_launch_needs_lock_and_vls_cooldown(prerefit2):
    from naval.env import _VLS_BASE
    env = _cruiser_env(800.0)
    w = env._world
    s0 = w.ships["ship_0"]
    s0.satellite = False                       # radar only (450 px): no lock at 800
    obs, *_ = env.step({"ship_0": MSL, "ship_1": HOLD7})
    assert w.missiles == [] and obs["ship_0"][_VLS_BASE + 1] == 0.0
    assert obs["ship_0"][_VLS_BASE] == 0.0                    # VLS is ready
    s0.satellite = True                        # lock again
    obs, *_ = env.step({"ship_0": HOLD7, "ship_1": HOLD7})
    assert obs["ship_0"][_VLS_BASE + 1] == 1.0
    obs, *_ = env.step({"ship_0": MSL, "ship_1": HOLD7})
    s0 = w.ships["ship_0"]
    assert len(w.missiles) == 1 and obs["ship_0"][_VLS_BASE] == pytest.approx(
        min(1.0, s0.vls_left / (8 * env.cfg.vls_per_missile)), abs=1e-5)
    n = 1
    for k in range(30):                        # one launch per 2.5 s while held
        obs, *_ = env.step({"ship_0": MSL, "ship_1": HOLD7})
        n_now = sum(e["type"] == "missile_launch" for e in w.event_log)
        if k < 24:
            assert n_now == 1, k
        n = n_now
    assert n == 2
    # a dead target gives no lock
    w.ships["ship_1"].dead = True
    s0.vls_left = 0.0
    env.step({"ship_0": MSL, "ship_1": HOLD7})
    assert sum(e["type"] == "missile_launch" for e in w.event_log) == 2


def test_missile_minimum_range_blocks_close_launch():
    from naval.env import _VLS_BASE
    env = _cruiser_env(250.0)                  # inside the 300 px minimum range
    w = env._world
    obs, *_ = env.step({"ship_0": HOLD7, "ship_1": HOLD7})
    assert obs["ship_0"][_VLS_BASE + 1] == 0.0  # no launchable lock
    env.step({"ship_0": MSL, "ship_1": HOLD7})
    assert w.missiles == []
    env = _cruiser_env(400.0)                  # outside it: launches
    w = env._world
    env.step({"ship_0": MSL, "ship_1": HOLD7})
    assert len(w.missiles) == 1


def test_ciws_engages_a_close_surface_ship(prerefit):
    env = _cruiser_env(150.0, ciws_surface_range=200.0)   # patrol 150 px away
    w = env._world
    env.step({"ship_0": HOLD7, "ship_1": HOLD7})
    evs = [e for e in w.event_log if e["type"] == "ciws_fire"]
    assert evs and evs[0]["agent"] == "ship_0" and evs[0].get("surface")
    assert any(sh.battery == "ciws" and sh.damage == env.cfg.ciws_surface_damage
               for sh in w.shells) or any(e["type"] == "hit" and e.get("battery") == "ciws"
                                          for e in w.event_log)
    env = _cruiser_env(400.0, ciws_surface_range=200.0)   # out of range: silent
    env.step({"ship_0": HOLD7, "ship_1": HOLD7})
    assert not [e for e in env._world.event_log if e["type"] == "ciws_fire"]


def test_classes_without_vls_ignore_missile_launch():
    from naval.env import _VLS_BASE
    env = _world_env(300.0)
    obs, *_ = env.step({"ship_0": MSL, "ship_1": MSL})
    assert env._world.missiles == []
    assert obs["ship_0"][_VLS_BASE] == 1.0 and obs["ship_0"][_VLS_BASE + 1] == 0.0
    env2 = _class_env(200.0, {"ship_0": "supply", "ship_1": "supply"})
    env2.step({"ship_0": MSL, "ship_1": MSL})
    assert env2._world.missiles == []


def test_missile_hit_damages_credits_and_scales_effects():
    env = _cruiser_env(400.0, shaping=True, aim_reward=0.0, near_miss_reward=0.0,
                       approach_reward=0.0, hit_reward_per_damage=0.05)
    w = env._world
    s1 = w.ships["ship_1"]
    s1.max_hp = s1.hp = 300.0
    import naval.world as W
    old = W.World._apply_hit
    seen = {}

    def spy(self, *a, **k):
        seen.update(effect=a[3], cap=k.get("det_cap"), dmg=a[2])
        return old(self, *a, **k)
    W.World._apply_hit = spy
    total = 0.0
    try:
        _, r, *_ = env.step({"ship_0": MSL, "ship_1": HOLD7})
        total += r["ship_0"]
        for _ in range(40):
            _, r, *_ = env.step({"ship_0": HOLD7, "ship_1": HOLD7})
            total += r["ship_0"]
            if not w.missiles:
                break
    finally:
        W.World._apply_hit = old
    mh = next(e for e in w.event_log if e["type"] == "missile_hit")
    assert mh["agent"] == "ship_0" and mh["on"] == "ship_1"
    hit = next(e for e in w.event_log if e["type"] == "hit")
    assert hit["by"] == "ship_0" and hit["weapon"] == "missile" and hit["damage"] == 150.0
    assert s1.hp == pytest.approx(150.0)
    assert total == pytest.approx(0.05 * 150.0)
    assert seen == {"effect": 1.5, "cap": env.cfg.missile_det_cap, "dmg": 150.0}
    from naval.world import _hull_dist
    assert _hull_dist(s1, mh["x"], mh["y"], env.cfg) <= s1.hull_beam + env.cfg.missile_hit_pad
    # ~2 s of flight for ~370 px
    i_hit = next(i for i, e in enumerate(w.event_log) if e["type"] == "missile_hit")
    assert not any(e["type"].startswith("intercept") for e in w.event_log[:i_hit])


def _intercept_run(p):
    env = _cruiser_env(800.0, opp="cruiser", intercept_p=p)
    w = env._world
    env.step({"ship_0": HOLD7, "ship_1": MSL})       # ship_1 fires at ship_0
    for _ in range(80):
        env.step({"ship_0": HOLD7, "ship_1": HOLD7})
        if not w.missiles:
            break
    return env, w


def test_auto_interception_kills_with_p1(prerefit2):
    env, w = _intercept_run(1.0)
    log = w.event_log
    il = [e for e in log if e["type"] == "intercept_launch"]
    assert len(il) == 1 and il[0]["agent"] == "ship_0"
    kill = next(e for e in log if e["type"] == "intercept_kill")
    assert kill["agent"] == "ship_0" and kill["missile_owner"] == "ship_1"
    assert not any(e["type"] == "missile_hit" for e in log)
    assert w.ships["ship_0"].hp == w.ships["ship_0"].max_hp
    assert w.missiles == []


def test_interceptor_waits_for_range_and_respects_cooldown(prerefit2):
    env = _cruiser_env(800.0, opp="cruiser", intercept_p=0.0)
    w = env._world
    s0 = w.ships["ship_0"]
    env.step({"ship_0": HOLD7, "ship_1": MSL})
    launches = []
    for t in range(80):
        env.step({"ship_0": HOLD7, "ship_1": HOLD7})
        for e in w.event_log:
            if e["type"] == "intercept_launch" and e not in [x for _, x in launches]:
                m = next((m for m in w.missiles if m.id == e["missile"]), None)
                launches.append((t, e))
                if len(launches) == 1:
                    # the missile flew this tick after the launch decision: it was
                    # within 400 px when the interceptor went
                    assert m is not None
                    assert math.hypot(m.x - s0.x, m.y - s0.y) <= 400.0
                    assert math.hypot(m.x - s0.x, m.y - s0.y) > 400.0 - 2 * 19.0 - 1
        if not w.missiles:
            break
    log = w.event_log
    misses = [e for e in log if e["type"] == "intercept_miss"]
    assert misses and all(e["reason"] == "miss" for e in misses)
    assert not any(e["type"] == "intercept_kill" for e in log)
    assert any(e["type"] == "missile_hit" and e["on"] == "ship_0" for e in log)
    assert len(launches) >= 2
    gaps = [b[0] - a[0] for a, b in zip(launches, launches[1:])]
    assert all(g >= 15 for g in gaps)               # 1.5 s cooldown
    assert w.ships["ship_0"].hp == pytest.approx(450.0 - 150.0)


def test_no_interception_without_vls():
    env = _cruiser_env(400.0, intercept_p=1.0)      # cruiser -> patrol (no VLS)
    w = env._world
    env.step({"ship_0": MSL, "ship_1": HOLD7})
    for _ in range(40):
        env.step({"ship_0": HOLD7, "ship_1": HOLD7})
    assert not any(e["type"].startswith("intercept") for e in w.event_log)
    assert any(e["type"] == "missile_hit" for e in w.event_log)


def test_missiles_visible_in_sight_torpedoes_not():
    from naval.env import _EMSL_BASE, _ETORP_BASE, _OMSL_BASE, _OTORP_BASE
    from naval.world import Missile, Torpedo
    env = _cruiser_env(800.0, opp="cruiser")
    w = env._world
    s0, s1 = w.ships["ship_0"], w.ships["ship_1"]
    w.torpedoes.append(Torpedo(1, "ship_1", s0.x + 350.0, s0.y, math.pi, 20.0))
    w.missiles.append(Missile(7, "ship_1", "missile", s0.x + 700.0, s0.y + 100.0,
                              math.pi, 190.0, 1.2, 12.0, target="ship_0"))
    o = env._observe("ship_0")
    assert np.all(o[_ETORP_BASE:_OTORP_BASE] == 0.0)         # torpedo at 350: beyond sonar
    R = env.cfg.radar_range
    assert o[_EMSL_BASE] == pytest.approx(700.0 / R, rel=1e-5)   # satellite: seen at 700
    assert o[_EMSL_BASE + 1] == pytest.approx(100.0 / R, rel=1e-5)
    assert o[_EMSL_BASE + 2] == pytest.approx(-1.0) and o[_EMSL_BASE + 3] == pytest.approx(0.0, abs=1e-6)
    assert env._observe("ship_1")[_OMSL_BASE] != 0.0          # its owner tracks it
    # a patrol boat (radar 450 px) sees a missile only inside its radar
    env2 = _cruiser_env(800.0)
    w2 = env2._world
    p1 = w2.ships["ship_1"]
    m = Missile(3, "ship_0", "missile", p1.x - 600.0, p1.y, 0.0, 190.0, 1.2, 12.0,
                target="ship_1")
    w2.missiles.append(m)
    assert np.all(env2._observe("ship_1")[_EMSL_BASE:_OMSL_BASE] == 0.0)
    m.x = p1.x - 300.0
    o1 = env2._observe("ship_1")
    # ship_1 is on the east side: its observation is mirrored (dx > 0)
    assert o1[_EMSL_BASE] == pytest.approx(300.0 / R, rel=1e-5)
    # interceptors are not reported as enemy missiles
    w2.missiles.append(Missile(4, "ship_0", "interceptor", p1.x - 100.0, p1.y, 0.0,
                               300.0, 4.0, 3.0, target_id=99))
    o1 = env2._observe("ship_1")
    assert o1[_EMSL_BASE + 4] == 0.0


def test_per_launch_costs():
    kw = dict(shaping=True, aim_reward=0.0, near_miss_reward=0.0, hit_reward_per_damage=0.0,
              approach_reward=0.0, blind_fire_penalty=0.5, torpedo_cost=0.3,
              missile_cost=0.5)
    env = _cruiser_env(800.0, **kw)
    _, r, *_ = env.step({"ship_0": np.array([1, 1, 1, 0, 0, 1, 1]), "ship_1": HOLD7})
    assert r["ship_0"] == pytest.approx(-0.8)           # in sight: no blind penalty
    _, r, *_ = env.step({"ship_0": np.array([1, 1, 1, 0, 0, 0, 1]), "ship_1": HOLD7})
    assert r["ship_0"] == 0.0                           # VLS not ready: no launch, no cost
    assert MatchConfig().torpedo_cost == 0.0 and MatchConfig().missile_cost == 0.0


def test_train_defaults_for_costs_and_cruiser_opponent():
    import subprocess
    import sys
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    src = (root / "train" / "train_ppo.py").read_text()
    assert '"--torpedo-cost", type=float, default=0.3' in src
    assert '"--missile-cost", type=float, default=0.5' in src
    out = subprocess.run([sys.executable, str(root / "naval.py"), "train", "x",
                          "--class", "cruiser", "--dry-run"],
                         capture_output=True, text=True, cwd=root)
    assert "--opp-class patrol" in out.stdout
    out = subprocess.run([sys.executable, str(root / "naval.py"), "train", "x",
                          "--class", "cruiser", "--opp-class", "cruiser", "--dry-run"],
                         capture_output=True, text=True, cwd=root)
    assert "--opp-class cruiser" in out.stdout


def test_adapter_loads_a_torpedo_era_checkpoint():
    torch = pytest.importorskip("torch")
    from train.train_ppo import ActorCritic, adapt_state_dict
    new = ActorCritic()
    dst = new.state_dict()
    old = {k: v.clone() for k, v in dst.items() if not k.startswith("policy_heads.6.")}
    for k in ("trunk.0.weight", "v_trunk.0.weight"):
        old[k] = torch.randn(256, 107)
    fitted, notes = adapt_state_dict(old, dst)
    new.load_state_dict(fitted)
    assert len(notes) == 3
    assert torch.equal(fitted["trunk.0.weight"][:, :107], old["trunk.0.weight"])
    assert torch.all(fitted["trunk.0.weight"][:, 107:] == 0)
    assert torch.equal(fitted["policy_heads.5.bias"], old["policy_heads.5.bias"])
    probs = torch.softmax(new.policy_heads[6](new.trunk(torch.randn(8, OBS_DIM))), -1)
    assert torch.all(probs[:, 0] > 0.97)


def test_missiles_reach_the_replay_sounds_and_crew_lines(tmp_path, prerefit2):
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "viewer"))
    import sfx
    cfg = MatchConfig(timeout_s=12.0, spawn_margin=100.0, fire_chance=0.0,
                      part_damage=False, detonation_chance=0.0, intercept_p=1.0,
                      intercept_range=200.0)   # splash comes > 3 s after "Vampire"
    env = NavalParallelEnv(cfg, record_replays=True, replays_dir=str(tmp_path))
    env.reset(seed=4, options={"classes": {"ship_0": "cruiser", "ship_1": "cruiser"}})
    t = 0
    while env.agents:
        # ship_0 fires one missile after the 'Enemy contact!' gap; ship_1 holds
        env.step({"ship_0": MSL if t == 35 else HOLD7, "ship_1": HOLD7})
        t += 1
    rep = json.loads(open(env.last_replay_path).read())
    kinds = {m["kind"] for tk in rep["ticks"] for m in tk.get("missiles", [])}
    assert kinds == {"missile", "interceptor"}
    m = next(m for tk in rep["ticks"] for m in tk["missiles"])
    assert {"id", "owner", "kind", "x", "y", "heading"} <= set(m)
    types = {e["type"] for tk in rep["ticks"] for e in tk["events"]}
    assert {"missile_launch", "intercept_launch", "intercept_kill"} <= types
    assert "vls" in rep["ticks"][-1]["ships"][0] and "intercept" in rep["ticks"][-1]["ships"][1]
    sched = sfx.voice_schedule(rep)
    keys = [(s, k) for i, s, k in sched]
    assert ("blue", "missile_away") in keys
    assert ("red", "vampire") in keys and ("red", "splash_one") in keys
    assert sum(k == "vampire" for s, k in keys) == 1
    voices = sfx.load_voices()
    for side in ("blue", "red"):
        for key in ("missile_away", "vampire", "splash_one"):
            assert (side, key) in voices and key in sfx.LINE_TEXT
    snd = [n for tk in rep["ticks"] for n in sfx.tick_sounds(tk)]
    assert "missile_launch" in snd and "intercept" in snd
    assert sfx.tick_sounds({"events": [{"type": "missile_hit", "agent": "ship_0"},
                                       {"type": "hit", "by": "ship_0", "on": "ship_1",
                                        "weapon": "missile"}]}) == ["hit", "big"]



def test_missile_salvo_ripples_and_interceptors_fire_at_once(prerefit):
    env = _cruiser_env(700.0, opp="cruiser", 
                       intercept_cooldown=0.0, intercept_p=1.0, salvo_ripple=0.5)
    fire = np.array([1, 1, 1, 0, 0, 0, 3])   # option 3 = 4-missile salvo
    hold = np.array([1, 1, 1, 0, 0, 0, 0])
    w = env._world
    launches = []
    for k in range(20):                      # 2 s: missiles at 0, 0.5, 1.0, 1.5 s
        env.step({"ship_0": fire if k == 0 else hold, "ship_1": hold})
        launches.append(sum(1 for e in w.event_log
                            if e["type"] == "missile_launch" and e["agent"] == "ship_0"))
    assert launches[0] == 1 and launches[-1] == 4
    assert launches[4] == 1 and launches[5] == 2 and launches[10] == 3   # one per 0.5 s
    for _ in range(60):                      # missiles fly in; red intercepts each at once
        env.step({"ship_0": hold, "ship_1": hold})
    chased = sum(1 for e in w.event_log
                 if e["type"] == "intercept_launch" and e["agent"] == "ship_1")
    kills = sum(1 for e in w.event_log
                if e["type"] == "intercept_kill" and e["agent"] == "ship_1")
    assert chased == 4 and kills == 4        # cooldown 0: one interceptor per missile



def test_limited_interceptor_stock(prerefit2):
    env = _cruiser_env(700.0, opp="cruiser", 
                       intercept_cooldown=0.0, intercept_p=1.0, interceptor_stock=2)
    fire = np.array([1, 1, 1, 0, 0, 0, 3])   # option 3 = 4-missile salvo
    hold = np.array([1, 1, 1, 0, 0, 0, 0])
    for k in range(80):
        env.step({"ship_0": fire if k == 0 else hold, "ship_1": hold})
    w = env._world
    assert sum(1 for e in w.event_log if e["type"] == "intercept_launch"
               and e["agent"] == "ship_1") == 2



def test_policy_chooses_salvo_size_and_vls_cooldown_scales():
    for opt, n in ((1, 1), (4, 8)):
        env = _cruiser_env(700.0, opp="cruiser", salvo_ripple=0.1, intercept_p=0.0)
        hold = np.array([1, 1, 1, 0, 0, 0, 0])
        env.step({"ship_0": np.array([1, 1, 1, 0, 0, 0, opt]), "ship_1": hold})
        s0 = env._world.ships["ship_0"]
        assert s0.vls_left == pytest.approx(2.5 * n - 0.0, abs=0.11)
        for _ in range(n + 2):
            env.step({"ship_0": hold, "ship_1": hold})
        fired = sum(1 for e in env._world.event_log
                    if e["type"] == "missile_launch" and e["agent"] == "ship_0")
        assert fired == n


# ---------------------------------------------------------------------------
# CIWS 近防炮 (cruiser): automatic, enemy shells only
# ---------------------------------------------------------------------------
def _shell_at(w, target, owner, dist=200.0, speed=500.0, miss=5.0, calibre=76.0):
    """An enemy shell ``dist`` px east of ``target`` flying west, landing
    ``miss`` px east of its centre."""
    from naval.world import Shell
    t = w.ships[target]
    x0, tx = t.x + dist, t.x + miss
    sh = Shell(owner, x0, t.y, -speed, 0.0, tx, t.y, (x0 - tx) / speed, damage=30.0,
               calibre=calibre)
    w.shells.append(sh)
    return sh


def _ciws_env(opp="patrol", **kw):
    return _cruiser_env(800.0, opp=opp, **kw)


def _run_quiet(env, n):
    for _ in range(n):
        env.step({"ship_0": HOLD7, "ship_1": HOLD7})


def _ev(w, typ):
    return [e for e in w.event_log if e["type"] == typ]


def test_ciws_kills_incoming_shell_with_p1(prerefit):
    from naval.config import CIWS_COOLDOWN, CIWS_P, CIWS_RANGE
    assert (CIWS_RANGE, CIWS_P, CIWS_COOLDOWN) == (60.0, 0.25, 1.0)
    env = _ciws_env(ciws_p=1.0)
    w = env._world
    s0 = w.ships["ship_0"]
    assert len(s0.ciws_left) == 1
    sh = _shell_at(w, "ship_0", "ship_1")
    _run_quiet(env, 6)
    fire, kill = _ev(w, "ciws_fire"), _ev(w, "ciws_kill")
    assert len(fire) == 1 and len(kill) == 1
    assert fire[0]["agent"] == "ship_0" and fire[0]["owner"] == "ship_1"
    assert kill[0]["agent"] == "ship_0"
    assert math.hypot(kill[0]["x"] - s0.x, kill[0]["y"] - s0.y) <= 60.0 + 1e-6
    assert sh not in w.shells and not _ev(w, "hit") and not _ev(w, "miss")
    assert s0.hp == s0.max_hp


def test_ciws_ignores_missiles_and_torpedoes(prerefit):
    from naval.world import Torpedo
    env = _ciws_env(opp="cruiser", ciws_p=1.0, intercept_range=0.0)   # no interceptors
    w = env._world
    env.step({"ship_0": HOLD7, "ship_1": MSL})
    s0 = w.ships["ship_0"]
    w.torpedoes.append(Torpedo(99, "ship_1", s0.x + 40.0, s0.y, math.pi, 20.0))
    for _ in range(80):
        env.step({"ship_0": HOLD7, "ship_1": HOLD7})
        if _ev(w, "missile_hit") and _ev(w, "torpedo_hit"):
            break
    assert _ev(w, "missile_hit") and _ev(w, "torpedo_hit")
    assert not _ev(w, "ciws_fire") and not _ev(w, "ciws_kill")


def test_ciws_ignores_own_and_wide_shells():
    env = _ciws_env(ciws_p=1.0)
    w = env._world
    _shell_at(w, "ship_0", "ship_0")                 # its own shell (ricochet test)
    _shell_at(w, "ship_0", "ship_1", miss=-100.0)    # passes overhead, lands 100 px beyond
    _run_quiet(env, 10)
    assert not _ev(w, "ciws_fire")


def test_ciws_cooldown_between_engagements(prerefit):
    env = _ciws_env(ciws_p=1.0)
    w = env._world
    _shell_at(w, "ship_0", "ship_1")
    _shell_at(w, "ship_0", "ship_1", dist=450.0)     # arrives 0.5 s later: mount cooling
    _shell_at(w, "ship_0", "ship_1", dist=900.0)     # arrives 1.4 s later: ready again
    _run_quiet(env, 25)
    assert len(_ev(w, "ciws_fire")) == 2 and len(_ev(w, "ciws_kill")) == 2
    assert len(_ev(w, "hit")) == 1                   # the middle shell got through


def test_ciws_engages_each_shell_once():
    env = _ciws_env(ciws_p=0.0, ciws_cooldown=0.0)
    w = env._world
    _shell_at(w, "ship_0", "ship_1", dist=150.0, speed=60.0)   # lingers in range ~1.5 s
    _run_quiet(env, 30)
    assert len(_ev(w, "ciws_fire")) == 1 and not _ev(w, "ciws_kill")
    assert len(_ev(w, "hit")) == 1


def test_ships_without_ciws_do_not_engage():
    env = _ciws_env(opp="patrol", ciws_p=1.0)
    w = env._world
    assert w.ships["ship_1"].ciws_left == []
    _shell_at(w, "ship_1", "ship_0", dist=-200.0, speed=-500.0, miss=-5.0)  # from the west
    _run_quiet(env, 6)
    assert not _ev(w, "ciws_fire") and len(_ev(w, "hit")) == 1


def test_ciws_heavy_shells_half_chance(prerefit):
    kills = {76.0: 0, 406.0: 0}
    for cal in kills:
        for seed in range(200):
            cfg = MatchConfig(spawn_margin=100.0, shaping=False, ciws_p=0.5)
            env = NavalParallelEnv(cfg, record_replays=False)
            env.reset(seed=seed, options={"classes": {"ship_0": "cruiser", "ship_1": "patrol"},
                                          "loadouts": PINNED})
            w = env._world
            _shell_at(w, "ship_0", "ship_1", dist=50.0, calibre=cal)   # in range now
            w._step_ciws(env.cfg.dt, w.event_log)
            w._step_ciws(env.cfg.dt, w.event_log)      # engaged once only
            kills[cal] += len(_ev(w, "ciws_kill"))
    assert 70 <= kills[76.0] <= 130          # ~50 %
    assert 25 <= kills[406.0] <= 75          # ~25 %


# ---------------------------------------------------------------------------
# viewer: CIWS sound, sonar crew line, taunts 嘴炮
# ---------------------------------------------------------------------------
def _sfx():
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "viewer"))
    import sfx
    return sfx


def _crafted_replay(n, hp0=450.0, hp1=450.0, cls1="cruiser"):
    """A replay of ``n`` quiet ticks, ships far apart (no sight change after
    tick 0); tests then add events / torpedoes / HP changes."""
    st = {"max_hp": 450.0, "radar_range": 0.0, "satellite": True, "sonar_range": 300.0}
    st1 = st if cls1 == "cruiser" else {"max_hp": 130.0, "radar_range": 450.0}
    ticks = []
    for i in range(n):
        ticks.append({"i": i, "t": i * 0.1, "events": [], "torpedoes": [], "missiles": [],
                      "ships": [{"agent": "ship_0", "x": 100.0, "y": 500.0, "hp": hp0,
                                 "dead": False},
                                {"agent": "ship_1", "x": 900.0, "y": 500.0, "hp": hp1,
                                 "dead": False}]})
    return {"config": {"dt": 0.1, "radar_range": 450.0, "visual_range": 200.0,
                       "torpedo_detect": 100.0},
            "agents": {"ship_0": {"class": "cruiser", "stats": st},
                       "ship_1": {"class": cls1, "stats": st1}},
            "ticks": ticks}


def _hit(rep, i, on, by, hp):
    rep["ticks"][i]["events"].append({"type": "hit", "by": by, "on": on, "damage": 30.0,
                                      "x": 0, "y": 0})
    for j in range(i, len(rep["ticks"])):
        rep["ticks"][j]["ships"][0 if on == "ship_0" else 1]["hp"] = hp


def test_ciws_sound_and_voice_files():
    sfx = _sfx()
    assert "ciws" in sfx.SOUNDS and 0.2 < len(sfx.SOUNDS["ciws"]) / sfx.SR < 0.6
    assert "ciws" in sfx.tick_sounds({"events": [{"type": "ciws_fire", "agent": "ship_0"}]})
    assert "intercept" in sfx.tick_sounds({"events": [{"type": "ciws_kill", "agent": "ship_0"}]})
    voices = sfx.load_voices()
    for side in ("blue", "red"):
        for key in ("taunt_hit", "nice_try", "just_scratch", "gg_easy"):
            assert (side, key) in voices and key in sfx.LINE_TEXT
    assert sfx.LINE_TEXT["gg_easy"] == "GG, easy."
    assert sfx.LINE_TEXT["taunt_hit"] == "Is that all you've got?"


def test_sonar_torpedo_warning_radius():
    sfx = _sfx()
    rep = _crafted_replay(80, cls1="patrol")
    # an enemy torpedo 250 px from each ship: the cruiser's sonar hears it,
    # the patrol boat (eyes only, 100 px) does not
    for tk in rep["ticks"][40:]:
        tk["torpedoes"] = [{"id": 1, "owner": "ship_1", "x": 350.0, "y": 500.0, "heading": 3.14},
                           {"id": 2, "owner": "ship_0", "x": 650.0, "y": 500.0, "heading": 0.0}]
    warn = [(i, s) for i, s, k in sfx.voice_schedule(rep) if k == "torpedo_warn"]
    assert warn == [(40, "blue")]


def test_taunt_lines_alternate_and_trigger():
    sfx = _sfx()
    rep = _crafted_replay(400)
    # ship_0 hit at > 50 % HP four times (4 s apart): We're hit / taunt / We're hit / taunt
    for n, i in enumerate((40, 80, 120, 160)):
        _hit(rep, i, "ship_0", "ship_1", 450.0 - 30.0 * (n + 1))
    # ship_1: interceptor kills alternate Splash one! / Nice try!; a CIWS kill -> Nice try!
    # (after its "Direct hit!" lines, which outrank them)
    for i in (280, 320):
        rep["ticks"][i]["events"].append({"type": "intercept_kill", "agent": "ship_1",
                                          "x": 0, "y": 0})
    rep["ticks"][360]["events"].append({"type": "ciws_kill", "agent": "ship_1", "x": 0, "y": 0})
    # ship_0 drops below 40 %: "Just a scratch!" (beats "We're hit!"), once only
    _hit(rep, 200, "ship_0", "ship_1", 170.0)
    _hit(rep, 240, "ship_0", "ship_1", 150.0)
    sched = sfx.voice_schedule(rep)
    blue = [(i, k) for i, s, k in sched if s == "blue" and i > 0]
    red = [(i, k) for i, s, k in sched if s == "red" and i > 0]
    assert blue == [(40, "hit_taken"), (80, "taunt_hit"), (120, "hit_taken"),
                    (160, "taunt_hit"), (200, "just_scratch"), (240, "hit_taken")]
    assert red[-3:] == [(280, "splash_one"), (320, "nice_try"), (360, "nice_try")]


def test_gg_easy_only_with_more_than_half_hp():
    sfx = _sfx()
    rep = _crafted_replay(60)
    tk = rep["ticks"][50]
    tk["events"].append({"type": "sink", "agent": "ship_1", "by": "ship_0", "x": 0, "y": 0})
    tk["ships"][1]["dead"] = True
    lines = [(s, k) for i, s, k in sfx.voice_schedule(rep) if i == 50]
    assert ("blue", "gg_easy") in lines and ("red", "abandon") in lines
    rep = _crafted_replay(60, hp0=200.0)          # 44 %: the old line
    tk = rep["ticks"][50]
    tk["events"].append({"type": "sink", "agent": "ship_1", "by": "ship_0", "x": 0, "y": 0})
    tk["ships"][1]["dead"] = True
    lines = [(s, k) for i, s, k in sfx.voice_schedule(rep) if i == 50]
    assert ("blue", "enemy_sunk") in lines


# ---- 狗子号 (battleship) ------------------------------------------------------
HOLD7 = np.array([1, 1, 1, 0, 0, 0, 0])


def _bb_env(gap, opp="patrol", **cfg_kw):
    cfg_kw.setdefault("part_damage", False)
    cfg_kw.setdefault("fire_chance", 0.0)
    cfg_kw.setdefault("detonation_chance", 0.0)
    return _class_env(gap, {"ship_0": "battleship", "ship_1": opp}, **cfg_kw)


def test_battleship_class_stats():
    from naval.ships import get_class, knots_to_px
    sc = get_class("battleship")
    assert sc.display_name == "狗子号" and sc.en_name == "Goz"
    st = sc.stats(MatchConfig())
    assert st["max_hp"] == 1500.0 and st["thrust"] == pytest.approx(knots_to_px(22.0))
    assert st["armor"] and st["rangefinder"] and not st["satellite"]
    assert len(st["gun_mounts"]) == 4 and st["barrels"] == 3
    assert st["shell_damage"] == 150.0 and st["reload_s"] == 15.0
    assert st["calibre_mm"] == 406.0 and st["max_range"] == 800.0
    assert st["radar_range"] == 800.0 and st["sonar_range"] == 500.0   # v2
    assert st["ciws"] == 12 and len(st["torpedo_tubes"]) == 10                  # v2
    assert st["vls_cells"] == 64 and st["missile_damage"] == 150.0     # v2 medium
    assert st["big_launchers"] == 2 and st["big_missile_damage"] == 300.0
    assert len(st["secondary"]["mounts"]) == 6 and st["secondary"]["calibre_mm"] == 152.0
    env = _bb_env(700.0)
    s0 = env._world.ships["ship_0"]
    assert s0.damage_control and s0.sight(env.cfg) == 800.0
    assert get_class("cruiser").stats(MatchConfig())["missile_damage"] == 150.0


def test_battleship_main_salvo_rangefinder():
    """12 shells (4 triple turrets), all landing around the enemy's true
    distance even though range level 0 aims at 400 px."""
    env = _bb_env(700.0, base_spread=0.0)
    env.step({"ship_0": np.array([1, 1, 1, 0, 1, 0, 0]), "ship_1": HOLD7})
    w = env._world
    main = [sh for sh in w.shells if sh.owner == "ship_0" and sh.battery == "main"]
    assert len(main) == 12 and all(sh.calibre == 406.0 and sh.damage == 150.0 for sh in main)
    e = w.ships["ship_1"]
    for sh in main:
        assert math.hypot(sh.tx - e.x, sh.ty - e.y) < 60.0
    assert len({(round(sh.x, 3), round(sh.y, 3)) for sh in main}) == 12   # own barrels
    assert w.ships["ship_0"].reload_t == 0.0


def test_battleship_armor_halves_small_shells():
    from naval.world import Shell
    env = _bb_env(300.0, opp="cruiser")
    w = env._world
    s0 = w.ships["ship_0"]
    for cal, dmg in ((76.0, 30.0), (406.0, 150.0)):
        hp = s0.hp
        w.shells.append(Shell("ship_1", s0.x, s0.y, 0.0, 0.0, s0.x, s0.y, 0.0,
                              damage=dmg, calibre=cal))
        w._step_shells(0.1, [], {a: 0.0 for a in w.ships}, {a: 0.0 for a in w.ships}, set())
        assert hp - s0.hp == pytest.approx(dmg * (0.5 if cal < 200 else 1.0))
    # unarmoured cruiser takes full damage
    s1 = w.ships["ship_1"]
    hp = s1.hp
    w.shells.append(Shell("ship_0", s1.x, s1.y, 0.0, 0.0, s1.x, s1.y, 0.0, damage=20.0,
                          calibre=127.0))
    w._step_shells(0.1, [], {a: 0.0 for a in w.ships}, {a: 0.0 for a in w.ships}, set())
    assert hp - s1.hp == pytest.approx(20.0)


def test_battleship_secondary_auto_fires_one_side():
    env = _bb_env(300.0)
    w = env._world
    s0 = w.ships["ship_0"]
    s0.heading = math.pi / 2          # enemy (east) is now on one beam
    s0.sec_reload_t = 10.0
    env.step({"ship_0": HOLD7, "ship_1": HOLD7})
    sec = [sh for sh in w.shells if sh.battery == "secondary"]
    assert len(sec) == 6               # v2: 3 twin mounts on the engaged side
    ch, sh_ = math.cos(s0.heading), math.sin(s0.heading)
    sides = {round(-(sh.x - s0.x) * sh_ + (sh.y - s0.y) * ch) > 0 for sh in sec}
    assert len(sides) == 1
    assert all(sh.calibre == 152.0 for sh in sec)
    from naval.ships import get_class
    sp = get_class("battleship").secondary                         # wpd: 152 mm secondaries
    assert (sp.name, sp.shell_damage, sp.reload_s, sp.max_range, sp.calibre_mm,
            sp.effect_scale) == ("152mm", 50.0, 4.0, 600.0, 152.0, 0.8)
    # out of range: no secondary fire
    env2 = _bb_env(700.0)
    env2._world.ships["ship_0"].sec_reload_t = 10.0
    env2.step({"ship_0": HOLD7, "ship_1": HOLD7})
    assert not [sh for sh in env2._world.shells if sh.battery == "secondary"]


def test_battleship_big_missiles_capped_salvo():
    """v2: head 5 = a 16-salvo of medium missiles (32 cells); head 6 = the
    big pair (see tests/test_battleship_v2.py)."""
    env = _bb_env(700.0, opp="cruiser", intercept_p=0.0)
    w = env._world
    env.step({"ship_0": np.array([1, 1, 1, 0, 0, 0, 5]), "ship_1": HOLD7})
    s0 = w.ships["ship_0"]
    assert s0.salvo_n == 16 and s0.vls_left == pytest.approx(16 * 2.5, abs=0.11)
    msl = [m for m in w.missiles if m.owner == "ship_0" and m.kind == "missile"]
    assert msl and msl[0].damage == 150.0


def test_battleship_smoke_matches():
    """Random play runs to the end against patrol and cruiser, both sides."""
    for opp in ("patrol", "cruiser"):
        for seed in range(2):
            env = _class_env(800.0, {"ship_0": "battleship", "ship_1": opp}, seed=seed,
                             timeout_s=40.0)
            rng = np.random.default_rng(seed)
            done = False
            while not done:
                acts = {a: rng.integers(0, ACTION_SHAPE) for a in env.possible_agents}
                obs, rew, term, trunc, info = env.step(acts)
                assert all(np.isfinite(o).all() for o in obs.values())
                done = all(term.values())


def test_battleship_fire_control_arc():
    """Turret 0.1 rad off: the director still aims at the enemy; 0.3 rad off: it
    does not (the shells follow the turret bearing)."""
    for off, near in ((0.1, True), (0.3, False)):
        env = _bb_env(700.0)
        w = env._world
        w.ships["ship_0"].turret += off
        env.step({"ship_0": np.array([1, 1, 1, 0, 1, 0, 0]), "ship_1": HOLD7})
        e = w.ships["ship_1"]
        d = np.mean([math.hypot(sh.tx - e.x, sh.ty - e.y) for sh in w.shells
                     if sh.battery == "main"])
        assert (d < 60.0) == near


def test_target_hulk_class_is_unarmed_and_tough():
    from naval.ships import get_class
    from naval.config import MatchConfig
    st = get_class("target").stats(MatchConfig())
    assert st["max_hp"] == 10000.0 and st["gun_mounts"] == ()
    cfg = MatchConfig()
    env = NavalParallelEnv(cfg, record_replays=False)
    env.reset(seed=1, options={"classes": {"ship_0": "patrol", "ship_1": "target"}})
    idle = np.array([1, 1, 1, 0, 1, 1, 1])     # even "fire" / "launch" do nothing
    for _ in range(30):
        env.step({"ship_0": np.array([1, 1, 1, 0, 0, 0, 0]), "ship_1": idle})
    assert not [e for e in env._world.event_log if e.get("agent") == "ship_1"
                and e["type"] in ("fire", "torpedo_launch", "missile_launch")]



def test_steam_battleship_class_guns_only_eyes_only():
    from naval.ships import get_class
    from naval.config import MatchConfig
    cfg = MatchConfig()
    st = get_class("steam").stats(cfg)
    assert st["max_hp"] == 1000.0 and len(st["gun_mounts"]) == 2   # wpd: 1000, was 10000
    assert st["secondary"] is not None
    c = get_class("steam")
    assert c.telescope == 400.0
    assert c.radar_range == 0.0 and c.vls_cells == 0 and c.torpedo_tubes == () and c.ciws == 0


def test_steam_captain_turns_its_turret_onto_the_enemy_from_either_side():
    """Regression: the env mirrors the inputs of an east-side ship; the
    scripted captain must still train its turret onto the enemy (from the
    east it used to slew away from it and never fired its main guns)."""
    import importlib.util, math, pathlib
    spec = importlib.util.spec_from_file_location(
        "eval_policy", pathlib.Path(__file__).resolve().parents[1] / "scripts" / "eval_policy.py")
    ep = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ep)
    cfg = MatchConfig(spawn_margin=350.0)                 # 300 px: inside the telescope
    hold = np.array([1, 1, 1, 0, 0, 0, 0])
    for swap in (False, True):
        env = NavalParallelEnv(cfg, record_replays=False)
        env.reset(seed=0, options={"classes": {"ship_0": "patrol", "ship_1": "steam"},
                                   "swap_sides": swap})
        st, en = env._world.ships["ship_1"], env._world.ships["ship_0"]
        st.turret += 0.8                                  # turret trained 0.8 rad off target

        def err():
            want = math.atan2(en.y - st.y, en.x - st.x)
            return abs((want - st.turret + math.pi) % (2 * math.pi) - math.pi)
        e0, memo = err(), {}
        for _ in range(10):
            env.step({"ship_0": hold, "ship_1": ep.steam_captain_env(env, "ship_1", memo)})
        assert err() < e0 - 0.1, f"turret slewed the wrong way (swap_sides={swap})"


def test_collect_logs_win_rate_per_starting_side():
    from train.train_ppo import ActorCritic, collect
    cfg = MatchConfig(spawn_margin=450.0, timeout_s=3.0)   # short matches: many episodes
    envs = [NavalParallelEnv(cfg, record_replays=False) for _ in range(2)]
    pol = ActorCritic()
    _, st = collect(envs, 0, pol, pol, 80, 0.99, 0.95)
    assert st["episodes_west"] > 0 and st["episodes_east"] > 0
    assert 0.0 <= st["policy_win_rate_west"] <= 1.0 and 0.0 <= st["policy_win_rate_east"] <= 1.0


# ---------------------------------------------------------------------------
# 猫猫号 (submarine) + nuclear missile
# ---------------------------------------------------------------------------
SUB_HOLD = np.array([1, 1, 1, 0, 0, 0, 0])
SUB_DIVE = np.array([1, 1, 1, 0, 1, 0, 0])      # "fire" = be submerged
SUB_NUKE = np.array([1, 1, 1, 4, 0, 0, 0])      # range level 4 = nuke key


def _sub_env(gap, opp="cruiser", **cfg_kw):
    cfg_kw.setdefault("part_damage", False)
    cfg_kw.setdefault("fire_chance", 0.0)
    cfg_kw.setdefault("detonation_chance", 0.0)
    cfg_kw.setdefault("ciws_surface_range", 0.0)
    cfg_kw.setdefault("missile_min_range", 0.0)
    cfg_kw.setdefault("sub_start_submerged", False)   # these tests start surfaced (v1)
    return _class_env(gap, {"ship_0": "submarine", "ship_1": opp}, **cfg_kw)


def _run(env, n, a0, a1=SUB_HOLD):
    for _ in range(n):
        env.step({"ship_0": a0, "ship_1": a1})


def test_submarine_class_stats():
    from naval.ships import get_class, knots_to_px
    cfg = MatchConfig()
    st = get_class("submarine").stats(cfg)
    assert st["max_hp"] == 600.0 and st["vls_cells"] == 40 and st["missile_damage"] == 100.0
    assert len(st["torpedo_tubes"]) == 16 and st["torpedo_tubes"][1] == 22.5
    assert st["submarine"] and not st["interceptors"] and st["nukes"] == 1
    assert st["thrust_submerged"] == pytest.approx(knots_to_px(15.0) * cfg.drag)
    assert st["radar_range"] == 700.0 and st["sonar_range"] == 400.0


def test_submarine_dives_in_5s_visible_until_then_and_surfaces():
    env = _sub_env(600.0)
    w = env._world
    s = w.ships["ship_0"]
    env.step({"ship_0": SUB_DIVE, "ship_1": SUB_HOLD})
    assert not s.submerged and s.dive_t > 0 and w.can_see("ship_1", "ship_0")
    _run(env, 48, SUB_DIVE)
    assert not s.submerged                       # 4.9 s: still on the surface
    _run(env, 2, SUB_DIVE)
    assert s.submerged and not w.can_see("ship_1", "ship_0")   # 600 px > sonar 300
    assert w.lock_target("ship_1") is None
    obs, *_ = env.step({"ship_0": SUB_DIVE, "ship_1": SUB_HOLD})
    from naval.env import _SUB_BASE
    assert obs["ship_0"][_SUB_BASE] == 1.0 and obs["ship_1"][12] == 0.0
    # surfacing: seen again at once, missiles only after the 5 s switch
    env.step({"ship_0": SUB_HOLD, "ship_1": SUB_HOLD})
    assert not s.submerged and s.dive_t > 0 and w.can_see("ship_1", "ship_0")
    assert not s.surfaced_steady
    _run(env, 50, SUB_HOLD)
    assert s.surfaced_steady
    # a started dive completes even if the input flips back at once
    env.step({"ship_0": SUB_DIVE, "ship_1": SUB_HOLD})
    _run(env, 50, SUB_HOLD)
    assert s.submerged


def test_submerged_submarine_seen_only_by_sonar():
    from naval.env import _SUB_BASE
    env = _sub_env(250.0)          # inside the cruiser's 300 px sonar
    _run(env, 51, SUB_DIVE)
    w = env._world
    w.ships["ship_0"].quiet_speed = 0.0     # loud (quiet running: test_smuggler / refit tests)
    assert w.ships["ship_0"].submerged and w.can_see("ship_1", "ship_0")
    obs, *_ = env.step({"ship_0": SUB_DIVE, "ship_1": SUB_HOLD})
    assert obs["ship_1"][12] == 1.0 and obs["ship_1"][_SUB_BASE + 2] == 1.0
    assert w.lock_target("ship_1") is None       # seen, but no missile lock
    env = _sub_env(100.0, opp="patrol")          # no sonar: never, even this close
    _run(env, 51, SUB_DIVE)
    assert not env._world.can_see("ship_1", "ship_0")
    # submerged, the sub itself sees only by sonar (400 px)
    env = _sub_env(500.0)
    _run(env, 51, SUB_DIVE)
    s = env._world.ships["ship_0"]
    assert s.sight(env.cfg) == 400.0 and not env._world.can_see("ship_0", "ship_1")


def test_shells_and_missiles_cannot_hit_a_submerged_sub_torpedoes_can():
    from naval.world import Missile, Shell, Torpedo
    env = _sub_env(400.0)
    _run(env, 51, SUB_DIVE)
    w = env._world
    s = w.ships["ship_0"]
    w.shells.append(Shell("ship_1", s.x, s.y + 1, 0.0, -1.0, s.x, s.y, 0.05, damage=30.0))
    w._missile_id += 1
    w.missiles.append(Missile(w._missile_id, "ship_1", "missile", s.x + 50, s.y, math.pi,
                              190.0, 1.2, 12.0, target="ship_0", damage=150.0))
    env.step({"ship_0": SUB_DIVE, "ship_1": SUB_HOLD})
    assert s.hp == s.max_hp
    assert any(e["type"] == "missile_end" and e["reason"] == "target_lost"
               for e in w.event_log)
    s.decoys_left = s.atts_left = 0              # anti-torpedo defence tested elsewhere
    w._torp_id += 1
    w.torpedoes.append(Torpedo(w._torp_id, "ship_1", s.x + 12, s.y, math.pi, 20.0))
    env.step({"ship_0": SUB_DIVE, "ship_1": SUB_HOLD})
    assert s.hp < s.max_hp and any(e["type"] == "torpedo_hit" for e in w.event_log)


def test_submarine_missiles_surfaced_only_salvo_40_and_dive_aborts():
    env = _sub_env(500.0, opp="patrol")
    w = env._world
    s = w.ships["ship_0"]
    big = np.array([1, 1, 1, 0, 0, 0, 7])        # the "90" option = empty the 40 cells
    env.step({"ship_0": big, "ship_1": SUB_HOLD})
    assert s.salvo_n == 40 and s.vls_left == pytest.approx(40 * 2.5)
    assert sum(e["type"] == "missile_launch" for e in w.event_log) == 1
    _run(env, 8, SUB_HOLD)
    n = sum(e["type"] == "missile_launch" for e in w.event_log)
    assert n == 2                                # rippled 0.8 s apart
    env.step({"ship_0": SUB_DIVE, "ship_1": SUB_HOLD})   # start diving: salvo over
    assert s.salvo_left == 0
    _run(env, 20, SUB_DIVE)
    assert sum(e["type"] == "missile_launch" for e in w.event_log) == n
    # submerged: the missile key does nothing
    env = _sub_env(500.0, opp="patrol")
    _run(env, 51, SUB_DIVE)
    env.step({"ship_0": np.array([1, 1, 1, 0, 1, 0, 1]), "ship_1": SUB_HOLD})
    assert not any(e["type"] == "missile_launch" for e in env._world.event_log)


def test_submarine_has_no_interceptors():
    from naval.world import Missile
    env = _sub_env(500.0)
    w = env._world
    w._missile_id += 1
    w.missiles.append(Missile(w._missile_id, "ship_1", "missile", 300.0, 500.0, math.pi,
                              190.0, 1.2, 12.0, target="ship_0"))
    env.step({"ship_0": SUB_HOLD, "ship_1": SUB_HOLD})
    assert not any(e["type"] == "intercept_launch" and e["agent"] == "ship_0"
                   for e in w.event_log)


def test_nuke_prep_warning_launch_and_alert_in_obs():
    from naval.env import _SUB_BASE
    env = _sub_env(600.0, opp="patrol")
    w = env._world
    s = w.ships["ship_0"]
    obs, *_ = env.step({"ship_0": SUB_NUKE, "ship_1": SUB_HOLD})
    assert s.nuke_prep_t > 0 and any(e["type"] == "nuke_warning" for e in w.event_log)
    assert obs["ship_1"][_SUB_BASE + 3] == 1.0              # the enemy is warned ...
    # ... and where it comes from (ship_1 starts east: mirrored, so +dx)
    assert obs["ship_1"][_SUB_BASE + 4] == pytest.approx(600.0 / 450.0, abs=0.02)
    assert obs["ship_0"][_SUB_BASE + 7] > 0.9 and obs["ship_0"][_SUB_BASE + 3] == 0.0
    _run(env, int(round(s.nuke_prep * 10)) + 1, SUB_HOLD)   # refit: 8 s (was 15 s)
    assert any(e["type"] == "nuke_launch" for e in w.event_log) and s.nukes_left == 0
    obs, *_ = env.step({"ship_0": SUB_HOLD, "ship_1": SUB_HOLD})
    assert obs["ship_1"][_SUB_BASE + 3] == 1.0
    # a second nuke key does nothing (one per match)
    env.step({"ship_0": SUB_NUKE, "ship_1": SUB_HOLD})
    assert s.nuke_prep_t == 0.0
    # diving during the preparation calls it off and keeps the nuke
    env = _sub_env(600.0, opp="patrol")
    env.step({"ship_0": SUB_NUKE, "ship_1": SUB_HOLD})
    env.step({"ship_0": SUB_DIVE, "ship_1": SUB_HOLD})
    s2 = env._world.ships["ship_0"]
    assert s2.nuke_prep_t == 0.0 and s2.nukes_left == 1
    assert any(e["type"] == "nuke_abort" for e in env._world.event_log)


def test_nuke_blast_hits_everyone_linear_half_submerged_no_self_credit():
    """v1 "abs" blast (kept as an option): 800 at ground zero, linear to 0."""
    from naval.world import Missile
    env = _sub_env(200.0, opp="patrol", nuke_mode="abs", nuke_radius=250.0)
    w = env._world
    sub, pat = w.ships["ship_0"], w.ships["ship_1"]
    pat.max_hp = pat.hp = 5000.0
    sub.max_hp = sub.hp = 5000.0
    m = Missile(99, "ship_0", "nuke", 0, 0, 0, 190.0, 1.2, 12.0, target="ship_1")
    ev, dealt, taken, dead = [], {"ship_0": 0.0, "ship_1": 0.0}, \
        {"ship_0": 0.0, "ship_1": 0.0}, set()
    w._detonate_nuke(m, pat.x, pat.y, "hit", ev, dealt, taken, dead)
    assert taken["ship_1"] == pytest.approx(800.0)              # ground zero
    assert taken["ship_0"] == pytest.approx(800.0 * (1 - 200.0 / 250.0))   # 200 px away
    assert dealt["ship_0"] == pytest.approx(800.0)              # own damage not credited
    sub.submerged = True
    taken = {"ship_0": 0.0, "ship_1": 0.0}
    w._detonate_nuke(m, pat.x, pat.y, "hit", ev, dealt, taken, dead)
    assert taken["ship_0"] == pytest.approx(0.5 * 800.0 * 0.2)
    far = {"ship_0": 0.0, "ship_1": 0.0}
    w._detonate_nuke(m, pat.x + 400.0, pat.y, "hit", ev, {"ship_0": 0.0, "ship_1": 0.0},
                     far, dead)
    assert far == {"ship_0": 0.0, "ship_1": 0.0}


def test_nuke_pct_blast_is_share_of_max_hp():
    """Default "pct" blast (wpd option A): 100 % max HP within 150 px (sinks even
    the steam ship), linear to 0 % at 400 px; submerged half; self hit."""
    from naval.world import Missile
    env = _sub_env(300.0, opp="steam")
    w = env._world
    assert (env.cfg.nuke_mode, env.cfg.nuke_kill_radius, env.cfg.nuke_radius) == \
        ("pct", 150.0, 400.0)
    sub, st = w.ships["ship_0"], w.ships["ship_1"]
    m = Missile(99, "ship_0", "nuke", 0, 0, 0, 190.0, 1.2, 12.0, target="ship_1")
    ev, dealt, taken, dead = [], {"ship_0": 0.0, "ship_1": 0.0}, \
        {"ship_0": 0.0, "ship_1": 0.0}, set()
    w._detonate_nuke(m, st.x + 100.0, st.y, "hit", ev, dealt, taken, dead)   # 100 px
    assert taken["ship_1"] == pytest.approx(st.max_hp) and "ship_1" in dead
    d_sub = math.hypot(sub.x - st.x - 100.0, sub.y - st.y)
    frac = max(0.0, min(1.0, 1.0 - (d_sub - 150.0) / 250.0)) if d_sub > 150 else 1.0
    assert taken["ship_0"] == pytest.approx(sub.max_hp * frac if d_sub < 400 else 0.0)
    det = [e for e in ev if e["type"] == "nuke_detonation"][0]
    assert det["radius"] == 400.0 and det["kill_radius"] == 150.0
    # 275 px out: half of max HP; submerged: a quarter
    env = _sub_env(300.0, opp="patrol")
    w = env._world
    pat = w.ships["ship_1"]
    for sub_down, share in ((False, 0.5), (True, 0.25)):
        pat.hp = pat.max_hp
        pat.submerged = sub_down
        t = {"ship_0": 0.0, "ship_1": 0.0}
        w._detonate_nuke(m, pat.x + 275.0, pat.y, "hit", [], {"ship_0": 0.0, "ship_1": 0.0},
                         t, set())
        assert t["ship_1"] == pytest.approx(pat.max_hp * share)


def test_intercepted_nuke_still_detonates():
    from naval.world import Missile
    env = _sub_env(600.0, opp="cruiser", intercept_p=1.0)
    w = env._world
    cr = w.ships["ship_1"]
    w._missile_id += 1
    w.missiles.append(Missile(w._missile_id, "ship_0", "nuke", cr.x - 380.0, cr.y, 0.0,
                              190.0, 1.2, 12.0, target="ship_1", damage=800.0))
    for _ in range(30):
        env.step({"ship_0": SUB_HOLD, "ship_1": SUB_HOLD})
        if any(e["type"] == "nuke_detonation" for e in w.event_log):
            break
    det = [e for e in w.event_log if e["type"] == "nuke_detonation"]
    assert det and det[0]["how"] == "intercepted"
    d = math.hypot(det[0]["x"] - cr.x, det[0]["y"] - cr.y)
    if d < env.cfg.nuke_radius:
        assert cr.hp < cr.max_hp


def test_submarine_mirror_symmetry_of_new_fields():
    from naval.env import _SUB_BASE
    cfg = MatchConfig(spawn_margin=200.0, part_damage=False, sub_start_submerged=False)
    for swap in (False, True):
        env = NavalParallelEnv(cfg, record_replays=False)
        env.reset(seed=1, options={"classes": {"ship_0": "submarine", "ship_1": "submarine"},
                                   "swap_sides": swap})
        obs, *_ = env.step({"ship_0": SUB_NUKE, "ship_1": SUB_NUKE})
        assert np.allclose(obs["ship_0"], obs["ship_1"], atol=1e-5)
        assert obs["ship_0"][_SUB_BASE + 3] == 1.0 and obs["ship_0"][_SUB_BASE + 4] > 0.0


def test_shaping_norm_hp_scales_damage_by_max_hp():
    """--shaping-norm hp: dealing X damage to a ship with max HP M gives
    shaping_hp_scale * X / M (raw mode keeps hit_reward_per_damage * X)."""
    from naval.config import MatchConfig
    for norm in ("raw", "hp"):
        cfg = MatchConfig(fire_chance=0.0, detonation_chance=0.0, part_damage=False,
                          near_miss_reward=0.0, aim_reward=0.0, shaping_norm=norm,
                          shaping_hp_scale=10.0)
        env = NavalParallelEnv(cfg, record_replays=False)
        env.reset(seed=0, options={"classes": {"ship_0": "patrol", "ship_1": "steam"}})
        w = env._world
        orig = w.step

        def fake(acts, orig=orig):
            res = orig(acts)
            res["damage_dealt"]["ship_0"] += 1000.0
            res["damage_taken"]["ship_1"] += 1000.0
            return res
        w.step = fake
        hold = np.array([1, 1, 1, 0, 0, 0, 0])
        _, r, *_ = env.step({"ship_0": hold, "ship_1": hold})
        if norm == "raw":
            assert r["ship_0"] == pytest.approx(cfg.hit_reward_per_damage * 1000.0, abs=1e-6)
        else:
            hp1 = w.ships["ship_1"].max_hp                                  # steam: 1000 HP
            assert r["ship_0"] == pytest.approx(10.0 * 1000.0 / hp1, abs=1e-6)
            p0 = w.ships["ship_0"].max_hp
            assert r["ship_1"] == pytest.approx(-10.0 * 1000.0 / hp1, abs=1e-6)


def test_sub_starts_submerged_by_default_and_surfaced_option():
    import dataclasses
    cfg = MatchConfig(spawn_margin=200.0)
    env = NavalParallelEnv(cfg, record_replays=False)
    env.reset(seed=0, options={"classes": {"ship_0": "submarine", "ship_1": "battleship"}})
    assert env._world.ships["ship_0"].submerged               # default: start submerged
    assert not env._world.can_see("ship_1", "ship_0")         # 600 px: outside sonar
    env.reset(seed=0, options={"classes": {"ship_0": "submarine", "ship_1": "battleship"},
                               "submerged": {"ship_0": False}})
    assert not env._world.ships["ship_0"].submerged           # per-reset override
    env = NavalParallelEnv(dataclasses.replace(cfg, sub_start_submerged=False),
                           record_replays=False)
    env.reset(seed=0, options={"classes": {"ship_0": "submarine", "ship_1": "battleship"}})
    assert not env._world.ships["ship_0"].submerged           # v1 surfaced start


def test_torpedo_sub_script_mirrors_for_the_east_side():
    from naval.scripted import torpedo_sub, torpedo_sub_env
    cfg = MatchConfig(spawn_margin=300.0)
    for swap in (False, True):
        env = NavalParallelEnv(cfg, record_replays=False)
        env.reset(seed=2, options={"classes": {"ship_0": "submarine", "ship_1": "patrol"},
                                   "swap_sides": swap})
        w = env._world
        s = w.ships["ship_0"]
        s.heading += 0.4                   # bow off the target: the script must turn back
        raw = torpedo_sub(w, "ship_0", {})
        a = torpedo_sub_env(env, "ship_0", {})
        assert a[4] == 1                   # stays submerged
        if swap:
            assert a[1] == 2 - raw[1] and a[2] == 2 - raw[2]
        else:
            assert (a == raw).all()
        h0 = abs((math.atan2(w.ships["ship_1"].y - s.y, w.ships["ship_1"].x - s.x)
                  - s.heading + math.pi) % (2 * math.pi) - math.pi)
        for _ in range(5):
            env.step({"ship_0": torpedo_sub_env(env, "ship_0", {}), "ship_1": SUB_HOLD})
        h1 = abs((math.atan2(w.ships["ship_1"].y - s.y, w.ships["ship_1"].x - s.x)
                  - s.heading + math.pi) % (2 * math.pi) - math.pi)
        assert h1 < h0                     # turned towards the enemy on both sides

# ---------------------------------------------------------------------------
# 柯基号 (anti-submarine destroyer)
# ---------------------------------------------------------------------------
DD_HOLD = np.array([1, 1, 1, 0, 0, 0, 0])
DD_PING = np.array([1, 1, 1, 0, 0, 0, 1])
DD_DC = np.array([1, 1, 1, 0, 0, 0, 2])
DD_ROCKET = np.array([1, 1, 1, 4, 0, 0, 3])      # range level 4 = full 300 px


def _dd_env(gap, **cfg_kw):
    """ship_0 = destroyer (west), ship_1 = submerged submarine (east)."""
    cfg_kw.setdefault("part_damage", False)
    cfg_kw.setdefault("fire_chance", 0.0)
    cfg_kw.setdefault("detonation_chance", 0.0)
    cfg_kw.setdefault("sub_start_submerged", True)
    return _class_env(gap, {"ship_0": "destroyer", "ship_1": "submarine"}, **cfg_kw)


def test_destroyer_class_stats(prerefit):
    from naval.ships import get_class, knots_to_px
    cfg = MatchConfig()
    st = get_class("destroyer").stats(cfg)
    assert st["max_hp"] == 350.0 and st["asw"] and st["sonar_range"] == 600.0
    assert st["thrust"] == pytest.approx(knots_to_px(35.0) * cfg.drag)
    assert st["vls_cells"] == 0 and st["ciws"] == 1
    assert st["torpedo_tubes"] == (60.0, 75.0, 105.0, 120.0, -60.0, -75.0, -105.0, -120.0)
    assert st["gun_mounts"] == (14.0, -15.0)                # 76 mm fore + aft
    assert st["reload_s"] == 0.5 and st["rapid_fire"] and not st["armor"]
    assert st["max_hp"] > cfg.dc_min_hp                     # has damage control


def test_destroyer_passive_sonar_450_and_ping_reveals_800_but_is_heard():
    from naval.env import _ASW_BASE
    env = _dd_env(700.0)                                     # sub at 700: beyond passive 600
    w = env._world
    assert w.ships["ship_1"].submerged
    obs, *_ = env.step({"ship_0": DD_HOLD, "ship_1": SUB_DIVE})
    assert not w.can_see("ship_0", "ship_1") and obs["ship_0"][12] == 0.0
    obs, *_ = env.step({"ship_0": DD_PING, "ship_1": SUB_DIVE})
    pings = [e for e in w.event_log if e["type"] == "ping"]
    assert len(pings) == 1 and pings[0]["heard_by"] == ["ship_1"]
    assert w.can_see("ship_0", "ship_1") and obs["ship_0"][12] == 1.0
    # the sub heard it: knows the pinger, sees it in its enemy slot
    assert obs["ship_1"][_ASW_BASE + 4] > 0.0 and obs["ship_1"][12] == 1.0
    assert obs["ship_0"][_ASW_BASE] == pytest.approx(
        (env.cfg.ping_cooldown - env.cfg.dt) / env.cfg.ping_cooldown, abs=0.02)
    # cooldown: a second ping right away does nothing
    env.step({"ship_0": DD_PING, "ship_1": SUB_DIVE})
    assert sum(e["type"] == "ping" for e in w.event_log) == 1
    # the reveal lasts ping_reveal s, then the sub is lost again
    for _ in range(int(env.cfg.ping_reveal / env.cfg.dt) + 2):
        env.step({"ship_0": DD_HOLD, "ship_1": SUB_DIVE})
    assert not w.can_see("ship_0", "ship_1")


def test_depth_charge_hits_only_a_submerged_sub_after_the_fuse(prerefit):
    for submerged in (True, False):
        env = _dd_env(600.0, sub_start_submerged=submerged,
                      ciws_surface_range=0.0)   # (its CIWS would shoot a surfaced sub)
        w = env._world
        d, sub = w.ships["ship_0"], w.ships["ship_1"]
        # park the sub just behind the destroyer's stern
        sub.x = d.x - math.cos(d.heading) * (d.hull_half_len + 10.0)
        sub.y = d.y - math.sin(d.heading) * (d.hull_half_len + 10.0)
        hp0 = sub.hp
        hold_sub = SUB_DIVE if submerged else SUB_HOLD
        env.step({"ship_0": DD_DC, "ship_1": hold_sub})
        assert len(w.charges) == 1 and w.charges[0].kind == "depth_charge"
        for _ in range(int(env.cfg.dc_fuse / env.cfg.dt) - 2):
            env.step({"ship_0": DD_HOLD, "ship_1": hold_sub})
        assert sub.hp == hp0                                 # not yet
        for _ in range(3):
            env.step({"ship_0": DD_HOLD, "ship_1": hold_sub})
        assert w.charges == []
        if submerged:
            assert sub.hp == pytest.approx(hp0 - env.cfg.dc_damage)
        else:
            assert sub.hp == hp0                             # surfaced: unharmed
        # still cooling down (dc_cooldown > fuse): no second charge yet
        env.step({"ship_0": DD_DC, "ship_1": hold_sub})
        assert sum(e["type"] == "depth_charge" for e in w.event_log) == 1


def test_asw_rocket_lands_300px_ahead_and_hurts_submerged_only():
    env = _dd_env(600.0)
    w = env._world
    d, sub = w.ships["ship_0"], w.ships["ship_1"]
    d.turret = d.heading
    R = env.cfg.rocket_range                                   # 600 (柯基号 buff)
    sub.x = d.x + math.cos(d.heading) * R
    sub.y = d.y + math.sin(d.heading) * R
    sub.vx = sub.vy = 0.0
    hp0 = sub.hp
    env.step({"ship_0": DD_ROCKET, "ship_1": SUB_DIVE})
    evs = [e for e in w.event_log if e["type"] == "asw_rocket"]
    assert len(evs) == env.cfg.rocket_count == 4               # a 4-rocket pattern
    ev = evs[0]
    assert math.hypot(ev["tx"] - ev["x"], ev["ty"] - ev["y"]) == pytest.approx(R, abs=1.0)
    for _ in range(int((R + 50.0) / env.cfg.rocket_speed / env.cfg.dt) + 2):
        env.step({"ship_0": DD_HOLD, "ship_1": SUB_DIVE})
    assert sub.hp < hp0 - env.cfg.rocket_damage                 # more than one landed on it
    env.step({"ship_0": DD_ROCKET, "ship_1": SUB_DIVE})           # 10 s cooldown
    assert sum(e["type"] == "asw_rocket" for e in w.event_log) == 4


def test_asw_obs_mirror_symmetry():
    from naval.env import _ASW_BASE
    obs_by = {}
    for swap in (False, True):
        cfg = MatchConfig(spawn_margin=200.0, part_damage=False, fire_chance=0.0,
                          detonation_chance=0.0)
        env = NavalParallelEnv(cfg, record_replays=False)
        env.reset(seed=1, options={"classes": {"ship_0": "destroyer", "ship_1": "submarine"},
                                   "swap_sides": swap})
        obs, *_ = env.step({"ship_0": DD_PING, "ship_1": SUB_DIVE})
        obs_by[swap] = obs
        assert obs["ship_1"][_ASW_BASE + 4] > 0.0
        # ship_1 starts east, so its frame is mirrored: the pinger (to the
        # west in the world) is "ahead" (+dx) like every enemy at the start
        assert obs["ship_1"][_ASW_BASE + 5] > 0.0
    assert np.allclose(obs_by[False]["ship_1"], obs_by[True]["ship_1"], atol=1e-5)
    assert np.allclose(obs_by[False]["ship_0"], obs_by[True]["ship_0"], atol=1e-5)


def test_non_asw_classes_ignore_asw_commands_and_report_unavailable():
    from naval.env import _ASW_BASE
    env = _class_env(600.0, {"ship_0": "patrol", "ship_1": "patrol"})
    obs, *_ = env.step({"ship_0": np.array([1, 1, 1, 0, 0, 0, 3]), "ship_1": DD_HOLD})
    assert env._world.charges == []
    assert not any(e["type"] in ("ping", "asw_rocket") for e in env._world.event_log)
    assert obs["ship_0"][_ASW_BASE] == 1.0 and obs["ship_0"][_ASW_BASE + 3] == 1.0


def test_surface_ship_passes_over_a_submerged_sub():
    env = _dd_env(600.0)
    w = env._world
    d, sub = w.ships["ship_0"], w.ships["ship_1"]
    sub.x, sub.y = d.x + 5.0, d.y            # right under the destroyer
    env.step({"ship_0": DD_HOLD, "ship_1": SUB_DIVE})
    assert math.hypot(sub.x - d.x, sub.y - d.y) < 10.0   # not pushed apart


def test_submarine_submerged_launch_is_small_and_limited():
    env = _sub_env(500.0, opp="patrol")
    w = env._world
    s = w.ships["ship_0"]
    big = np.array([1, 1, 1, 0, 1, 0, 7])         # stay down + biggest salvo
    _run(env, 51, SUB_DIVE)                       # down (5 s) and steady
    assert s.submerged and s.dive_t <= 0.0
    s.sonar_range = 1000.0                        # keep the target in sonar contact
    env.step({"ship_0": big, "ship_1": SUB_HOLD})
    assert s.salvo_n == env.cfg.sub_uw_salvo == 2
    _run(env, 10, SUB_DIVE)
    uw = [e for e in w.event_log if e["type"] == "missile_launch" and e.get("uw")]
    assert len(uw) == 2 and s.uw_left == 6
    s.uw_left, s.vls_left = 0, 0.0                # stock spent: nothing more under water
    n0 = sum(e["type"] == "missile_launch" for e in w.event_log)
    _run(env, 3, big)
    assert sum(e["type"] == "missile_launch" for e in w.event_log) == n0
