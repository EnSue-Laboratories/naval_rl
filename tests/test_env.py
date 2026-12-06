"""Environment smoke tests: spaces, match completion, replay, determinism."""
import json

import numpy as np
import pytest

from naval.config import MatchConfig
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
    assert set(st) == {"max_hp", "thrust", "turret_rate", "shell_speeds", "reload_s"}
    with pytest.raises(ValueError):
        Loadout.validate(armor=30, speed=30, turret=30, range=30, reload=30)  # 150 pts
    with pytest.raises(ValueError):
        Loadout.validate(armor=5, speed=20, turret=20, range=20, reload=35)
    for s in range(25):
        r = Loadout.random(np.random.default_rng(s))
        Loadout.validate(**r.as_dict())
        assert sum(r.as_dict().values()) == 100


def test_sink_terminates_match(tmp_path):
    """Fixture match: both hold position and fire at level 3; seed 106 ends
    in a sink (verified deterministic)."""
    cfg = MatchConfig(shaping=False)
    env = NavalParallelEnv(cfg, record_replays=True, replays_dir=str(tmp_path))
    env.reset(seed=106)
    act = np.array([1, 1, 1, 3, 1], dtype=np.int64)  # hold position, fire L3
    total = {a: 0.0 for a in env.possible_agents}
    info = {}
    while env.agents:
        _, rew, term, trunc, info = env.step({a: act for a in env.possible_agents})
        for a in total:
            total[a] += rew[a]
    assert info["ship_0"]["reason"] == "sink"
    assert info["ship_0"]["winner"] == "ship_1"
    assert info["ship_0"]["steps"] == 422
    assert info["ship_1"]["terminal_reward"] == 50.0
    assert info["ship_0"]["terminal_reward"] == -50.0
    assert total["ship_1"] == 50.0 and total["ship_0"] == -50.0   # pure terminal
    rep = json.loads((tmp_path / "naval_106.json").read_text())
    assert rep["result"]["reason"] == "sink"
    assert rep["result"]["final_hp"]["ship_0"] == 0.0
    assert any(e["type"] == "sink" for e in rep["ticks"][-1]["events"])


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
