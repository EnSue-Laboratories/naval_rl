"""猫猫号 refit (wpd 2026-12-13, items 2-5): quiet running, 8 s nuke countdown,
EMP missile, faster homing torpedoes -- and ``ships.set_refit(False)`` gives
the old rules back for every one of them."""
import contextlib
import math

import numpy as np
import pytest

from naval import ships
from naval.config import MatchConfig
from naval.env import OBS_DIM, OBS_DIM_V10, OBS_DIM_V11, NavalParallelEnv, _EMP_BASE, _SUB_BASE
from naval.world import Decoy, Torpedo

HOLD = np.array([1, 1, 1, 0, 0, 0, 0])
DIVE = np.array([1, 1, 1, 0, 1, 0, 0])
NUKE = np.array([1, 1, 1, 4, 0, 0, 0])
EMP = np.array([1, 1, 1, 3, 0, 0, 0])          # range level 3 = EMP key (refit sub)


def _cfg(**kw):
    for k, v in dict(fire_chance=0.0, detonation_chance=0.0, part_damage=False,
                     ciws_surface_range=0.0, shaping=False, sub_start_submerged=False).items():
        kw.setdefault(k, v)
    return MatchConfig(**kw)


def _env(other="battleship", gap=600.0, cfg=None, seed=3, **opt):
    """ship_0 = 猫猫号 (west), ship_1 = ``other`` (east), ``gap`` px apart."""
    env = NavalParallelEnv(cfg or _cfg(), record_replays=False)
    o = {"classes": {"ship_0": "submarine", "ship_1": other}, "gap": gap}
    o.update(opt)
    env.reset(seed=seed, options=o)
    return env


@contextlib.contextmanager
def prerefit():
    ships.set_refit(False)
    try:
        yield
    finally:
        ships.set_refit(True)


def _step(env, a0=HOLD, a1=HOLD, n=1):
    out = None
    for _ in range(n):
        out = env.step({a: (a0 if a == "ship_0" else a1) for a in env.agents})
    return out


# ---- class numbers -----------------------------------------------------------
def test_refit_numbers_and_prerefit_class():
    sub = ships.get_class("submarine")
    assert (sub.quiet_kn, sub.nuke_prep, sub.emp_missiles) == (7.5, 8.0, 1)
    assert sub.torpedo_speed_mult == 1.5 and sub.torpedo_homing
    assert sub.quiet_kn == sub.submerged_speed_kn / 2
    # wpd's memory check: submerged missile launches = 2 per salvo, 8 per match
    assert MatchConfig().sub_uw_salvo == 2 and sub.uw_missiles == 8
    with prerefit():
        old = ships.get_class("submarine")
        assert (old.quiet_kn, old.nuke_prep, old.emp_missiles) == (0.0, None, 0)
        assert old.torpedo_speed_mult == 1.0 and not old.torpedo_homing
        st = old.stats(MatchConfig())
        assert st["nuke_prep"] == 15.0 and st["quiet_speed"] == 0.0
    assert ships.get_class("submarine") is ships.SUBMARINE
    for other in ("battleship", "cruiser", "destroyer"):    # the refit is the sub's only
        c = ships.get_class(other)
        assert c.emp_missiles == 0 and not c.torpedo_homing and c.quiet_kn == 0.0


# ---- 2. quiet running ----------------------------------------------------------
def test_quiet_running_halves_nothing_but_shrinks_enemy_sonar():
    env = _env(gap=400.0, submerged={"ship_0": True})
    w = env._world
    sub = w.ships["ship_0"]
    assert sub.submerged and sub.quiet                     # stopped under water = quiet
    assert w.sonar_reach(w.ships["ship_1"], sub) == pytest.approx(300.0)   # 500 x 0.6
    assert not w.can_see("ship_1", "ship_0")               # 400 px > 300: not heard
    # fast (above 7.5 kn = 2.97 px/s) is loud again: heard at 400 < 500
    sub.vx = 5.0
    assert not sub.quiet and w.can_see("ship_1", "ship_0")
    sub.vx = 2.9                                           # just under the threshold
    assert sub.quiet and not w.can_see("ship_1", "ship_0")
    # inside 300 px the quiet sub is heard anyway
    sub.x = w.ships["ship_1"].x - 290.0
    w.invalidate()
    assert w.can_see("ship_1", "ship_0")


def test_quiet_sub_is_not_rocketed_at_400px_but_is_when_loud():
    env = _env(gap=400.0, submerged={"ship_0": True})
    w = env._world
    _step(env, a0=DIVE, n=3)                               # stay down, stopped
    assert w.ships["ship_0"].submerged
    assert not [e for e in w.event_log if e["type"] == "asw_rocket"]
    w.ships["ship_0"].vx = 5.0                              # sprinting: loud
    _step(env, a0=np.array([2, 1, 1, 0, 1, 0, 0]))
    assert len([e for e in w.event_log if e["type"] == "asw_rocket"]) == 4


def test_quiet_running_off_before_the_refit():
    with prerefit():
        env = _env(gap=400.0, submerged={"ship_0": True})
        w = env._world
        assert not w.ships["ship_0"].quiet and w.can_see("ship_1", "ship_0")


# ---- 3. nuke countdown ---------------------------------------------------------
def test_nuke_countdown_8s_refit_15s_before():
    env = _env("target", gap=700.0)
    w = env._world
    s = w.ships["ship_0"]
    obs, *_ = _step(env, a0=NUKE)
    assert s.nuke_prep_t == pytest.approx(8.0 - 0.1, abs=1e-6) or s.nuke_prep_t == 8.0
    assert obs["ship_0"][_SUB_BASE + 7] > 0.95             # normalised by the class's 8 s
    _step(env, n=78)
    assert not [e for e in w.event_log if e["type"] == "nuke_launch"]
    _step(env, n=3)
    assert [e for e in w.event_log if e["type"] == "nuke_launch"]
    with prerefit():
        env = _env("target", gap=700.0)
        w = env._world
        _step(env, a0=NUKE)
        assert w.ships["ship_0"].nuke_prep == 15.0
        _step(env, n=120)
        assert not [e for e in w.event_log if e["type"] == "nuke_launch"]
        _step(env, n=40)
        assert [e for e in w.event_log if e["type"] == "nuke_launch"]


# ---- 4. EMP missile ------------------------------------------------------------
def _fly_emp(env, max_ticks=60):
    w = env._world
    _step(env, a0=EMP)
    for _ in range(max_ticks):
        if [e for e in w.event_log if e["type"] in ("emp_detonation", "intercept_kill",
                                                   "ciws_kill")]:
            break
        _step(env)
    return w


def test_emp_launch_rules_one_per_match_surfaced_and_locked():
    env = _env("target", gap=500.0)
    w = env._world
    s = w.ships["ship_0"]
    obs, *_ = _step(env)
    assert obs["ship_0"].shape == (OBS_DIM,) and OBS_DIM_V11 == OBS_DIM_V10 + 2 == 247
    assert obs["ship_0"][_EMP_BASE] == 1.0 and obs["ship_1"][_EMP_BASE] == 0.0
    _step(env, a0=EMP)
    assert s.emp_left == 0 and [m for m in w.missiles if m.kind == "emp"]
    assert [e for e in w.event_log if e["type"] == "emp_launch"]
    n = len(w.missiles)
    _step(env, a0=EMP)                                      # only one per match
    assert len(w.missiles) == n
    # submerged (wpd: 水下也能发): launches on a sonar contact
    env = _env("target", gap=350.0, submerged={"ship_0": True})
    _step(env, a0=np.array([1, 1, 1, 3, 1, 0, 0]))
    w2 = env._world
    assert w2.ships["ship_0"].submerged and w2.ships["ship_0"].emp_left == 0
    assert [m for m in w2.missiles if m.kind == "emp"]
    # submerged but no sonar contact: nothing
    env = _env("target", gap=500.0, submerged={"ship_0": True})
    _step(env, a0=np.array([1, 1, 1, 3, 1, 0, 0]))
    assert env._world.ships["ship_0"].emp_left == 1 and not env._world.missiles
    # no lock (target beyond the 700 px radar): nothing
    env = _env("target", gap=900.0)
    _step(env, a0=EMP)
    assert env._world.ships["ship_0"].emp_left == 1 and not env._world.missiles


def test_emp_pulse_disables_the_target_no_damage():
    env = _env("battleship", gap=500.0, cfg=_cfg(emp_intercept_p=0.0))   # can't shoot it down
    w = _fly_emp(env)
    bb, sub = w.ships["ship_1"], w.ships["ship_0"]
    det = [e for e in w.event_log if e["type"] == "emp_detonation"]
    assert det and det[0]["ships"] == ["ship_1"] and det[0]["radius"] == 300.0
    assert bb.emp_t == pytest.approx(15.0, abs=0.11) and sub.emp_t == 0.0
    assert bb.hp == bb.max_hp                               # no damage
    obs, *_ = _step(env)
    assert obs["ship_1"][_EMP_BASE + 1] > 0.95
    # radar off (eyes only), half speed
    assert bb.sight(env.cfg) == max(env.cfg.visual_range, bb.telescope)
    assert bb.thrust_now() == pytest.approx(bb.thrust * 0.5)
    # no guns / missiles / big pair / ASW rockets / interceptors while disabled
    n_ev = len(w.event_log)
    sub.x = bb.x - 450.0
    sub.submerged = True                                    # in sonar range: would be rocketed
    sub.vx = 5.0
    bb.reload_t = bb.reload_time
    bb.turret = bb.heading + math.radians(90.0)            # a beam tube bears
    for a1 in (np.array([1, 1, 1, 0, 1, 1, 4]), np.array([1, 1, 1, 0, 1, 0, 6])):
        _step(env, a0=np.array([2, 1, 1, 0, 1, 0, 0]), a1=a1, n=5)
    kinds = {e["type"] for e in w.event_log[n_ev:]}
    assert not kinds & {"fire", "missile_launch", "asw_rocket", "intercept_launch",
                        "ciws_fire"}
    assert "torpedo_launch" in kinds                        # torpedoes still work
    # after 15 s everything is back
    _step(env, n=150)
    assert bb.emp_t == 0.0 and [e for e in w.event_log if e["type"] == "emp_end"]
    assert bb.sight(env.cfg) == bb.radar_range


def test_emp_hits_friend_foe_and_self_submerged_7s():
    from naval.world import Missile
    env = _env("battleship", gap=250.0)
    w = env._world
    sub, bb = w.ships["ship_0"], w.ships["ship_1"]
    sub.submerged = True
    m = Missile(999, "ship_0", "emp", bb.x, bb.y, 0.0, 190.0, 1.2, 12.0, target="ship_1",
                damage=0.0)
    ev = []
    w._detonate_emp(m, bb.x, bb.y, "hit", ev)
    assert set(ev[0]["ships"]) == {"ship_0", "ship_1"}
    assert bb.emp_t == 15.0 and sub.emp_t == 7.0            # submerged: 7 s


def test_emp_cuts_a_salvo_and_the_nuke_countdown():
    from naval.world import Missile
    env = _env("target", gap=250.0)
    w = env._world
    sub = w.ships["ship_0"]
    _step(env, a0=NUKE)
    assert sub.nuke_prep_t > 0.0
    w._detonate_emp(Missile(999, "ship_1", "emp", 0, 0, 0, 1, 1, 1), sub.x, sub.y, "hit", [])
    _step(env)
    assert sub.nuke_prep_t == 0.0 and sub.nukes_left == 1
    assert [e for e in w.event_log if e["type"] == "nuke_abort" and e["reason"] == "emp"]
    _step(env, a0=NUKE)                                     # can't start while EMP'd
    assert sub.nuke_prep_t == 0.0


def test_emp_is_interceptable_and_then_does_not_pulse():
    env = _env("battleship", gap=600.0, cfg=_cfg(emp_intercept_p=1.0))
    w = _fly_emp(env, 80)
    assert [e for e in w.event_log if e["type"] in ("intercept_kill", "ciws_kill")]
    assert not [e for e in w.event_log if e["type"] == "emp_detonation"]
    assert w.ships["ship_1"].emp_t == 0.0


def test_emp_cannot_be_intercepted_and_is_supersonic():
    # wpd: EMP 很轻的, 无法被拦截, 超音速
    cfg = MatchConfig()
    assert cfg.emp_intercept_p == 0.0
    assert cfg.emp_missile_speed == 3 * cfg.missile_speed
    got = 0
    for seed in range(10):
        env = _env("battleship", gap=600.0, seed=seed)
        w = _fly_emp(env, 80)
        got += bool([e for e in w.event_log if e["type"] == "emp_detonation"])
    assert got == 10                                        # never stopped


def test_no_emp_before_the_refit():
    with prerefit():
        env = _env("target", gap=500.0)
        w = env._world
        obs, *_ = _step(env, a0=EMP, n=3)
        assert w.ships["ship_0"].emp_left == 0 and not w.missiles
        assert obs["ship_0"][_EMP_BASE] == 0.0


# ---- 5. torpedoes ---------------------------------------------------------------
def test_sub_torpedoes_faster_and_homing_others_unchanged():
    env = _env("target", gap=700.0)
    w = env._world
    sub = w.ships["ship_0"]
    sub.turret = sub.heading
    _step(env, a0=np.array([1, 1, 1, 0, 0, 1, 0]))
    tp = w.torpedoes[0]
    assert tp.speed == pytest.approx(30.0) and tp.homing
    with prerefit():
        env2 = _env("target", gap=700.0)
        s2 = env2._world.ships["ship_0"]
        s2.turret = s2.heading
        _step(env2, a0=np.array([1, 1, 1, 0, 0, 1, 0]))
        tp2 = env2._world.torpedoes[0]
        assert tp2.speed == pytest.approx(20.0) and not tp2.homing
    env3 = NavalParallelEnv(_cfg(), record_replays=False)
    env3.reset(seed=1, options={"classes": {"ship_0": "cruiser", "ship_1": "target"},
                                "gap": 600.0})
    c = env3._world.ships["ship_0"]
    c.turret = c.heading
    env3.step({"ship_0": np.array([1, 1, 1, 0, 0, 1, 0]), "ship_1": HOLD})
    assert env3._world.torpedoes[0].speed == pytest.approx(20.0)
    assert not env3._world.torpedoes[0].homing


def test_homing_torpedo_turns_onto_an_offset_target():
    env = _env("target", gap=700.0)
    w = env._world
    tgt = w.ships["ship_1"]
    tgt.y += 0.0
    w.torpedoes = []
    # a torpedo 250 px west of the hulk, aimed 20 deg off: it homes in and hits
    off = math.radians(20.0)
    tp = Torpedo(1, "ship_0", tgt.x - 250.0, tgt.y, off, 30.0, homing=True)
    w.torpedoes.append(tp)
    straight = Torpedo(2, "ship_0", tgt.x - 250.0, tgt.y + 0.5, off, 30.0, homing=False)
    w.torpedoes.append(straight)
    w.ships["ship_0"].x, w.ships["ship_0"].y = 50.0, 50.0
    for _ in range(150):
        _step(env)
    hits = {e["id"] for e in w.event_log if e["type"] == "torpedo_hit"}
    assert 1 in hits and 2 not in hits


def test_homing_torpedo_still_takes_a_decoy():
    env = _env("target", gap=700.0, cfg=_cfg(decoy_p=1.0))
    w = env._world
    tgt = w.ships["ship_1"]
    w.ships["ship_0"].x, w.ships["ship_0"].y = 50.0, 50.0
    w.torpedoes = [Torpedo(1, "ship_0", tgt.x - 250.0, tgt.y + 60.0,
                           math.radians(-5.0), 30.0, homing=True)]
    # a decoy (the hulk's team) off to the torpedo's side, nearer than the hull
    w.decoys.append(Decoy(77, "ship_1", tgt.team, tgt.x - 150.0, tgt.y + 40.0, 20.0, 45.0))
    for _ in range(100):
        _step(env)
    ends = [e for e in w.event_log if e["type"] == "torpedo_end"]
    assert ends and ends[0]["reason"] == "decoy"
    assert not [e for e in w.event_log if e["type"] == "torpedo_hit"]


# ---- replays / obs compatibility --------------------------------------------------
def test_replay_carries_emp_and_old_wrappers_still_load():
    from pathlib import Path
    import importlib.util
    env = _env("battleship", gap=500.0, cfg=_cfg(emp_intercept_p=0.0))
    env._world.ships["ship_0"]  # noqa: B018
    w = _fly_emp(env)
    pay = env._tick_payload([], 0)
    assert any(s.get("emp") for s in pay["ships"])
    root = Path(__file__).resolve().parents[1]
    p = root / "duelists" / "claude_bb.py"
    if not (root / "models" / "claude_bb" / "policy.pt").exists():
        pytest.skip("duel models not in this checkout")
    spec = importlib.util.spec_from_file_location("claude_bb_t", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    d = mod.Duelist("battleship", np.random.default_rng(0))
    a = d.act(np.zeros(OBS_DIM, np.float32))
    assert a.shape == (7,)
    del w


# ---- scripted 猫猫号 ----------------------------------------------------------------
def _play_scripted(other, seed, ticks, prerefit_sub=False):
    from naval.scripted import scripted_env
    if prerefit_sub:
        ships.SHIP_CLASSES["submarine"] = ships.PRE_REFIT["submarine"]
    try:
        env = NavalParallelEnv(MatchConfig(shaping=False, action_repeat=1, timeout_s=300.0,
                                           timeout_hp_win=False), record_replays=False)
        env.reset(seed=seed, options={"classes": {"ship_0": "submarine", "ship_1": other},
                                      "gap": 600.0})
        memos = {a: {} for a in env.agents}
        speeds, acts = [], {}
        for k in range(ticks):
            if not env.agents:
                break
            if k % 5 == 0:
                for a in env.agents:
                    acts[a] = np.asarray(scripted_env(env, a, memos[a]))
            env.step({a: acts[a] for a in env.agents})
            s = env._world.ships["ship_0"]
            if s.submerged and not s.dead:
                speeds.append(math.hypot(s.vx, s.vy))
        return env, speeds
    finally:
        ships.set_refit(True)


def test_scripted_refit_sub_runs_quiet_under_water():
    env, speeds = _play_scripted("battleship", 80000, 600)    # 60 s vs a holding 狗子号
    assert speeds and max(speeds) <= ships.knots_to_px(7.5) + 1e-6
    env, speeds = _play_scripted("battleship", 80000, 600, prerefit_sub=True)
    assert max(speeds) > ships.knots_to_px(7.5)               # the old sub never ran quiet


def test_scripted_refit_sub_fires_emp_before_salvo_at_point_defence():
    env, _ = _play_scripted("supply", 90000, 3000)
    ev = env._world.event_log
    emp = [k for k, e in enumerate(ev) if e["type"] == "emp_launch"]
    msl = [k for k, e in enumerate(ev) if e["type"] == "missile_launch"]
    assert len(emp) == 1 and msl and emp[0] < msl[0]
