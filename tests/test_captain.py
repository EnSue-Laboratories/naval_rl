"""Fleet captain harness (naval/captain.py, scripts/captain_match.py)."""
import time
import types

import numpy as np

import captains.baseline as baseline
from naval.captain import FLEET, noop_action, run_match


def _mod(cls):
    m = types.ModuleType("cap")
    m.Captain = cls
    return m


class Crasher:
    def __init__(self, side, ship_ids, rng, info):
        self.n = 0

    def act(self, obs):
        self.n += 1
        if self.n % 2:
            raise RuntimeError("boom")
        return {a: [9, 9, 9, 9, 9, 9, 9] for a in obs}     # invalid every other step


class Sleeper:
    def __init__(self, side, ship_ids, rng, info):
        pass

    def act(self, obs):
        time.sleep(0.12)
        return {}


def test_baseline_match_and_swap_symmetry():
    r1 = run_match(baseline, baseline, 90000, swap=False, labels=("A", "B"), timeout_s=120)
    r2 = run_match(baseline, baseline, 90000, swap=True, labels=("A", "B"), timeout_s=120)
    assert set(r1["sides"]) == {"A", "B"}
    assert r1["sides"]["A"]["spawn"] == "west" and r2["sides"]["A"]["spawn"] == "east"
    # identical deterministic captains: swapping sides mirrors the outcome
    flip = {"A": "B", "B": "A", None: None}
    assert r2["winner"] == flip[r1["winner"]]
    assert r1["sides"]["A"]["lost"] == r2["sides"]["B"]["lost"]
    for s in r1["sides"].values():
        assert s["forfeits"] == 0 and 0 <= s["lost"] <= len(FLEET)


def test_crashing_captain_forfeits_steps():
    r = run_match(_mod(Crasher), baseline, 90001, labels=("crash", "base"), timeout_s=10)
    c = r["sides"]["crash"]
    assert c["forfeits"] >= 5
    kinds = {i["kind"] for i in c["incidents"]}
    assert "exception" in kinds and "bad_action" in kinds


def test_slow_captain_is_skipped_over_budget():
    r = run_match(_mod(Sleeper), baseline, 90002, labels=("slow", "base"), timeout_s=20)
    s = r["sides"]["slow"]
    assert any(i["kind"] == "budget_skip" for i in s["incidents"])
    assert s["forfeits"] > 0


def test_noop_keeps_sub_dive_and_never_nukes():
    last = np.array([2, 0, 2, 4, 1, 1, 3])
    a = noop_action("submarine", last)
    assert list(a) == [1, 1, 1, 0, 1, 0, 0]
    assert list(noop_action("cruiser", last)) == [1, 1, 1, 4, 0, 0, 0]
