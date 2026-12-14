"""Procedural sound effects (numpy only, no audio assets).

Every sound is synthesized from noise + sine, so there is nothing to
license. Used by the viewer (live, via pygame.mixer) and by the mp4 export
(mixed into an audio track at the event times).
"""
from __future__ import annotations

import math
import wave
from pathlib import Path
from typing import Dict, Iterable, List, Set, Tuple

import numpy as np

SR = 22050
SMALL_GUN_CLASSES = {"supply", "skiff"}   # 30 mm autocannon / 12.7 mm machine gun


def _env(n: int, attack: float, decay: float) -> np.ndarray:
    t = np.arange(n) / SR
    a = np.minimum(1.0, t / max(attack, 1e-4))
    return a * np.exp(-t / decay)


def _lowpass(x: np.ndarray, k: int) -> np.ndarray:
    """Cheap low-pass: moving average of width k (applied twice)."""
    if k <= 1:
        return x
    ker = np.ones(k) / k
    return np.convolve(np.convolve(x, ker, "same"), ker, "same")


def _noise(n: int, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).uniform(-1, 1, n)


def _make() -> Dict[str, np.ndarray]:
    s = {}
    # gun: sharp crack + low thump
    n = int(SR * 0.6)
    t = np.arange(n) / SR
    crack = _lowpass(_noise(n, 1), 3) * _env(n, 0.001, 0.04)
    thump = np.sin(2 * np.pi * (70 - 30 * t) * t) * _env(n, 0.002, 0.18)
    s["gun"] = 0.55 * crack + 0.8 * thump
    # gun_small: 30 mm autocannon, a short light "pop" (fires 4x a second)
    n = int(SR * 0.12)
    t = np.arange(n) / SR
    pop = _lowpass(_noise(n, 8), 2) * _env(n, 0.0005, 0.012)
    knock = np.sin(2 * np.pi * (260 - 900 * t) * t) * _env(n, 0.001, 0.025)
    s["gun_small"] = 0.35 * pop + 0.35 * knock
    # splash: soft filtered noise whoosh
    n = int(SR * 0.7)
    s["splash"] = 0.5 * _lowpass(_noise(n, 2), 12) * _env(n, 0.03, 0.18)
    # hit: explosion, mid-low rumble
    n = int(SR * 1.0)
    t = np.arange(n) / SR
    s["hit"] = (0.9 * _lowpass(_noise(n, 3), 8) * _env(n, 0.003, 0.25)
                + 0.5 * np.sin(2 * np.pi * 45 * t) * _env(n, 0.005, 0.3))
    # big: magazine detonation / sinking, long deep rumble
    n = int(SR * 2.8)
    t = np.arange(n) / SR
    s["big"] = (1.0 * _lowpass(_noise(n, 4), 25) * _env(n, 0.005, 0.9)
                + 0.7 * np.sin(2 * np.pi * (38 - 8 * t) * t) * _env(n, 0.01, 1.0)
                + 0.4 * _lowpass(_noise(n, 5), 2) * _env(n, 0.001, 0.08))
    # crackle: a few random clicks (fire)
    n = int(SR * 0.5)
    x = np.zeros(n)
    rng = np.random.default_rng(6)
    for p in rng.integers(0, n - 200, 14):
        x[p:p + 120] += rng.uniform(-1, 1, 120) * np.exp(-np.arange(120) / 25)
    s["crackle"] = 0.35 * x
    # repair: soft rising two-tone chime
    n = int(SR * 0.35)
    t = np.arange(n) / SR
    s["repair"] = 0.18 * (np.sin(2 * np.pi * 660 * t) + np.sin(2 * np.pi * 990 * t)) * _env(n, 0.01, 0.12)
    # clank: metallic hit (a part gets knocked out)
    n = int(SR * 0.45)
    t = np.arange(n) / SR
    s["clank"] = 0.3 * (np.sin(2 * np.pi * 310 * t) + 0.7 * np.sin(2 * np.pi * 523 * t)
                        + 0.4 * np.sin(2 * np.pi * 870 * t)) * _env(n, 0.001, 0.09)
    # launch: compressed-air thump + a soft splash as the torpedo drops in
    n = int(SR * 0.6)
    t = np.arange(n) / SR
    s["launch"] = (0.5 * np.sin(2 * np.pi * (90 - 40 * t) * t) * _env(n, 0.003, 0.08)
                   + 0.35 * _lowpass(_noise(n, 9), 10) * _env(n, 0.05, 0.15))
    # torpedo: deep underwater boom, then the water column coming down
    n = int(SR * 3.2)
    t = np.arange(n) / SR
    s["torpedo"] = (1.0 * np.sin(2 * np.pi * (32 - 6 * t) * t) * _env(n, 0.01, 0.9)
                    + 0.8 * _lowpass(_noise(n, 10), 40) * _env(n, 0.004, 0.6)
                    + 0.45 * _lowpass(_noise(n, 11), 6) * _env(n, 0.35, 0.5))
    # missile_launch: rocket-motor roar with a rising whoosh as it climbs out
    n = int(SR * 1.3)
    t = np.arange(n) / SR
    roar = _lowpass(_noise(n, 12), 4) * _env(n, 0.02, 0.5)
    sweep = np.sin(2 * np.pi * (180 * t + 380 * t * t)) * _env(n, 0.05, 0.35)
    s["missile_launch"] = 0.55 * roar + 0.25 * sweep * np.minimum(1.0, t / 0.3)
    # intercept: a sharp high crack (the interceptor's warhead) + a short sizzle
    n = int(SR * 0.5)
    t = np.arange(n) / SR
    s["intercept"] = (0.8 * _noise(n, 13) * _env(n, 0.0003, 0.015)
                      + 0.35 * np.sin(2 * np.pi * (1400 - 1600 * t) * t) * _env(n, 0.0005, 0.03)
                      + 0.25 * _lowpass(_noise(n, 14), 3) * _env(n, 0.005, 0.12))
    # ciws: a fast "brrrt" buzz (a ~70 rounds/s gatling burst, 0.35 s)
    n = int(SR * 0.4)
    t = np.arange(n) / SR
    rounds = (np.sin(2 * np.pi * 70 * t) > 0.2).astype(float)        # 70 Hz pulse train
    buzz = _lowpass(_noise(n, 15), 2) * rounds
    gate = np.where(t < 0.33, 1.0, np.exp(-(t - 0.33) / 0.02))
    s["ciws"] = (0.45 * buzz + 0.25 * np.sin(2 * np.pi * 140 * t) * rounds) \
        * gate * np.minimum(1.0, t / 0.004)
    # ping: active sonar, a clear ~1.3 kHz tone with a long ringing tail
    n = int(SR * 1.4)
    t = np.arange(n) / SR
    s["ping"] = 0.35 * np.sin(2 * np.pi * 1320 * t) * _env(n, 0.004, 0.45)
    # depth charge / ASW rocket burst: a muffled underwater thud
    n = int(SR * 0.9)
    t = np.arange(n) / SR
    s["thud"] = (0.7 * np.sin(2 * np.pi * (55 - 20 * t) * t) * _env(n, 0.01, 0.3)
                 + 0.4 * _lowpass(_noise(n, 21), 20) * _env(n, 0.01, 0.2))
    return {k: v.astype(np.float32) for k, v in s.items()}


SOUNDS = _make()


def small_gun_agents(replay: dict) -> Set[str]:
    """Agents whose ship class fires the light 30 mm autocannon."""
    return {a for a, info in (replay.get("agents") or {}).items()
            if (info or {}).get("class") in SMALL_GUN_CLASSES}


def tick_sounds(tick: dict, small_gun: Iterable[str] = ()) -> List[str]:
    """Sound names for one replay tick's events (salvos collapse to one);
    shots from ``small_gun`` agents use the light ``gun_small`` pop."""
    names = []
    evs = tick.get("events", [])
    types = [e["type"] for e in evs]
    small = set(small_gun)
    shooters = {e.get("agent") for e in evs if e["type"] == "fire"
                and e.get("battery") not in ("mg", "ak", "rpg")}
    light = any(e["type"] == "fire" and e.get("battery") in ("mg", "ak", "rpg")
                for e in evs)
    if shooters - small:
        names.append("gun")
    if (shooters & small) or light:
        names.append("gun_small")
    if "miss" in types or "splash" in types:
        names.append("splash")
    if any(e["type"] == "hit" and e.get("weapon") != "torpedo" for e in evs):
        names.append("hit")
    if "torpedo_launch" in types:
        names.append("launch")
    if "missile_launch" in types or "intercept_launch" in types:
        names.append("missile_launch")
    if "intercept_kill" in types or "intercept_miss" in types or "ciws_kill" in types:
        names.append("intercept")     # the shell's air-burst cracks like an interceptor
    if "ciws_fire" in types:
        names.append("ciws")
    if "torpedo_hit" in types:
        names.append("torpedo")
    if "detonation" in types or "sink" in types or "missile_hit" in types:
        names.append("big")       # a missile warhead booms like a magazine
    if "nuke_detonation" in types:
        names += ["big", "big", "torpedo"]   # 核爆: stacked deep booms
    if "nuke_launch" in types:
        names.append("missile_launch")
    if "emp_launch" in types:
        names.append("missile_launch")
    if "emp_detonation" in types:
        names += ["ping", "crackle"]       # EMP: an electric zap
    # 鹈鹕号 carrier: catapult launches, AA against the 小鹈鹕, a pelican going down
    if "plane_launch" in types or "aew_launch" in types or "sam_launch" in types:
        names.append("missile_launch")
    if any(e["type"] == "aa_fire" and e.get("weapon") in ("mg", "ciws") for e in evs):
        names.append("ciws")
    if any(e["type"] == "aa_fire" and e.get("weapon") == "flak" for e in evs):
        names.append("gun_small")
    if "plane_down" in types:
        names.append("hit")
    # refit2: 30 mm strafing runs, bombs going off, helicopter launches
    if "strafe" in types:
        names.append("ciws")
    if "bomb_burst" in types:
        names.append("big")
    if "helo_launch" in types:
        names.append("ping")
    if "ping" in types:
        names.append("ping")
    if "depth_charge_burst" in types or "asw_rocket_burst" in types or "air_dc_burst" in types:
        names.append("thud")
    if "asw_rocket" in types:
        names.append("missile_launch")
    if "ignite" in types:
        names.append("crackle")
    if "part_damage" in types:
        names.append("clank")
    if "repair_start" in types:
        names.append("repair")
    return names


def track(replay: dict, speed: float, extra_s: float = 0.0, voice: bool = True) -> np.ndarray:
    """Mono audio for a replay played back at ``speed`` (video time of tick
    i is i*dt/speed), plus ``extra_s`` seconds of tail."""
    dt = float(replay["config"].get("dt") or 0.1)
    ticks = replay["ticks"]
    dur = len(ticks) * dt / speed + extra_s + 3.0
    out = np.zeros(int(dur * SR) + 1, dtype=np.float32)
    small = small_gun_agents(replay)
    for i, tk in enumerate(ticks):
        for name in tick_sounds(tk, small):
            snd = SOUNDS[name]
            a = int(i * dt / speed * SR)
            b = min(len(out), a + len(snd))
            out[a:b] += snd[:b - a]
    if voice and VOICE_DIR.is_dir():
        v = voice_track(replay, speed, extra_s=extra_s)
        n = min(len(out), len(v))
        out[:n] = 0.6 * out[:n] + v[:n]   # duck effects under the crew
    return out


def write_wav(path: str, x: np.ndarray) -> None:
    y = np.tanh(x * 0.6)                      # soft limiter for stacked sounds
    pcm = (y * 32000).astype(np.int16)
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(pcm.tobytes())


# ---------------------------------------------------------------------------
# crew voice lines (pre-generated with Kokoro TTS, Apache-2.0; see voice/README)
# blue = ship_0 (US voice), red = ship_1 (UK voice)
VOICE_DIR = Path(__file__).resolve().parent / "voice"
SIDE = {"ship_0": "blue", "ship_1": "red"}
# higher = more important; a side says at most one line per VOICE_GAP seconds
PRIORITY = {"abandon": 9, "enemy_sunk": 9, "magazine": 9, "on_fire": 6, "flooding": 6,
            "engine": 5, "rudder": 5, "turret": 5, "radar": 5, "critical": 6,
            "hit_taken": 4, "hit_enemy": 4, "spotted": 3, "fire": 1,
            "torpedo_warn": 7, "torpedo_away": 2,
            "vampire": 7, "splash_one": 6, "missile_away": 2,
            # taunts 嘴炮 (Kira's idea)
            "taunt_hit": 3, "nice_try": 3, "just_scratch": 5, "gg_easy": 9}
# a side alternates these: when both are candidates and it said the first one
# last time (of the pair), it says the second instead
ALTERNATE = {"hit_taken": "taunt_hit", "splash_one": "nice_try"}
VOICE_GAP = 3.0   # game seconds between lines of one side
LINE_TEXT = {
    "spotted": "Enemy contact!", "fire": "Fire!", "hit_enemy": "Direct hit!",
    "hit_taken": "We're hit!", "on_fire": "Fire on board! Damage control!",
    "engine": "Engine damaged!", "rudder": "Rudder stuck!", "turret": "Turret stuck!",
    "radar": "Radar down!", "flooding": "We're taking on water!",
    "critical": "Hull critical!", "enemy_sunk": "Enemy ship sunk!",
    "abandon": "Abandon ship!", "magazine": "Enemy magazine detonated!",
    "torpedo_warn": "Torpedo in the water!", "torpedo_away": "Torpedo away!",
    "missile_away": "Missile away!", "vampire": "Vampire, vampire!",
    "splash_one": "Splash one!",
    "taunt_hit": "Is that all you've got?", "nice_try": "Nice try!",
    "just_scratch": "Just a scratch!", "gg_easy": "GG, easy.",
    "wave_cleared": "Wave cleared!", "nuke_warn": "Nuclear launch detected!",
}

# fleet mode (wpd: 语音怎么没了): every ship of the defending fleet talks with
# its own voice, a call sign first ("Goz: Fire!"); one line at a time
FLEET_VOICE = {"battleship": "blue", "cruiser": "red", "destroyer": "corgi",
               "supply": "kibble", "submarine": "kitty"}
CALLSIGN = {"battleship": "Goz", "cruiser": "Little Goz", "destroyer": "Corgi",
            "supply": "Kibble", "submarine": "Kitty"}
FLEET_PRIORITY = {"nuke_warn": 10, "abandon": 9, "wave_cleared": 8, "magazine": 8,
                  "torpedo_warn": 7, "vampire": 7, "hit_taken": 6, "critical": 6,
                  "on_fire": 5, "flooding": 5, "splash_one": 5, "nice_try": 4,
                  "enemy_sunk": 4, "gg_easy": 4, "just_scratch": 4, "taunt_hit": 3,
                  "engine": 3, "rudder": 3, "turret": 3, "radar": 3,
                  "spotted": 2, "missile_away": 2, "torpedo_away": 2, "fire": 1}
FLEET_LINE_GAP = 0.4    # real seconds of silence between two fleet lines
FLEET_ROUTINE_GAP = 1.5  # extra real seconds before a routine line (priority <= 2)
FLEET_REPEAT = {"fire": 20.0, "missile_away": 10.0, "torpedo_away": 10.0,
                "hit_taken": 8.0, "taunt_hit": 8.0, "enemy_sunk": 4.0, "gg_easy": 15.0}  # game s per ship


def _read_wav(path: Path) -> np.ndarray:
    with wave.open(str(path)) as w:
        x = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
    return x.astype(np.float32) / 32767.0


def load_voices() -> Dict[Tuple[str, str], np.ndarray]:
    out = {}
    for d in sorted(p for p in VOICE_DIR.iterdir() if p.is_dir()):
        for f in sorted(d.glob("*.wav")):
            out[(d.name, f.stem)] = _read_wav(f)
    return out


def voice_schedule(replay: dict) -> List[Tuple[int, str, str]]:
    """[(tick, side, line)] for a replay: events -> candidate lines, then per
    side keep the most important line and respect VOICE_GAP."""
    if set((replay.get("agents") or {"ship_0": 1, "ship_1": 1})) != {"ship_0", "ship_1"}:
        return []          # crew lines are written for the 1v1 duel (fleet replays: none)
    dt = float(replay["config"].get("dt") or 0.1)
    radar = float(replay["config"].get("radar_range", 450.0))
    visual = float(replay["config"].get("visual_range", 200.0))
    agents = replay.get("agents", {})
    sight = {}
    for ag in ("ship_0", "ship_1"):   # per-class sight: satellite, radar, or eyes only
        st = (agents.get(ag) or {}).get("stats", {})
        r = float(st.get("radar_range", radar))
        sight[ag] = (math.inf if st.get("satellite")
                     else max(r, visual) if r > 0 else visual)
    eye = float(replay["config"].get("torpedo_detect", 100.0))
    detect = {ag: max(eye, float((agents.get(ag) or {}).get("stats", {}).get("sonar_range", 0.0)
                                 or 0.0))
              for ag in ("ship_0", "ship_1")}   # eyes or sonar
    max_hp = {ag: float((agents.get(ag) or {}).get("stats", {}).get("max_hp", 1.0)) or 1.0
              for ag in ("ship_0", "ship_1")}
    warned = set()   # (torpedo id, ship) pairs already called out
    raid = {"ship_0": False, "ship_1": False}   # an enemy missile was in sight last tick
    cands: Dict[int, Dict[str, List[str]]] = {}

    def add(i, agent, key):
        cands.setdefault(i, {}).setdefault(SIDE.get(agent, "blue"), []).append(key)

    seen_prev, low, scratched = {"ship_0": False, "ship_1": False}, set(), set()
    for i, tk in enumerate(replay["ticks"]):
        ships = {s["agent"]: s for s in tk["ships"]}
        if len(ships) == 2:
            a, b = ships["ship_0"], ships["ship_1"]
            d = math.hypot(a["x"] - b["x"], a["y"] - b["y"])
            for ag in ("ship_0", "ship_1"):
                seen = not a["dead"] and not b["dead"] and d <= sight[ag]
                if seen and not seen_prev[ag]:
                    add(i, ag, "spotted")
                seen_prev[ag] = seen
        for tp in tk.get("torpedoes", []):   # an enemy torpedo comes into view
            for ag, s in ships.items():
                if (ag == tp["owner"] or s["dead"] or (tp["id"], ag) in warned
                        or math.hypot(tp["x"] - s["x"], tp["y"] - s["y"]) > detect.get(ag, eye)):
                    continue
                warned.add((tp["id"], ag))
                add(i, ag, "torpedo_warn")
        for ag, s in ships.items():   # "Vampire!": enemy missiles show up in sight
            now = not s["dead"] and any(
                m.get("kind") == "missile" and m["owner"] != ag
                and math.hypot(m["x"] - s["x"], m["y"] - s["y"]) <= sight[ag]
                for m in tk.get("missiles", []))
            if now and not raid.get(ag):
                add(i, ag, "vampire")   # once per raid, not for every missile in it
            raid[ag] = now
        for ag, s in ships.items():
            mx = max_hp.get(ag) or float(
                agents.get(ag, {}).get("stats", {}).get("max_hp", 1.0)) or 1.0
            if not s["dead"] and s["hp"] / mx < 0.25 and ag not in low:
                low.add(ag)
                add(i, ag, "critical")
            if not s["dead"] and s["hp"] / mx < 0.40 and ag not in scratched:
                scratched.add(ag)
                add(i, ag, "just_scratch")       # "Just a scratch!" (first time < 40 %)

        def hp_frac(ag):
            s_ = ships.get(ag)
            return 0.0 if s_ is None or s_["dead"] else s_["hp"] / max_hp.get(ag, 1.0)

        for e in tk.get("events", []):
            t = e["type"]
            if t == "fire":
                add(i, e["agent"], "fire")
            elif t == "hit":
                add(i, e["by"], "hit_enemy")
                add(i, e["on"], "hit_taken")
                if hp_frac(e["on"]) > 0.5:
                    add(i, e["on"], "taunt_hit")     # "Is that all you've got?"
            elif t == "ignite":
                add(i, e["agent"], "on_fire")
            elif t == "part_damage":
                add(i, e["agent"], e["part"])
            elif t == "detonation":
                add(i, e["by"], "magazine")
            elif t == "torpedo_launch":
                add(i, e["agent"], "torpedo_away")
            elif t == "missile_launch":
                add(i, e["agent"], "missile_away")
            elif t == "intercept_kill":
                add(i, e["agent"], "splash_one")
                add(i, e["agent"], "nice_try")       # alternates with "Splash one!"
            elif t == "ciws_kill":
                add(i, e["agent"], "nice_try")
            elif t == "sink":
                add(i, e["agent"], "abandon")
                other = "ship_1" if e["agent"] == "ship_0" else "ship_0"
                # "GG, easy." if the winner still has more than half its HP
                add(i, other, "gg_easy" if hp_frac(other) > 0.5 else "enemy_sunk")
    out, last = [], {"blue": -1e9, "red": -1e9}
    said_pair: Dict[Tuple[str, str], str] = {}   # (side, first) -> last said of the pair
    for i in sorted(cands):
        for side, keys in cands[i].items():
            keys = list(keys)
            for first, second in ALTERNATE.items():
                if (first in keys and second in keys
                        and said_pair.get((side, first)) == first):
                    keys = [k for k in keys if k != first]   # take turns
            key = max(keys, key=lambda k: PRIORITY.get(k, 0))
            urgent = PRIORITY.get(key, 0) >= 9
            if urgent or (i - last[side]) * dt >= VOICE_GAP:
                out.append((i, side, key))
                last[side] = i
                for first, second in ALTERNATE.items():
                    if key in (first, second):
                        said_pair[(side, first)] = key
    return out


def is_fleet(replay: dict) -> bool:
    return set((replay.get("agents") or {"ship_0": 1, "ship_1": 1})) != {"ship_0", "ship_1"}


def fleet_team(replay: dict) -> int:
    agents = replay.get("agents") or {}
    teams = sorted({int(v.get("team", 0)) for v in agents.values()})
    wv = replay.get("waves") or {}
    if wv:
        return next((t for t in teams if t != wv.get("team")), teams[0] if teams else 0)
    return teams[0] if teams else 0


def _voice_len(voices, vdir, key) -> float:
    a = voices.get((vdir, "callsign"))
    b = voices.get((vdir, key))
    return ((len(a) if a is not None else 0) + (len(b) if b is not None else SR)) / SR


def fleet_voice_schedule(replay: dict, speed: float = 1.0, voices=None
                         ) -> List[Tuple[int, str, str]]:
    """[(tick, agent, line)] for a fleet replay: only the defending fleet's
    ships talk (call sign + line), at most ONE line at a time (real-time
    length of the clip at playback ``speed``), the most important candidate
    first; urgent lines (priority >= 7) wait up to ~3 game s for a free slot,
    routine ones are dropped."""
    voices = voices if voices is not None else load_voices()
    dt = float(replay["config"].get("dt") or 0.1)
    agents = replay.get("agents") or {}
    team = fleet_team(replay)
    fleet = {a for a, v in agents.items()
             if int(v.get("team", 0)) == team and v.get("class") in FLEET_VOICE}
    if not fleet:
        return []
    max_hp = {a: float(agents[a]["stats"].get("max_hp", 1.0)) or 1.0 for a in agents}
    cfg = replay["config"]
    visual = float(cfg.get("visual_range", 200.0))
    eye = float(cfg.get("torpedo_detect", 100.0))

    def sight(a, ship):
        st = agents[a]["stats"]
        if st.get("satellite"):
            return math.inf
        r = float(st.get("radar_range", 0.0) or 0.0)
        tel = float(st.get("telescope", 0.0) or 0.0)
        return max(r, visual, tel)

    cands: Dict[int, List[Tuple[int, str, str]]] = {}

    def add(i, a, key):
        if a in fleet:
            cands.setdefault(i, []).append((FLEET_PRIORITY.get(key, 0), a, key))

    warned, raid, low, scratched, spotted = set(), {}, set(), set(), False
    for i, tk in enumerate(replay["ticks"]):
        ships = {s["agent"]: s for s in tk["ships"]}
        live = [a for a in fleet if a in ships and not ships[a]["dead"]]
        foes = [s for a, s in ships.items()
                if not s["dead"] and int(agents.get(a, {}).get("team", 0)) != team]
        if not spotted and live and foes:
            for a in live:
                me = ships[a]
                if any(math.hypot(f["x"] - me["x"], f["y"] - me["y"]) <= sight(a, me)
                       for f in foes):
                    add(i, a, "spotted")
                    spotted = True
                    break
        for tp in tk.get("torpedoes", []):
            for a in live:
                me = ships[a]
                if tp["owner"] in fleet or (tp["id"], a) in warned:
                    continue
                det = max(eye, float(agents[a]["stats"].get("sonar_range", 0.0) or 0.0))
                if math.hypot(tp["x"] - me["x"], tp["y"] - me["y"]) <= det:
                    warned.add((tp["id"], a))
                    add(i, a, "torpedo_warn")
        for a in live:
            me = ships[a]
            now = any(m.get("kind") == "missile" and m["owner"] not in fleet
                      and math.hypot(m["x"] - me["x"], m["y"] - me["y"]) <= sight(a, me)
                      for m in tk.get("missiles", []))
            if now and not raid.get(a):
                add(i, a, "vampire")
            raid[a] = now
            frac = me["hp"] / max_hp[a]
            if frac < 0.25 and a not in low:
                low.add(a)
                add(i, a, "critical")
            if frac < 0.40 and a not in scratched:
                scratched.add(a)
                add(i, a, "just_scratch")
        for e in tk.get("events", []):
            t = e["type"]
            ag = e.get("agent")
            if t == "fire" and "battery" not in e:
                add(i, ag, "fire")
            elif t == "hit":
                on = e.get("on")
                if on in fleet and e.get("damage", 0.0) >= 0.025 * max_hp.get(on, 1.0):
                    s_ = ships.get(on)
                    big = s_ is not None and s_["hp"] / max_hp[on] > 0.5
                    add(i, on, "taunt_hit" if big and (i // 7) % 2 else "hit_taken")
            elif t == "ignite":
                add(i, ag, "on_fire")
            elif t == "part_damage":
                add(i, ag, e["part"] if e["part"] in FLEET_PRIORITY else "engine")
            elif t == "detonation" and e.get("by") in fleet:
                add(i, e["by"], "magazine")
            elif t == "torpedo_launch":
                add(i, ag, "torpedo_away")
            elif t == "missile_launch":
                add(i, ag, "missile_away")
            elif t == "intercept_kill":
                add(i, ag, "splash_one" if (i // 11) % 2 else "nice_try")
            elif t == "ciws_kill":
                add(i, ag, "nice_try")
            elif t == "sink":
                if ag in fleet:
                    add(i, ag, "abandon")
                elif e.get("by") in fleet:
                    by = e["by"]
                    s_ = ships.get(by)
                    gg = s_ is not None and s_["hp"] / max_hp[by] > 0.8
                    add(i, by, "gg_easy" if gg and (i // 13) % 3 == 0 else "enemy_sunk")
            elif t in ("nuke_warning",):
                for a in live:          # the first fleet ship calls it
                    add(i, a, "nuke_warn")
                    break
            elif t == "wave":
                lead = sorted(live, key=lambda a: list(FLEET_VOICE).index(
                    agents[a]["class"]))
                if lead:
                    add(i, lead[0], "wave_cleared")
    res = replay.get("result") or {}
    if res.get("winner") == f"team_{team}" and replay["ticks"]:
        i = len(replay["ticks"]) - 1
        ships = {s["agent"]: s for s in replay["ticks"][-1]["ships"]}
        live = sorted((a for a in fleet if a in ships and not ships[a]["dead"]),
                      key=lambda a: list(FLEET_VOICE).index(agents[a]["class"]))
        if live:
            add(i, live[0], "wave_cleared")
    out = []
    free_at = -1e9                      # real (video) time the speaker is free
    pending = []                        # urgent lines waiting: (prio, tick_expire, agent, key)
    said = {}                           # (agent, key) -> game time last said
    for i in range(len(replay["ticks"])):
        now = i * dt / speed
        tg = i * dt
        cs = [c for c in cands.get(i, [])
              if tg - said.get((c[1], c[2]), -1e9) >= FLEET_REPEAT.get(c[2], 0.0)]
        pending = [p for p in pending if i <= p[1]]
        for c in cs:
            if c[0] >= 7:
                pending.append((c[0], i + int(8.0 / dt), c[1], c[2]))
        if now < free_at:
            continue
        pick = None
        if pending:
            pending.sort(key=lambda p: (-p[0], p[1]))
            _, _, a_, k_ = pending.pop(0)
            pick = (a_, k_)
        elif cs:
            best = max(cs)
            if best[0] > 2 or now >= free_at + FLEET_ROUTINE_GAP:
                pick = (best[1], best[2])
        if pick is None:
            continue
        a, key = pick
        out.append((i, a, key))
        said[(a, key)] = tg
        free_at = now + _voice_len(voices, FLEET_VOICE[agents[a]["class"]], key) + FLEET_LINE_GAP
    return out


def voice_lines(replay: dict, speed: float = 1.0, voices=None):
    """[(tick, agent, voice dir, key, label)] for 1v1 and fleet replays;
    ``label`` is the subtitle (fleet: with the call sign)."""
    if not is_fleet(replay):
        side_agent = {"blue": "ship_0", "red": "ship_1"}
        return [(i, side_agent[side], side, key, LINE_TEXT.get(key, key))
                for i, side, key in voice_schedule(replay)]
    agents = replay.get("agents") or {}
    out = []
    for i, a, key in fleet_voice_schedule(replay, speed, voices):
        cl = agents[a]["class"]
        out.append((i, a, FLEET_VOICE[cl], key, f"{CALLSIGN[cl]}: {LINE_TEXT.get(key, key)}"))
    return out


def voice_track(replay: dict, speed: float, voices=None, extra_s: float = 0.0) -> np.ndarray:
    voices = voices or load_voices()
    dt = float(replay["config"].get("dt") or 0.1)
    dur = len(replay["ticks"]) * dt / speed + extra_s + 4.0
    out = np.zeros(int(dur * SR) + 1, dtype=np.float32)
    fleet = is_fleet(replay)
    for i, agent, vdir, key, _ in voice_lines(replay, speed, voices):
        parts = []
        if fleet and (vdir, "callsign") in voices:
            parts.append(voices[(vdir, "callsign")])
            parts.append(np.zeros(int(0.08 * SR), dtype=np.float32))
        snd = voices.get((vdir, key))
        if snd is None:
            continue
        parts.append(snd)
        clip = np.concatenate(parts)
        a = int(i * dt / speed * SR)
        b = min(len(out), a + len(clip))
        out[a:b] += 1.3 * clip[:b - a]
    return out
