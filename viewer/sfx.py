"""Procedural sound effects (numpy only, no audio assets).

Every sound is synthesized from noise + sine, so there is nothing to
license. Used by the viewer (live, via pygame.mixer) and by the mp4 export
(mixed into an audio track at the event times).
"""
from __future__ import annotations

import wave
from typing import Dict, List

import numpy as np

SR = 22050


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
    return {k: v.astype(np.float32) for k, v in s.items()}


SOUNDS = _make()


def tick_sounds(tick: dict) -> List[str]:
    """Sound names for one replay tick's events (salvos collapse to one)."""
    names = []
    types = [e["type"] for e in tick.get("events", [])]
    if "fire" in types:
        names.append("gun")
    if "miss" in types or "splash" in types:
        names.append("splash")
    if "hit" in types:
        names.append("hit")
    if "detonation" in types or "sink" in types:
        names.append("big")
    if "ignite" in types:
        names.append("crackle")
    if "part_damage" in types:
        names.append("clank")
    if "repair_start" in types:
        names.append("repair")
    return names


def track(replay: dict, speed: float, extra_s: float = 0.0) -> np.ndarray:
    """Mono audio for a replay played back at ``speed`` (video time of tick
    i is i*dt/speed), plus ``extra_s`` seconds of tail."""
    dt = float(replay["config"].get("dt") or 0.1)
    ticks = replay["ticks"]
    dur = len(ticks) * dt / speed + extra_s + 3.0
    out = np.zeros(int(dur * SR) + 1, dtype=np.float32)
    for i, tk in enumerate(ticks):
        for name in tick_sounds(tk):
            snd = SOUNDS[name]
            a = int(i * dt / speed * SR)
            b = min(len(out), a + len(snd))
            out[a:b] += snd[:b - a]
    return out


def write_wav(path: str, x: np.ndarray) -> None:
    y = np.tanh(x * 0.6)                      # soft limiter for stacked sounds
    pcm = (y * 32000).astype(np.int16)
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(pcm.tobytes())
