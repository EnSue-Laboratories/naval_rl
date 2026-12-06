#!/usr/bin/env python3
"""pygame replay viewer for naval match JSON replays.

    python viewer/replay_viewer.py                      # newest replay in ./replays
    python viewer/replay_viewer.py replays/naval_7.json

Keys: SPACE play/pause, LEFT/RIGHT step 1 tick (Shift = 10), R restart,
      O radar circles, A aim markers, L crew-line subtitles, 1..5 speed 0.25/0.5/1/2/4x, Q/ESC quit.
Headless smoke test:
    SDL_VIDEODRIVER=dummy python viewer/replay_viewer.py replays/naval_7.json --auto-quit 60
Sound effects are synthesized (viewer/sfx.py); --mute turns them off.
Export a video (pip install imageio-ffmpeg):
    python viewer/replay_viewer.py replays/naval_7.json --mp4 match.mp4 --speed 3
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import random
import sys
from pathlib import Path

import numpy as np
import pygame

try:   # procedural sound effects (numpy); optional
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import sfx
except Exception:   # pragma: no cover - numpy missing etc.
    sfx = None

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
WIN_W, WIN_H = 800, 800

SEA = (11, 30, 45)
GRID = (18, 44, 66)
ISLAND = (96, 90, 66)
SHELL_COLOR = (250, 210, 90)
RADAR_COLOR = (40, 90, 120)
OUTLINE = (230, 235, 240)
SUNKEN = (70, 70, 70)
AGENT_COLORS = {"ship_0": (90, 160, 255), "ship_1": (255, 96, 96)}
FLASH_TICKS = 6      # muzzle flash + smoke
SPLASH_TICKS = 14    # water splash rings / spray
EXPLO_TICKS = 18     # hit / sink explosion
SINK_TICKS = 40      # ship going down
SHAKE_TICKS = 6      # screen shake after a hit
WAKE_TICKS = 60      # wake trail length
LINE_SECONDS = 2.5   # crew line subtitle stays this many game seconds
DMG_TICKS = 16       # floating damage numbers
PART_LABEL = {"engine": "ENGINE", "rudder": "RUDDER", "turret": "TURRET",
              "radar": "RADAR", "flooding": "FLOOD"}
M_PER_PX = 1.3       # world scale (see naval/config.py) for the knots readout
KN_PER_MS = 1.94384
POST_TICKS = 50      # keep animating this long after the last tick (sinking)


class Viewer:
    def __init__(self, replay: dict):
        self.replay = replay
        self.ticks = replay["ticks"]
        self.cfg = replay["config"]
        self.result = replay.get("result") or {}
        self.n = len(self.ticks)
        self.i = 0
        self.playing = True
        self.speed = 1.0
        self.show_radar = True
        self.show_aim = True
        self._world_surf = None
        self._fx_surf = None
        self._acc = 0.0
        self.post = 0   # ticks played past the last replay tick (end effects)
        self.show_lines = True
        self.lines = {}   # tick -> [(side, key)] crew voice lines (subtitles)
        if sfx is not None:
            try:
                for i, side, key in sfx.voice_schedule(replay):
                    self.lines.setdefault(i, []).append((side, key))
            except Exception:
                self.lines = {}
        self._font = None

    # -- playback ---------------------------------------------------------
    def advance(self, dt_real: float) -> None:
        if not self.playing:
            return
        dt_cfg = float(self.cfg.get("dt") or 0.1)
        self._acc += dt_real * self.speed / dt_cfg
        steps = int(self._acc)
        if steps > 0:
            self._acc -= steps
            over = self.i + steps - (self.n - 1)
            self.i = min(self.n - 1, self.i + steps)
            if over > 0:
                self.post = min(POST_TICKS, self.post + over)
                if self.post >= POST_TICKS:
                    self.playing = False

    # -- drawing ----------------------------------------------------------
    def draw(self, surf: pygame.Surface, scale: float) -> None:
        cfg = self.cfg
        tick = self.ticks[self.i]
        dt_cfg = float(cfg.get("dt") or 0.1)
        vi = self.i + (self.post if self.i == self.n - 1 else 0)   # effect clock
        self._vi = vi
        t_now = vi * dt_cfg

        def P(wx: float, wy: float):
            return (wx * scale, WIN_H - wy * scale)  # world y-up -> screen y-down

        # screen shake from recent hits / sinks
        shake = 0.0
        for j in range(max(0, self.i - SHAKE_TICKS), self.i + 1):
            for ev in self.ticks[j]["events"]:
                if ev["type"] in ("hit", "sink", "detonation"):
                    k = {"hit": 0.45, "sink": 1.0, "detonation": 1.8}[ev["type"]]
                    shake = max(shake, k * (1 - (vi - j) / SHAKE_TICKS))
        world = self._world_surf
        if world is None or world.get_size() != surf.get_size():
            world = self._world_surf = pygame.Surface(surf.get_size())
        self._draw_sea(world, scale, t_now)
        fx = self._fx_surf
        if fx is None or fx.get_size() != surf.get_size():
            fx = self._fx_surf = pygame.Surface(surf.get_size(), pygame.SRCALPHA)
        fx.fill((0, 0, 0, 0))

        for ix, iy, ir in cfg.get("islands", []):
            c = P(float(ix), float(iy))
            pygame.draw.circle(world, (180, 170, 120), c, ir * scale + 3)
            pygame.draw.circle(world, ISLAND, c, ir * scale)

        self._draw_wakes(fx, P, scale)
        self._draw_oil(fx, P, scale)
        self._draw_events_under(fx, P, scale)
        world.blit(fx, (0, 0))
        fx.fill((0, 0, 0, 0))

        # shells: glowing tracers
        for sh in tick["shells"]:
            x, y = P(sh["x"], sh["y"])
            tx, ty = P(sh["x"] - sh["vx"] * 0.06, sh["y"] - sh["vy"] * 0.06)
            pygame.draw.line(fx, (255, 170, 60, 110), (tx, ty), (x, y), 4)
            pygame.draw.line(fx, (255, 240, 180, 230), (tx, ty), (x, y), 2)
            pygame.draw.circle(fx, (255, 250, 220, 255), (int(x), int(y)), 2)
            if self.show_aim and "tx" in sh:  # aimed impact point
                ix, iy = P(sh["tx"], sh["ty"])
                c = AGENT_COLORS.get(sh["owner"], SHELL_COLOR) + (150,)
                pygame.draw.line(fx, c, (ix - 4, iy - 4), (ix + 4, iy + 4), 1)
                pygame.draw.line(fx, c, (ix - 4, iy + 4), (ix + 4, iy - 4), 1)

        agents = self.replay.get("agents", {})
        for s in tick["ships"]:
            self._draw_ship(world, fx, s, agents, P, scale, t_now)
        self._draw_events_over(fx, P, scale)
        world.blit(fx, (0, 0))
        self._draw_damage_numbers(world, P)
        if self.show_lines:
            self._draw_lines(world, P)

        ox = oy = 0
        if shake > 0:
            r = _rng(vi, 99)
            ox, oy = (int(round((r.random() - 0.5) * 10 * shake)),
                      int(round((r.random() - 0.5) * 10 * shake)))
        surf.fill(SEA)
        surf.blit(world, (ox, oy))
        self._draw_hud(surf, tick)

    # -- sea ------------------------------------------------------------------
    def _draw_sea(self, surf, scale, t):
        surf.fill(SEA)
        size = float(self.cfg["map_size"])
        for x in range(0, int(size) + 1, 100):
            sx, sy = x * scale, WIN_H - x * scale
            pygame.draw.line(surf, GRID, (sx, 0), (sx, WIN_H))
            pygame.draw.line(surf, GRID, (0, sy), (WIN_W, sy))
        # drifting wave glints (deterministic, keyed on time)
        r = _rng(0, 7)
        for _ in range(140):
            bx, by, ph = r.random() * WIN_W, r.random() * WIN_H, r.random() * 6.283
            a = 0.5 + 0.5 * math.sin(t * 1.3 + ph)
            x = (bx + t * 6.0) % WIN_W
            c = (int(SEA[0] + 25 * a), int(SEA[1] + 40 * a), int(SEA[2] + 50 * a))
            pygame.draw.line(surf, c, (x, by), (x + 6 + 4 * a, by), 1)

    # -- wakes / oil ----------------------------------------------------------
    def _draw_wakes(self, fx, P, scale):
        n = WAKE_TICKS
        lo = max(0, self.i - n)
        for idx in range(2):
            prev = None
            for j in range(lo, self.i + 1, 2):
                s = self.ticks[j]["ships"][idx]
                if s["dead"]:
                    prev = None
                    continue
                spd = math.hypot(s["vx"], s["vy"])
                if spd < 1.0:
                    prev = None
                    continue
                age = (self.i - j) / n
                h = s["heading"]
                bx, by = s["x"] - 16 * math.cos(h), s["y"] - 16 * math.sin(h)
                spread = 4 + 22 * age
                nx, ny = -math.sin(h), math.cos(h)
                l = P(bx + nx * spread, by + ny * spread)
                r = P(bx - nx * spread, by - ny * spread)
                a = int(120 * (1 - age) * min(1.0, spd / 10.0))
                if prev is not None and a > 0:
                    pygame.draw.line(fx, (210, 230, 245, a), prev[0], l, 2)
                    pygame.draw.line(fx, (210, 230, 245, a), prev[1], r, 2)
                prev = (l, r)

    def _draw_oil(self, fx, P, scale):
        for j in range(0, self.i + 1):
            for ev in self.ticks[j]["events"]:
                if ev["type"] != "sink":
                    continue
                age = (self._vi - j)
                rad = min(70.0, 12 + age * 0.8) * scale
                x, y = P(ev["x"], ev["y"])
                pygame.draw.circle(fx, (20, 18, 14, 140), (int(x), int(y)), int(rad))
                pygame.draw.circle(fx, (80, 60, 110, 60), (int(x), int(y)), int(rad), 2)

    # -- events ---------------------------------------------------------------
    def _recent(self, life):
        for j in range(max(0, self._vi - life + 1), self.i + 1):
            for k, ev in enumerate(self.ticks[j]["events"]):
                yield j, k, ev, self._vi - j

    def _draw_events_under(self, fx, P, scale):
        for j, k, ev, age in self._recent(SPLASH_TICKS):
            if ev["type"] not in ("miss", "splash") or "x" not in ev:
                continue
            f = age / SPLASH_TICKS
            x, y = P(ev["x"], ev["y"])
            for ring in range(2):
                rr = 8 + 34 * f - ring * 10
                if rr > 1:
                    pygame.draw.circle(fx, (220, 235, 250, int(180 * (1 - f))),
                                       (int(x), int(y)), int(rr), 2)
            r = _rng(j, k)
            for _ in range(10):   # spray droplets arcing out and falling back
                ang, sp = r.random() * 6.283, 10 + r.random() * 22
                d = sp * f * 2.2
                lift = 22 * math.sin(min(1.0, f * 1.6) * math.pi)
                px = x + math.cos(ang) * d
                py = y + math.sin(ang) * d * 0.6 - lift * (0.5 + r.random())
                pygame.draw.circle(fx, (235, 245, 255, int(220 * (1 - f))),
                                   (int(px), int(py)), 2)

    def _draw_events_over(self, fx, P, scale):
        for j, k, ev, age in self._recent(EXPLO_TICKS):
            if "x" not in ev:
                continue
            x, y = P(ev["x"], ev["y"])
            typ = ev["type"]
            r = _rng(j, k)
            if typ == "fire" and age < FLASH_TICKS:
                f = age / FLASH_TICKS
                ship = self.ticks[j]["ships"][0 if ev["agent"] == "ship_0" else 1]
                tb = ship.get("turret", ship["heading"])
                mx, my = P(ev["x"] + 12 * math.cos(tb), ev["y"] + 12 * math.sin(tb))
                if age == 0:
                    pygame.draw.circle(fx, (255, 255, 210, 255), (int(mx), int(my)), 9)
                pygame.draw.circle(fx, (255, 190, 80, int(200 * (1 - f))),
                                   (int(mx), int(my)), int(5 + 9 * (1 - f)))
                for n in range(4):   # smoke puffs drifting forward
                    d = 6 + n * 5 + f * 10
                    sx_ = mx + math.cos(-tb) * d * 0.4 + (r.random() - 0.5) * 6
                    sy_ = my + math.sin(-tb) * d * 0.4 + (r.random() - 0.5) * 6
                    pygame.draw.circle(fx, (170, 170, 170, int(110 * (1 - f))),
                                       (int(sx_), int(sy_)), int(3 + 6 * f))
            elif typ in ("hit", "sink", "detonation"):
                big = typ != "hit"
                boom = 1.8 if typ == "detonation" else 1.0   # magazine goes up
                life = int((EXPLO_TICKS if big else EXPLO_TICKS * 2 // 3) * boom)
                if age >= life:
                    continue
                f = age / life
                core = (44 if big else 20) * boom * (0.6 + f)
                pygame.draw.circle(fx, (255, 120, 30, int(200 * (1 - f))),
                                   (int(x), int(y)), int(core))
                pygame.draw.circle(fx, (255, 230, 150, int(255 * max(0, 1 - 2 * f))),
                                   (int(x), int(y)), int(core * 0.55))
                pygame.draw.circle(fx, (255, 200, 120, int(160 * (1 - f))),
                                   (int(x), int(y)), int(core * 1.6 + 10 * f), 2)
                if typ == "detonation" and age < 3:   # white flash
                    pygame.draw.circle(fx, (255, 255, 255, 200 - 60 * age),
                                       (int(x), int(y)), int(90 - 15 * age))
                for _ in range(int((26 if big else 12) * boom)):   # debris
                    ang, sp = r.random() * 6.283, 25 + r.random() * (90 if big else 45) * boom
                    d = sp * f
                    px, py = x + math.cos(ang) * d, y + math.sin(ang) * d
                    col = (255, 200, 90) if r.random() < 0.5 else (60, 50, 45)
                    pygame.draw.circle(fx, col + (int(255 * (1 - f)),),
                                       (int(px), int(py)), 2 if r.random() < 0.7 else 3)

    # -- ships ----------------------------------------------------------------
    def _sink_age(self, agent):
        for j in range(self.i, -1, -1):
            for ev in self.ticks[j]["events"]:
                if ev["type"] == "sink" and ev["agent"] == agent:
                    return self._vi - j
        return None

    def _draw_ship(self, world, fx, s, agents, P, scale, t_now):
        cfg = self.cfg
        color = AGENT_COLORS.get(s["agent"], (200, 200, 200))
        x, y = P(s["x"], s["y"])
        h = s["heading"]
        ch, shh = math.cos(h), math.sin(h)
        stats = agents.get(s["agent"], {}).get("stats", {})
        maxhp = float(stats.get("max_hp", 1.0)) or 1.0
        frac = max(0.0, s["hp"] / maxhp)
        sunk = 0.0
        if s["dead"]:
            age = self._sink_age(s["agent"]) or SINK_TICKS
            sunk = min(1.0, age / SINK_TICKS)
            if sunk >= 1.0:
                return
        if self.show_radar and not s["dead"]:
            rr = float(cfg.get("radar_range", 450.0)) * scale
            sweep = (t_now * 2.0) % 6.283
            pygame.draw.circle(fx, RADAR_COLOR + (90,), (int(x), int(y)), int(rr), 1)
            ex, ey = x + math.cos(sweep) * rr, y - math.sin(sweep) * rr
            pygame.draw.line(fx, RADAR_COLOR + (70,), (x, y), (ex, ey), 1)
        k = (1.0 - 0.5 * sunk)   # shrink as it goes down
        L = float(cfg.get("hull_half_len", 24.0))
        B = float(cfg.get("hull_beam", 9.0)) + 2.0
        local = [(L + 10, 0), (L - 4, B), (-L + 2, B), (-L - 6, B * 0.6),
                 (-L - 6, -B * 0.6), (-L + 2, -B), (L - 4, -B)]
        pts = [P(s["x"] + k * (lx * ch - ly * shh), s["y"] + k * (lx * shh + ly * ch))
               for lx, ly in local]
        if s["dead"]:
            a = int(255 * (1 - sunk))
            pygame.draw.polygon(fx, SUNKEN + (a,), pts)
            r = _rng(self._vi, 5)
            for _ in range(8):   # bubbles
                bx = x + (r.random() - 0.5) * 30
                by = y + (r.random() - 0.5) * 30
                pygame.draw.circle(fx, (220, 235, 250, int(160 * (1 - sunk))),
                                   (int(bx), int(by)), 2, 1)
            return
        pygame.draw.polygon(world, color, pts)
        pygame.draw.polygon(world, OUTLINE, pts, 1)
        tb = s.get("turret", h)
        # superstructure + fore / aft turrets (both follow the same bearing)
        bridge = [P(s["x"] + lx * ch - ly * shh, s["y"] + lx * shh + ly * ch)
                  for lx, ly in ((5, 5), (-5, 5), (-5, -5), (5, -5))]
        pygame.draw.polygon(world, tuple(int(c * 0.7) for c in color), bridge)
        off = float(cfg.get("turret_offset", 15.0))
        for o in (off, -off):
            cx_, cy_ = s["x"] + o * ch, s["y"] + o * shh
            c0 = P(cx_, cy_)
            c1 = P(cx_ + 12 * math.cos(tb), cy_ + 12 * math.sin(tb))
            pygame.draw.line(world, OUTLINE, c0, c1, 3)
            pygame.draw.circle(world, OUTLINE, (int(c0[0]), int(c0[1])), 4)
        # damage smoke: light below 60% HP, heavy black plume when nearly
        # sunk (below 25%) or burning; flames while burning or below 30%
        burning = bool(s.get("burning")) or frac < 0.3
        heavy = frac < 0.25
        if frac < 0.6 or burning:
            r = _rng(0, sum(map(ord, s["agent"])))
            n = 16 if heavy else (8 if burning else 5)
            rise = 95 if heavy else 50
            for m in range(n):
                ph = (t_now * (0.7 if heavy else 0.9) + m / n) % 1.0
                drift = 10 + rise * ph
                sx_ = x + (r.random() - 0.5) * (14 if heavy else 8) - drift * 0.6
                sy_ = y - drift
                g = 55 if heavy else (60 if burning else 120)
                a_ = 235 if heavy else 150
                size = (8 + 22 * ph) if heavy else (4 + 8 * ph)
                pygame.draw.circle(fx, (g, g, g, int(a_ * (1 - ph))),
                                   (int(sx_), int(sy_)), int(size))
                if heavy:   # lighter rim so the black plume reads on the dark sea
                    pygame.draw.circle(fx, (140, 140, 145, int(170 * (1 - ph))),
                                       (int(sx_), int(sy_)), int(size), 2)
            if burning:
                fl = 0.5 + 0.5 * math.sin(t_now * 25 + sum(map(ord, s["agent"])) % 7)
                pygame.draw.circle(fx, (255, 140, 40, int(160 + 80 * fl)),
                                   (int(x - 4), int(y + 2)), int(4 + 3 * fl))
                pygame.draw.circle(fx, (255, 230, 120, 220), (int(x - 4), int(y + 2)), 2)
        # HP bar + numbers, speed readout
        self._fonts()
        bw, bx, by = 44, int(x - 22), int(y - 40)
        pygame.draw.rect(world, (40, 40, 40), (bx, by, bw, 5))
        hc = color if frac > 0.3 else (255, 80, 60)
        pygame.draw.rect(world, hc, (bx, by, int(bw * frac), 5))
        pygame.draw.rect(world, OUTLINE, (bx, by, bw, 5), 1)
        # gun reload bar under the HP bar (full + bright = ready to fire)
        rt = float(stats.get("reload_s", 0.0) or 0.0)
        left = s.get("reload_left")
        if rt > 0 and left is not None:
            rf = 1.0 - min(1.0, left / rt)
            rc = (250, 220, 90) if rf >= 1.0 else (120, 120, 140)
            pygame.draw.rect(world, (40, 40, 40), (bx, by + 7, bw, 3))
            pygame.draw.rect(world, rc, (bx, by + 7, int(bw * rf), 3))
        _text(world, self._small, f"{math.ceil(s['hp'])}/{int(maxhp)}",
              (x, by - 8), (235, 240, 245))
        name = agents.get(s["agent"], {}).get("name")
        if name:
            _text(world, self._font, name, (x, by - 22), color)
        kn = math.hypot(s["vx"], s["vy"]) * M_PER_PX * KN_PER_MS
        _text(world, self._small, f"{kn:4.1f} kn", (x, y + 30), (190, 210, 225))
        # damaged parts under the speed readout
        for n, (part, left) in enumerate(sorted((s.get("parts") or {}).items())):
            col = (120, 180, 255) if part == "flooding" else (255, 150, 90)
            _text(world, self._small, f"{PART_LABEL.get(part, part)} {left:.0f}s",
                  (x, y + 43 + 12 * n), col)
        if (s.get("parts") or {}).get("flooding"):
            r = _rng(self._vi, 77)
            for _ in range(5):   # water pouring in
                bx, by_ = x + (r.random() - 0.5) * 26, y + (r.random() - 0.5) * 14
                pygame.draw.circle(fx, (120, 180, 255, 170), (int(bx), int(by_)), 2)

    def _draw_damage_numbers(self, surf, P):
        """Floating '-30' over the target on every hit, '-2' per second of
        fire, a big number for a magazine detonation."""
        self._fonts()
        for j in range(max(0, self._vi - DMG_TICKS * 2 + 1), self.i + 1):
            age = self._vi - j
            per_target = {}   # salvo hits landing on the same tick add up
            for ev in self.ticks[j]["events"]:
                if ev["type"] in ("hit", "detonation"):
                    on = ev.get("on") or ev.get("agent")
                    d = per_target.setdefault(on, {"dmg": 0.0, "det": False, "ev": ev})
                    d["dmg"] += float(ev.get("damage", 0.0))
                    d["det"] = d["det"] or ev["type"] == "detonation"
            for on, d in per_target.items():
                life = DMG_TICKS * (2 if d["det"] else 1)
                if age >= life:
                    continue
                f = age / life
                ship = next((s for s in self.ticks[min(j, self.n - 1)]["ships"]
                             if s["agent"] == on), None)
                ev = d["ev"]
                wx, wy = (ship["x"], ship["y"]) if ship else (ev["x"], ev["y"])
                x, y = P(wx, wy)
                if d["det"]:
                    txt, col = f"MAGAZINE! -{int(round(d['dmg']))}", (255, 240, 120)
                else:
                    txt, col = f"-{int(round(d['dmg']))}", (255, 120, 80)
                _text(surf, self._mid, txt, (x, y - 56 - 30 * f), col, int(255 * (1 - f * f)))
        stack = {}   # ship -> list of (age, part): one line each, newest on top
        for j in range(max(0, self._vi - DMG_TICKS * 2 + 1), self.i + 1):
            for ev in self.ticks[j]["events"]:
                if ev["type"] == "part_damage":
                    stack.setdefault(ev["agent"], []).append((self._vi - j, ev["part"]))
        ships_now = {s["agent"]: s for s in self.ticks[self.i]["ships"]}
        for agent, items in stack.items():
            ship = ships_now.get(agent)
            if ship is None:
                continue
            x, y = P(ship["x"], ship["y"])
            for n, (age, part) in enumerate(sorted(items)):
                f = age / (DMG_TICKS * 2)
                _text(surf, self._font, f"{PART_LABEL.get(part, part)} HIT!",
                      (x, y - 80 - 15 * n), (255, 200, 90), int(255 * (1 - f * f)))
        # fire ticks: one '-2' per second while burning
        dt_cfg = float(self.cfg.get("dt") or 0.1)
        per = max(1, int(round(1.0 / dt_cfg)))
        dps = float(self.cfg.get("fire_dps", 2.0))
        for j in range(max(0, self.i - DMG_TICKS + 1), self.i + 1):
            if j % per:
                continue
            age = self._vi - j
            f = age / DMG_TICKS
            rate = float(self.cfg.get("dc_repair_rate", 1.0))
            for s in self.ticks[j]["ships"]:
                if s.get("burning") and not s["dead"]:
                    x, y = P(s["x"], s["y"])
                    _text(surf, self._font, f"-{dps:g}", (x + 30, y - 28 - 20 * f),
                          (255, 170, 60), int(230 * (1 - f)))
                if s.get("repairing") and not s["dead"]:
                    x, y = P(s["x"], s["y"])
                    _text(surf, self._font, f"+{rate:g}", (x - 30, y - 28 - 20 * f),
                          (110, 230, 130), int(230 * (1 - f)))

    def _draw_lines(self, surf, P):
        """Crew callouts as speech bubbles next to the speaking ship."""
        dt_cfg = float(self.cfg.get("dt") or 0.1)
        life = int(LINE_SECONDS / dt_cfg)
        ships = {s["agent"]: s for s in self.ticks[self.i]["ships"]}
        side_agent = {"blue": "ship_0", "red": "ship_1"}
        latest = {}
        for j in range(max(0, self._vi - life + 1), self.i + 1):
            for side, key in self.lines.get(j, []):
                latest[side] = (j, key)
        for side, (j, key) in latest.items():
            s = ships.get(side_agent[side])
            if s is None:
                continue
            age = (self._vi - j) / life
            x, y = P(s["x"], s["y"])
            txt = sfx.LINE_TEXT.get(key, key)
            img = self._font.render(txt, True, (15, 20, 28))
            w_, h_ = img.get_width() + 12, img.get_height() + 8
            bx = int(x + 26) if side == "blue" else int(x - 26 - w_)
            by = int(y - 70)
            col = AGENT_COLORS[side_agent[side]]
            a = int(255 * (1 - max(0.0, age - 0.7) / 0.3))
            # draw the bubble opaque, then fade the whole thing (fading the
            # text surface separately left an empty grey box)
            bub = pygame.Surface((w_, h_))
            bub.fill((0, 0, 0))
            bub.set_colorkey((0, 0, 0))
            pygame.draw.rect(bub, (240, 244, 248), (0, 0, w_, h_), border_radius=6)
            pygame.draw.rect(bub, col, (0, 0, w_, h_), 2, border_radius=6)
            bub.blit(img, (6, 4))
            bub.set_alpha(a)
            surf.blit(bub, (bx, by))
            tail_x = bx if side == "blue" else bx + w_
            pygame.draw.line(surf, col, (tail_x, by + h_ - 4), (int(x), int(y - 14)), 2)

    def _fonts(self):
        if self._font is None:
            self._font = pygame.font.SysFont("Menlo", 14)
            self._big = pygame.font.SysFont("Menlo", 40, bold=True)
            self._mid = pygame.font.SysFont("Menlo", 18, bold=True)
            self._small = pygame.font.SysFont("Menlo", 11)

    # -- HUD ------------------------------------------------------------------
    def _draw_hud(self, surf, tick):
        self._fonts()
        hud = pygame.Surface((WIN_W, 22), flags=pygame.SRCALPHA)
        hud.fill((0, 0, 0, 140))
        surf.blit(hud, (0, 0))
        state = "PAUSED" if not self.playing else "playing"
        text = (f"tick {self.i}/{self.n - 1}  t={tick['t']:.1f}s  "
                f"speed {self.speed:g}x  {state}")
        surf.blit(self._font.render(text, True, (220, 230, 240)), (8, 4))
        # status panel: HP, speed, fire for both ships
        agents = self.replay.get("agents", {})
        rows = []
        for s in tick["ships"]:
            maxhp = float(agents.get(s["agent"], {}).get("stats", {}).get("max_hp", 1.0)) or 1.0
            kn = math.hypot(s["vx"], s["vy"]) * M_PER_PX * KN_PER_MS
            state = "SUNK" if s["dead"] else ("ON FIRE" if s.get("burning")
                                              else "REPAIR" if s.get("repairing") else "")
            if maxhp > float(self.cfg.get("dc_min_hp", 1e9)):
                state = ("DC " + state).strip()
            label = agents.get(s["agent"], {}).get("name") or s["agent"]
            broken = " ".join(PART_LABEL.get(p, p)[:3] for p in sorted(s.get("parts") or {}))
            if broken:
                state = (state + " " + broken).strip()
            left = s.get("reload_left")
            gun = ("" if s["dead"] or left is None
                   else "GUN READY" if left <= 0 else f"GUN {left:3.1f}s")
            rows.append((AGENT_COLORS.get(s["agent"], (220, 220, 220)),
                         f"{label:<7} HP {math.ceil(s['hp']):>3}/{int(maxhp):<3}  "
                         f"{kn:4.1f} kn  {gun:<9} {state}"))
        ph = 8 + 18 * len(rows)
        panel = pygame.Surface((430, ph), flags=pygame.SRCALPHA)
        panel.fill((0, 0, 0, 150))
        surf.blit(panel, (8, WIN_H - ph - 8))
        for n, (col, line) in enumerate(rows):
            surf.blit(self._font.render(line, True, col), (14, WIN_H - ph - 4 + 18 * n))
        res = self.result
        if res and self.i == self.n - 1 and self.post >= POST_TICKS // 2:
            winner = res.get("winner")
            wname = (self.replay.get("agents", {}).get(winner, {}).get("name")
                     or winner) if winner else None
            end = f"{wname} WINS" if winner else f"DRAW ({res.get('reason')})"
            col = AGENT_COLORS.get(winner, (250, 220, 120))
            s2 = self._big.render(end, True, col)
            shadow = self._big.render(end, True, (0, 0, 0))
            cx, cy = WIN_W // 2 - s2.get_width() // 2, WIN_H // 2 - s2.get_height() // 2
            surf.blit(shadow, (cx + 2, cy + 2))
            surf.blit(s2, (cx, cy))


def _text(surf, font, txt, center, color, alpha=255):
    """Text with a dark outline, centred on ``center``."""
    img = font.render(txt, True, color)
    sh = font.render(txt, True, (0, 0, 0))
    if alpha < 255:
        img.set_alpha(max(0, alpha))
        sh.set_alpha(max(0, alpha))
    cx, cy = int(center[0] - img.get_width() / 2), int(center[1] - img.get_height() / 2)
    for ox, oy in ((1, 1), (-1, 1), (1, -1), (-1, -1)):
        surf.blit(sh, (cx + ox, cy + oy))
    surf.blit(img, (cx, cy))


def _rng(a: int, b: int) -> random.Random:
    """Deterministic per-effect RNG so stepping back and forth redraws the same."""
    return random.Random(a * 1_000_003 + b)


def render_mp4(replay: dict, out: str, speed: float = 3.0, fps: int = 30,
               mute: bool = False) -> None:
    """Draw every frame headless and pipe it to ffmpeg (from imageio-ffmpeg)."""
    import os
    import subprocess
    try:
        import imageio_ffmpeg
    except ImportError:
        sys.exit("mp4 export needs imageio-ffmpeg: .venv/bin/pip install imageio-ffmpeg")
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    pygame.init()
    screen = pygame.display.set_mode((WIN_W, WIN_H))
    v = Viewer(replay)
    scale = min(WIN_W, WIN_H) / float(replay["config"]["map_size"])
    step = speed / (fps * float(replay["config"].get("dt") or 0.1))
    audio = []
    if sfx is not None and not mute:
        import tempfile
        wav = tempfile.NamedTemporaryFile(suffix=".wav", delete=False).name
        sfx.write_wav(wav, sfx.track(replay, speed))
        audio = ["-i", wav, "-c:a", "aac", "-b:a", "96k"]
    ff = subprocess.Popen(
        [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "rawvideo",
         "-pix_fmt", "rgb24", "-s", f"{WIN_W}x{WIN_H}", "-r", str(fps), "-i", "-",
         *audio, "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23", out],
        stdin=subprocess.PIPE)
    pos, last = 0.0, v.n - 1
    while True:
        v.i = min(last, int(pos))
        v.post = max(0, min(POST_TICKS, int(pos) - last))
        v.draw(screen, scale)
        ff.stdin.write(pygame.image.tostring(screen, "RGB"))
        if v.post >= POST_TICKS:
            break
        pos += step if v.i < last else min(step, 1.0)
    for _ in range(fps * 2):   # hold the result screen
        ff.stdin.write(pygame.image.tostring(screen, "RGB"))
    ff.stdin.close()
    ff.wait()
    pygame.quit()
    print(f"wrote {out}")


def pick_replay(explicit: str | None) -> str:
    if explicit:
        return explicit
    cands = sorted(glob.glob(str(ROOT / "replays" / "*.json")))
    if not cands:
        sys.exit("no replays found in replays/ — run scripts/play_random.py first")
    return cands[-1]


def main() -> None:
    ap = argparse.ArgumentParser(description="pygame viewer for naval JSON replays")
    ap.add_argument("replay", nargs="?",
                    help="replay JSON file (default: newest in replays/)")
    ap.add_argument("--auto-quit", type=int, default=0, metavar="N",
                    help="quit after N frames (headless smoke test)")
    ap.add_argument("--mp4", metavar="OUT",
                    help="render the replay to an mp4 instead of opening a window "
                         "(needs: pip install imageio-ffmpeg)")
    ap.add_argument("--speed", type=float, default=3.0, help="mp4 playback speed")
    ap.add_argument("--mute", action="store_true", help="no sound effects")
    args = ap.parse_args()

    path = pick_replay(args.replay)
    replay = json.loads(Path(path).read_text())
    if args.mp4:
        render_mp4(replay, args.mp4, args.speed, mute=args.mute)
        return
    sounds, voices, schedule = {}, {}, {}
    if sfx is not None and not args.mute:
        for i, side, key in sfx.voice_schedule(replay):
            schedule.setdefault(i, []).append((side, key))
        try:   # mono 16-bit at the synth rate
            pygame.mixer.pre_init(sfx.SR, -16, 1, 512)
            pygame.mixer.init()
            pygame.mixer.set_num_channels(24)
            for nm, arr in sfx.SOUNDS.items():
                pcm = (np.tanh(arr * 0.6) * 32000).astype(np.int16)
                sounds[nm] = pygame.mixer.Sound(buffer=pcm.tobytes())
                sounds[nm].set_volume(0.6)
            for (side, key), arr in sfx.load_voices().items():
                pcm = (np.clip(arr, -1, 1) * 32000).astype(np.int16)
                voices[(side, key)] = pygame.mixer.Sound(buffer=pcm.tobytes())
        except Exception as e:   # no audio device: play silently
            print(f"(sound off: {e})")
            sounds = {}
    pygame.init()
    screen = pygame.display.set_mode((WIN_W, WIN_H))
    pygame.display.set_caption(f"naval replay — {Path(path).name}")
    viewer = Viewer(replay)
    clock = pygame.time.Clock()
    scale = min(WIN_W, WIN_H) / float(replay["config"]["map_size"])
    frames = 0
    while True:
        dt = clock.tick(60) / 1000.0
        for e in pygame.event.get():
            if e.type == pygame.QUIT:
                return
            if e.type != pygame.KEYDOWN:
                continue
            k = e.key
            if k in (pygame.K_q, pygame.K_ESCAPE):
                return
            elif k == pygame.K_SPACE:
                viewer.playing = not viewer.playing
            elif k == pygame.K_r:
                viewer.i, viewer._acc, viewer.post = 0, 0.0, 0
                viewer.playing = True
            elif k == pygame.K_LEFT:
                viewer.i = max(0, viewer.i - (10 if e.mod & pygame.KMOD_SHIFT else 1))
                viewer.post = 0
            elif k == pygame.K_RIGHT:
                viewer.i = min(viewer.n - 1,
                               viewer.i + (10 if e.mod & pygame.KMOD_SHIFT else 1))
            elif k == pygame.K_o:
                viewer.show_radar = not viewer.show_radar
            elif k == pygame.K_a:
                viewer.show_aim = not viewer.show_aim
            elif k == pygame.K_l:
                viewer.show_lines = not viewer.show_lines
            elif k in (pygame.K_1, pygame.K_2, pygame.K_3, pygame.K_4, pygame.K_5):
                viewer.speed = {pygame.K_1: 0.25, pygame.K_2: 0.5, pygame.K_3: 1.0,
                                 pygame.K_4: 2.0, pygame.K_5: 4.0}[k]
        before = viewer.i
        viewer.advance(dt)
        if sounds and viewer.i > before:
            names = set()
            for j in range(before + 1, viewer.i + 1):
                names.update(sfx.tick_sounds(viewer.ticks[j]))
            for nm in names:     # at most one of each per frame
                sounds[nm].play()
            for j in range(before + 1, viewer.i + 1):
                for side, key in schedule.get(j, []):
                    if (side, key) in voices:
                        voices[(side, key)].play()
        viewer.draw(screen, scale)
        pygame.display.flip()
        frames += 1
        if args.auto_quit and frames >= args.auto_quit:
            break
    pygame.quit()


if __name__ == "__main__":
    main()
