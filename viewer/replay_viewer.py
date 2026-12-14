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
from pelican import deck_emblem, pelican_bike  # noqa: E402  (小鹈鹕 sprites)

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
# fleet mode: one colour family per team, a slightly different shade per ship
TEAM_PALETTES = [
    [(90, 160, 255), (120, 200, 255), (70, 130, 230), (150, 180, 255), (60, 190, 230)],
    [(255, 96, 96), (255, 140, 90), (230, 80, 120), (255, 120, 140), (220, 110, 70)],
    [(110, 220, 120), (170, 230, 90), (80, 200, 170)],
    [(240, 210, 90), (220, 180, 60)],
]
TEAM_NAMES = {0: "BLUE", 1: "RED", 2: "GREEN", 3: "GOLD"}
FLASH_TICKS = 6      # muzzle flash + smoke
SPLASH_TICKS = 14    # water splash rings / spray
EXPLO_TICKS = 18     # hit / sink explosion
SINK_TICKS = 40      # ship going down
SHAKE_TICKS = 6      # screen shake after a hit
WAKE_TICKS = 60      # wake trail length
LINE_SECONDS = 2.5   # crew line subtitle stays this many game seconds
DMG_TICKS = 16       # floating damage numbers
PART_LABEL = {"engine": "ENGINE", "rudder": "RUDDER", "turret": "TURRET",
              "radar": "RADAR", "flooding": "FLOOD", "gatling": "GATLING",
              "phalanx": "PHALANX"}
SAM_WEAPONS = ("bb_sam", "area_sam", "sr_sam")   # refit2 ship SAMs (aa_fire weapons)
M_PER_PX = 1.3       # world scale (see naval/config.py) for the knots readout
KN_PER_MS = 1.94384
POST_TICKS = 50      # keep animating this long after the last tick (sinking)
LIGHT_BATTERIES = ("mg", "ak")   # 狗子号 v2 machine guns, skiff crew AK-47s
SMALL_GUN_CLASSES = {"supply", "skiff"}   # 30 mm / 12.7 mm: short tracers, small flash
CARGO_COLOR = (205, 160, 90)
HEAL_COLOR = (110, 230, 130)
TORPEDO_BODY = (62, 66, 72)
TORPEDO_EDGE = (150, 158, 168)
TORP_WAKE_TICKS = 50   # torpedo wake length (ticks)
TORP_HIT_TICKS = 34    # water column + explosion of a torpedo hit
MISSILE_BODY = (226, 230, 236)
MSL_TRAIL_TICKS = 22   # missile smoke trail length (ticks)
INT_TRAIL_TICKS = 10   # interceptor trail length
INTERCEPT_TICKS = 12   # interception flash + debris
CIWS_TICKS = 6         # CIWS tracer burst (ship -> shell)
CIWS_KILL_TICKS = 12   # small air-burst of a shell the CIWS shot down
SONAR_COLOR = (140, 200, 255)
PING_TICKS = 18          # active-sonar ping ring animation
RADAR_RING = (70, 150, 195)     # radar range ring: brighter than the sweep
NUKE_TICKS = 90        # nuclear blast: flash, shock ring, mushroom cloud
EMP_TICKS = 40         # EMP pulse: blue / white expanding rings + crackle
EMP_BLUE = (90, 170, 255)
SUB_HULL = (26, 28, 34)          # 猫猫号: black teardrop hull
PIRATE_WOOD = (122, 80, 42)      # 骷髅狗号: tarred oak
GOLD = (214, 172, 58)            # 金饭碗号: gold-painted hull
PLANE_TRAIL_TICKS = 25   # carrier aircraft: team-colour contrail length
PLANE_ICON_W = 26        # px: pelican-on-bike sprite width (fixed on screen, any map size)
AA_TICKS = 4             # anti-air tracer / flak burst
PLANE_DOWN_TICKS = 30    # a shot-down pelican: fireball, smoke, falling feathers
DECK_GREY = (72, 76, 82)
CJK_FONTS = "hiraginosansgb,stheiti,pingfangsc,notosanscjksc,wenquanyizenhei,arialunicodems"


def ship_class(agents: dict, agent: str) -> str:
    """Class name of an agent in a replay (old replays: the patrol boat)."""
    return (agents.get(agent) or {}).get("class") or "patrol"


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
        self.lines = {}   # tick -> [(agent, label)] crew voice lines (subtitles)
        self.set_voice_speed(1.0)
        self._font = None
        agents = replay.get("agents", {})
        # fleet mode (more than the 1v1 pair): team colours, wave / kill counters
        self.fleet = set(agents) != {"ship_0", "ship_1"} and len(agents) > 0
        self.colors = {}
        seen = {}
        for a in agents:
            if not self.fleet and a in AGENT_COLORS:
                self.colors[a] = AGENT_COLORS[a]
                continue
            t = int((agents[a] or {}).get("team", 0))
            pal = TEAM_PALETTES[t % len(TEAM_PALETTES)]
            self.colors[a] = pal[seen.get(t, 0) % len(pal)]
            seen[t] = seen.get(t, 0) + 1
        self.team_of = {a: int((agents[a] or {}).get("team", 0)) for a in agents}
        self.waves = replay.get("waves")
        fleet_team = min(self.team_of.values()) if self.team_of else 0
        if self.waves:
            fleet_team = next((t for t in sorted(set(self.team_of.values()))
                               if t != self.waves.get("team")), fleet_team)
        self.fleet_team = fleet_team
        self.kills_at, self.wave_at, self.lost_at = [], [], []
        k = lost = 0
        wave = 1
        for tk in self.ticks:
            for ev in tk.get("events", ()):
                if ev["type"] == "sink":
                    if self.team_of.get(ev["agent"], 0) == fleet_team:
                        lost += 1
                    else:
                        k += 1
                elif ev["type"] == "wave":
                    wave = ev.get("wave", wave + 1)
            self.kills_at.append(k)
            self.wave_at.append(wave)
            self.lost_at.append(lost)
        # 缉私 mode: leaks / motherships sunk / skiffs launched + sunk per tick
        self.smuggle = replay.get("smuggle")
        self.sm_at = []
        if self.smuggle:
            moth = set(self.smuggle.get("ships") or {})
            lk = sk = sl = ss = 0
            for tk in self.ticks:
                for ev in tk.get("events", ()):
                    t_ = ev["type"]
                    if t_ == "leak":
                        lk += 1
                    elif t_ == "skiff_launch":
                        sl += 1
                    elif t_ == "sink" and ev["agent"] in moth:
                        sk += 1
                    elif t_ == "sink" and ship_class(agents, ev["agent"]) == "skiff":
                        ss += 1
                self.sm_at.append((lk, sk, sl, ss))
        self.small_gun = {a for a in agents if ship_class(agents, a) in SMALL_GUN_CLASSES}
        self.big_gun = {a for a in agents if ship_class(agents, a) == "battleship"}
        # torpedo id -> [(tick, x, y)] for the wakes (old replays: none)
        self.torp_hist = {}
        for i, tk in enumerate(self.ticks):
            for tp in tk.get("torpedoes", ()):
                self.torp_hist.setdefault(tp["id"], []).append((i, tp["x"], tp["y"]))
        # missile / interceptor id -> [(tick, x, y)] for the smoke trails
        self.cam = None          # (x0, y0) world offset of the view (None = whole map)
        self.plane_icon_w = PLANE_ICON_W
        # skiffs drawn x this (videos on big maps) + an optional red halo ring
        self.skiff_scale = 1.0
        self.skiff_halo = False
        self.skiff_labels = True     # HP bar / name / speed over every skiff
        self.show_hud = True         # header + bottom ship table
        # carrier aircraft id -> [(tick, x, y)] for the contrails
        self.plane_hist = {}
        for i, tk in enumerate(self.ticks):
            for pl in tk.get("planes", ()):
                self.plane_hist.setdefault(pl[0], []).append((i, pl[3], pl[4]))
        self.msl_hist = {}
        self.msl_kind = {}
        for i, tk in enumerate(self.ticks):
            for m in tk.get("missiles", ()):
                self.msl_hist.setdefault(m["id"], []).append((i, m["x"], m["y"]))
                self.msl_kind[m["id"]] = m.get("kind", "missile")

    def set_voice_speed(self, speed: float) -> None:
        """Crew-line subtitles for playback at ``speed`` (fleet mode: one line
        at a time, so the schedule depends on the real-time clip lengths)."""
        self.lines = {}
        if sfx is None:
            return
        try:
            for i, agent, _vdir, _key, label in sfx.voice_lines(self.replay, speed):
                self.lines.setdefault(i, []).append((agent, label))
        except Exception:
            self.lines = {}

    def _col(self, agent, default=(200, 200, 200)):
        """Ship / owner colour: 1v1 blue / red, fleet mode a team shade."""
        if agent in self.colors:
            return self.colors[agent]
        if isinstance(agent, str) and agent.startswith("team_"):
            t = int(agent[5:])
            return TEAM_PALETTES[t % len(TEAM_PALETTES)][0]
        return AGENT_COLORS.get(agent, default)

    def _ship_at(self, j, agent):
        for sh in self.ticks[j]["ships"]:
            if sh["agent"] == agent:
                return sh
        return self.ticks[j]["ships"][0]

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
        self._scale = scale
        tick = self.ticks[self.i]
        dt_cfg = float(cfg.get("dt") or 0.1)
        vi = self.i + (self.post if self.i == self.n - 1 else 0)   # effect clock
        self._vi = vi
        t_now = vi * dt_cfg

        cx0, cy0 = self.cam or (0.0, 0.0)
        self._cam0 = (cx0, cy0)

        def P(wx: float, wy: float):   # world y-up -> screen y-down (camera offset)
            return ((wx - cx0) * scale, WIN_H - (wy - cy0) * scale)

        # screen shake from recent hits / sinks
        shake = 0.0
        for j in range(max(0, self.i - SHAKE_TICKS), self.i + 1):
            for ev in self.ticks[j]["events"]:
                if ev["type"] in ("hit", "sink", "detonation", "torpedo_hit", "missile_hit",
                                  "nuke_detonation", "emp_detonation"):
                    k = {"hit": 0.45, "sink": 1.0, "detonation": 1.8,
                         "torpedo_hit": 1.4, "missile_hit": 1.3,
                         "nuke_detonation": 4.0, "emp_detonation": 1.2}[ev["type"]]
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

        self._draw_port(world, P)
        self._draw_zone(world, P, scale, t_now)
        self._draw_wakes(fx, P, scale)
        self._draw_oil(fx, P, scale)
        self._draw_events_under(fx, P, scale)
        self._draw_asw(fx, tick, P, scale)
        self._draw_torpedoes(fx, tick, P)
        world.blit(fx, (0, 0))
        fx.fill((0, 0, 0, 0))
        self._draw_missiles(fx, tick, P)

        # shells: glowing tracers
        for sh in tick["shells"]:
            x, y = P(sh["x"], sh["y"])
            if sh.get("b") == "rpg":            # RPG: grey smoke trail + hot head
                v = math.hypot(sh["vx"], sh["vy"]) or 1.0
                ux, uy = sh["vx"] / v, sh["vy"] / v
                for k in range(8):
                    px_, py_ = P(sh["x"] - ux * 5 * (k + 1), sh["y"] - uy * 5 * (k + 1))
                    pygame.draw.circle(fx, (190, 190, 190, max(0, 150 - 17 * k)),
                                       (int(px_), int(py_)), 2 + k // 3)
                pygame.draw.circle(fx, (255, 190, 80, 255), (int(x), int(y)), 3)
                pygame.draw.circle(fx, (255, 250, 220, 255), (int(x), int(y)), 1)
                continue
            if sh["owner"] in self.small_gun or sh.get("b") in LIGHT_BATTERIES:
                # 30 mm / 12.7 mm / machine guns / AK: short, thin tracer
                tx, ty = P(sh["x"] - sh["vx"] * 0.018, sh["y"] - sh["vy"] * 0.018)
                pygame.draw.line(fx, (255, 150, 60, 120), (tx, ty), (x, y), 2)
                pygame.draw.line(fx, (255, 245, 200, 240), (tx, ty), (x, y), 1)
            else:
                tx, ty = P(sh["x"] - sh["vx"] * 0.06, sh["y"] - sh["vy"] * 0.06)
                pygame.draw.line(fx, (255, 170, 60, 110), (tx, ty), (x, y), 4)
                pygame.draw.line(fx, (255, 240, 180, 230), (tx, ty), (x, y), 2)
                pygame.draw.circle(fx, (255, 250, 220, 255), (int(x), int(y)), 2)
            if self.show_aim and "tx" in sh:  # aimed impact point
                ix, iy = P(sh["tx"], sh["ty"])
                c = self._col(sh["owner"], SHELL_COLOR) + (150,)
                pygame.draw.line(fx, c, (ix - 4, iy - 4), (ix + 4, iy + 4), 1)
                pygame.draw.line(fx, c, (ix - 4, iy + 4), (ix + 4, iy - 4), 1)

        agents = self.replay.get("agents", {})
        for s in tick["ships"]:
            self._draw_ship(world, fx, s, agents, P, scale, t_now)
        self._draw_events_over(fx, P, scale)
        self._draw_air(fx, tick, P, scale)
        self._draw_nukes(fx, P, scale)
        self._draw_emps(fx, P, scale)
        world.blit(fx, (0, 0))          # (pygame.draw overwrites alpha: marks go on top)
        fx.fill((0, 0, 0, 0))
        for s in tick["ships"]:         # EMP-disabled ships: crackling ring + time left
            if float(s.get("emp", 0.0) or 0.0) > 0.0 and not s["dead"]:
                self._draw_emp_mark(fx, s, P, scale, t_now)
        self._draw_smokes(fx, tick, P, scale, t_now)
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
        if self.show_hud:
            self._draw_hud(surf, tick)
        self._draw_wind(surf)
        self._draw_boarded_banner(surf)

    # -- sea ------------------------------------------------------------------
    def _draw_sea(self, surf, scale, t):
        surf.fill(SEA)
        size = float(self.cfg["map_size"])
        cx0, cy0 = getattr(self, "_cam0", (0.0, 0.0))
        for x in range(0, int(size) + 1, 100):
            sx, sy = (x - cx0) * scale, WIN_H - (x - cy0) * scale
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
        for idx in range(len(self.ticks[self.i]["ships"])):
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
                fade = 1.0
                if self.fleet:   # many sinkings: smaller slicks that fade in ~60 s
                    fade = max(0.0, 1.0 - age / 600.0)
                    if fade <= 0.0:
                        continue
                rad = min(40.0 if self.fleet else 70.0, 12 + age * 0.8) * scale
                x, y = P(ev["x"], ev["y"])
                pygame.draw.circle(fx, (20, 18, 14, int(140 * fade)), (int(x), int(y)), int(rad))
                pygame.draw.circle(fx, (80, 60, 110, int(60 * fade)), (int(x), int(y)), int(rad), 2)

    def _draw_torpedoes(self, fx, tick, P):
        """Torpedoes: a thin white wake line behind a small dark-grey body."""
        for tp in tick.get("torpedoes", ()):
            hist = self.torp_hist.get(tp["id"], ())
            pts = [(i, x, y) for i, x, y in hist if self.i - TORP_WAKE_TICKS <= i <= self.i]
            for (i0, x0, y0), (i1, x1, y1) in zip(pts[::3], pts[3::3] + pts[-1:]):
                a = int(170 * (1 - (self.i - i1) / TORP_WAKE_TICKS))
                if a > 0:
                    pygame.draw.line(fx, (235, 245, 255, a), P(x0, y0), P(x1, y1), 1)
            h = tp["heading"]
            ch, sh = math.cos(h), math.sin(h)
            x, y = tp["x"], tp["y"]
            body = [P(x + lx * ch - ly * sh, y + lx * sh + ly * ch)
                    for lx, ly in ((10, 0), (6, 2.4), (-8, 2.4), (-10, 0), (-8, -2.4), (6, -2.4))]
            pygame.draw.polygon(fx, TORPEDO_BODY + (255,), body)
            pygame.draw.polygon(fx, TORPEDO_EDGE + (230,), body, 1)
            col = self._col(tp["owner"], OUTLINE)    # owner tint at the nose
            nx, ny = P(x + 8 * ch, y + 8 * sh)
            pygame.draw.circle(fx, col + (230,), (int(nx), int(ny)), 1)

    def _draw_missiles(self, fx, tick, P):
        """Missiles: a small light body with a fading grey smoke trail;
        interceptors: thinner, white, with a short bright trail."""
        for m in tick.get("missiles", ()):
            if m.get("kind") == "ssam":         # refit2 ship SAM: team-tinted long trail
                life = INT_TRAIL_TICKS * 3
                hist = self.msl_hist.get(m["id"], ())
                pts = [(i, x, y) for i, x, y in hist if self.i - life <= i <= self.i]
                col = self._col(m["owner"], OUTLINE)
                for (i0, x0, y0), (i1, x1, y1) in zip(pts, pts[1:]):
                    a = int(230 * (1 - (self.i - i1) / life))
                    if a > 0:
                        pygame.draw.line(fx, (245, 248, 255, a), P(x0, y0), P(x1, y1), 2)
                        pygame.draw.line(fx, col + (a // 2,), P(x0, y0), P(x1, y1), 1)
                h = m["heading"]
                ch, sh = math.cos(h), math.sin(h)
                x, y = m["x"], m["y"]
                body = [P(x + lx * ch - ly * sh, y + lx * sh + ly * ch)
                        for lx, ly in ((7, 0), (4.5, 1.2), (-7, 1.2), (-7, -1.2), (4.5, -1.2))]
                pygame.draw.polygon(fx, (255, 255, 255, 255), body)
                nx, ny = P(x + 5 * ch, y + 5 * sh)
                pygame.draw.circle(fx, col + (255,), (int(nx), int(ny)), 2)
                tail = P(x - 9 * ch, y - 9 * sh)
                pygame.draw.circle(fx, (255, 210, 120, 240), (int(tail[0]), int(tail[1])), 2)
                continue
            intc = m.get("kind") in ("interceptor", "sam")
            life = INT_TRAIL_TICKS if intc else MSL_TRAIL_TICKS
            hist = self.msl_hist.get(m["id"], ())
            pts = [(i, x, y) for i, x, y in hist if self.i - life <= i <= self.i]
            if intc:
                for (i0, x0, y0), (i1, x1, y1) in zip(pts, pts[1:]):
                    a = int(220 * (1 - (self.i - i1) / life))
                    if a > 0:
                        pygame.draw.line(fx, (245, 248, 255, a), P(x0, y0), P(x1, y1), 1)
            else:
                # smoke: overlapping puffs (3 per tick of flight) that grow,
                # drift and fade with age, over a thin continuous exhaust line
                for (i0, x0, y0), (i1, x1, y1) in zip(pts, pts[1:]):
                    for q in (0.0, 0.33, 0.67):
                        f = min(1.0, (self.i - i0 - q) / life)
                        if f <= 0.0:
                            continue
                        r_ = _rng(m["id"], i0 * 3 + int(q * 3))
                        wx = x0 + (x1 - x0) * q + (r_.random() - 0.5) * 6 * f
                        wy = y0 + (y1 - y0) * q + (r_.random() - 0.5) * 6 * f
                        px, py = P(wx, wy)
                        pygame.draw.circle(fx, (168, 172, 178, int(95 * (1 - f) ** 1.5)),
                                           (int(px), int(py)), int(2 + 6 * f))
                    a = int(200 * (1 - (self.i - i1) / life))
                    if a > 0:
                        pygame.draw.line(fx, (225, 228, 232, a), P(x0, y0), P(x1, y1), 1)
            h = m["heading"]
            ch, sh = math.cos(h), math.sin(h)
            x, y = m["x"], m["y"]
            nuke = m.get("kind") == "nuke"
            emp = m.get("kind") == "emp"
            L, B = (6.0, 0.9) if intc else ((14.0, 3.0) if (nuke or emp) else (9.0, 1.8))
            body = [P(x + lx * ch - ly * sh, y + lx * sh + ly * ch)
                    for lx, ly in ((L, 0), (L - 2.5, B), (-L, B), (-L, -B), (L - 2.5, -B))]
            col = (255, 255, 255) if intc else ((250, 215, 40) if nuke else
                                                 (EMP_BLUE if emp else MISSILE_BODY))
            pygame.draw.polygon(fx, col + (255,), body)
            if emp:                    # EMP: white outline + a flickering blue halo
                pygame.draw.polygon(fx, (235, 245, 255, 255), body, 1)
                cx_, cy_ = P(x, y)
                pul = 0.5 + 0.5 * math.sin(self._vi * 0.9)
                pygame.draw.circle(fx, EMP_BLUE + (int(90 + 90 * pul),), (int(cx_), int(cy_)),
                                   int(10 + 4 * pul), 2)
            if nuke:
                pygame.draw.polygon(fx, (20, 20, 20, 255), body, 1)
                _trefoil(fx, (int(P(x, y)[0]), int(P(x, y)[1])), 3, (20, 20, 20, 255))
            tail = P(x - (L + 2.5) * ch, y - (L + 2.5) * sh)   # motor flame
            pygame.draw.circle(fx, (255, 200, 110, 230), (int(tail[0]), int(tail[1])),
                               1 if intc else 2)
            if not intc:                                     # owner tint at the nose
                nx, ny = P(x + (L - 1.5) * ch, y + (L - 1.5) * sh)
                pygame.draw.circle(fx, self._col(m["owner"], OUTLINE) + (255,),
                                   (int(nx), int(ny)), 2)

    def _draw_intercept(self, fx, x, y, age, r, kill):
        """An interception: a bright white flash and small debris (kill),
        or a small grey puff (the interceptor missed)."""
        if age >= INTERCEPT_TICKS:
            return
        f = age / INTERCEPT_TICKS
        if not kill:
            pygame.draw.circle(fx, (200, 200, 205, int(160 * (1 - f))), (int(x), int(y)),
                               int(4 + 8 * f))
            return
        if age < 3:
            pygame.draw.circle(fx, (255, 255, 255, 255 - 70 * age), (int(x), int(y)),
                               int(18 - 4 * age))
        pygame.draw.circle(fx, (255, 255, 235, int(200 * (1 - f))), (int(x), int(y)),
                           int(6 + 22 * f), 2)
        for _ in range(12):
            ang, sp = r.random() * 6.283, 15 + r.random() * 40
            d = sp * f
            col = (255, 255, 255) if r.random() < 0.6 else (255, 190, 90)
            pygame.draw.circle(fx, col + (int(255 * (1 - f)),),
                               (int(x + math.cos(ang) * d), int(y + math.sin(ang) * d)), 1)

    # -- events ---------------------------------------------------------------
    def _recent(self, life):
        for j in range(max(0, self._vi - life + 1), self.i + 1):
            for k, ev in enumerate(self.ticks[j]["events"]):
                yield j, k, ev, self._vi - j

    def _draw_events_under(self, fx, P, scale):
        for j, k, ev, age in self._recent(SPLASH_TICKS):
            if (ev["type"] not in ("miss", "splash", "torpedo_launch", "torpedo_end",
                                   "missile_end")
                    or "x" not in ev):
                continue
            f = age / SPLASH_TICKS
            x, y = P(ev["x"], ev["y"])
            z = 0.4 if (ev.get("agent") in self.small_gun
                        or ev.get("battery") in LIGHT_BATTERIES) else 1.0   # small splash
            if ev["type"] == "torpedo_launch":
                z = 0.5                                            # drops in at the tube
            elif ev["type"] == "torpedo_end":
                z = 0.3                                            # sinks: a few bubbles
            elif ev["type"] == "missile_end":
                z = 0.5                                            # ditches in the sea
            for ring in range(2):
                rr = z * (8 + 34 * f - ring * 10)
                if rr > 1:
                    pygame.draw.circle(fx, (220, 235, 250, int(180 * (1 - f))),
                                       (int(x), int(y)), int(rr), 2 if z == 1.0 else 1)
            r = _rng(j, k)
            for _ in range(10 if z == 1.0 else 4):   # spray droplets arcing out, falling back
                ang, sp = r.random() * 6.283, 10 + r.random() * 22
                d = sp * f * 2.2 * z
                lift = 22 * z * math.sin(min(1.0, f * 1.6) * math.pi)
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
            if typ == "fire" and ev.get("battery") == "broadside":
                if age < 3:   # each gun port flashes
                    tb = math.atan2(ev["ty"] - ev["y"], ev["tx"] - ev["x"])
                    mx, my = P(ev["x"] + 4 * math.cos(tb), ev["y"] + 4 * math.sin(tb))
                    pygame.draw.circle(fx, (255, 210, 120, 230 - 70 * age),
                                       (int(mx), int(my)), 4 - age)
            elif typ == "broadside" and age < EXPLO_TICKS:
                f = age / EXPLO_TICKS     # a bank of white powder smoke along that side
                b = float(ev.get("bearing", 0.0))
                for m in range(10):
                    along = (m - 4.5) * 4.0
                    wx = ev["x"] + math.cos(b) * (14 + 10 * f) - math.sin(b) * along
                    wy = ev["y"] + math.sin(b) * (14 + 10 * f) + math.cos(b) * along
                    px, py = P(wx, wy)
                    pygame.draw.circle(fx, (235, 235, 230, int(200 * (1 - f))),
                                       (int(px), int(py)), int(3 + 7 * f))
            elif typ == "boarded" and age < EXPLO_TICKS * 2:
                f = age / (EXPLO_TICKS * 2)
                pygame.draw.circle(fx, (255, 80, 60, int(230 * (1 - f))), (int(x), int(y)),
                                   int(16 + 40 * f), 3)
            elif typ == "fire" and ev.get("battery") == "ciws":
                pass          # 近防炮 surface burst: drawn by its ciws_fire tracer
            elif typ == "fire" and ev.get("battery") == "secondary":
                if age < 3:   # 127 mm 副炮: small flash towards its aim point
                    tb = math.atan2(ev["ty"] - ev["y"], ev["tx"] - ev["x"])
                    mx, my = P(ev["x"] + 6 * math.cos(tb), ev["y"] + 6 * math.sin(tb))
                    pygame.draw.circle(fx, (255, 220, 140, 230 - 70 * age),
                                       (int(mx), int(my)), 5 - age)
            elif typ == "fire" and ev["agent"] in self.big_gun and age < FLASH_TICKS * 2:
                f = age / (FLASH_TICKS * 2)   # 406 mm: huge muzzle blast + smoke
                tb = math.atan2(ev["ty"] - ev["y"], ev["tx"] - ev["x"])
                mx, my = P(ev["x"] + 20 * math.cos(tb), ev["y"] + 20 * math.sin(tb))
                if age < 2:
                    pygame.draw.circle(fx, (255, 255, 215, 255), (int(mx), int(my)), 16)
                pygame.draw.circle(fx, (255, 170, 60, int(190 * (1 - f))),
                                   (int(mx), int(my)), int(8 + 16 * (1 - f)))
                for n in range(5):
                    d = 10 + n * 7 + f * 18
                    sx_ = mx + math.cos(tb) * d * 0.5 + (r.random() - 0.5) * 10
                    sy_ = my - math.sin(tb) * d * 0.5 + (r.random() - 0.5) * 10
                    pygame.draw.circle(fx, (175, 175, 175, int(120 * (1 - f))),
                                       (int(sx_), int(sy_)), int(5 + 10 * f))
            elif typ == "fire" and (ev["agent"] in self.small_gun
                                    or ev.get("battery") in LIGHT_BATTERIES + ("rpg",)):
                if age < 2:   # 30 mm: a quick small flash, no smoke
                    ship = self._ship_at(j, ev["agent"])
                    tb = ship.get("turret", ship["heading"])
                    mx, my = P(ev["x"] + 8 * math.cos(tb), ev["y"] + 8 * math.sin(tb))
                    pygame.draw.circle(fx, (255, 230, 150, 230 - 100 * age),
                                       (int(mx), int(my)), 4 - age)
            elif typ == "fire" and age < FLASH_TICKS:
                f = age / FLASH_TICKS
                ship = self._ship_at(j, ev["agent"])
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
            elif typ == "torpedo_hit":
                self._draw_torpedo_hit(fx, x, y, age, r)
            elif typ == "ciws_fire" and age < CIWS_TICKS:
                self._draw_ciws_burst(fx, ev, age, r, P)
            elif typ == "ciws_kill" and age < CIWS_KILL_TICKS:
                f = age / CIWS_KILL_TICKS          # small air-burst: flash, puff, sparks
                if age < 3:
                    pygame.draw.circle(fx, (255, 250, 225, 250), (int(x), int(y)), 10 - 3 * age)
                pygame.draw.circle(fx, (160, 160, 165, int(190 * (1 - f))), (int(x), int(y)),
                                   int(5 + 11 * f))
                pygame.draw.circle(fx, (255, 235, 180, int(220 * (1 - f))), (int(x), int(y)),
                                   int(6 + 16 * f), 1)
                for _ in range(12):
                    ang, sp = r.random() * 6.283, 12 + r.random() * 30
                    d = sp * f
                    pygame.draw.circle(fx, (255, 210, 120, int(255 * (1 - f))),
                                       (int(x + math.cos(ang) * d), int(y + math.sin(ang) * d)), 1)
            elif typ in ("intercept_kill", "intercept_miss"):
                if typ == "intercept_kill" or ev.get("reason") == "miss":
                    self._draw_intercept(fx, x, y, age, r, typ == "intercept_kill")
            elif typ in ("missile_launch", "intercept_launch"):
                if age < 8:                        # VLS hatch: flash + a puff of smoke
                    f = age / 8
                    big_ = typ == "missile_launch"
                    if age < 2:
                        pygame.draw.circle(fx, (255, 235, 170, 230), (int(x), int(y)),
                                           6 if big_ else 4)
                    pygame.draw.circle(fx, (190, 190, 195, int(150 * (1 - f))),
                                       (int(x), int(y)), int((5 if big_ else 3) + 10 * f))
            elif typ in ("hit", "sink", "detonation"):
                if typ == "hit" and ev.get("weapon") == "torpedo":
                    continue                       # drawn by its torpedo_hit event
                big = typ != "hit"
                boom = 1.8 if typ == "detonation" else 1.0   # magazine goes up
                if typ == "hit" and ev.get("weapon") == "missile":
                    big, boom = True, 1.35                    # 150 kg-class warhead
                if typ == "hit" and (ev.get("by") in self.small_gun
                                     or ev.get("battery") in LIGHT_BATTERIES):
                    boom = 0.45                               # 30 mm: small bursts
                if typ == "hit" and ev.get("battery") == "secondary":
                    boom = 0.6                                # 127 mm 副炮
                elif typ == "hit" and ev.get("battery") == "ciws":
                    boom = 0.3                                # 20 mm 近防炮
                elif (typ == "hit" and ev.get("by") in self.big_gun
                      and not ev.get("weapon")):
                    big, boom = True, 1.25                    # 406 mm shell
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

    def _draw_ciws_burst(self, fx, ev, age, r, P):
        """CIWS: a short stream of bright tracers from the ship towards the
        shell, plus a tiny muzzle flash on the ship."""
        sx, sy = ev["x"], ev["y"]
        tx, ty = ev.get("sx", sx), ev.get("sy", sy)
        dx, dy = tx - sx, ty - sy
        d = math.hypot(dx, dy) or 1.0
        ux, uy = dx / d, dy / d
        a0 = int(255 * (1 - age / CIWS_TICKS))
        mx, my = P(sx + ux * 8, sy + uy * 8)
        if age < 2:
            pygame.draw.circle(fx, (255, 250, 210, 240), (int(mx), int(my)), 3)
        for n in range(6):          # dashes of tracer, scattered a little
            q0 = (n / 6 + age * 0.17 + r.random() * 0.05) % 1.0
            q1 = min(1.0, q0 + 0.09)
            jx, jy = (r.random() - 0.5) * 4, (r.random() - 0.5) * 4
            p0 = P(sx + ux * 8 + dx * q0 + jx * q0, sy + uy * 8 + dy * q0 + jy * q0)
            p1 = P(sx + ux * 8 + dx * q1 + jx * q1, sy + uy * 8 + dy * q1 + jy * q1)
            pygame.draw.line(fx, (255, 170, 70, a0 // 2), p0, p1, 3)
            pygame.draw.line(fx, (255, 245, 190, a0), p0, p1, 1)

    def _draw_torpedo_hit(self, fx, x, y, age, r):
        """A torpedo hit: a tall water column thrown up at the hull, plus an
        explosion bigger than a shell hit."""
        if age >= TORP_HIT_TICKS:
            return
        f = age / TORP_HIT_TICKS
        # explosion (larger and longer than a shell hit) ...
        if f < 0.5:
            g = f / 0.5
            core = 30 * (0.6 + g)
            pygame.draw.circle(fx, (255, 120, 30, int(210 * (1 - g))), (int(x), int(y)),
                               int(core))
            pygame.draw.circle(fx, (255, 235, 160, int(255 * max(0, 1 - 1.5 * g))),
                               (int(x), int(y)), int(core * 0.6))
        if age < 2:
            pygame.draw.circle(fx, (255, 255, 255, 200), (int(x), int(y)), 34 - 10 * age)
        # ... under a tall water column thrown up at the hull: it shoots up,
        # hangs, then collapses into a spreading ring of foam
        rise = min(1.0, age / 5.0)
        fall = max(0.0, f - 0.45) / 0.55
        top = 95 * rise * (1 - 0.8 * fall)
        a = int(240 * (1 - fall * 0.9))
        for n in range(14):
            q = n / 13
            rad = 4 + 9 * (1 - q) + 10 * fall
            cx = x + (r.random() - 0.5) * (4 + 10 * q)
            pygame.draw.circle(fx, (232, 242, 252, int(a * (1 - 0.35 * q))),
                               (int(cx), int(y - top * q)), int(rad))
        pygame.draw.circle(fx, (215, 232, 248, int(220 * (1 - f))), (int(x), int(y)),
                           int(12 + 70 * f), 3)
        for _ in range(30):                     # spray + debris
            ang, sp = r.random() * 6.283, 30 + r.random() * 90
            d = sp * f
            px = x + math.cos(ang) * d
            py = y + math.sin(ang) * d * 0.7 - 30 * math.sin(min(1.0, f * 1.5) * math.pi)
            col = (235, 245, 255) if r.random() < 0.6 else (70, 60, 50)
            pygame.draw.circle(fx, col + (int(240 * (1 - f)),), (int(px), int(py)), 2)

    # -- ships ----------------------------------------------------------------
    def _sink_age(self, agent):
        for j in range(self.i, -1, -1):
            for ev in self.ticks[j]["events"]:
                if ev["type"] == "sink" and ev["agent"] == agent:
                    return self._vi - j
        return None

    def _draw_ship(self, world, fx, s, agents, P, scale, t_now):
        cfg = self.cfg
        color = self._col(s["agent"], (200, 200, 200))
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
        cls = ship_class(agents, s["agent"])
        radar = float(stats.get("radar_range", cfg.get("radar_range", 450.0)))
        if (self.show_radar and not s["dead"]
                and not (self.fleet and self.team_of.get(s["agent"], 0) != self.fleet_team)):
            # (fleet mode: sensor rings only for the defending fleet, not every attacker)
            if stats.get("satellite"):
                pass                     # full-map satellite link: no ring (HUD says SAT)
            elif radar > 0:
                rr = radar * scale
                sweep = (t_now * 2.0) % 6.283
                pygame.draw.circle(fx, RADAR_RING + (170,), (int(x), int(y)), int(rr), 2)
                ex, ey = x + math.cos(sweep) * rr, y - math.sin(sweep) * rr
                pygame.draw.line(fx, RADAR_COLOR + (90,), (x, y), (ex, ey), 1)
                self._ring_label(fx, x, y, rr, f"RADAR {radar:g}", RADAR_RING)
            else:   # no radar: only the eye's visual range (dotted ring)
                eyes = max(float(cfg.get("visual_range", 200.0)),
                           float(stats.get("telescope", 0.0) or 0.0))   # 望远镜
                rr = eyes * scale
                for n in range(48):
                    a0 = n * 6.283 / 48
                    pygame.draw.arc(fx, (150, 170, 120, 150),
                                    (x - rr, y - rr, 2 * rr, 2 * rr), a0, a0 + 0.07, 1)
                self._ring_label(fx, x, y, rr, f"EYES {eyes:g}", (170, 190, 135))
            sonar = float(stats.get("sonar_range", 0.0) or 0.0)
            if sonar > 0:        # sonar: faint light-blue dashed ring
                rr = sonar * scale
                for n in range(40):
                    a0 = n * 6.283 / 40
                    pygame.draw.arc(fx, SONAR_COLOR + (70,),
                                    (x - rr, y - rr, 2 * rr, 2 * rr), a0, a0 + 0.08, 1)
                self._ring_label(fx, x, y, rr, f"SONAR {sonar:g}", SONAR_COLOR, low=True)
            heal_r = float(stats.get("heal_radius", 0.0) or 0.0)
            if heal_r > 0 and s.get("cargo", 0.0) > 0:
                pygame.draw.circle(fx, HEAL_COLOR + (45,), (int(x), int(y)),
                                   int(heal_r * scale), 1)
        k = (1.0 - 0.5 * sunk)   # shrink as it goes down
        if cls == "cruiser":   # sleek: long clipper bow, narrow waist, rounded stern
            L = float(stats.get("draw_half_len") or stats.get("hull_half_len", 30.0))
            B = float(stats.get("draw_beam") or stats.get("hull_beam", 10.0))
            local = [(L + 14, 0), (L, B * 0.7), (L - 12, B), (-L + 6, B), (-L - 1, B * 0.75),
                     (-L - 3, 0), (-L - 1, -B * 0.75), (-L + 6, -B), (L - 12, -B),
                     (L, -B * 0.7)]
        elif cls == "battleship":   # long, broad: pointed bow, wide beam, round stern
            L = float(stats.get("draw_half_len") or stats.get("hull_half_len", 44.0))
            B = float(stats.get("draw_beam") or stats.get("hull_beam", 13.0))
            local = [(L + 12, 0), (L - 6, B * 0.75), (L - 24, B), (-L + 14, B),
                     (-L + 2, B * 0.8), (-L - 4, B * 0.35), (-L - 4, -B * 0.35),
                     (-L + 2, -B * 0.8), (-L + 14, -B), (L - 24, -B), (L - 6, -B * 0.75)]
        elif cls == "steam":   # 1890s pre-dreadnought: ram bow, straight sides, round stern
            L = float(stats.get("draw_half_len") or stats.get("hull_half_len", 45.0))
            B = float(stats.get("draw_beam") or stats.get("hull_beam", 14.0))
            local = [(L + 6, 0), (L + 1, B * 0.45), (L - 10, B * 0.95), (-L + 10, B),
                     (-L, B * 0.75), (-L - 4, B * 0.3), (-L - 4, -B * 0.3), (-L, -B * 0.75),
                     (-L + 10, -B), (L - 10, -B * 0.95), (L + 1, -B * 0.45)]
            color = tuple(int(c * 0.35 + 18) for c in color)   # dark iron hull, team tint
        elif cls == "submarine":   # 猫猫号: black teardrop, round bow, tapered tail
            L = float(stats.get("draw_half_len") or stats.get("hull_half_len", 26.0))
            B = float(stats.get("draw_beam") or stats.get("hull_beam", 7.0))
            local = [(L + 4, 0), (L + 2, B * 0.55), (L - 4, B * 0.95), (L * 0.2, B),
                     (-L * 0.5, B * 0.8), (-L, B * 0.35), (-L - 6, B * 0.15),
                     (-L - 6, -B * 0.15), (-L, -B * 0.35), (-L * 0.5, -B * 0.8),
                     (L * 0.2, -B), (L - 4, -B * 0.95), (L + 2, -B * 0.55)]
            color = SUB_HULL
        elif cls == "destroyer":   # 柯基号: slim, sharp bow, transom stern
            L = float(stats.get("draw_half_len") or stats.get("hull_half_len", 24.0))
            B = float(stats.get("draw_beam") or stats.get("hull_beam", 6.0))
            local = [(L + 12, 0), (L - 2, B * 0.8), (L - 10, B), (-L + 2, B),
                     (-L, B * 0.85), (-L, -B * 0.85), (-L + 2, -B), (L - 10, -B),
                     (L - 2, -B * 0.8)]
        elif cls == "pirate":   # 骷髅狗号: wooden galleon, pointed bow, high square stern
            L = float(stats.get("draw_half_len") or stats.get("hull_half_len", 24.0))
            B = float(stats.get("draw_beam") or stats.get("hull_beam", 8.0))
            local = [(L + 8, 0), (L, B * 0.6), (L - 8, B), (-L + 6, B), (-L, B * 0.9),
                     (-L - 2, B * 0.5), (-L - 2, -B * 0.5), (-L, -B * 0.9), (-L + 6, -B),
                     (L - 8, -B), (L, -B * 0.6)]
            color = tuple(int(0.65 * w_ + 0.35 * c) for w_, c in zip(PIRATE_WOOD, color))
        elif cls == "skiff":   # 海盗快艇: a small open speedboat, sharp V bow
            k *= self.skiff_scale
            L = float(stats.get("draw_half_len") or stats.get("hull_half_len", 8.0))
            B = float(stats.get("draw_beam") or stats.get("hull_beam", 3.0))
            if self.skiff_halo and not s["dead"]:
                pygame.draw.circle(fx, (255, 70, 60, 150), (int(x), int(y)),
                                   max(6, int((L + 6) * k * scale)), 2)
            local = [(L + 4, 0), (L - 2, B), (-L, B), (-L, -B), (L - 2, -B)]
            color = tuple(int(0.55 * w_ + 0.45 * c) for w_, c in zip((40, 44, 52), color))
        elif cls == "freighter":   # 金饭碗号: fat gold-painted hull, blunt bow
            L = float(stats.get("draw_half_len") or stats.get("hull_half_len", 32.0))
            B = float(stats.get("draw_beam") or stats.get("hull_beam", 11.0))
            local = [(L + 6, 0), (L + 2, B * 0.7), (L - 6, B), (-L + 2, B), (-L, B * 0.85),
                     (-L, -B * 0.85), (-L + 2, -B), (L - 6, -B), (L + 2, -B * 0.7)]
            color = GOLD
        elif cls == "smuggler":   # 走私母船: big rust-black hull, blunt bow, wide stern
            L = float(stats.get("draw_half_len") or stats.get("hull_half_len", 40.0))
            B = float(stats.get("draw_beam") or stats.get("hull_beam", 13.0))
            local = [(L + 8, 0), (L + 2, B * 0.75), (L - 8, B), (-L + 2, B), (-L, B * 0.9),
                     (-L, -B * 0.9), (-L + 2, -B), (L - 8, -B), (L + 2, -B * 0.75)]
            color = tuple(int(0.6 * w_ + 0.4 * c) for w_, c in zip((70, 52, 40), color))
        elif cls == "lair":   # 海盗老窝: a fortified harbour (stone mole round a basin)
            L = float(stats.get("draw_half_len") or stats.get("hull_half_len", 70.0))
            B = float(stats.get("draw_beam") or stats.get("hull_beam", 45.0))
            local = [(L, B * 0.35), (L * 0.6, B), (-L * 0.7, B), (-L, B * 0.6), (-L, -B * 0.6),
                     (-L * 0.7, -B), (L * 0.6, -B), (L, -B * 0.35)]
            color = (120, 108, 88)
        elif cls == "carrier":   # 鹈鹕号: long flat-top, flared flight deck, square stern
            L = float(stats.get("draw_half_len") or stats.get("hull_half_len", 75.0))
            B = float(stats.get("draw_beam") or stats.get("hull_beam", 20.0))
            local = [(L + 6, B * 0.15), (L + 4, B * 0.55), (L - 10, B * 0.95), (-L * 0.1, B * 1.05),
                     (-L, B), (-L - 2, B * 0.5), (-L - 2, -B * 0.6), (-L, -B * 0.85),
                     (L - 6, -B * 0.85), (L + 6, -B * 0.4)]
        elif cls == "supply":   # boxy cargo hull: blunt bow, square stern
            L = float(stats.get("draw_half_len") or stats.get("hull_half_len", 27.0))
            B = float(stats.get("draw_beam") or stats.get("hull_beam", 11.0))
            local = [(L + 5, 0), (L, B * 0.75), (L - 6, B), (-L, B), (-L, -B),
                     (L - 6, -B), (L, -B * 0.75)]
        else:
            L = float(stats.get("hull_half_len", cfg.get("hull_half_len", 24.0)))
            B = float(stats.get("hull_beam", cfg.get("hull_beam", 9.0))) + 2.0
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
        tb = s.get("turret", h)
        if cls == "submarine":
            self._draw_submarine(world, fx, s, pts, ch, shh, L, B, tb, P, t_now)
            return
        pygame.draw.polygon(world, color, pts)
        pygame.draw.polygon(world, OUTLINE, pts, 1)

        def W(lx, ly):   # ship-local -> screen
            return P(s["x"] + lx * ch - ly * shh, s["y"] + lx * shh + ly * ch)

        if cls == "supply":
            self._draw_supply_deck(world, s, color, W, L, B, tb, P)
        elif cls == "battleship":
            self._draw_battleship_deck(world, s, color, W, L, B, tb, P, stats)
        elif cls == "steam":
            self._draw_steam_deck(world, fx, s, color, W, L, B, tb, P, stats, t_now)
        elif cls == "cruiser":
            self._draw_cruiser_deck(world, s, color, W, L, B, tb, P, stats)
        elif cls == "destroyer":
            self._draw_destroyer_deck(world, fx, s, color, W, L, B, tb, P, stats, t_now)
        elif cls == "pirate":
            self._draw_pirate_deck(world, fx, s, color, W, L, B, tb, P, stats, t_now)
        elif cls == "freighter":
            self._draw_freighter_deck(world, s, color, W, L, B)
        elif cls == "carrier":
            self._draw_carrier_deck(world, s, color, W, L, B, P)
        elif cls == "lair":   # harbour basin (open to the bow side), towers, skull flag
            basin = [W(lx, ly) for lx, ly in ((L + 1, B * 0.3), (L * 0.1, B * 0.55),
                                               (-L * 0.35, B * 0.45), (-L * 0.35, -B * 0.45),
                                               (L * 0.1, -B * 0.55), (L + 1, -B * 0.3))]
            pygame.draw.polygon(world, (20, 46, 70), basin)
            for lx, ly in ((L * 0.85, B * 0.7), (0, B * 0.85), (-L * 0.85, B * 0.7),
                           (L * 0.85, -B * 0.7), (0, -B * 0.85), (-L * 0.85, -B * 0.7)):
                cx_, cy_ = W(lx, ly)                        # MG nest towers
                r_ = max(2, int(6 * self._scale))
                pygame.draw.circle(world, (80, 72, 60), (int(cx_), int(cy_)), r_)
                pygame.draw.circle(world, OUTLINE, (int(cx_), int(cy_)), r_, 1)
            keep = [W(lx, ly) for lx, ly in ((-L * 0.45, B * 0.3), (-L * 0.9, B * 0.3),
                                              (-L * 0.9, -B * 0.3), (-L * 0.45, -B * 0.3))]
            pygame.draw.polygon(world, (95, 82, 66), keep)  # the fort
            pygame.draw.polygon(world, OUTLINE, keep, 1)
            fx_, fy_ = W(-L * 0.68, 0)
            sz = max(4, int(10 * self._scale))
            pygame.draw.line(world, (30, 30, 30), (fx_, fy_), (fx_, fy_ - 2.2 * sz), 2)
            pygame.draw.rect(world, (15, 15, 15), (int(fx_), int(fy_ - 2.2 * sz), int(1.6 * sz), sz))
            pygame.draw.circle(world, (235, 235, 235),
                               (int(fx_ + 0.8 * sz), int(fy_ - 1.75 * sz)), max(1, sz // 3))
        elif cls == "smuggler":   # deck of stacked containers + bridge aft
            cols = [(200, 80, 60), (60, 120, 180), (210, 170, 60), (80, 150, 90)]
            for k, x0 in enumerate(range(int(L - 14), int(-L + 12), -11)):
                for side in (-1, 1):
                    box = [W(x0 + dx, side * (B * 0.5) + dy) for dx, dy in
                           ((4, 3.5), (-4, 3.5), (-4, -3.5), (4, -3.5))]
                    pygame.draw.polygon(world, cols[(k + (side > 0)) % 4], box)
                    pygame.draw.polygon(world, OUTLINE, box, 1)
            bridge = [W(lx, ly) for lx, ly in ((-L + 10, B * 0.8), (-L + 2, B * 0.8),
                                                (-L + 2, -B * 0.8), (-L + 10, -B * 0.8))]
            pygame.draw.polygon(world, (225, 225, 215), bridge)
            pygame.draw.polygon(world, OUTLINE, bridge, 1)
        elif cls == "skiff":
            pygame.draw.circle(world, (200, 200, 205), [int(v) for v in W(1, 0)], 2)  # console
            gx, gy = W(4, 0)                                        # 12.7 mm on a pintle
            pygame.draw.line(world, OUTLINE, (gx, gy),
                             P(s["x"] + 4 * math.cos(s["heading"]) + 7 * math.cos(tb),
                               s["y"] + 4 * math.sin(s["heading"]) + 7 * math.sin(tb)), 1)
            pygame.draw.rect(world, (30, 30, 34), (*[int(v) for v in W(-L - 1, 0)], 2, 2))
            if math.hypot(s["vx"], s["vy"]) > 8.0:                  # rooster tail spray
                for k in range(3):
                    c = W(-L - 3 - 3 * k, 0)
                    pygame.draw.circle(fx, (235, 245, 255, 150 - 40 * k),
                                       [int(v) for v in c], 2 + k)
        else:
            # superstructure + fore / aft turrets (both follow the same bearing)
            bridge = [W(lx, ly) for lx, ly in ((5, 5), (-5, 5), (-5, -5), (5, -5))]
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
        if cls == "skiff" and not self.skiff_labels:
            return
        self._fonts()
        top = max(40, int((L + 12) * scale + 12))   # big hulls: bars above the bow
        bw, bx, by = 44, int(x - 22), int(y - top)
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
        tubes = s.get("tubes")
        if tubes:   # torpedo tubes: one pip each, bright = loaded
            step = min(7, max(3, bw // len(tubes)))      # 狗子号 v2: 10 tubes fit
            for n, left in enumerate(tubes):
                pc = (235, 240, 245) if left <= 0 else (70, 70, 80)
                pygame.draw.rect(world, pc, (bx + 1 + n * step, by + 12, step - 2, 3))
        cmax = float(stats.get("cargo", 0.0) or 0.0)
        if cmax > 0 and s.get("cargo") is not None:   # cargo hold: crate + bar
            cf = max(0.0, s["cargo"] / cmax)
            pygame.draw.rect(world, CARGO_COLOR, (bx - 8, by + 11, 5, 5))
            pygame.draw.rect(world, (90, 60, 30), (bx - 8, by + 11, 5, 5), 1)
            pygame.draw.rect(world, (40, 40, 40), (bx, by + 12, bw, 3))
            pygame.draw.rect(world, CARGO_COLOR, (bx, by + 12, int(bw * cf), 3))
            if s.get("healed"):   # heal beams to the allies being patched up
                for o in self.ticks[self.i]["ships"]:
                    if o["agent"] == s["agent"] or o["dead"]:
                        continue
                    if ((agents.get(o["agent"]) or {}).get("team", -1)
                            != (agents.get(s["agent"]) or {}).get("team", -2)):
                        continue
                    d = math.hypot(o["x"] - s["x"], o["y"] - s["y"])
                    if d <= float(stats.get("heal_radius", 0.0)):
                        pygame.draw.line(fx, HEAL_COLOR + (150,), (x, y), P(o["x"], o["y"]), 2)
        _text(world, self._small, f"{math.ceil(s['hp'])}/{int(maxhp)}",
              (x, by - 8), (235, 240, 245))
        name = self._label(s["agent"], agents)
        if name:
            _text(world, self._cjk if not name.isascii() else self._font, name,
                  (x, by - 22), color)
        kn = math.hypot(s["vx"], s["vy"]) * M_PER_PX * KN_PER_MS
        low = max(30, int((L + 12) * scale + 4))
        _text(world, self._small, f"{kn:4.1f} kn", (x, y + low), (190, 210, 225))
        # damaged parts under the speed readout
        for n, (part, left) in enumerate(sorted((s.get("parts") or {}).items())):
            col = (120, 180, 255) if part == "flooding" else (255, 150, 90)
            _text(world, self._small, f"{PART_LABEL.get(part, part)} {left:.0f}s",
                  (x, y + low + 13 + 12 * n), col)
        if (s.get("parts") or {}).get("flooding"):
            r = _rng(self._vi, 77)
            for _ in range(5):   # water pouring in
                bx, by_ = x + (r.random() - 0.5) * 26, y + (r.random() - 0.5) * 14
                pygame.draw.circle(fx, (120, 180, 255, 170), (int(bx), int(by_)), 2)

    @staticmethod
    def _sub_vis(s) -> float:
        """How much of the submarine shows: 1 surfaced, ~0.22 submerged,
        blending during the 5 s dive / surface switch."""
        dive = float(s.get("dive", 0.0) or 0.0)
        f = min(1.0, dive / 5.0)
        if s.get("submerged"):
            return 0.22
        if s.get("dive_dir") == 1:      # diving: fading out
            return 0.22 + 0.78 * f
        if s.get("dive_dir") == -1:     # surfacing: coming up
            return 1.0 - 0.78 * f
        return 1.0

    def _draw_submarine(self, world, fx, s, pts, ch, shh, L, B, tb, P, t_now):
        """猫猫号: black teardrop hull with a sail that has cat ears and a
        periscope (along the torpedo bearing); submerged only a faint
        shadow with bubbles; a pulsing ring while the nuke is prepared."""
        team = self._col(s["agent"], (200, 200, 200))
        vis = self._sub_vis(s)

        def W(lx, ly):
            return P(s["x"] + lx * ch - ly * shh, s["y"] + lx * shh + ly * ch)

        a = int(255 * vis)
        hull = SUB_HULL if vis >= 0.99 else (40, 70, 95)
        pygame.draw.polygon(fx, hull + (a,), pts)
        pygame.draw.polygon(fx, team + (max(60, a),), pts, 1)
        if vis > 0.5:
            sa = int(255 * (vis - 0.5) / 0.5)
            # sail (conning tower) a bit forward of the middle, with cat ears
            sail = [W(lx, ly) for lx, ly in ((10, 4.2), (-4, 4.2), (-7, 0), (-4, -4.2),
                                             (10, -4.2), (13, 0))]
            pygame.draw.polygon(fx, (44, 46, 54, sa), sail)
            pygame.draw.polygon(fx, team + (sa,), sail, 1)
            for side in (1, -1):         # 猫耳: two little triangles on the sail
                ear = [W(7, side * 1.0), W(3, side * 6.5), W(0, side * 1.2)]
                pygame.draw.polygon(fx, (60, 62, 72, sa), ear)
                pygame.draw.polygon(fx, (255, 170, 200, sa), ear, 1)
            # periscope / torpedo bearing
            px0, py0 = P(s["x"] + 4 * ch, s["y"] + 4 * shh)
            px1, py1 = P(s["x"] + 4 * ch + 9 * math.cos(tb), s["y"] + 4 * shh + 9 * math.sin(tb))
            pygame.draw.line(fx, (200, 205, 215, sa), (px0, py0), (px1, py1), 1)
            # rear fins
            for side in (1, -1):
                fin = [W(-L + 2, side * B * 0.3), W(-L - 4, side * (B + 3)),
                       W(-L - 6, side * B * 0.2)]
                pygame.draw.polygon(fx, (40, 42, 50, sa), fin)
        if vis < 0.99:                   # under water: bubbles trailing behind
            r = _rng(self._vi // 3, sum(map(ord, s["agent"])))
            for n in range(7):
                ph = (t_now * 0.8 + n / 7) % 1.0
                bx, by = W(-L - 4 - 30 * ph + (r.random() - 0.5) * 6, (r.random() - 0.5) * 8)
                pygame.draw.circle(fx, (200, 230, 255, int(150 * (1 - ph))),
                                   (int(bx), int(by)), 1 + int(2 * ph), 1)
        x, y = P(s["x"], s["y"])
        if float(s.get("nuke_prep", 0.0) or 0.0) > 0.0:   # launch preparation
            pul = 0.5 + 0.5 * math.sin(t_now * 8)
            pygame.draw.circle(fx, (255, 220, 40, int(120 + 100 * pul)), (int(x), int(y)),
                               int(L + 10 + 6 * pul), 2)
            top_ = max(40, int((L + 12) * self._scale + 12))
            _trefoil(fx, (int(x + 34), int(y - top_ + 2)), 8, (255, 220, 40, 255))
        # HP bar / name / speed like the other ships (fainter under water)
        self._fonts()
        agents = self.replay.get("agents", {})
        maxhp = float(agents.get(s["agent"], {}).get("stats", {}).get("max_hp", 1.0)) or 1.0
        frac = max(0.0, s["hp"] / maxhp)
        top = max(40, int((L + 12) * self._scale + 12))
        bw, bx, by = 44, int(x - 22), int(y - top)
        pygame.draw.rect(world, (40, 40, 40), (bx, by, bw, 5))
        pygame.draw.rect(world, team if frac > 0.3 else (255, 80, 60), (bx, by, int(bw * frac), 5))
        pygame.draw.rect(world, OUTLINE, (bx, by, bw, 5), 1)
        tubes = s.get("tubes") or []
        for n, left in enumerate(tubes):   # 16 tube pips, bright = loaded
            pc = (235, 240, 245) if left <= 0 else (70, 70, 80)
            pygame.draw.rect(world, pc, (bx + n * 3, by + 7, 2, 3))
        _text(world, self._small, f"{math.ceil(s['hp'])}/{int(maxhp)}", (x, by - 8),
              (235, 240, 245))
        name = self._label(s["agent"], agents)
        if name:
            _text(world, self._cjk if not name.isascii() else self._font, name,
                  (x, by - 22), team)
        kn = math.hypot(s["vx"], s["vy"]) * M_PER_PX * KN_PER_MS
        low = max(30, int((L + 12) * self._scale + 4))
        tag = "SUBMERGED" if s.get("submerged") else (
            "DIVING" if s.get("dive_dir") == 1 else "SURFACING" if s.get("dive_dir") == -1
            else "")
        _text(world, self._small, f"{kn:4.1f} kn {tag}".strip(), (x, y + low), (190, 210, 225))

    def _draw_nukes(self, fx, P, scale):
        """核爆: white flash, an expanding shock ring out to the blast radius,
        a fireball and a rising mushroom cloud."""
        for j in range(max(0, self.i - NUKE_TICKS), self.i + 1):
            for ev in self.ticks[j]["events"]:
                if ev["type"] != "nuke_detonation":
                    continue
                age = self._vi - j
                if age > NUKE_TICKS:
                    continue
                f = age / NUKE_TICKS
                x, y = P(ev["x"], ev["y"])
                R = float(ev.get("radius", 250.0)) * scale
                KR = float(ev.get("kill_radius", 0.0) or 0.0) * scale
                if age < 4:                              # blinding flash
                    pygame.draw.circle(fx, (255, 255, 240, 230 - 50 * age), (int(x), int(y)),
                                       int(R * (0.4 + 0.2 * age)))
                ring = min(1.0, age / 12.0)              # shock ring
                if KR > 0 and age < 60:                   # sure-kill zone (100 % max HP)
                    pygame.draw.circle(fx, (255, 60, 40, int(90 * (1 - age / 60))),
                                       (int(x), int(y)), int(KR * min(1.0, age / 8.0)))
                    pygame.draw.circle(fx, (255, 90, 60, int(200 * (1 - age / 60))),
                                       (int(x), int(y)), int(KR * min(1.0, age / 8.0)), 2)
                if age < 26:
                    pygame.draw.circle(fx, (255, 250, 230, int(220 * (1 - age / 26))),
                                       (int(x), int(y)), int(R * ring), 3)
                    pygame.draw.circle(fx, (255, 140, 60, int(60 * (1 - age / 26))),
                                       (int(x), int(y)), int(R * ring))
                fb = int((KR or R * 0.6) * 0.45 * (1 - 0.5 * f))   # fireball
                pygame.draw.circle(fx, (255, 120, 40, int(230 * (1 - f))), (int(x), int(y)), fb)
                pygame.draw.circle(fx, (255, 230, 140, int(220 * (1 - f))), (int(x), int(y)),
                                   max(2, fb // 2))
                Rm = KR * 1.6 if KR > 0 else R           # mushroom sized like v1
                rise = Rm * 0.9 * min(1.0, age / 40.0)   # mushroom: stem + cap
                stem_w = max(3, int(Rm * 0.08))
                pygame.draw.line(fx, (150, 130, 120, int(200 * (1 - f))), (x, y),
                                 (x, y - rise), stem_w)
                cap = int(Rm * 0.18 + Rm * 0.25 * min(1.0, age / 40.0))
                r = _rng(ev.get("id", 0), 3)
                for n in range(14):
                    ang = n / 14 * 6.283
                    cx = x + math.cos(ang) * cap * 0.8 + (r.random() - 0.5) * 6
                    cy = y - rise + math.sin(ang) * cap * 0.35 + (r.random() - 0.5) * 6
                    pygame.draw.circle(fx, (185, 160, 140, int(190 * (1 - f))),
                                       (int(cx), int(cy)), int(cap * 0.45))
                pygame.draw.circle(fx, (255, 170, 90, int(150 * (1 - f))),
                                   (int(x), int(y - rise)), int(cap * 0.5))

    def _draw_emps(self, fx, P, scale):
        """EMP pulse: a white flash, blue / white rings racing out to the
        pulse radius, and lightning crackle inside it."""
        for j in range(max(0, self.i - EMP_TICKS), self.i + 1):
            for ev in self.ticks[j]["events"]:
                if ev["type"] != "emp_detonation":
                    continue
                age = self._vi - j
                if age > EMP_TICKS:
                    continue
                f = age / EMP_TICKS
                x, y = P(ev["x"], ev["y"])
                R = float(ev.get("radius", 300.0)) * scale
                if age < 4:
                    pygame.draw.circle(fx, (235, 245, 255, 200 - 45 * age), (int(x), int(y)),
                                       int(R * 0.25 * (1 + age)))
                for k, (col, w_) in enumerate((((255, 255, 255), 3), (EMP_BLUE, 4),
                                               ((170, 220, 255), 2))):
                    rr = min(1.0, max(0.0, (age - 4 * k) / 16.0))
                    if rr <= 0.0:
                        continue
                    pygame.draw.circle(fx, col + (int(230 * (1 - f)),), (int(x), int(y)),
                                       max(2, int(R * rr)), w_)
                pygame.draw.circle(fx, EMP_BLUE + (int(45 * (1 - f)),), (int(x), int(y)),
                                   int(R * min(1.0, age / 16.0)))
                r = _rng(ev.get("id", 0), age // 2)       # lightning crackle
                for n in range(6):
                    a0 = r.random() * 6.283
                    pts = [(x, y)]
                    for q in range(1, 5):
                        rad = R * min(1.0, age / 16.0) * q / 4
                        a0 += (r.random() - 0.5) * 0.6
                        pts.append((x + math.cos(a0) * rad, y + math.sin(a0) * rad))
                    pygame.draw.lines(fx, (220, 240, 255, int(200 * (1 - f))), False, pts, 1)

    def _draw_emp_mark(self, fx, s, P, scale, t_now):
        """A ship disabled by an EMP: a crackling blue ring around it, little
        sparks, and "EMP 12s" under the hull."""
        x, y = P(s["x"], s["y"])
        agents = self.replay.get("agents", {})
        L = float(agents.get(s["agent"], {}).get("stats", {}).get("draw_half_len", 20.0))
        rr = int(L * scale + 12)
        pul = 0.5 + 0.5 * math.sin(t_now * 10)
        pygame.draw.circle(fx, EMP_BLUE + (int(110 + 100 * pul),), (int(x), int(y)), rr, 2)
        r = _rng(self._vi // 2, sum(map(ord, s["agent"])))
        for _ in range(5):
            a = r.random() * 6.283
            px, py = x + math.cos(a) * rr, y + math.sin(a) * rr
            qx, qy = px + (r.random() - 0.5) * 10, py + (r.random() - 0.5) * 10
            pygame.draw.line(fx, (230, 245, 255, 230), (px, py), (qx, qy), 1)
        self._fonts()
        _text(fx, self._small, f"EMP {float(s['emp']):.0f}s", (x, y + rr + 8),
              (150, 200, 255))

    def _nuke_alert(self, tick) -> bool:
        return (any(float(s.get("nuke_prep", 0.0) or 0.0) > 0 for s in tick["ships"])
                or any(m.get("kind") == "nuke" for m in tick.get("missiles", ())))

    def _label(self, agent: str, agents: dict, fallback: str = "") -> str:
        """Ship label: its name, else the class display name (non-patrol
        classes; ASCII name if no CJK font), else ``fallback``."""
        self._fonts()
        info = agents.get(agent) or {}
        if info.get("name"):
            return info["name"]
        if ship_class(agents, agent) != "patrol":
            cn = info.get("class_name") or ""
            if cn and (cn.isascii() or self._has_cjk):
                return cn
            return info.get("class_en") or ship_class(agents, agent)
        return fallback

    def _draw_cruiser_deck(self, world, s, color, W, L, B, tb, P, stats):
        """小狗子号: long superstructure with a mast, ONE single 76 mm mount
        forward, and six torpedo tube marks (bright = loaded)."""
        dark = tuple(int(c * 0.62) for c in color)
        sup = [W(8, B * 0.55), W(-16, B * 0.55), W(-20, 0), W(-16, -B * 0.55), W(8, -B * 0.55)]
        pygame.draw.polygon(world, dark, sup)
        pygame.draw.polygon(world, OUTLINE, sup, 1)
        pygame.draw.line(world, OUTLINE, W(-2, 0), W(-10, 0), 2)          # mast / funnel
        pygame.draw.circle(world, OUTLINE, [int(v) for v in W(-4, 0)], 2)
        mount = float((stats.get("gun_mounts") or [18.0])[0])
        h = s["heading"]
        mx = s["x"] + mount * math.cos(h)
        my = s["y"] + mount * math.sin(h)
        c0 = P(mx, my)
        pygame.draw.line(world, OUTLINE, c0, P(mx + 14 * math.cos(tb), my + 14 * math.sin(tb)), 2)
        pygame.draw.circle(world, OUTLINE, (int(c0[0]), int(c0[1])), 4)
        pygame.draw.circle(world, dark, (int(c0[0]), int(c0[1])), 2)
        hl = float(stats.get("hull_half_len", L))
        hb = float(stats.get("hull_beam", B))
        tubes = s.get("tubes") or []
        for n, a_deg in enumerate(stats.get("torpedo_tubes") or ()):
            a = math.radians(a_deg)
            lx, ly = math.cos(a) * hl * 0.8, math.sin(a) * hb * 0.8
            ex, ey = lx + math.cos(a) * 5, ly + math.sin(a) * 5
            loaded = n >= len(tubes) or tubes[n] <= 0.0
            col = (235, 240, 245) if loaded else (60, 60, 70)
            pygame.draw.line(world, col, W(lx, ly), W(ex, ey), 2)

    def _draw_destroyer_deck(self, world, fx, s, color, W, L, B, tb, P, stats, t_now):
        """柯基号: low superstructure with a corgi-head mast (two perky
        triangular ears + a snout, facing the bow), 76 mm mounts fore and aft,
        a quad torpedo launcher per beam, a CIWS dome aft, depth-charge racks
        at the stern and a
        pulsing sonar dome while its active ping still reveals."""
        dark = tuple(int(c * 0.62) for c in color)
        sup = [W(6, B * 0.6), W(-10, B * 0.6), W(-13, 0), W(-10, -B * 0.6), W(6, -B * 0.6)]
        pygame.draw.polygon(world, dark, sup)
        pygame.draw.polygon(world, OUTLINE, sup, 1)
        # corgi head on the mast: face, snout toward the bow, two ears
        fur = (214, 150, 80)
        head = [W(2, 2.6), W(-3, 2.6), W(-3, -2.6), W(2, -2.6)]
        pygame.draw.polygon(world, fur, head)
        snout = [W(2, 1.4), W(6, 0.8), W(6, -0.8), W(2, -1.4)]
        pygame.draw.polygon(world, (240, 225, 200), snout)
        pygame.draw.circle(world, (30, 25, 25), [int(v) for v in W(6.2, 0)], 1)
        for side in (1, -1):
            ear = [W(-1, side * 2.4), W(-4.5, side * 4.8), W(-3.5, side * 1.2)]
            pygame.draw.polygon(world, fur, ear)
            pygame.draw.polygon(world, OUTLINE, ear, 1)
        # 76 mm mounts (fore + aft), all on the gun bearing
        h = s["heading"]
        for mount in (stats.get("gun_mounts") or [14.0]):
            mount = float(mount)
            mx = s["x"] + mount * math.cos(h)
            my = s["y"] + mount * math.sin(h)
            c0 = P(mx, my)
            pygame.draw.line(world, OUTLINE, c0,
                             P(mx + 11 * math.cos(tb), my + 11 * math.sin(tb)), 2)
            pygame.draw.circle(world, OUTLINE, (int(c0[0]), int(c0[1])), 3)
        # torpedo launchers: one quad (or single) box per beam, a tick per
        # tube pointing out along its bearing (bright = loaded)
        hl = float(stats.get("hull_half_len", L))
        hb = float(stats.get("hull_beam", B))
        tubes = s.get("tubes") or []
        for n, a_deg in enumerate(stats.get("torpedo_tubes") or ()):
            a = math.radians(a_deg)
            side = 1.0 if a_deg > 0 else -1.0
            lx = -4.0 + 1.6 * math.cos(a) * 3.0       # tubes fan fore / aft along the beam
            ly = side * hb * 0.7
            ex, ey = lx + math.cos(a) * 3.0, ly + math.sin(a) * 3.0
            loaded = n >= len(tubes) or tubes[n] <= 0.0
            col = (235, 240, 245) if loaded else (60, 60, 70)
            pygame.draw.line(world, col, W(lx, ly), W(ex, ey), 2)
        # CIWS dome on the after deckhouse
        if int(stats.get("ciws", 0) or 0) > 0:
            pygame.draw.circle(world, (230, 232, 236), [int(v) for v in W(-9.5, 0)], 2)
            pygame.draw.circle(world, OUTLINE, [int(v) for v in W(-9.5, 0)], 2, 1)
        # depth-charge racks at the stern (bright = ready)
        ready = float(s.get("dc_cd", 0.0) or 0.0) <= 0.0
        for side in (1, -1):
            pygame.draw.line(world, (235, 235, 210) if ready else (70, 70, 70),
                             W(-hl + 3, side * hb * 0.45), W(-hl + 9, side * hb * 0.45), 2)
        # sonar dome under the bow pulses while the ping reveals
        if float(s.get("ping_t", 0.0) or 0.0) > 0.0:
            pulse = 0.5 + 0.5 * math.sin(t_now * 12.0)
            pygame.draw.circle(fx, SONAR_COLOR + (int(120 + 120 * pulse),),
                               [int(v) for v in W(hl * 0.6, 0)], 3)

    def _draw_asw(self, fx, tick, P, scale):
        """Active-sonar pings (an expanding ring out to their range),
        depth charges sinking / rockets in flight, and their bursts."""
        dt_cfg = float(self.cfg.get("dt") or 0.1)
        for j, k, ev, age in self._recent(PING_TICKS):
            if ev["type"] != "ping":
                continue
            f = age / PING_TICKS
            x, y = P(ev["x"], ev["y"])
            rr = float(ev.get("range", 800.0)) * scale * min(1.0, f * 1.4)
            if rr > 2:
                pygame.draw.circle(fx, SONAR_COLOR + (int(200 * (1 - f)),),
                                   (int(x), int(y)), int(rr), 2)
                pygame.draw.circle(fx, SONAR_COLOR + (int(90 * (1 - f)),),
                                   (int(x), int(y)), max(1, int(rr * 0.8)), 1)
            if age < PING_TICKS // 2:
                self._ring_label(fx, x, y, max(rr, 30.0), "PING", SONAR_COLOR)
        for c in tick.get("charges", ()):
            if c["kind"] == "bomb":              # 攻击机 bomb falling: shrinking shadow
                x, y = P(c["x"], c["y"])
                f = max(0.0, min(1.0, c["t_left"] / float(self.cfg.get("plane_bomb_fuse", 1.0))))
                pygame.draw.circle(fx, (20, 20, 24, 120), (int(x), int(y)), int(2 + 5 * f))
                pygame.draw.circle(fx, (40, 40, 46, 255), (int(x - 4 * f), int(y - 10 * f)), 3)
                continue
            if c["kind"] in ("depth_charge", "air_dc"):   # a dark can sinking, bubbles
                x, y = P(c["x"], c["y"])
                pygame.draw.circle(fx, (30, 35, 40, 220), (int(x), int(y)), 3)
                pygame.draw.circle(fx, (220, 235, 250, 120), (int(x), int(y)), 6, 1)
            else:                               # rocket pattern in flight
                fuse = max(1e-6, math.hypot(c["x"] - c["sx"], c["y"] - c["sy"])
                           / float(self.cfg.get("rocket_speed", 200.0)))
                p = 1.0 - max(0.0, min(1.0, c["t_left"] / fuse))
                for n in range(5):
                    ox = (n - 2) * 4.0
                    rx = c["sx"] + (c["x"] - c["sx"]) * p + ox
                    ry = c["sy"] + (c["y"] - c["sy"]) * p + 18.0 * math.sin(p * math.pi)
                    px, py = P(rx, ry)
                    pygame.draw.circle(fx, (255, 220, 150, 230), (int(px), int(py)), 2)
        # anti-torpedo decoys (pulsing yellow buoys) + anti-torpedo torpedoes
        t_now = float(tick.get("t", 0.0))
        for dc in tick.get("decoys", ()):
            x, y = P(dc["x"], dc["y"])
            pulse = 0.5 + 0.5 * math.sin(t_now * 8.0 + dc["id"])
            pygame.draw.circle(fx, (255, 215, 80, 230), (int(x), int(y)), 3)
            pygame.draw.circle(fx, (255, 215, 80, int(60 + 90 * pulse)), (int(x), int(y)),
                               max(4, int(float(dc.get("r", 45.0)) * scale)), 1)
        for at in tick.get("atts", ()):
            x, y = P(at["x"], at["y"])
            pygame.draw.circle(fx, (120, 255, 170, 240), (int(x), int(y)), 2)
            pygame.draw.circle(fx, (120, 255, 170, 90), (int(x), int(y)), 5, 1)
        for j, k, ev, age in self._recent(SPLASH_TICKS * 2):
            if ev["type"] in ("att_kill", "att_miss") or (
                    ev["type"] == "torpedo_end" and ev.get("reason") == "decoy"):
                f = age / (SPLASH_TICKS * 2)
                x, y = P(ev["x"], ev["y"])
                col = (120, 255, 170) if ev["type"] != "torpedo_end" else (255, 215, 80)
                ok = ev["type"] != "att_miss"
                pygame.draw.circle(fx, col + (int(220 * (1 - f)),), (int(x), int(y)),
                                   max(2, int((6 + 18 * f) * (1.0 if ok else 0.5))), 2)
                if ok and age < SPLASH_TICKS:
                    self._ring_label(fx, x, y, 14.0, "DECOY" if ev["type"] == "torpedo_end"
                                     else "TORP KILL", col)
        for j, k, ev, age in self._recent(SPLASH_TICKS * 2):
            if ev["type"] == "bomb_burst":       # bomb: fireball on a hull, else a splash
                f = age / (SPLASH_TICKS * 2)
                x, y = P(ev["x"], ev["y"])
                if ev.get("hit"):
                    pygame.draw.circle(fx, (255, 150, 50, int(230 * (1 - f))), (int(x), int(y)),
                                       int(6 + 20 * f))
                    pygame.draw.circle(fx, (255, 240, 170, int(250 * (1 - f))), (int(x), int(y)),
                                       int(3 + 8 * f))
                    if age < SPLASH_TICKS:
                        self._ring_label(fx, x, y, 22.0, "BOMB", (255, 190, 90))
                else:
                    hgt = 16 * math.sin(min(1.0, f * 2.0) * math.pi)
                    pygame.draw.ellipse(fx, (240, 248, 255, int(220 * (1 - f))),
                                        (x - 4, y - hgt - 2, 8, hgt + 4))
                continue
            if ev["type"] not in ("depth_charge_burst", "asw_rocket_burst", "air_dc_burst"):
                continue
            f = age / (SPLASH_TICKS * 2)
            x, y = P(ev["x"], ev["y"])
            rad = float(ev.get("radius", 50.0)) * scale
            hit = bool(ev.get("hit"))
            pygame.draw.circle(fx, (235, 245, 255, int(200 * (1 - f))), (int(x), int(y)),
                               max(2, int(rad * (0.3 + 0.9 * f))), 2)
            r = _rng(j, k)
            spots = 6 if ev["type"] == "asw_rocket_burst" else 1
            for _ in range(spots):     # white water columns
                ang, dd = r.random() * 6.283, r.random() * rad * (0.0 if spots == 1 else 0.8)
                cx, cy = x + math.cos(ang) * dd, y + math.sin(ang) * dd
                hgt = (14 if spots == 1 else 7) * math.sin(min(1.0, f * 2.0) * math.pi)
                pygame.draw.ellipse(fx, (240, 248, 255, int(220 * (1 - f))),
                                    (cx - 3, cy - hgt - 2, 6, hgt + 4))
            if hit and age < 4:
                pygame.draw.circle(fx, (255, 200, 120, 200), (int(x), int(y)), 6)

    def _draw_battleship_deck(self, world, s, color, W, L, B, tb, P, stats):
        """狗子号 (v2 万金油 hull, 60 x 17): tower superstructure + funnel
        amidships flanked by the 64-cell VLS (2 rows of 16 along each beam),
        2 big missile launchers forward of the bridge, 4 triple 406 mm turrets
        (2 fore, 2 aft, all on the main battery bearing), 6 twin 152 mm mounts
        on the beams, 12 CIWS, 10 torpedo tubes (5 per beam) and an (empty)
        helicopter deck at the stern. Older replays (44 x 13 hull) scale."""
        dark = tuple(int(c * 0.6) for c in color)
        k = L / 60.0                                       # v1 replays: smaller hull
        sup = [W(16 * k, B * 0.42), W(-14 * k, B * 0.42), W(-18 * k, 0),
               W(-14 * k, -B * 0.42), W(16 * k, -B * 0.42)]
        pygame.draw.polygon(world, dark, sup)
        pygame.draw.polygon(world, OUTLINE, sup, 1)
        tower = [W(12 * k, 4), W(4 * k, 4), W(4 * k, -4), W(12 * k, -4)]
        pygame.draw.polygon(world, tuple(int(c * 0.45) for c in color), tower)
        pygame.draw.circle(world, (60, 60, 66), [int(v) for v in W(-6 * k, 0)], 4)   # funnel
        pygame.draw.circle(world, OUTLINE, [int(v) for v in W(-6 * k, 0)], 4, 1)
        cells = int(stats.get("vls_cells", 0) or 0)
        if cells >= 8:                                     # VLS: 2 strips of 2 rows
            per_row = cells // 4
            vc = tuple(int(c * 0.5) for c in color)
            for sgn in (1.0, -1.0):
                for row in range(2):
                    for n in range(per_row):
                        x0 = (-13 + 26 * n / max(per_row - 1, 1)) * k
                        c = W(x0, sgn * (B * 0.52 + row * 2.2))
                        pygame.draw.rect(world, vc, (int(c[0]) - 1, int(c[1]) - 1, 2, 2))
        if stats.get("big_launchers"):                     # helicopter deck (v2)
            deck = [W(-45, B * 0.62), W(-L + 1, B * 0.55), W(-L + 1, -B * 0.55),
                    W(-45, -B * 0.62)]
            pygame.draw.polygon(world, (62, 66, 70), deck)
            pygame.draw.polygon(world, (230, 230, 230), deck, 1)
            hc = W(-52, 0)
            pygame.draw.circle(world, (235, 225, 120), [int(v) for v in hc], 5, 1)
            for ly in (2.5, -2.5):                                     # "H"
                pygame.draw.line(world, (240, 240, 240), W(-49, ly), W(-55, ly), 1)
            pygame.draw.line(world, (240, 240, 240), W(-52, 2.5), W(-52, -2.5), 1)
        for sgn in (1.0, -1.0) if stats.get("big_launchers") else ():   # big launchers
            box = [W(22 * k, sgn * 2), W(17 * k, sgn * 2), W(17 * k, sgn * 7),
                   W(22 * k, sgn * 7)]
            pygame.draw.polygon(world, (70, 72, 78), box)
            pygame.draw.polygon(world, OUTLINE, box, 1)
        h = s["heading"]
        for mount in stats.get("gun_mounts") or (44.0, 29.0, -22.0, -36.0):
            mx = s["x"] + mount * math.cos(h)
            my = s["y"] + mount * math.sin(h)
            c0 = P(mx, my)
            for side in (-2.5, 0.0, 2.5):     # three barrels
                sx_, sy_ = mx - math.sin(tb) * side, my + math.cos(tb) * side
                pygame.draw.line(world, OUTLINE, P(sx_, sy_),
                                 P(sx_ + 16 * math.cos(tb), sy_ + 16 * math.sin(tb)), 2)
            pygame.draw.circle(world, OUTLINE, (int(c0[0]), int(c0[1])), 6)
            pygame.draw.circle(world, dark, (int(c0[0]), int(c0[1])), 4)
        sec = stats.get("secondary") or {}
        for al, ac in sec.get("mounts") or ():
            c = W(al, ac * 0.92)
            pygame.draw.circle(world, OUTLINE, (int(c[0]), int(c[1])), 2)
        ciws = ((22.0, 10.0), (-22.0, 10.0), (50.0, 6.0), (-40.0, 11.0),
                (36.0, 11.0), (-30.0, 12.0))
        n_ciws = int(stats.get("ciws", 4) or 0)
        for al, ac in ciws[:max(1, n_ciws // 2)]:          # CIWS, mirrored per beam
            for sgn in (1.0, -1.0):
                c = W(al * k, sgn * ac * k)
                pygame.draw.circle(world, (230, 232, 236), (int(c[0]), int(c[1])), 1)
        for al, ac in stats.get("mg_mounts") or ():          # heavy MGs on the deck edge
            c = W(al * k, ac * 0.95)
            e = W(al * k, ac * 0.95 + (2.5 if ac > 0 else -2.5))
            pygame.draw.line(world, (25, 25, 28), c, e, 1)
            pygame.draw.circle(world, (95, 98, 104), [int(v) for v in c], 1)
        tubes = s.get("tubes") or []
        hb = float(stats.get("hull_beam", B))
        for n, a_deg in enumerate(stats.get("torpedo_tubes") or ()):
            a = math.radians(a_deg)
            sgn = 1.0 if a_deg > 0 else -1.0
            lx, ly = (math.cos(a) * 24.0 - 30.0) * k, sgn * hb * 0.85
            loaded = n >= len(tubes) or tubes[n] <= 0.0
            col = (235, 240, 245) if loaded else (60, 60, 70)
            ex, ey = lx + math.cos(a) * 5, ly + math.sin(a) * 5
            pygame.draw.line(world, col, W(lx, ly), W(ex, ey), 2)

    def _ring_label(self, fx, x, y, rr, text, col, low=False):
        """Small label on a range ring, at the first point of the ring (from
        the top, or the bottom with ``low``) that is on screen, so a ring that
        is mostly off-screen still says what it is."""
        font = getattr(self, "_ring_font", None)
        if font is None:
            font = self._ring_font = pygame.font.SysFont("Menlo", 11)
        img = font.render(text, True, col)
        img.set_alpha(200)
        w, h = fx.get_width(), fx.get_height()
        start = 1.5708 if not low else -1.5708            # screen up / down
        for k in range(36):
            for sgn in (1, -1):
                a = start + sgn * k * 0.0873               # 5 degree steps both ways
                px, py = x + math.cos(a) * rr, y - math.sin(a) * rr
                if 4 <= px <= w - img.get_width() - 4 and 30 <= py <= h - 40:
                    fx.blit(img, (int(px) + 3, int(py) - img.get_height() - 1))
                    return

    def _draw_steam_deck(self, world, fx, s, color, W, L, B, tb, P, stats, t_now):
        """蒸汽战列舰 (1890s pre-dreadnought): dark hull, 2 twin 305 mm turrets
        fore / aft on the main battery bearing, 2 tall funnels trailing coal
        smoke, a central superstructure with 2 masts, 3 casemate 152 mm guns
        per side pointing out of the hull."""
        wood = (150, 128, 96)
        deck = [W(L - 8, B * 0.7), W(-L + 8, B * 0.7), W(-L + 8, -B * 0.7), W(L - 8, -B * 0.7)]
        pygame.draw.polygon(world, wood, deck)
        sup = [W(14, B * 0.55), W(-14, B * 0.55), W(-14, -B * 0.55), W(14, -B * 0.55)]
        pygame.draw.polygon(world, (70, 70, 74), sup)
        pygame.draw.polygon(world, OUTLINE, sup, 1)
        for mx in (16.0, -16.0):                     # masts with fighting tops
            c = W(mx, 0)
            pygame.draw.circle(world, (45, 40, 35), (int(c[0]), int(c[1])), 3)
        # casemates: 3 short barrels per side, square to the hull
        sec = stats.get("secondary") or {}
        for al, ac in sec.get("mounts") or ():
            sgn = 1.0 if ac > 0 else -1.0
            pygame.draw.line(world, OUTLINE, W(al, ac * 0.85), W(al, ac * 0.85 + sgn * 7), 2)
            c = W(al, ac * 0.8)
            pygame.draw.circle(world, (55, 55, 60), (int(c[0]), int(c[1])), 2)
        # 2 twin turrets fore / aft
        h = s["heading"]
        for mount in stats.get("gun_mounts") or (25.0, -25.0):
            mx = s["x"] + mount * math.cos(h)
            my = s["y"] + mount * math.sin(h)
            c0 = P(mx, my)
            for side in (-2.0, 2.0):                 # two barrels
                sx_, sy_ = mx - math.sin(tb) * side, my + math.cos(tb) * side
                pygame.draw.line(world, OUTLINE, P(sx_, sy_),
                                 P(sx_ + 14 * math.cos(tb), sy_ + 14 * math.sin(tb)), 3)
            pygame.draw.circle(world, OUTLINE, (int(c0[0]), int(c0[1])), 7)
            pygame.draw.circle(world, (85, 85, 92), (int(c0[0]), int(c0[1])), 5)
        # 2 tall funnels + coal smoke drifting aft
        r = _rng(1, sum(map(ord, s["agent"])))
        for fx_l in (6.0, -6.0):
            c = W(fx_l, 0)
            pygame.draw.ellipse(world, (35, 32, 30),
                                (int(c[0]) - 4, int(c[1]) - 4, 8, 8))
            pygame.draw.ellipse(world, (180, 60, 40),
                                (int(c[0]) - 4, int(c[1]) - 4, 8, 8), 1)
            for m in range(6):
                ph = (t_now * 0.6 + m / 6 + fx_l * 0.01) % 1.0
                d = 6 + 34 * ph
                p_ = W(fx_l - d, (r.random() - 0.5) * 4 + 6 * ph)
                pygame.draw.circle(fx, (40, 40, 42, int(150 * (1 - ph))),
                                   (int(p_[0]), int(p_[1])), int(3 + 7 * ph))

    def _draw_pirate_deck(self, world, fx, s, color, W, L, B, tb, P, stats, t_now):
        """骷髅狗号: plank deck, gun ports along both sides (dark = reloading),
        two masts whose square sails are braced to the wind, a black flag
        with a white skull at the stern, grappling lines while boarding."""
        deck = [W(L - 6, B * 0.75), W(-L + 4, B * 0.75), W(-L + 4, -B * 0.75),
                W(L - 6, -B * 0.75)]
        pygame.draw.polygon(world, (170, 130, 80), deck)
        for n in range(-2, 3):                       # plank lines
            pygame.draw.line(world, (140, 100, 60), W(L - 6, n * B * 0.3),
                             W(-L + 4, n * B * 0.3), 1)
        bs = s.get("bs") or [0.0, 0.0]
        for side, k in ((1.0, 0), (-1.0, 1)):        # 5 gun ports a side (10 guns)
            col = (25, 20, 18) if bs[k] > 0 else (240, 200, 90)
            for n in range(5):
                c = W(-L * 0.65 + n * L * 0.32, side * B * 0.95)
                pygame.draw.circle(world, col, (int(c[0]), int(c[1])), 2)
        wind = float(self.replay.get("wind") or 0.0)
        h = s["heading"]
        # yards square to the wind, but a ship can only brace them ~60 deg
        # off square to the keel
        yard = wind + math.pi / 2.0                 # square to the wind ...
        rel = (yard - h) % math.pi                  # (a yard is a line: mod 180 deg)
        rel = min(max(rel, math.radians(30)), math.radians(150))   # ... braced <= 60 deg
        for mx, span in ((L * 0.35, B * 1.9), (-L * 0.25, B * 2.1)):
            cx, cy = s["x"] + mx * math.cos(h), s["y"] + mx * math.sin(h)
            a = h + rel
            p0 = P(cx + span * math.cos(a), cy + span * math.sin(a))
            p1 = P(cx - span * math.cos(a), cy - span * math.sin(a))
            pygame.draw.line(world, (235, 228, 205), p0, p1, 5)   # canvas
            pygame.draw.line(world, (110, 80, 50), p0, p1, 1)     # yard
            c = P(cx, cy)
            pygame.draw.circle(world, (80, 55, 30), (int(c[0]), int(c[1])), 2)
        # skull flag streaming downwind from the stern
        fx0, fy0 = s["x"] - L * 0.9 * math.cos(h), s["y"] - L * 0.9 * math.sin(h)
        q = [P(fx0, fy0), P(fx0 + 12 * math.cos(wind), fy0 + 12 * math.sin(wind)),
             P(fx0 + 12 * math.cos(wind) - 7 * math.sin(wind),
               fy0 + 12 * math.sin(wind) + 7 * math.cos(wind)),
             P(fx0 - 7 * math.sin(wind), fy0 + 7 * math.cos(wind))]
        pygame.draw.polygon(world, (15, 15, 15), q)
        cxf = sum(p[0] for p in q) / 4.0
        cyf = sum(p[1] for p in q) / 4.0
        pygame.draw.circle(world, (240, 240, 240), (int(cxf), int(cyf)), 2)
        # boarding in progress: grappling lines + a filling ring
        bt = float(s.get("board", 0.0) or 0.0)
        if bt > 0.0:
            x, y = P(s["x"], s["y"])
            tick = self.ticks[self.i]
            prey = [o for o in tick["ships"] if not o["dead"]
                    and o["agent"] != s["agent"]
                    and self.team_of.get(o["agent"], -1) != self.team_of.get(s["agent"], -2)
                    and math.hypot(o["x"] - s["x"], o["y"] - s["y"]) < 90.0]
            for o in prey[:1]:
                ox, oy = P(o["x"], o["y"])
                for d_ in (-6, 0, 6):
                    pygame.draw.line(fx, (240, 220, 160, 220), (x, y + d_), (ox, oy + d_), 1)
            frac = min(1.0, bt / float(self.cfg.get("board_time", 5.0) or 5.0))
            rr = int(max(18, (L + 10) * self._scale))
            pygame.draw.arc(fx, (255, 80, 60, 230), (x - rr, y - rr, 2 * rr, 2 * rr),
                            math.pi / 2, math.pi / 2 + frac * 2 * math.pi, 3)

    def _draw_freighter_deck(self, world, s, color, W, L, B):
        """金饭碗号: gold hull, stacks of gold-crate cargo, bridge aft."""
        for n in range(4):
            x0 = L - 12 - n * 11
            crate = [W(x0, B * 0.6), W(x0 - 8, B * 0.6), W(x0 - 8, -B * 0.6), W(x0, -B * 0.6)]
            pygame.draw.polygon(world, (150, 105, 45), crate)
            pygame.draw.polygon(world, (255, 225, 120), crate, 1)
        br = [W(-L + 10, B * 0.7), W(-L + 3, B * 0.7), W(-L + 3, -B * 0.7), W(-L + 10, -B * 0.7)]
        pygame.draw.polygon(world, (235, 235, 230), br)
        pygame.draw.polygon(world, OUTLINE, br, 1)

    def _draw_smokes(self, fx, tick, P, scale, t_now):
        """狗子号 v2 smoke screens: grey billowing puffs over the ships,
        thinning out over their last 5 s."""
        for sm in tick.get("smokes", ()):
            fade = min(1.0, sm["t_left"] / 5.0)
            r = sm["r"] * scale
            rng = random.Random(sm["id"])
            for k in range(14):
                ang = rng.uniform(0, 2 * math.pi) + 0.05 * t_now
                rad = r * math.sqrt(rng.random()) * 0.75
                x, y = P(sm["x"] + math.cos(ang) * rad / scale,
                         sm["y"] + math.sin(ang) * rad / scale)
                pr = r * rng.uniform(0.35, 0.55)
                g = rng.randint(150, 190)
                pygame.draw.circle(fx, (g, g, g + 5, int(110 * fade)), (int(x), int(y)), int(pr))
            cx, cy = P(sm["x"], sm["y"])
            pygame.draw.circle(fx, (200, 200, 205, int(60 * fade)), (int(cx), int(cy)), int(r))

    def _draw_port(self, world, P):
        esc = self.replay.get("escort")
        if not esc or not esc.get("port"):
            return
        x0, y0, x1, y1 = esc["port"]
        a, b = P(x0, y1), P(x1, y0)
        rect = pygame.Rect(int(a[0]), int(a[1]), int(b[0] - a[0]), int(b[1] - a[1]))
        box = pygame.Surface(rect.size, pygame.SRCALPHA)
        box.fill((90, 200, 120, 55))
        world.blit(box, rect.topleft)
        pygame.draw.rect(world, (120, 230, 150), rect, 2)
        for n in range(0, rect.height, 18):       # quay bollards
            pygame.draw.circle(world, (200, 200, 190), (rect.right - 6, rect.top + 9 + n), 2)
        self._fonts()
        _text(world, self._font, "PORT", (rect.centerx, rect.top - 10), (150, 240, 170))

    def _draw_zone(self, world, P, scale, t_now):
        """缉私 mode: the protected zone (red dashed circle) + leak flashes."""
        sm = self.smuggle
        if not sm or not sm.get("zone") or sm.get("duel"):   # duel: no zone rule
            return
        cx, cy, r = sm["zone"]
        c = P(cx, cy)
        rr = int(r * scale)
        disc = pygame.Surface((2 * rr + 4, 2 * rr + 4), pygame.SRCALPHA)
        pygame.draw.circle(disc, (220, 60, 60, 38), (rr + 2, rr + 2), rr)
        world.blit(disc, (int(c[0]) - rr - 2, int(c[1]) - rr - 2))
        n = 56
        for k in range(n):
            if k % 2:
                continue
            a0 = k * 2 * math.pi / n + t_now * 0.05
            a1 = a0 + 2 * math.pi / n
            p0 = (c[0] + rr * math.cos(a0), c[1] + rr * math.sin(a0))
            p1 = (c[0] + rr * math.cos(a1), c[1] + rr * math.sin(a1))
            pygame.draw.line(world, (240, 90, 90), p0, p1, 3)
        self._fonts()
        f = self._cjk if self._has_cjk else self._font
        _text(world, f, "禁区" if self._has_cjk else "NO-GO ZONE", (c[0], c[1] - rr - 12),
              (255, 140, 140))
        # leak flashes: a red burst + label where a mothership got in
        for j in range(max(0, self.i - 60), self.i + 1):
            for ev in self.ticks[j]["events"]:
                if ev["type"] != "leak":
                    continue
                age = self._vi - j
                x, y = P(ev["x"], ev["y"])
                pygame.draw.circle(world, (255, 70, 70), (int(x), int(y)),
                                   int(10 + age * 0.8), 3)
                _text(world, f, ("漏网!" if self._has_cjk else "LEAK!"), (x, y - 22),
                      (255, 90, 90), alpha=max(0, 255 - age * 4))

    def _draw_wind(self, surf):
        wind = self.replay.get("wind")
        if wind is None or not any(
                (a.get("stats") or {}).get("sail") for a in self.replay.get("agents", {}).values()):
            return
        cx, cy = 44, 74
        pygame.draw.circle(surf, (0, 0, 0), (cx, cy), 30)
        pygame.draw.circle(surf, (170, 190, 205), (cx, cy), 30, 1)
        dx, dy = math.cos(wind), -math.sin(wind)     # screen y-down
        tip = (cx + dx * 24, cy + dy * 24)
        tail = (cx - dx * 24, cy - dy * 24)
        pygame.draw.line(surf, (235, 240, 245), tail, tip, 3)
        for s_ in (0.5, -0.5):
            a = math.atan2(dy, dx) + math.pi + s_
            pygame.draw.line(surf, (235, 240, 245), tip,
                             (tip[0] + 9 * math.cos(a), tip[1] + 9 * math.sin(a)), 3)
        self._fonts()
        _text(surf, self._small, "WIND", (cx, cy + 40), (200, 215, 225))

    def _draw_boarded_banner(self, surf):
        dt_cfg = float(self.cfg.get("dt") or 0.1)
        life = int(3.0 / dt_cfg)
        for j in range(max(0, self.i - life), self.i + 1):
            for ev in self.ticks[j]["events"]:
                if ev["type"] == "boarded":
                    f = (self.i - j) / life
                    self._fonts()
                    who = self._label(ev["agent"], self.replay.get("agents", {}))
                    big = self._big if hasattr(self, "_big") else self._font
                    _text(surf, big, "BOARDED!", (WIN_W / 2, 90), (255, 90, 70),
                          int(255 * (1 - f)))
                    if who:
                        _text(surf, self._cjk if not who.isascii() else self._font,
                              who, (WIN_W / 2, 122), (255, 230, 200), int(255 * (1 - f)))
                    return

    def _draw_carrier_deck(self, world, s, color, W, L, B, P):
        """鹈鹕号: grey flight deck inside the team-colour hull, angled
        landing deck, bow catapult tracks, the island on the starboard
        side, the pelican-on-bike deck emblem and parked planes (one dot
        per ~10 ready on deck)."""
        deck = [W(L + 2, B * 0.4), W(L - 10, B * 0.8), W(-L + 2, B * 0.82),
                W(-L + 2, -B * 0.7), W(L - 4, -B * 0.7), W(L + 2, -B * 0.3)]
        pygame.draw.polygon(world, DECK_GREY, deck)
        ang = [W(-L + 4, B * 0.1), W(-L * 0.05, B * 0.95), W(L * 0.15, B * 0.6), W(-L + 14, -B * 0.4)]
        pygame.draw.polygon(world, (84, 88, 95), ang)
        pygame.draw.line(world, (235, 235, 210), W(-L + 8, -B * 0.1), W(L * 0.05, B * 0.75), 1)
        for y_ in (B * 0.3, -B * 0.25):                 # bow catapults
            pygame.draw.line(world, (225, 225, 230), W(L * 0.25, y_), W(L - 2, y_), 1)
        for k in range(6):                                # centre line dashes
            x0 = -L + 10 + k * (2 * L - 20) / 6
            pygame.draw.line(world, (235, 235, 210), W(x0, 0), W(x0 + 5, 0), 1)
        isl = [W(L * 0.15, -B * 0.62), W(-L * 0.12, -B * 0.62), W(-L * 0.12, -B * 0.98),
               W(L * 0.15, -B * 0.98)]
        pygame.draw.polygon(world, (190, 195, 200), isl)
        pygame.draw.polygon(world, OUTLINE, isl, 1)
        mx, my = W(0.0, -B * 0.8)
        pygame.draw.circle(world, (60, 64, 70), (int(mx), int(my)), max(1, int(B * 0.12 * self._scale)))
        ew = int(L * 0.7 * self._scale)
        if ew >= 12:                                      # the deck emblem
            img = deck_emblem(tuple(color), ew)
            cx, cy = W(-L * 0.35, B * 0.05)
            world.blit(img, (int(cx - img.get_width() / 2), int(cy - img.get_height() / 2)))
        air = s.get("air")
        if air:
            n = min(12, (int(air[0]) + 9) // 10)
            for k in range(n):                            # parked planes aft
                px, py = W(-L + 8 + (k // 2) * 7, (B * 0.45) * (1 if k % 2 else -0.6))
                pygame.draw.circle(world, (235, 238, 242), (int(px), int(py)), 2)

    def _draw_air(self, fx, tick, P, scale):
        """Carrier aircraft (scripted 小鹈鹕 + the AEW): team-colour contrails,
        pelican-on-bike sprites (fixed size, facing the way they fly), the
        AEW's rotodome + dashed link ring; anti-air tracers, flak bursts and
        shot-down pelicans (fireball + falling feathers)."""
        for j, k, ev, age in self._recent(PLANE_DOWN_TICKS):
            typ = ev["type"]
            if typ == "aa_fire" and age < AA_TICKS:
                x0, y0 = P(ev["x"], ev["y"])
                x1, y1 = P(ev["sx"], ev["sy"])
                wpn = ev.get("weapon")
                a = int(230 * (1 - age / AA_TICKS))
                if wpn == "flak":
                    r = _rng(j, k)
                    for _ in range(4):
                        ox, oy = (r.random() - 0.5) * 18, (r.random() - 0.5) * 18
                        pygame.draw.circle(fx, (40, 40, 44, a), (int(x1 + ox), int(y1 + oy)),
                                           int(3 + 3 * age))
                    pygame.draw.circle(fx, (255, 200, 90, a), (int(x1), int(y1)), 3)
                elif wpn == "aam":                             # air-to-air missile
                    pygame.draw.line(fx, (255, 255, 255, a), (x0, y0), (x1, y1), 1)
                    pygame.draw.circle(fx, (255, 230, 150, a), (int(x1), int(y1)), 3)
                elif wpn in SAM_WEAPONS:                       # ship SAM reaches its plane
                    r = _rng(j, k)
                    self._draw_intercept(fx, x1, y1, age * 2, r, bool(ev.get("kill")))
                elif wpn in ("mg", "ciws"):
                    col = (255, 160, 60) if wpn == "mg" else (255, 250, 210)
                    r = _rng(j, k)
                    for _ in range(2):
                        ox, oy = (r.random() - 0.5) * 14, (r.random() - 0.5) * 14
                        pygame.draw.line(fx, col + (a,), (x0, y0), (x1 + ox, y1 + oy), 1)
            if typ == "plane_down":
                f = age / PLANE_DOWN_TICKS
                x, y = P(ev["x"], ev["y"])
                y += 18 * f                                    # falling
                if age < 10:
                    pygame.draw.circle(fx, (255, 140, 40, int(230 * (1 - age / 10))),
                                       (int(x), int(y)), int(6 + 10 * age / 10))
                    pygame.draw.circle(fx, (255, 240, 170, int(250 * (1 - age / 10))),
                                       (int(x), int(y)), int(3 + 4 * age / 10))
                pygame.draw.circle(fx, (70, 70, 72, int(150 * (1 - f))),
                                   (int(x - 4 * f), int(y - 10 * f)), int(4 + 8 * f))
                r = _rng(j, k)
                for _ in range(7):                             # feathers
                    ang, sp = r.random() * 6.283, 8 + r.random() * 22
                    fx_, fy_ = x + math.cos(ang) * sp * f, y + math.sin(ang) * sp * f + 10 * f
                    pygame.draw.line(fx, (245, 245, 250, int(230 * (1 - f))), (fx_, fy_),
                                     (fx_ + 3, fy_ - 1), 1)
            elif typ == "strafe" and age < AA_TICKS:           # 30 mm strafing burst
                x0, y0 = P(ev["x"], ev["y"])
                x1, y1 = P(ev["sx"], ev["sy"])
                a = int(240 * (1 - age / AA_TICKS))
                r = _rng(j, k)
                for _ in range(3):
                    ox, oy = (r.random() - 0.5) * 16, (r.random() - 0.5) * 16
                    pygame.draw.line(fx, (255, 230, 80, a), (x0, y0), (x1 + ox, y1 + oy), 1)
                    pygame.draw.circle(fx, (255, 200, 90, a), (int(x1 + ox), int(y1 + oy)), 2)
            if typ == "plane_down" and ev.get("weapon") in SAM_WEAPONS and age < 14:
                x, y = P(ev["x"], ev["y"])
                self._ring_label(fx, x, y, 16.0, "SAM", (200, 235, 255))
            elif typ == "asw_contact" and age < 20:            # sonobuoy contact ring
                x, y = P(ev["x"], ev["y"])
                pygame.draw.circle(fx, SONAR_COLOR + (int(220 * (1 - age / 20)),),
                                   (int(x), int(y)), int(8 + 2 * age), 2)
            elif typ in ("plane_launch", "aew_launch") and age < 10:
                x, y = P(ev["x"], ev["y"])
                pygame.draw.circle(fx, (235, 240, 245, int(160 * (1 - age / 10))),
                                   (int(x), int(y)), int(6 + 2 * age), 1)
        planes = tick.get("planes") or ()
        if not planes:
            return
        iw = self.plane_icon_w
        for pl in planes:
            pid, owner, kind, x, y, h = pl[0], pl[1], pl[2], pl[3], pl[4], pl[5]
            col = self._col(owner, OUTLINE)
            hist = self.plane_hist.get(pid, ())
            pts = [(i, hx, hy) for i, hx, hy in hist if self.i - PLANE_TRAIL_TICKS <= i <= self.i]
            for (i0, x0, y0), (i1, x1, y1) in zip(pts, pts[1:]):
                a = int(150 * (1 - (self.i - i1) / PLANE_TRAIL_TICKS))
                if a > 0:
                    pygame.draw.line(fx, col + (a,), P(x0, y0), P(x1, y1), 2)
            sx, sy = P(x, y)
            if kind == "a":                                    # AEW: link ring
                r = int(14 + 3 * math.sin(self._vi * 0.4))
                pygame.draw.circle(fx, (150, 220, 255, 120), (int(sx), int(sy)), r, 1)
            facing = 1 if math.cos(h) >= 0 else -1
            lo = pl[8] if len(pl) > 8 else "A"
            payload = ("torpedo" if lo == "T" else "bombs" if lo == "K" else
                       "helo" if kind == "h" else "")
            spr = pelican_bike(tuple(col), int(iw * (1.25 if kind == "a" else 1.0)), facing,
                               kind == "a", len(pl) > 7 and pl[7] > 0 and not payload,
                               payload, (self._vi // 2) % 2 if kind == "h" else 0)
            fx.blit(spr, (int(sx - spr.get_width() / 2), int(sy - spr.get_height() / 2)))
            lo = pl[8] if len(pl) > 8 else "A"
            if kind == "s" and lo in ("S", "F"):              # loadout tag above the sprite
                tc = SONAR_COLOR if lo == "S" else (255, 225, 90)
                pygame.draw.circle(fx, tc + (230,), (int(sx), int(sy - spr.get_height() / 2 - 3)), 3)

    def _draw_supply_deck(self, world, s, color, W, L, B, tb, P):
        """Cargo ship deck: crates amidships, bridge aft, one twin 30 mm
        mount on the foredeck (two short barrels on the turret bearing)."""
        dark = tuple(int(c * 0.65) for c in color)
        for n in range(3):   # cargo crates
            cx = L - 14 - n * 10
            pygame.draw.polygon(world, CARGO_COLOR,
                                [W(cx + 4, 6), W(cx - 4, 6), W(cx - 4, -6), W(cx + 4, -6)])
            pygame.draw.polygon(world, (90, 60, 30),
                                [W(cx + 4, 6), W(cx - 4, 6), W(cx - 4, -6), W(cx + 4, -6)], 1)
        bridge = [W(-L + 12, B - 2), W(-L + 3, B - 2), W(-L + 3, -B + 2), W(-L + 12, -B + 2)]
        pygame.draw.polygon(world, dark, bridge)
        pygame.draw.polygon(world, OUTLINE, bridge, 1)
        mx, my = s["x"], s["y"]
        h = s["heading"]
        mox, moy = mx + (L - 2) * math.cos(h), my + (L - 2) * math.sin(h)   # mount
        c0 = P(mox, moy)
        for side in (-1.5, 1.5):
            sx_, sy_ = mox - math.sin(tb) * side, moy + math.cos(tb) * side
            pygame.draw.line(world, OUTLINE, P(sx_, sy_),
                             P(sx_ + 8 * math.cos(tb), sy_ + 8 * math.sin(tb)), 1)
        pygame.draw.circle(world, OUTLINE, (int(c0[0]), int(c0[1])), 3)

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
                    d = per_target.setdefault(on, {"dmg": 0.0, "det": False, "ev": ev,
                                                   "torp": False, "msl": False})
                    d["dmg"] += float(ev.get("damage", 0.0))
                    d["det"] = d["det"] or ev["type"] == "detonation"
                    d["torp"] = d["torp"] or ev.get("weapon") == "torpedo"
                    d["msl"] = d["msl"] or ev.get("weapon") == "missile"
            for on, d in per_target.items():
                life = DMG_TICKS * (2 if d["det"] or d["torp"] or d["msl"] else 1)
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
                elif d["torp"]:
                    txt, col = f"TORPEDO! -{int(round(d['dmg']))}", (140, 210, 255)
                elif d["msl"]:
                    txt, col = f"MISSILE! -{int(round(d['dmg']))}", (255, 175, 90)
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

    def _draw_fleet_overlay(self, surf, tick):
        lines = _fleet_overlay_text(self, tick)
        if self.smuggle and self._has_cjk:      # bigger CJK counters for 缉私 mode
            f = self._cjk_hud = getattr(self, "_cjk_hud", None) or pygame.font.Font(
                pygame.font.match_font(CJK_FONTS), 20)
            w_ = max(f.size(l)[0] for l in lines) + 20
            h_ = 8 + 26 * len(lines)
            box = pygame.Surface((w_, h_), flags=pygame.SRCALPHA)
            box.fill((0, 0, 0, 160))
            surf.blit(box, (WIN_W - w_ - 8, 28))
            for n, l in enumerate(lines):
                col = ((255, 110, 110) if n == 0 else (130, 230, 150) if n == 1
                       else (220, 230, 240))
                surf.blit(f.render(l, True, col), (WIN_W - w_ + 2, 32 + 26 * n))
            return
        w_ = max(self._font.size(l)[0] for l in lines) + 16
        h_ = 6 + 18 * len(lines)
        box = pygame.Surface((w_, h_), flags=pygame.SRCALPHA)
        box.fill((0, 0, 0, 150))
        surf.blit(box, (WIN_W - w_ - 8, 28))
        for n, l in enumerate(lines):
            col = (250, 220, 120) if n == 0 else (220, 230, 240)
            surf.blit(self._font.render(l, True, col), (WIN_W - w_, 31 + 18 * n))

    def _draw_lines(self, surf, P):
        """Crew callouts as speech bubbles next to the speaking ship."""
        dt_cfg = float(self.cfg.get("dt") or 0.1)
        life = int(LINE_SECONDS / dt_cfg)
        ships = {s["agent"]: s for s in self.ticks[self.i]["ships"]}
        latest = {}
        for j in range(max(0, self._vi - life + 1), self.i + 1):
            for agent, label in self.lines.get(j, []):
                latest[agent] = (j, label)
        for agent, (j, txt) in latest.items():
            s = ships.get(agent)
            if s is None:
                continue
            right = (agent == "ship_0" if not self.fleet
                     else self.team_of.get(agent, 0) == self.fleet_team)
            age = (self._vi - j) / life
            x, y = P(s["x"], s["y"])
            img = self._font.render(txt, True, (15, 20, 28))
            w_, h_ = img.get_width() + 12, img.get_height() + 8
            bx = int(x + 26) if right else int(x - 26 - w_)
            if bx < 4 or bx + w_ > WIN_W - 4:      # near the map edge: flip to the other side
                bx = int(x - 26 - w_) if right else int(x + 26)
            bx = min(max(bx, 4), WIN_W - w_ - 4)
            by = max(26, int(y - 70))
            col = self._col(agent)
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
            tail_x = bx if bx + w_ / 2 > x else bx + w_
            pygame.draw.line(surf, col, (tail_x, by + h_ - 4), (int(x), int(y - 14)), 2)

    def _fonts(self):
        if self._font is None:
            self._font = pygame.font.SysFont("Menlo", 14)
            self._big = pygame.font.SysFont("Menlo", 40, bold=True)
            self._mid = pygame.font.SysFont("Menlo", 18, bold=True)
            self._small = pygame.font.SysFont("Menlo", 11)
            cjk = pygame.font.match_font(CJK_FONTS)
            self._has_cjk = bool(cjk)
            self._cjk = pygame.font.Font(cjk, 14) if cjk else self._font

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
        if self.fleet:
            self._draw_fleet_overlay(surf, tick)
        for s in tick["ships"]:
            if self.fleet and self.team_of.get(s["agent"], 0) != self.fleet_team:
                continue          # fleet mode: list only the defending fleet
            maxhp = float(agents.get(s["agent"], {}).get("stats", {}).get("max_hp", 1.0)) or 1.0
            kn = math.hypot(s["vx"], s["vy"]) * M_PER_PX * KN_PER_MS
            state = "SUNK" if s["dead"] else ("ON FIRE" if s.get("burning")
                                              else "REPAIR" if s.get("repairing") else "")
            if maxhp > float(self.cfg.get("dc_min_hp", 1e9)):
                state = ("DC " + state).strip()
            label = self._label(s["agent"], agents, s["agent"])
            broken = " ".join(PART_LABEL.get(p, p)[:3] for p in sorted(s.get("parts") or {}))
            if broken:
                state = (state + " " + broken).strip()
            left = s.get("reload_left")
            gun = ("" if s["dead"] or left is None or left > 1e6   # no gun (sub / freighter)
                   else "GUN READY" if left <= 0 else f"GUN {left:3.1f}s")
            if s.get("bs") is not None and not s["dead"]:
                gun = "BROADSIDE " + "/".join("RDY" if t <= 0 else f"{t:.0f}s" for t in s["bs"])
            cargo = (f" CARGO {s['cargo']:.0f}" if s.get("cargo") is not None else "")
            if s.get("tubes") is not None and not s["dead"]:
                cargo += f" TORP {sum(t <= 0 for t in s['tubes'])}/{len(s['tubes'])}"
            if s.get("vls") is not None and not s["dead"]:
                cargo += " VLS RDY" if s["vls"] <= 0 else f" VLS {s['vls']:.1f}s"
            if s.get("big") is not None and not s["dead"]:
                cargo += f" BIG {sum(t <= 0 for t in s['big'])}/{len(s['big'])}"
                cargo += f" SMOKE {s.get('smoke', 0)}"
            st_ = agents.get(s["agent"], {}).get("stats", {}) or {}
            if st_.get("submarine") and not s["dead"]:
                gun = ""
                cargo += (" SUBMERGED" if s.get("submerged") else
                          " DIVING" if s.get("dive_dir") == 1 else
                          " SURFACING" if s.get("dive_dir") == -1 else " SURFACE")
                if s.get("nukes"):
                    cargo += " NUKE x1"
                if s.get("emps"):
                    cargo += " EMP x1"
                if s.get("quiet"):
                    cargo += " QUIET"
            if float(s.get("emp", 0.0) or 0.0) > 0.0 and not s["dead"]:
                cargo += f" EMP'D {float(s['emp']):.0f}s"
            if st_.get("asw") and not s["dead"]:      # 柯基号's ASW kit
                pc = float(s.get("ping_cd", 0.0) or 0.0)
                rc = float(s.get("rocket_cd", 0.0) or 0.0)
                cargo += (" PING" if pc <= 0 else f" PING {pc:.0f}s")
                cargo += (" DC" if float(s.get("dc_cd", 0.0) or 0.0) <= 0 else " dc")
                cargo += (" RKT" if rc <= 0 else f" RKT {rc:.0f}s")
            air = s.get("air")
            if air and not s["dead"]:                 # 鹈鹕号: air wing + AEW
                up = sum(1 for pl in tick.get("planes") or () if pl[1] == s["agent"]
                         and pl[2] == "s")
                lo = {"A": "ASHM", "S": "ASW", "F": "FTR"}.get(air[6] if len(air) > 6 else "A")
                cargo += (f" AIR {lo} up {up} deck {air[0]}+{air[1]} lost {air[2]}"
                          + (" AEW ON" if air[3] else " AEW LAUNCH" if air[4] <= 0
                             else f" AEW OFF {air[4]:.0f}s"))
            if st_.get("satellite"):
                cargo += " SAT"
            if st_.get("sonar_range"):
                cargo += " SONAR"
            if st_.get("ciws") and not s["dead"]:
                cargo += " CIWS"
            rows.append((self._col(s["agent"], (220, 220, 220)), label,
                         f"HP {math.ceil(s['hp']):>3}/{int(maxhp):<3}  "
                         f"{kn:4.1f} kn  {gun:<9}{cargo} {state}"))
        ph = 8 + 18 * len(rows)
        lw = max([self._cjk.size(r[1])[0] if not r[1].isascii() else
                  self._font.size(r[1])[0] for r in rows] + [self._font.size("x" * 7)[0]])
        pw = min(WIN_W - 16, 30 + lw + max(self._font.size(r[2])[0] for r in rows))
        panel = pygame.Surface((pw, ph), flags=pygame.SRCALPHA)
        panel.fill((0, 0, 0, 150))
        surf.blit(panel, (8, WIN_H - ph - 8))
        for n, (col, label, line) in enumerate(rows):
            yy = WIN_H - ph - 4 + 18 * n
            font = self._font if label.isascii() else self._cjk
            surf.blit(font.render(label, True, col), (14, yy))
            surf.blit(self._font.render(line, True, col), (14 + lw + 10, yy))
        if self._nuke_alert(tick) and (self._vi // 4) % 2 == 0:   # blinking banner
            msg = "NUCLEAR LAUNCH DETECTED"
            img = self._big.render(msg, True, (255, 220, 40))
            bw_ = img.get_width() + 70
            bar = pygame.Surface((bw_, img.get_height() + 12), flags=pygame.SRCALPHA)
            bar.fill((60, 0, 0, 190))
            bx_ = WIN_W // 2 - bw_ // 2
            surf.blit(bar, (bx_, 34))
            _trefoil(surf, (bx_ + 28, 34 + bar.get_height() // 2), 14, (255, 220, 40, 255))
            surf.blit(img, (bx_ + 56, 40))
        res = self.result
        if res and self.i == self.n - 1 and self.post >= POST_TICKS // 2:
            winner = res.get("winner")
            if winner and winner.startswith("team_"):
                t = int(winner[5:])
                wname = ("FLEET" if t == self.fleet_team and self.waves
                         else "ATTACKERS" if self.waves else TEAM_NAMES.get(t, f"TEAM {t}"))
            else:
                wname = (self._label(winner, self.replay.get("agents", {}), winner)
                         if winner else None)
            end = f"{wname} WINS" if winner else f"DRAW ({res.get('reason')})"
            col = self._col(winner, (250, 220, 120))
            big = self._big
            if not end.isascii() and self._has_cjk:
                big = self._cjk_big = getattr(self, "_cjk_big", None) or pygame.font.Font(
                    pygame.font.match_font(CJK_FONTS), 40)
            s2 = big.render(end, True, col)
            shadow = big.render(end, True, (0, 0, 0))
            cx, cy = WIN_W // 2 - s2.get_width() // 2, WIN_H // 2 - s2.get_height() // 2
            surf.blit(shadow, (cx + 2, cy + 2))
            surf.blit(s2, (cx, cy))


def _fleet_overlay_text(v, tick):
    """Top-right counters for fleet / wave mode."""
    i = v.i
    lines = []
    alive = {}
    for s in tick["ships"]:
        if not s["dead"]:
            t = v.team_of.get(s["agent"], 0)
            alive[t] = alive.get(t, 0) + 1
    if v.smuggle:
        lk, sk, sl, ss = v.sm_at[i]
        mx = v.smuggle.get("max_leaks", 3)
        tot = len(v.smuggle.get("ships") or {})
        cj = getattr(v, "_has_cjk", False)
        if not v.smuggle.get("duel"):
            lines.append((f"漏网 {lk}/{mx}" if cj else f"LEAKED {lk}/{mx}")
                         + ("  !!" if lk > mx else ""))
        lines.append(f"拦截 {sk}/{tot}" if cj else f"STOPPED {sk}/{tot}")
        lines.append(f"快艇 击沉 {ss}/{sl}" if cj else f"SKIFFS SUNK {ss}/{sl}")
        lines.append(f"t = {tick['t']:.0f} s")
        return lines
    if v.waves:
        tot = v.waves.get("total", 0)
        nw = -(-tot // max(1, v.waves.get("size", 1)))
        if v.waves.get("mode") == "rolling":
            lines.append(f"ROLLING  SUNK {v.kills_at[i]}/{tot}")
        else:
            lines.append(f"WAVE {v.wave_at[i]}/{nw}  SUNK {v.kills_at[i]}/{tot}")
        lines.append(f"ENEMIES ON MAP {alive.get(v.waves.get('team', 1), 0)}")
    else:
        for t in sorted(set(v.team_of.values())):
            lines.append(f"{TEAM_NAMES.get(t, f'TEAM {t}')} afloat {alive.get(t, 0)}")
    lines.append(f"FLEET LOST {v.lost_at[i]}")
    if v.kills_at[i] and tick["t"] > 0:
        lines.append(f"{tick['t'] / v.kills_at[i]:.1f} s/kill")
    return lines


def _trefoil(surf, center, r, color):
    """Radiation symbol ☢ (three blades + a dot), drawn (fonts may lack it)."""
    cx, cy = center
    for k in range(3):
        a0 = math.radians(90 + 120 * k - 30)
        pts = [(cx, cy)] + [(cx + r * math.cos(a0 + t / 6 * math.radians(60)),
                             cy - r * math.sin(a0 + t / 6 * math.radians(60)))
                            for t in range(7)]
        pygame.draw.polygon(surf, color, pts)
    pygame.draw.circle(surf, (0, 0, 0, 255), (cx, cy), max(2, int(r * 0.32)))
    pygame.draw.circle(surf, color, (cx, cy), max(1, int(r * 0.2)))


def _text(surf, font, txt, center, color, alpha=255):
    """Text with a dark outline, centred on ``center``."""
    img = font.render(txt, True, color)
    sh = font.render(txt, True, (0, 0, 0))
    if alpha < 255:
        img.set_alpha(max(0, alpha))
        sh.set_alpha(max(0, alpha))
    cx, cy = int(center[0] - img.get_width() / 2), int(center[1] - img.get_height() / 2)
    cx = min(max(cx, 2), surf.get_width() - img.get_width() - 2)   # keep it on screen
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
    v.set_voice_speed(speed)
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
    fleet_mode = False
    if sfx is not None and not args.mute:
        fleet_mode = sfx.is_fleet(replay)
        for i, _agent, vdir, key, _label in sfx.voice_lines(replay, 1.0):
            schedule.setdefault(i, []).append((vdir, key))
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
                names.update(sfx.tick_sounds(viewer.ticks[j], viewer.small_gun))
            for nm in names:     # at most one of each per frame
                sounds[nm].play()
            for j in range(before + 1, viewer.i + 1):
                for vdir, key in schedule.get(j, []):
                    if (vdir, key) not in voices:
                        continue
                    if fleet_mode and (vdir, "callsign") in voices:
                        ch = voices[(vdir, "callsign")].play()   # "Goz:" then the line
                        if ch is not None:
                            ch.queue(voices[(vdir, key)])
                            continue
                    voices[(vdir, key)].play()
        viewer.draw(screen, scale)
        pygame.display.flip()
        frames += 1
        if args.auto_quit and frames >= args.auto_quit:
            break
    pygame.quit()


if __name__ == "__main__":
    main()
