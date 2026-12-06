#!/usr/bin/env python3
"""pygame replay viewer for naval match JSON replays.

    python viewer/replay_viewer.py                      # newest replay in ./replays
    python viewer/replay_viewer.py replays/naval_7.json

Keys: SPACE play/pause, LEFT/RIGHT step 1 tick (Shift = 10), R restart,
      O radar circles, 1..5 speed 0.25/0.5/1/2/4x, Q/ESC quit.
Headless smoke test:
    SDL_VIDEODRIVER=dummy python viewer/replay_viewer.py replays/naval_7.json --auto-quit 60
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import sys
from pathlib import Path

import pygame

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
WIN_W, WIN_H = 800, 800

SEA = (11, 30, 45)
GRID = (18, 44, 66)
ISLAND = (96, 90, 66)
SHELL_COLOR = (250, 210, 90)
SHELL_TRAIL = (140, 120, 60)
RADAR_COLOR = (40, 90, 120)
OUTLINE = (230, 235, 240)
SUNKEN = (70, 70, 70)
AGENT_COLORS = {"ship_0": (90, 160, 255), "ship_1": (255, 96, 96)}
EVENT_COLORS = {
    "hit": (255, 150, 40), "splash": (200, 220, 240),
    "miss": (120, 140, 160), "sink": (255, 60, 60), "fire": (250, 230, 120),
}
EVENT_LIFE = 5  # ticks an event marker stays visible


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
        self._acc = 0.0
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
            self.i = min(self.n - 1, self.i + steps)
            if self.i >= self.n - 1:
                self.playing = False

    # -- drawing ----------------------------------------------------------
    def draw(self, surf: pygame.Surface, scale: float) -> None:
        cfg = self.cfg
        tick = self.ticks[self.i]
        surf.fill(SEA)
        for x in range(0, int(cfg["map_size"]) + 1, 100):
            sx, sy = x * scale, WIN_H - x * scale
            pygame.draw.line(surf, GRID, (sx, 0), (sx, WIN_H))
            pygame.draw.line(surf, GRID, (0, sy), (WIN_W, sy))

        def P(wx: float, wy: float):
            return (wx * scale, WIN_H - wy * scale)  # world y-up -> screen y-down

        for ix, iy, ir in cfg.get("islands", []):
            pygame.draw.circle(surf, ISLAND, P(float(ix), float(iy)), ir * scale)

        # shells (behind ships)
        for sh in tick["shells"]:
            x, y = P(sh["x"], sh["y"])
            tx, ty = P(sh["x"] - sh["vx"] * 0.2, sh["y"] - sh["vy"] * 0.2)
            pygame.draw.line(surf, SHELL_TRAIL, (tx, ty), (x, y), 2)
            pygame.draw.circle(surf, SHELL_COLOR, (int(x), int(y)), 3)
            if "tx" in sh:  # v2 replays: aimed impact point
                ix, iy = P(sh["tx"], sh["ty"])
                c = AGENT_COLORS.get(sh["owner"], SHELL_COLOR)
                pygame.draw.line(surf, c, (ix - 4, iy - 4), (ix + 4, iy + 4), 1)
                pygame.draw.line(surf, c, (ix - 4, iy + 4), (ix + 4, iy - 4), 1)

        # event markers (recent ticks)
        for j in range(max(0, self.i - EVENT_LIFE + 1), self.i + 1):
            for ev in self.ticks[j]["events"]:
                if "x" not in ev:
                    continue
                age = self.i - j
                col = EVENT_COLORS.get(ev["type"], (255, 255, 255))
                r = 2 if ev["type"] == "fire" else 4 + 3 * age
                x, y = P(ev["x"], ev["y"])
                pygame.draw.circle(surf, col, (int(x), int(y)), int(r))

        # ships
        agents = self.replay.get("agents", {})
        for s in tick["ships"]:
            color = AGENT_COLORS.get(s["agent"], (200, 200, 200))
            x, y = P(s["x"], s["y"])
            if self.show_radar and not s["dead"]:
                rr = float(cfg.get("radar_range", 450.0)) * scale
                pygame.draw.circle(surf, RADAR_COLOR, (int(x), int(y)), int(rr), 1)
            h = s["heading"]
            ch, shh = math.cos(h), math.sin(h)
            local = [(24, 0), (8, 11), (-18, 9), (-18, -9), (8, -11)]
            pts = [P(s["x"] + lx * ch - ly * shh, s["y"] + lx * shh + ly * ch)
                   for lx, ly in local]
            if s["dead"]:
                pygame.draw.polygon(surf, SUNKEN, pts)
            else:
                pygame.draw.polygon(surf, color, pts)
                pygame.draw.polygon(surf, OUTLINE, pts, 1)
            tb = s.get("turret", h)
            tx, ty = P(s["x"] + 20 * math.cos(tb), s["y"] + 20 * math.sin(tb))
            pygame.draw.line(surf, OUTLINE, (int(x), int(y)), (int(tx), int(ty)), 2)
            # HP bar
            stats = agents.get(s["agent"], {}).get("stats", {})
            maxhp = float(stats.get("max_hp", 1.0)) or 1.0
            frac = max(0.0, s["hp"] / maxhp)
            bw, bx, by = 44, int(x - 22), int(y - 34)
            pygame.draw.rect(surf, (40, 40, 40), (bx, by, bw, 5))
            pygame.draw.rect(surf, color, (bx, by, int(bw * frac), 5))
            pygame.draw.rect(surf, OUTLINE, (bx, by, bw, 5), 1)

        # HUD
        if self._font is None:
            self._font = pygame.font.SysFont("Menlo", 14)
        hud = pygame.Surface((WIN_W, 22), flags=pygame.SRCALPHA)
        hud.fill((0, 0, 0, 140))
        surf.blit(hud, (0, 0))
        state = "PAUSED" if not self.playing else "playing"
        text = (f"tick {self.i}/{self.n - 1}  t={tick['t']:.1f}s  "
                f"speed {self.speed:g}x  {state}")
        surf.blit(self._font.render(text, True, (220, 230, 240)), (8, 4))
        res = self.result
        if res and self.i == self.n - 1:
            winner = res.get("winner")
            end = f"WINNER: {winner}" if winner else f"DRAW ({res.get('reason')})"
            s2 = self._font.render(end, True, (250, 220, 120))
            surf.blit(s2, (WIN_W - s2.get_width() - 8, 4))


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
    args = ap.parse_args()

    path = pick_replay(args.replay)
    replay = json.loads(Path(path).read_text())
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
                viewer.i, viewer._acc = 0, 0.0
                viewer.playing = True
            elif k == pygame.K_LEFT:
                viewer.i = max(0, viewer.i - (10 if e.mod & pygame.KMOD_SHIFT else 1))
            elif k == pygame.K_RIGHT:
                viewer.i = min(viewer.n - 1,
                               viewer.i + (10 if e.mod & pygame.KMOD_SHIFT else 1))
            elif k == pygame.K_o:
                viewer.show_radar = not viewer.show_radar
            elif k in (pygame.K_1, pygame.K_2, pygame.K_3, pygame.K_4, pygame.K_5):
                viewer.speed = {pygame.K_1: 0.25, pygame.K_2: 0.5, pygame.K_3: 1.0,
                                 pygame.K_4: 2.0, pygame.K_5: 4.0}[k]
        viewer.advance(dt)
        viewer.draw(screen, scale)
        pygame.display.flip()
        frames += 1
        if args.auto_quit and frames >= args.auto_quit:
            break
    pygame.quit()


if __name__ == "__main__":
    main()
