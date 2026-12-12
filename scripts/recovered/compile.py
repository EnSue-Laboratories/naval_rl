"""Render many replays into one compilation mp4 with title cards + running score.
usage: compile.py OUT.mp4 SPEED replay1.json replay2.json ...
"""
import os, sys, json, subprocess
os.environ["SDL_VIDEODRIVER"] = "dummy"
sys.path.insert(0, os.environ.get('VIEWER', 'naval_rl/viewer'))
import pygame, imageio_ffmpeg
from replay_viewer import Viewer, WIN_W, WIN_H, POST_TICKS, AGENT_COLORS

out, speed, paths = sys.argv[1], float(sys.argv[2]), sys.argv[3:]
fps = 30
pygame.init()
screen = pygame.display.set_mode((WIN_W, WIN_H))
big = pygame.font.SysFont("Menlo", 56, bold=True)
mid = pygame.font.SysFont("Menlo", 30, bold=True)
small = pygame.font.SysFont("Menlo", 20)
ff = subprocess.Popen(
    [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "rawvideo",
     "-pix_fmt", "rgb24", "-s", f"{WIN_W}x{WIN_H}", "-r", str(fps), "-i", "-",
     "-vf", "scale=600:600", "-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p",
     "-crf", "30", out], stdin=subprocess.PIPE)


def emit(n=1):
    data = pygame.image.tostring(screen, "RGB")
    for _ in range(n):
        ff.stdin.write(data)


def center(font, txt, y, col):
    img = font.render(txt, True, col)
    screen.blit(img, (WIN_W // 2 - img.get_width() // 2, y))


import collections
score = collections.defaultdict(int)
B, R, W = AGENT_COLORS["ship_0"], AGENT_COLORS["ship_1"], (230, 235, 240)
for k, p in enumerate(paths, 1):
    rep = json.load(open(p))
    # title card
    screen.fill((8, 20, 32))
    center(big, f"MATCH {k}/{len(paths)}", 250, W)
    center(mid, os.environ.get('TITLE', 'BLUE Goz  vs  RED Goz'), 350, W)
    center(mid, f"{score['ship_0']}  :  {score['ship_1']}   (draws {score[None]})", 420, (250, 220, 120))
    center(small, f"seed {rep['seed']}", 500, (140, 150, 160))
    emit(int(fps * 1.5))
    v = Viewer(rep)
    if hasattr(v, 'set_voice_speed'):
        v.set_voice_speed(speed)
    scale = WIN_W / rep["config"]["map_size"]
    step = speed / (fps * rep["config"]["dt"])
    pos, last = 0.0, v.n - 1
    while True:
        v.i = min(last, int(pos))
        v.post = max(0, min(POST_TICKS, int(pos) - last))
        v.draw(screen, scale)
        # running score overlay
        if not getattr(v, "fleet", False):     # fleet replays have their own overlay
            s = small.render(f"#{k}  BLUE {score['ship_0']} : {score['ship_1']} RED", True, W)
            screen.blit(s, (WIN_W - s.get_width() - 10, 28))
        emit()
        if v.post >= POST_TICKS:
            break
        pos += step if v.i < last else min(step, 1.0)
    w = (rep.get("result") or {}).get("winner")
    score[None if w is None else ("ship_0" if (w in ("ship_0", "team_0") or str(w).startswith("f")) else "ship_1")] += 1
    emit(fps)
# final card
screen.fill((8, 20, 32))
center(big, "FINAL", 250, W)
center(mid, f"BLUE {score['ship_0']}  :  {score['ship_1']} RED", 350, (250, 220, 120))
center(mid, f"draws {score[None]}", 410, W)
emit(fps * 4)
ff.stdin.close(); ff.wait()
print("score", score, "wrote", out)
