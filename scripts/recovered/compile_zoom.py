"""compile.py with a zoomed camera that follows the fighting; no HUD panel.
usage: compile_zoom.py OUT.mp4 SPEED replay...   env Z (zoom, default 2), TITLE"""
import os, sys, json, subprocess, math, collections
os.environ["SDL_VIDEODRIVER"] = "dummy"
sys.path.insert(0, os.environ.get('VIEWER', 'naval_close/viewer'))
import pygame, imageio_ffmpeg
import numpy as np
import sfx
import replay_viewer as RV
from replay_viewer import Viewer, POST_TICKS, AGENT_COLORS
OW = OH = 800
Z = float(os.environ.get("Z", "2"))
BW = int(OW * Z)
RV.WIN_W = RV.WIN_H = BW
fps = 30; frames_out = 0
audio = np.zeros(sfx.SR * 60 * 40, dtype=np.float32)
out, speed, paths = sys.argv[1], float(sys.argv[2]), sys.argv[3:]
video_tmp = out + ".video.mp4"
pygame.init()
screen = pygame.display.set_mode((OW, OH))
big = pygame.Surface((BW, BW))
fbig = pygame.font.SysFont("Menlo", 56, bold=True); mid = pygame.font.SysFont("Menlo", 30, bold=True)
small = pygame.font.SysFont("Menlo", 20, bold=True)
ff = subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "rawvideo",
     "-pix_fmt", "rgb24", "-s", f"{OW}x{OH}", "-r", str(fps), "-i", "-",
     "-vf", "scale=720:720", "-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p",
     "-crf", "28", video_tmp], stdin=subprocess.PIPE)
def emit(n=1):
    global frames_out
    d = pygame.image.tostring(screen, "RGB")
    for _ in range(n): ff.stdin.write(d)
    frames_out += n
def center(font, txt, y, col):
    img = font.render(txt, True, col); screen.blit(img, (OW // 2 - img.get_width() // 2, y))
def shadow(txt, font, pos, col):
    for d in ((2, 2),): screen.blit(font.render(txt, True, (0, 0, 0)), (pos[0] + d[0], pos[1] + d[1]))
    screen.blit(font.render(txt, True, col), pos)
score = collections.defaultdict(int)
B, R, W = AGENT_COLORS["ship_0"], AGENT_COLORS["ship_1"], (230, 235, 240)
for k, p in enumerate(paths, 1):
    rep = json.load(open(p))
    screen.fill((8, 20, 32))
    center(fbig, f"MATCH {k}/{len(paths)}", 250, W)
    center(mid, os.environ.get('TITLE', ''), 350, W)
    center(mid, f"{score['ship_0']}  :  {score['ship_1']}", 420, (250, 220, 120))
    emit(int(fps * 1.5))
    v = Viewer(rep)
    v._draw_hud = lambda *a, **kw: None
    if hasattr(v, 'set_voice_speed'): v.set_voice_speed(speed)
    tr = sfx.track(rep, speed); a0 = int(frames_out / fps * sfx.SR); b0 = min(len(audio), a0 + len(tr))
    audio[a0:b0] += tr[:b0 - a0]
    m = rep["config"]["map_size"]; scale = BW / m
    step = speed / (fps * rep["config"]["dt"])
    T = rep["ticks"]; last = v.n - 1
    # per-tick "action point": damage-weighted hit centroid over a window
    hp = []
    for t in T:
        hp.append([(e["x"], e["y"], e.get("damage", 50) * (20 if e["type"] == "nuke_detonation" else 1))
                   for e in t["events"] if "x" in e and e["type"] in ("hit", "nuke_detonation", "sink")])
    nukes = [i for i, t in enumerate(T) for e in t["events"] if e["type"] == "nuke_launch"]
    cam = None; pos = 0.0
    while True:
        v.i = min(last, int(pos)); v.post = max(0, min(POST_TICKS, int(pos) - last))
        pts = [q for j in range(max(0, v.i - 40), v.i + 1) for q in hp[j]]
        sw = 0
        if pts:
            best = max(pts, key=lambda a: sum(w for x, y, w in pts if (x - a[0]) ** 2 + (y - a[1]) ** 2 < 150 ** 2))
            near = [(x, y, w) for x, y, w in pts if (x - best[0]) ** 2 + (y - best[1]) ** 2 < 200 ** 2]
            sw = sum(w for _, _, w in near)
        if sw > 0: tgt = (sum(x * w for x, _, w in near) / sw, sum(y * w for _, y, w in near) / sw)
        else:
            al = [s for s in T[v.i]["ships"] if not s["dead"]] or T[v.i]["ships"]
            tgt = (sum(s["x"] for s in al) / len(al), sum(s["y"] for s in al) / len(al))
        cam = tgt if cam is None else (cam[0] + 0.04 * (tgt[0] - cam[0]), cam[1] + 0.04 * (tgt[1] - cam[1]))
        v.draw(big, scale)
        half = m / Z / 2
        cx = min(max(cam[0], half), m - half); cy = min(max(cam[1], half), m - half)
        px, py = int((cx - half) * scale), int(BW - (cy + half) * scale)
        screen.blit(big, (0, 0), pygame.Rect(px, py, OW, OH))
        sh = T[v.i]["ships"]
        nb = sum(1 for s in sh if s["agent"][0] == "f" and not s["dead"]); nr = sum(1 for s in sh if s["agent"][0] == "e" and not s["dead"])
        shadow(f"BLUE {nb}", small, (12, 10), B); img = small.render(f"RED {nr}", True, R)
        shadow(f"RED {nr}", small, (OW - img.get_width() - 12, 10), R)
        tt = f"t={T[v.i].get('t', v.i * 0.1):.0f}s"; shadow(tt, small, (OW // 2 - 40, 10), W)
        if any(0 <= v.i - n < 30 for n in nukes) and (v.i // 4) % 2 == 0:
            img = mid.render("NUCLEAR LAUNCH DETECTED", True, (255, 200, 60)); shadow("NUCLEAR LAUNCH DETECTED", mid, (OW // 2 - img.get_width() // 2, 50), (255, 200, 60))
        emit()
        if v.post >= POST_TICKS: break
        pos += step if v.i < last else min(step, 1.0)
    w = (rep.get("result") or {}).get("winner")
    score[None if w is None else ("ship_0" if (w in ("ship_0", "team_0") or str(w).startswith("f")) else "ship_1")] += 1
    emit(fps)
screen.fill((8, 20, 32)); center(fbig, "FINAL", 250, W)
center(mid, f"BLUE {score['ship_0']}  :  {score['ship_1']} RED", 350, (250, 220, 120)); emit(fps * 3)
ff.stdin.close(); ff.wait()
wav = out + ".wav"; sfx.write_wav(wav, audio[:int(frames_out / fps * sfx.SR)])
subprocess.check_call([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-i", video_tmp, "-i", wav, "-c:v", "copy", "-c:a", "aac", "-b:a", "80k", out])
os.remove(video_tmp); os.remove(wav); print("score", dict(score), "wrote", out)
