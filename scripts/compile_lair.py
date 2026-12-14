"""python scripts/compile_lair.py OUT.mp4 REPLAY --seg T0 T1 SPEED MODE CAPTION [--seg ...]
    [--title TEXT] [--card LINE]...

捅海盗老窝 video (scripts/lair_raid.py --record): one replay cut into
segments (sim seconds T0..T1 at SPEED x), each with its own camera (round 2 uses
only "wide": the fixed full-map view, wpd):

  lair   fixed on the lair (skiffs pouring out of the harbour)
  fleet  frames our live ships (the approach)
  swarm  follows the densest skiff cluster (the skiff fight, zoomed in)
  steam  frames the live steam battleships + our nearest ships
  wide   the whole map

Skiffs are drawn 1.8x with a red halo ring so they read on the big map
(the viewer's ``skiff_scale`` / ``skiff_halo``); the camera eases between
targets. A HUD shows the lair's HP, skiffs afloat / launched / sunk, steam
BBs and motherships left, our ships and the air wing."""
import json
import math
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ["SDL_VIDEODRIVER"] = "dummy"
sys.path.insert(0, str(ROOT / "viewer"))
import imageio_ffmpeg  # noqa: E402
import numpy as np  # noqa: E402
import pygame  # noqa: E402
import sfx  # noqa: E402
from replay_viewer import CJK_FONTS, POST_TICKS, WIN_H, WIN_W, Viewer  # noqa: E402

argv = sys.argv[1:]
segs, card, title = [], [], "捅海盗老窝"
while "--seg" in argv:
    k = argv.index("--seg")
    a, b, sp, mode, cap = argv[k + 1:k + 6]
    segs.append((float(a), float(b), float(sp), mode, cap))
    del argv[k:k + 6]
while "--card" in argv:
    k = argv.index("--card")
    card.append(argv[k + 1])
    del argv[k:k + 2]
if "--title" in argv:
    k = argv.index("--title")
    title = argv[k + 1]
    del argv[k:k + 2]
out, rp = argv[:2]
fps = 30
VIEW = {"lair": 900.0, "fleet": 1500.0, "swarm": 800.0, "steam": 1100.0, "wide": None}

pygame.init()
screen = pygame.display.set_mode((WIN_W, WIN_H))
cjk = pygame.font.match_font(CJK_FONTS)
big, mid, small, tiny = (pygame.font.Font(cjk, n) for n in (44, 26, 18, 15))
tmp = out + ".video.mp4"
ff = subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f",
                       "rawvideo", "-pix_fmt", "rgb24", "-s", f"{WIN_W}x{WIN_H}", "-r", str(fps),
                       "-i", "-", "-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p",
                       "-crf", "26", tmp], stdin=subprocess.PIPE)
audio = np.zeros(sfx.SR * 180, dtype=np.float32)
frames = [0]
W_, GOLD, RED, GREEN = (230, 235, 240), (250, 220, 120), (255, 110, 110), (130, 230, 150)


def emit(n=1):
    data = pygame.image.tostring(screen, "RGB")
    for _ in range(n):
        ff.stdin.write(data)
    frames[0] += n


def center(font, txt, y, col):
    img = font.render(txt, True, col)
    screen.blit(img, (WIN_W // 2 - img.get_width() // 2, y))


rep = json.load(open(rp))
agents = rep["agents"]
cls = {a: (v.get("class") or "") for a, v in agents.items()}
team = {a: v.get("team", 0) for a, v in agents.items()}
M = float(rep["config"]["map_size"])
dt = float(rep["config"].get("dt") or 0.5)
res = rep.get("result") or {}
raid = ((res.get("metrics") or {}).get("smuggle") or {}).get("raid") or {}
CN = {"battleship": "狗子号", "cruiser": "小狗子号", "destroyer": "柯基号", "submarine": "猫猫号",
      "supply": "狗粮袋子号", "carrier": "鹈鹕号"}

# title card
screen.fill((8, 20, 32))
center(big, title, 170, W_)
LAIR_MAX = float(((agents.get("lair") or {}).get("stats") or {}).get("max_hp", 8000.0))
N_ST = sum(1 for c in cls.values() if c == "steam")
N_MO = sum(1 for c in cls.values() if c == "smuggler")
center(mid, os.environ.get("INTRO", "舰队进攻海盗老窝：老窝每10秒放出20艘快艇"), 250, GOLD)
center(small, os.environ.get("DEFENCE", f"守军：海盗老窝 {LAIR_MAX:.0f}血 (机枪巢+岸炮) · "
                                        f"蒸汽战列舰×{N_ST} · 走私母船×{N_MO} (各10艇)"), 300, W_)
center(small, "我方：" + " · ".join(f"{CN[c]}" + (f"×{n}" if n > 1 else "")
                                  for c, n in ((c, sum(1 for a in cls if team[a] == 0
                                                       and cls[a] == c))
                                               for c in CN) if n), 335, (150, 200, 255))
center(small, "老窝被摧毁 = 舰队胜；舰队全灭或 1500 秒超时 = 海盗胜", 370, W_)
center(tiny, os.environ.get("NOTE", f"seed {rep['seed']} · 全部脚本指挥 · 快艇放大1.8倍+红圈显示"),
       410, (140, 150, 160))
emit(int(fps * 3.0))

v = Viewer(rep)
v.show_radar = False
v.skiff_scale = 1.8
v.skiff_halo = True
v.skiff_labels = False      # hundreds of skiffs: no per-boat HP / name / speed text
v.show_hud = False          # the compile HUD replaces the viewer's header + ship table
v.show_lines = False
v.show_aim = False
v.plane_icon_w = 16
if hasattr(v, "_draw_fleet_overlay"):
    v._draw_fleet_overlay = lambda *_: None
launched = sunk = 0
cum = []                       # per tick: (launched, sunk) so far
for tk in v.ticks:
    for e in tk.get("events") or ():
        if e["type"] == "skiff_launch":
            launched += 1
        elif e["type"] == "sink" and cls.get(e.get("agent")) == "skiff":
            sunk += 1
    cum.append((launched, sunk))


def hud(tk, cap):
    ships = tk["ships"]
    alive = {s["agent"]: not s["dead"] for s in ships}
    hp = {s["agent"]: s["hp"] for s in ships}
    lair_hp = max(0.0, hp.get("lair", 0.0))
    sk = sum(1 for a, c in cls.items() if c == "skiff" and alive.get(a))
    st = sum(1 for a, c in cls.items() if c == "steam" and alive.get(a))
    mo = sum(1 for a, c in cls.items() if c == "smuggler" and alive.get(a))
    own = sum(1 for a in cls if team[a] == 0 and alive.get(a))
    ownt = sum(1 for a in cls if team[a] == 0)
    up = sum(1 for pl in tk.get("planes") or () if pl[2] == "s")
    la, su = cum[v.i]
    lines = [(W_, f"t = {tk['t']:.0f} s"),
             ((150, 200, 255), f"我方舰艇 {own}/{ownt} · 小鹈鹕空中 {up}"),
             ((255, 140, 120), f"快艇 海上 {sk} · 放出 {la} · 击沉 {su}"),
             ((255, 190, 120), f"蒸汽战列舰 {st}/{N_ST} · 走私母船 {mo}/{N_MO}")]
    panel = pygame.Surface((260, 10 + 21 * len(lines) + 26), pygame.SRCALPHA)
    panel.fill((0, 0, 0, 165))
    screen.blit(panel, (8, 8))
    for n, (c, l) in enumerate(lines):
        screen.blit(small.render(l, True, c), (16, 12 + 21 * n))
    y = 14 + 21 * len(lines)
    screen.blit(tiny.render("海盗老窝", True, GOLD), (16, y))
    pygame.draw.rect(screen, (60, 60, 60), (86, y + 3, 170, 11))
    pygame.draw.rect(screen, (220, 70, 60), (86, y + 3, int(170 * lair_hp / LAIR_MAX), 11))
    if cap:
        img = mid.render(cap, True, GOLD)
        bar = pygame.Surface((img.get_width() + 24, img.get_height() + 10), pygame.SRCALPHA)
        bar.fill((0, 0, 0, 170))
        x0 = WIN_W // 2 - bar.get_width() // 2
        screen.blit(bar, (x0, WIN_H - bar.get_height() - 14))
        screen.blit(img, (x0 + 12, WIN_H - bar.get_height() - 9))


def target(tk, mode):
    """(cx, cy, view) for this tick's camera."""
    ships = [s for s in tk["ships"] if not s["dead"]]
    lair = next((s for s in tk["ships"] if s["agent"] == "lair"), None)
    own = [s for s in ships if team[s["agent"]] == 0]
    if mode == "wide":
        return M / 2, M / 2, M
    if mode == "lair" and lair is not None:
        return lair["x"] - 250.0, lair["y"], VIEW["lair"]
    if mode == "swarm":
        sk = np.array([(s["x"], s["y"]) for s in ships if cls[s["agent"]] == "skiff"])
        if len(sk) >= 3:
            d = np.hypot(sk[:, None, 0] - sk[None, :, 0], sk[:, None, 1] - sk[None, :, 1])
            best = int(np.argmax((d < 300.0).sum(1)))
            near = sk[d[best] < 350.0]
            return float(near[:, 0].mean()), float(near[:, 1].mean()), VIEW["swarm"]
        mode = "fleet"
    if mode == "steam":
        st = [s for s in ships if cls[s["agent"]] == "steam"]
        if st:
            cx = sum(s["x"] for s in st) / len(st)
            cy = sum(s["y"] for s in st) / len(st)
            if own:
                o = min(own, key=lambda s: math.hypot(s["x"] - cx, s["y"] - cy))
                pts = st + [o]
            else:
                pts = st
            xs, ys = [s["x"] for s in pts], [s["y"] for s in pts]
            span = max(max(xs) - min(xs), max(ys) - min(ys))
            return ((min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2,
                    min(M, max(VIEW["steam"], span * 1.2 + 200.0)))
        mode = "fleet"
    pts = [s for s in own if cls[s["agent"]] != "carrier"] or own or ships
    xs, ys = [s["x"] for s in pts], [s["y"] for s in pts]
    span = max(max(xs) - min(xs), max(ys) - min(ys))
    return ((min(xs) + max(xs)) / 2 + 150.0, (min(ys) + max(ys)) / 2,
            min(M, max(VIEW["fleet"], span * 1.2 + 300.0)))


cam = None
for (t0, t1, sp, mode, cap) in segs:
    a = max(0, min(v.n - 1, int(round(t0 / dt))))
    last = max(a, min(v.n - 1, int(round(t1 / dt))))
    sub = dict(rep)
    sub["ticks"] = rep["ticks"][a:last + 1]
    tr = sfx.track(sub, sp)
    a0 = int(frames[0] / fps * sfx.SR)
    b0 = min(len(audio), a0 + len(tr))
    audio[a0:b0] += 0.4 * tr[:b0 - a0]
    step = sp / (fps * dt)
    pos = float(a)
    while True:
        v.i = min(last, int(pos))
        v.post = max(0, min(POST_TICKS, int(pos) - last)) if last == v.n - 1 else 0
        tk = v.ticks[v.i]
        cx, cy, view = target(tk, mode)
        if cam is None:
            cam = [cx, cy, view]
        k = 0.08
        cam[0] += (cx - cam[0]) * k
        cam[1] += (cy - cam[1]) * k
        cam[2] += (view - cam[2]) * k
        vw = min(M, cam[2])
        x0 = min(max(cam[0] - vw / 2, 0.0), M - vw)
        y0 = min(max(cam[1] - vw / 2, 0.0), M - vw)
        v.cam = (x0, y0)
        v.draw(screen, WIN_W / vw)
        hud(tk, cap)
        emit()
        if pos >= last and (last < v.n - 1 or v.post >= POST_TICKS):
            break
        pos += step if v.i < last else min(step, 1.0)

win = res.get("winner") == "team_0"
screen.fill((8, 20, 32))
center(big, "老窝被端了！" if win else "进攻失败…", 160, GREEN if win else RED)
for i, l in enumerate(card):
    center(mid if i == 0 else small, l, 250 + 40 * i, GOLD if i == 0 else W_)
emit(int(fps * 4))
ff.stdin.close()
ff.wait()
wav = out + ".wav"
sfx.write_wav(wav, audio[:int(frames[0] / fps * sfx.SR)])
subprocess.check_call([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-i", tmp,
                       "-i", wav, "-c:v", "copy", "-c:a", "aac", "-b:a", "96k", "-shortest", out])
os.remove(tmp)
os.remove(wav)
print("wrote", out, round(frames[0] / fps, 1), "s")
