"""python scripts/compile_fleet_carrier.py OUT.mp4 REPLAY START END SPEED TITLE SUB [--card LINE]...

Fleet carrier video (scripts/fleet_carrier.py --record): 狗子号 fleet in
orange vs the 鹈鹕号 group in teal, a legend + per-carrier air panels, and
a tracking camera that zooms to keep every live ship in view (planes are
fixed-size sprites, so they stay visible on the 4000 px sea). Mixed goz
fleets (--fleet) get a per-class legend with SAMs left; the title card lists
the classes in the replay; --intro LINE replaces the default intro lines."""
import json, os, subprocess, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
os.environ["SDL_VIDEODRIVER"] = "dummy"
sys.path.insert(0, str(ROOT / "viewer"))
import imageio_ffmpeg, numpy as np, pygame, replay_viewer, sfx
from replay_viewer import CJK_FONTS, POST_TICKS, WIN_H, WIN_W, Viewer
from pelican import pelican_bike

GOZ = [(255, 150, 50), (255, 180, 90), (235, 125, 40), (255, 200, 120), (225, 150, 70)]
PEL = [(60, 210, 200), (110, 235, 220), (40, 175, 190)]
replay_viewer.TEAM_PALETTES[0] = GOZ
replay_viewer.TEAM_PALETTES[1] = PEL
replay_viewer.TEAM_NAMES.update({0: "GOZ", 1: "PELICAN"})

VIEW = 1700.0
argv = sys.argv[1:]
card = []
while "--card" in argv:
    k = argv.index("--card"); card.append(argv[k + 1]); del argv[k:k + 2]
intro = []
while "--intro" in argv:
    k = argv.index("--intro"); intro.append(argv[k + 1]); del argv[k:k + 2]
CN = {"battleship": "狗子号", "cruiser": "小狗子号", "destroyer": "柯基号", "carrier": "鹈鹕号"}
LO = {"A": "反舰导弹", "S": "反潜", "F": "制空", "T": "鱼雷机", "K": "攻击机"}
out, rp, a, b, sp, title, sub = argv[:7]
a, b, sp = int(a), int(b), float(sp)
fps = 30
pygame.init()
screen = pygame.display.set_mode((WIN_W, WIN_H))
cjk = pygame.font.match_font(CJK_FONTS)
big, mid, small = (pygame.font.Font(cjk, n) for n in (46, 28, 21))
tiny = pygame.font.Font(cjk, 16)
tmp = out + ".video.mp4"
ff = subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "rawvideo",
                       "-pix_fmt", "rgb24", "-s", f"{WIN_W}x{WIN_H}", "-r", str(fps), "-i", "-",
                       "-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p", "-crf", "26", tmp],
                      stdin=subprocess.PIPE)
audio = np.zeros(sfx.SR * 120, dtype=np.float32)
frames = [0]
W, GOLD = (230, 235, 240), (250, 220, 120)


def emit(n=1):
    data = pygame.image.tostring(screen, "RGB")
    for _ in range(n):
        ff.stdin.write(data)
    frames[0] += n


def center(font, txt, y, col):
    img = font.render(txt, True, col)
    screen.blit(img, (WIN_W // 2 - img.get_width() // 2, y))


def legend(v, tk):
    ships = tk["ships"]
    team = v.team_of
    alive = lambda t: sum(1 for s in ships if not s["dead"] and team.get(s["agent"]) == t)  # noqa: E731
    tot = lambda t: sum(1 for s in ships if team.get(s["agent"]) == t)  # noqa: E731
    up = sum(1 for pl in tk.get("planes") or () if pl[2] == "s")
    lost = sum(s["air"][2] for s in ships if s.get("air"))
    cls = lambda a: (v.replay["agents"].get(a) or {}).get("class", "")  # noqa: E731
    lines = []
    for c in ("battleship", "cruiser", "destroyer"):
        mine = [s for s in ships if team.get(s["agent"]) == 0 and cls(s["agent"]) == c]
        if not mine:
            continue
        live = [s for s in mine if not s["dead"]]
        sam = sum(s.get("sam", 0) for s in live)
        lines.append((GOZ[0], f"■ {CN[c]} {len(live)}/{len(mine)} · SAM {sam}"))
    lines += [(PEL[0], f"■ 鹈鹕号 航母 {alive(1)}/{tot(1)}"),
              (W, f"小鹈鹕 空中 {up} · 损失 {lost}"),
              (W, f"t = {tk['t']:.0f} s")]
    pw = 250
    panel = pygame.Surface((pw, 8 + 22 * len(lines)), pygame.SRCALPHA); panel.fill((0, 0, 0, 165))
    screen.blit(panel, (8, 26))
    for n, (c, l) in enumerate(lines):
        screen.blit(small.render(l, True, c), (16, 28 + 22 * n))


def air_panels(v, tk):
    cvs = [s for s in tk["ships"] if s.get("air")]
    for n, cv in enumerate(cvs):
        air = cv["air"]
        col = v._col(cv["agent"])
        top = 26 + 62 * n
        pw, ph = 280, 56
        panel = pygame.Surface((pw, ph), pygame.SRCALPHA); panel.fill((0, 0, 0, 160))
        screen.blit(panel, (WIN_W - pw - 8, top))
        screen.blit(pelican_bike(tuple(col), 34, 1, False, True), (WIN_W - pw - 2, top + 10))
        x0 = WIN_W - pw + 36
        name = (v.replay["agents"].get(cv["agent"]) or {}).get("name", cv["agent"])
        if cv["dead"]:
            screen.blit(tiny.render(f"{name} 已沉没", True, (255, 120, 110)), (x0, top + 6))
            continue
        up = sum(1 for pl in tk.get("planes") or () if pl[1] == cv["agent"] and pl[2] == "s")
        lo = LO.get(air[6] if len(air) > 6 else "A", "")
        screen.blit(tiny.render(f"{name} · 空中 {up} · 甲板 {air[0]} · {lo}", True, col),
                    (x0, top + 6))
        aew = "预警机 在空" if air[3] else "预警机 补发"
        screen.blit(tiny.render(f"损失 {air[2]}/240 · {aew}", True, W), (x0, top + 30))


screen.fill((8, 20, 32))
center(pygame.font.Font(cjk, 40), title, 170, W)
center(mid, sub, 240, GOLD)
_rp0 = json.load(open(rp))
_cnt = {}
for _a, _v in _rp0["agents"].items():
    _cnt[_v.get("class", "")] = _cnt.get(_v.get("class", ""), 0) + 1
_goz = " + ".join(f"{CN[c]} ×{_cnt[c]}" for c in ("battleship", "cruiser", "destroyer") if c in _cnt)
lines0 = intro or [f"橙 = {_goz} (scripted, 横队推进)",
                   f"青 = 鹈鹕号 航母 ×{_cnt.get('carrier', 0)} (每艘 240 小鹈鹕 · 4 弹射器)",
                   "地图 4000 · 间距 2400"]
for _k, _l in enumerate(lines0):
    center(small, _l, 320 + 36 * _k, GOZ[0] if _k == 0 else PEL[0] if _k == 1 else (190, 205, 220))
_y0 = 320 + 36 * len(lines0) + 40
screen.blit(pelican_bike(PEL[0], 110, 1, False, True), (WIN_W // 2 - 250, _y0))
screen.blit(pelican_bike(PEL[1], 110, 1, False, False, "torpedo"), (WIN_W // 2 - 120, _y0))
screen.blit(pelican_bike(PEL[2], 110, -1, False, False, "bombs"), (WIN_W // 2 + 10, _y0))
screen.blit(pelican_bike(GOZ[0], 110, -1, False, False, "helo", 1), (WIN_W // 2 + 140, _y0))
emit(int(fps * 4.0))

rep = json.load(open(rp))
v = Viewer(rep)
v._draw_fleet_overlay = lambda *_: None
v.show_radar = True
v.plane_icon_w = int(os.environ.get("PLANE_ICON_W", "22"))   # px per sprite
if hasattr(v, "set_voice_speed"):
    v.set_voice_speed(sp)
step = sp / (fps * rep["config"]["dt"])
last = min(b, v.n - 1)
sub_rep = dict(rep); sub_rep["ticks"] = rep["ticks"][a:last + 1]
tr = sfx.track(sub_rep, sp)
a0 = int(frames[0] / fps * sfx.SR); b0 = min(len(audio), a0 + len(tr))
audio[a0:b0] += 0.45 * tr[:b0 - a0]
pos = float(a)
cam = None
M = float(rep["config"]["map_size"])
while True:
    v.i = min(last, int(pos))
    v.post = max(0, min(POST_TICKS, int(pos) - last)) if last == v.n - 1 else 0
    tk = v.ticks[v.i]
    live = [s for s in tk["ships"] if not s["dead"]] or tk["ships"]
    xs = [s["x"] for s in live]
    ys = [s["y"] for s in live]
    cx, cy = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2
    span = max(max(xs) - min(xs), max(ys) - min(ys))
    want = min(M, max(VIEW, span * 1.2 + 500.0))
    if cam is None:
        cam = [cx, cy, want]
    cam[0] += (cx - cam[0]) * 0.05
    cam[1] += (cy - cam[1]) * 0.05
    cam[2] += (want - cam[2]) * 0.05
    view = cam[2]
    x0 = min(max(cam[0] - view / 2, 0.0), M - view)
    y0 = min(max(cam[1] - view / 2, 0.0), M - view)
    v.cam = (x0, y0)
    v.draw(screen, WIN_W / view)
    legend(v, tk)
    air_panels(v, tk)
    emit()
    if pos >= last and (last < v.n - 1 or v.post >= POST_TICKS):
        break
    pos += step if v.i < last else min(step, 1.0)
screen.fill((8, 20, 32))
for i, l in enumerate(card):
    center(mid if i == 0 else small, l, 150 + 44 * i, GOLD if i == 0 else W)
emit(int(fps * 6))
ff.stdin.close(); ff.wait()
wav = out + ".wav"
sfx.write_wav(wav, audio[:int(frames[0] / fps * sfx.SR)])
subprocess.check_call([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-i", tmp, "-i", wav,
                       "-c:v", "copy", "-c:a", "aac", "-b:a", "96k", "-shortest", out])
os.remove(tmp); os.remove(wav)
print("wrote", out, frames[0] / fps, "s")
