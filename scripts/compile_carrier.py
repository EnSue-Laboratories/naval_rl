"""python scripts/compile_carrier.py OUT.mp4 SEGMENT... [--card LINE]...

鹈鹕号 carrier highlight video (adapted from refit_work/compile_refit.py):
OUT.mp4 then segments REPLAY::START::END::SPEED::NAMES::TITLE::SUB, then
optional --card lines. A tracking camera (VIEW world px wide) follows the
carrier, its target and the air wing, so the 3000 px sea stays readable."""
import json, math, os, subprocess, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
os.environ["SDL_VIDEODRIVER"] = "dummy"
sys.path.insert(0, str(ROOT / "viewer"))
import imageio_ffmpeg, numpy as np, pygame, replay_viewer, sfx
from replay_viewer import CJK_FONTS, POST_TICKS, WIN_H, WIN_W, Viewer
from pelican import pelican_bike

VIEW = 1550.0
argv = sys.argv[1:]
card, intro = [], []
while "--card" in argv:
    k = argv.index("--card"); card.append(argv[k + 1]); del argv[k:k + 2]
while "--intro" in argv:      # first = title, rest = lines (default: the class sheet)
    k = argv.index("--intro"); intro.append(argv[k + 1]); del argv[k:k + 2]
out, segs = argv[0], argv[1:]
fps = 30
pygame.init()
screen = pygame.display.set_mode((WIN_W, WIN_H))
cjk = pygame.font.match_font(CJK_FONTS)
big, mid, small = (pygame.font.Font(cjk, n) for n in (52, 30, 22))
tiny = pygame.font.Font(cjk, 17)
tmp = out + ".video.mp4"
ff = subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "rawvideo",
                       "-pix_fmt", "rgb24", "-s", f"{WIN_W}x{WIN_H}", "-r", str(fps), "-i", "-",
                       "-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p", "-crf", "26", tmp],
                      stdin=subprocess.PIPE)
audio = np.zeros(sfx.SR * 120, dtype=np.float32)
frames = [0]
W, GOLD, BLUE = (230, 235, 240), (250, 220, 120), (120, 185, 255)

def emit(n=1):
    data = pygame.image.tostring(screen, "RGB")
    for _ in range(n):
        ff.stdin.write(data)
    frames[0] += n

def center(font, txt, y, col):
    img = font.render(txt, True, col)
    screen.blit(img, (WIN_W // 2 - img.get_width() // 2, y))

def air_panel(v, tick):
    for n, cv in enumerate(s for s in tick["ships"] if s.get("air") and not s["dead"]):
        one_panel(v, tick, cv, 30 + 128 * n)


def one_panel(v, tick, cv, top):
    air = cv["air"]
    up = sum(1 for pl in tick.get("planes") or () if pl[1] == cv["agent"] and pl[2] == "s")
    col = v._col(cv["agent"])
    pw, ph = 236, 112
    panel = pygame.Surface((pw, ph), pygame.SRCALPHA); panel.fill((0, 0, 0, 160))
    screen.blit(panel, (WIN_W - pw - 8, top))
    screen.blit(pelican_bike(tuple(col), 46, 1, False, True), (WIN_W - pw, top + 6))
    x0 = WIN_W - pw + 58
    lo = {"A": "反舰", "S": "反潜", "F": "制空"}.get(air[6] if len(air) > 6 else "A", "反舰")
    screen.blit(tiny.render(f"小鹈鹕 空中 {up} · {lo}", True, col), (x0, top + 6))
    screen.blit(tiny.render(f"甲板 {air[0]} (+{air[1]} 挂弹)", True, W), (x0, top + 28))
    screen.blit(tiny.render(f"损失 {air[2]} / 240", True, (255, 150, 120) if air[2] else W),
                (x0, top + 50))
    aew = ("预警机 在空 · 全图视野" if air[3] else "预警机 起飞中" if air[4] <= 0
           else f"预警机 被击落 · {air[4]:.0f}s 后补")
    screen.blit(tiny.render(aew, True, (150, 220, 255) if air[3] else (255, 150, 120)),
                (WIN_W - pw, top + 82))

screen.fill((8, 20, 32))
center(pygame.font.Font(cjk, 44), intro[0] if intro else "鹈鹕号 航空母舰 (wpd 2026-12-13)", 150, W)
for i, l in enumerate(intro[1:] or ["1800 血 · 30 节 · 转向笨重 · 4 密集阵 + 8 加特林 · 无主炮无导弹",
                       "小鹈鹕 ×240 · 4 弹射器每 8 秒 4 架 · 每架 2 枚反舰导弹 (150)",
                       "防区外 450 px 发射 · 航程 2000 px 往返 · 落舰 20 s 挂弹",
                       "预警机：全图看见水面舰艇 (潜艇除外) · 被击落 120 s 后补"]):
    center(small, l, 230 + 34 * i, (190, 205, 220))
screen.blit(pelican_bike((90, 160, 255), 120, 1, False, True), (WIN_W // 2 - 130, 400))
screen.blit(pelican_bike((90, 160, 255), 140, -1, True, False), (WIN_W // 2 + 10, 392))
emit(int(fps * 4.0))
for seg in segs:
    p, a, b, sp, names, title, sub = seg.split("::")
    rep = json.load(open(p))
    for ag, nm in zip(sorted(rep["agents"]), names.split("|")):
        rep["agents"][ag]["name"] = nm
    a, b, sp = int(a), int(b), float(sp)
    screen.fill((8, 20, 32))
    center(big, title, 230, W)
    center(mid, sub, 310, GOLD)
    emit(int(fps * 2.2))
    v = Viewer(rep)
    v.show_radar = True
    v.plane_icon_w = 24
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
        cx = sum(s["x"] for s in live) / len(live)
        cy = sum(s["y"] for s in live) / len(live)
        span = max([abs(s["x"] - cx) for s in live] + [abs(s["y"] - cy) for s in live]) * 2
        want = min(M, max(VIEW, span * 1.25 + 300.0))       # zoom out to keep both in view
        if cam is None:
            cam = [cx, cy, want]
        cam[0] += (cx - cam[0]) * 0.05
        cam[1] += (cy - cam[1]) * 0.05
        cam[2] += (want - cam[2]) * 0.05
        view = cam[2]
        scale = WIN_W / view
        x0 = min(max(cam[0] - view / 2, 0.0), M - view)
        y0 = min(max(cam[1] - view / 2, 0.0), M - view)
        v.cam = (x0, y0)
        v.draw(screen, scale)
        air_panel(v, tk)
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
