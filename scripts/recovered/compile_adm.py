"""Full-map render of an admiral match: freezes at each command checkpoint while the admiral's
radio lines play (voice + subtitles), draws the ordered waypoints, fast-forwards the tail.
usage: compile_adm.py OUT.mp4 ADMDIR   env SPEED (2) T1 (fast-forward from) FAST (10) MAXT (stop) TITLE"""
import os, sys, json, subprocess, math
os.environ["SDL_VIDEODRIVER"] = "dummy"
sys.path.insert(0, 'naval_close/viewer')
import pygame, imageio_ffmpeg, numpy as np, soundfile as sf
import sfx
import replay_viewer as RV
from replay_viewer import Viewer, AGENT_COLORS
OW = OH = 800
RV.WIN_W = RV.WIN_H = OW
out, D = sys.argv[1], sys.argv[2]
SPEED = float(os.environ.get("SPEED", "2")); T1 = float(os.environ.get("T1", "150"))
FAST = float(os.environ.get("FAST", "10")); MAXT = float(os.environ.get("MAXT", "1e9"))
log = json.load(open(f"{D}/log.json")); radio = json.load(open(f"{D}/radio.json"))
rep = json.load(open(log["result"]["replay"]))
fps = 30; frames_out = 0
audio = np.zeros(sfx.SR * 60 * 15, dtype=np.float32)
pygame.init(); screen = pygame.display.set_mode((OW, OH))
CJK = "/System/Library/Fonts/Hiragino Sans GB.ttc"
fbig = pygame.font.Font(CJK, 52); mid = pygame.font.Font(CJK, 28); sub = pygame.font.Font(CJK, 25); small = pygame.font.Font(CJK, 20)
ff = subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                       "-s", f"{OW}x{OH}", "-r", str(fps), "-i", "-", "-vf", "scale=720:720", "-c:v", "libx264",
                       "-preset", "veryfast", "-pix_fmt", "yuv420p", "-crf", "27", out + ".v.mp4"], stdin=subprocess.PIPE)
def emit(n=1):
    global frames_out
    d = pygame.image.tostring(screen, "RGB")
    for _ in range(n): ff.stdin.write(d)
    frames_out += n
def shadow(txt, font, pos, col):
    screen.blit(font.render(txt, True, (0, 0, 0)), (pos[0] + 2, pos[1] + 2)); screen.blit(font.render(txt, True, col), pos)
def center(font, txt, y, col):
    img = font.render(txt, True, col); shadow(txt, font, (OW // 2 - img.get_width() // 2, y), col)
def wrap(t, n=27):
    return [t[i:i + n] for i in range(0, len(t), n)]
def add_audio(a, sr=24000):
    if sr != sfx.SR:
        a = np.interp(np.arange(0, len(a), sr / sfx.SR), np.arange(len(a)), a).astype(np.float32)
    s = int(frames_out / fps * sfx.SR); e = min(len(audio), s + len(a)); audio[s:e] += 0.9 * a[:e - s]
B, R, W, Y = AGENT_COLORS["ship_0"], AGENT_COLORS["ship_1"], (230, 235, 240), (250, 220, 120)
# title card
screen.fill((8, 20, 32)); center(fbig, os.environ.get("TITLE", "司令 Claude"), 250, W)
center(mid, "蓝军：Claude 亲自指挥（舰长们大约三成概率不听）", 340, B)
center(mid, "红军：PPO 舰长自由发挥", 385, R); center(small, "50 vs 50 · 2500 地图", 440, W); emit(fps * 3)
v = Viewer(rep); v._draw_hud = lambda *a, **kw: None
m = rep["config"]["map_size"]; scale = OW / m; dt = float(rep["config"].get("dt") or 0.1)
T = rep["ticks"]; last = len(T) - 1
tick_t = lambda i: T[i].get("t", i * dt)
battle = sfx.track(rep, SPEED, voice=False)
by_k = {}
for r in radio: by_k.setdefault(r["k"], []).append(r)
cks = [(c["t"], c["k"], c["orders"]) for c in log["checkpoints"]]
nb_label = log["labels"]
active = []; ci = 0; pos = 0.0; cur_sub = None
def draw_frame(subtitle=None, paused=False):
    v.draw(screen, scale)
    for o in active:
        x, y = o["x"] * scale, OH - o["y"] * scale
        pygame.draw.circle(screen, Y, (int(x), int(y)), 9, 2); pygame.draw.line(screen, Y, (x, y), (x, y - 22), 2)
        shadow(o["who"], small, (int(x) + 5, int(y) - 30), Y)
    sh = T[v.i]["ships"]
    nb = sum(1 for s in sh if s["agent"][0] == "f" and not s["dead"]); nr = sum(1 for s in sh if s["agent"][0] == "e" and not s["dead"])
    shadow(f"蓝 {nb}", mid, (12, 8), B); img = mid.render(f"红 {nr}", True, R); shadow(f"红 {nr}", mid, (OW - img.get_width() - 12, 8), R)
    tt = f"t={tick_t(v.i):.0f}s"; shadow(tt, small, (OW // 2 - 30, 12), W)
    if paused: shadow("【暂停】司令部频道", small, (OW // 2 - 60, 40), Y)
    elif tick_t(v.i) >= T1: shadow(f"快进 ×{FAST:.0f}", small, (OW // 2 - 40, 40), Y)
    if subtitle:
        lines = wrap(subtitle); h = 34 * len(lines) + 16
        bg = pygame.Surface((OW - 40, h), pygame.SRCALPHA); bg.fill((0, 0, 0, 170)); screen.blit(bg, (20, OH - h - 20))
        shadow("司令 Claude：", small, (32, OH - h - 14), Y)
        for j, ln in enumerate(lines): shadow(ln, sub, (32, OH - h + 10 + 34 * j), W)
while True:
    v.i = min(last, int(pos)); t = tick_t(v.i)
    if ci < len(cks) and t >= cks[ci][0]:
        tk, k, orders = cks[ci]; ci += 1
        for o in orders:
            active = [a for a in active if a["who"] != o["who"] and not (o["who"] == "ALL")]
            if o["do"] == "move": active.append(o)
        for r in by_k.get(k, []):
            a, sr = sf.read(f"{D}/{r['wav']}", dtype="float32"); add_audio(a, sr)
            draw_frame(r["text"], paused=True); emit(int(fps * (r["dur"] + 0.35)))
    if t >= MAXT or v.i >= last: break
    draw_frame()
    sp = SPEED if t < T1 else FAST
    if sp == SPEED:   # battle sfx only at normal speed
        s0 = int(t / SPEED * sfx.SR); seg = battle[s0:s0 + sfx.SR // fps]
        a0 = int(frames_out / fps * sfx.SR); audio[a0:a0 + len(seg)] += 0.7 * seg
    emit()
    pos += sp / (fps * dt)
res = log["result"]
screen.fill((8, 20, 32)); center(fbig, "战报", 200, W)
center(mid, f"{res['t']} 秒超时：蓝 {res['blue_alive']}  :  红 {res['red_alive']}", 300, Y)
center(mid, "蓝军活到最后的：三条补给船", 360, B)
center(mid, "红军后期自相残杀：一条潜艇鱼雷了自家 4 条补给船", 405, R)
center(small, "司令评语：这不是指挥的问题，是海的问题。", 470, W); emit(fps * 4)
ff.stdin.close(); ff.wait()
sf.write(out + ".wav", audio[:int(frames_out / fps * sfx.SR)], sfx.SR)
subprocess.check_call([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-i", out + ".v.mp4", "-i", out + ".wav",
                       "-c:v", "copy", "-c:a", "aac", "-b:a", "96k", out])
os.remove(out + ".v.mp4"); os.remove(out + ".wav"); print("wrote", out, frames_out / fps, "s")
