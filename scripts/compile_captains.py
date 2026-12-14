#!/usr/bin/env python
"""Render captain-vs-captain replays into one mp4 (title / result cards,
team colours and HUD names per captain).

    python scripts/compile_captains.py OUT.mp4 SPEED "NameA" "NameB" \\
        replay1.json::subtitle [replay2.json::subtitle ...] [--summary "line"]...

Team 0 (the a* ships) is drawn as NameA, team 1 as NameB.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

os.environ["SDL_VIDEODRIVER"] = "dummy"
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "viewer"))
import imageio_ffmpeg  # noqa: E402
import numpy as np  # noqa: E402
import pygame  # noqa: E402
import replay_viewer  # noqa: E402
import sfx  # noqa: E402
from replay_viewer import CJK_FONTS, POST_TICKS, WIN_H, WIN_W, Viewer  # noqa: E402

COL_A = [(255, 150, 70), (255, 185, 110), (235, 120, 50), (255, 170, 90), (225, 140, 80)]
COL_B = [(70, 215, 190), (110, 235, 215), (50, 185, 170), (90, 200, 230), (60, 225, 160)]


def main():
    argv = sys.argv[1:]
    summary = []
    while "--summary" in argv:
        k = argv.index("--summary")
        summary.append(argv[k + 1])
        del argv[k:k + 2]
    out, speed, name_a, name_b, paths = argv[0], float(argv[1]), argv[2], argv[3], argv[4:]
    replay_viewer.TEAM_PALETTES[0] = COL_A
    replay_viewer.TEAM_PALETTES[1] = COL_B
    replay_viewer.TEAM_NAMES[0] = name_a
    replay_viewer.TEAM_NAMES[1] = name_b
    fps = 30
    pygame.init()
    screen = pygame.display.set_mode((WIN_W, WIN_H))
    cjk = pygame.font.match_font(CJK_FONTS)
    big = pygame.font.Font(cjk, 56)
    mid = pygame.font.Font(cjk, 30)
    small = pygame.font.Font(cjk, 20)
    video_tmp = out + ".video.mp4"
    ff = subprocess.Popen(
        [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "rawvideo",
         "-pix_fmt", "rgb24", "-s", f"{WIN_W}x{WIN_H}", "-r", str(fps), "-i", "-",
         "-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p", "-crf", "26",
         video_tmp], stdin=subprocess.PIPE)
    audio = np.zeros(sfx.SR * 60 * 20, dtype=np.float32)
    frames = [0]

    def emit(n=1):
        data = pygame.image.tostring(screen, "RGB")
        for _ in range(n):
            ff.stdin.write(data)
        frames[0] += n

    def center(font, txt, y, col):
        img = font.render(txt, True, col)
        screen.blit(img, (WIN_W // 2 - img.get_width() // 2, y))

    def versus(y):
        a = mid.render(name_a, True, COL_A[0])
        v = mid.render("  vs  ", True, (200, 205, 210))
        b = mid.render(name_b, True, COL_B[0])
        x = WIN_W // 2 - (a.get_width() + v.get_width() + b.get_width()) // 2
        for img in (a, v, b):
            screen.blit(img, (x, y))
            x += img.get_width()

    W, GOLD = (230, 235, 240), (250, 220, 120)
    screen.fill((8, 20, 32))
    center(big, "舰队指挥官对决", 200, W)
    versus(290)
    center(small, "两个AI各写一个脚本舰长，指挥同样的7艘船：", 350, (170, 180, 190))
    center(small, "狗子号 · 小狗子号×2 · 柯基号×2 · 狗粮袋子号 · 猫猫号", 378, (170, 180, 190))
    center(small, "只看各船自己的观测，限时45分钟，互相看不到代码", 406, (170, 180, 190))
    for i, line in enumerate(summary):
        center(mid if i == 0 else small, line, 450 + 40 * i, GOLD if i == 0 else W)
    emit(int(fps * 4))
    for k, p in enumerate(paths):
        p, _, sub = p.partition("::")
        rep = json.load(open(p))
        res = rep.get("result") or {}
        screen.fill((8, 20, 32))
        center(big, f"第{'一二三四五六七八'[k]}局", 230, W)
        versus(320)
        center(mid, sub, 380, GOLD)
        center(small, f"seed {rep['seed']}  ·  {speed:g}倍速  ·  {name_a} 西边 / {name_b} 东边",
               440, (140, 150, 160))
        emit(int(fps * 2.5))
        v = Viewer(rep)
        v.show_radar = False
        if hasattr(v, "set_voice_speed"):
            v.set_voice_speed(speed)
        scale = WIN_W / rep["config"]["map_size"]
        step = speed / (fps * rep["config"]["dt"])
        tr = sfx.track(rep, speed)
        a0 = int(frames[0] / fps * sfx.SR)
        b0 = min(len(audio), a0 + len(tr))
        audio[a0:b0] += 0.45 * tr[:b0 - a0]
        pos, last = 0.0, v.n - 1
        while True:
            v.i = min(last, int(pos))
            v.post = max(0, min(POST_TICKS, int(pos) - last))
            v.draw(screen, scale)
            emit()
            if v.post >= POST_TICKS:
                break
            pos += step if v.i < last else min(step, 1.0)
        shade = pygame.Surface((WIN_W, WIN_H), pygame.SRCALPHA)
        shade.fill((0, 0, 0, 170))
        screen.blit(shade, (0, 0))
        win = res.get("winner")
        wname = {"team_0": name_a, "team_1": name_b}.get(win)
        center(big, f"{wname} 胜" if wname else "平局", 240,
               COL_A[0] if win == "team_0" else COL_B[0] if win == "team_1" else GOLD)
        last_t = rep["ticks"][-1]["ships"]
        alive = {0: 0, 1: 0}
        for s_ in last_t:
            t = rep["agents"][s_["agent"]].get("team", 0)
            alive[t] += s_["hp"] > 0
        center(mid, f"{name_a} 剩 {alive[0]}/7    ·    {name_b} 剩 {alive[1]}/7", 340, W)
        center(small, f"用时 {res.get('metrics', {}).get('time_s', 0):.0f} 秒", 400, (170, 180, 190))
        emit(int(fps * 3))
    ff.stdin.close()
    ff.wait()
    wav = out + ".wav"
    sfx.write_wav(wav, audio[:int(frames[0] / fps * sfx.SR)])
    subprocess.check_call([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error",
                           "-i", video_tmp, "-i", wav, "-c:v", "copy", "-c:a", "aac",
                           "-b:a", "96k", "-shortest", out])
    os.remove(video_tmp)
    os.remove(wav)
    print("wrote", out)


if __name__ == "__main__":
    main()
