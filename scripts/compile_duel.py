#!/usr/bin/env python
"""Render trained-model duel replays (DUEL_SPEC.md) into one mp4: per-author
colours (Claude orange / Astra teal) and labels, title / result cards.

    python scripts/compile_duel.py OUT.mp4 SPEED \
        replay.json::SUB_AUTHOR::subtitle [replay2.json::SUB_AUTHOR::subtitle ...] \
        [--summary "line"]...

SUB_AUTHOR is claude or astra (who drove the submarine; the other drove the
battleship).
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


AUTH = {"claude": ("Claude (Opus)", COL_A), "astra": ("Astra (GPT-6.3)", COL_B)}
CLS_ZH = {"submarine": "猫猫号", "battleship": "狗子号"}


def main():
    argv = sys.argv[1:]
    summary = []
    while "--summary" in argv:
        k = argv.index("--summary")
        summary.append(argv[k + 1])
        del argv[k:k + 2]
    out, speed, paths = argv[0], float(argv[1]), argv[2:]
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

    def versus(y, la, ca, lb, cb, font=None):
        font = font or mid
        a = font.render(la, True, ca)
        v = font.render("  vs  ", True, (200, 205, 210))
        b = font.render(lb, True, cb)
        x = WIN_W // 2 - (a.get_width() + v.get_width() + b.get_width()) // 2
        for img in (a, v, b):
            screen.blit(img, (x, y))
            x += img.get_width()

    W, GOLD = (230, 235, 240), (250, 220, 120)
    screen.fill((8, 20, 32))
    center(pygame.font.Font(cjk, 44), "训练模型单挑：猫猫号 vs 狗子号", 196, W)
    versus(280, "Claude (Opus)", COL_A[0], "Astra (GPT-6.3)", COL_B[0])
    center(small, "两个AI各训练一艘潜艇和一艘战列舰（神经网络，不许手写战术）", 340, (170, 180, 190))
    center(small, "训练限时30分钟 · 每方4个CPU线程 · 互相看不到代码", 368, (170, 180, 190))
    for i, line in enumerate(summary):
        center(mid if i == 0 else small, line, 420 + 40 * i, GOLD if i == 0 else W)
    emit(int(fps * 4))
    for k, p in enumerate(paths):
        p, sub_auth, sub = (p.split("::") + ["", ""])[:3]
        bb_auth = "astra" if sub_auth == "claude" else "claude"
        rep = json.load(open(p))
        res = rep.get("result") or {}
        lab, col, team = {}, {}, {}
        for a, info in rep["agents"].items():
            auth = sub_auth if info["class"] == "submarine" else bb_auth
            lab[a] = f"{AUTH[auth][0]} {CLS_ZH[info['class']]}"
            col[a] = AUTH[auth][1]
            team[a] = int(info.get("team", 0))
            info["name"] = lab[a]
            replay_viewer.TEAM_PALETTES[team[a]] = col[a]
            replay_viewer.TEAM_NAMES[team[a]] = lab[a]
            replay_viewer.AGENT_COLORS[a] = col[a][0]
        sa = next(a for a in rep["agents"] if rep["agents"][a]["class"] == "submarine")
        ba = next(a for a in rep["agents"] if a != sa)
        screen.fill((8, 20, 32))
        center(big, f"Round {'AB'[k]}" if len(paths) == 2 else f"第{k + 1}局", 220, W)
        versus(310, lab[sa], col[sa][0], lab[ba], col[ba][0])
        center(mid, sub, 370, GOLD)
        center(small, f"seed {rep['seed']}  ·  {speed:g}倍速  ·  间距600 · 限时300秒", 430, (140, 150, 160))
        emit(int(fps * 2.5))
        v = Viewer(rep)
        v.colors.update({a: col[a][0] for a in col})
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
        shade.fill((0, 0, 0, 215))
        screen.blit(shade, (0, 0))
        fin = rep["ticks"][-1]["ships"]
        hp = {s_["agent"]: max(0.0, s_["hp"]) / rep["agents"][s_["agent"]]["stats"]["max_hp"]
              for s_ in fin}
        sunk = {a: hp.get(a, 0.0) <= 0 for a in rep["agents"]}
        if all(sunk.values()):
            win, how = None, "同归于尽"
        elif any(sunk.values()):
            win, how = next(a for a in rep["agents"] if not sunk[a]), "击沉"
        elif abs(hp[sa] - hp[ba]) < 0.01:
            win, how = None, "超时 · 血量相同"
        else:
            win, how = max(hp, key=hp.get), "超时 · 血量比例高"
        center(big, f"{lab[win]} 胜" if win else "平局", 240, col[win][0] if win else GOLD)
        center(mid, how, 320, W)
        center(small, f"剩余血量  {CLS_ZH['submarine']} {hp.get(sa, 0) * 100:.0f}%  ·  "
                      f"{CLS_ZH['battleship']} {hp.get(ba, 0) * 100:.0f}%  ·  用时 "
                      f"{rep['ticks'][-1].get('t', len(rep['ticks']) * rep['config']['dt']):.0f} 秒",
               380, (170, 180, 190))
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
