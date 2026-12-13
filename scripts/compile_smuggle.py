#!/usr/bin/env python
"""Render 缉私 (smuggle mode) replays into one mp4 with Chinese title and
result cards.

    python scripts/compile_smuggle.py OUT.mp4 SPEED replay1.json [replay2.json ...]
"""
import os
import subprocess
import sys
from pathlib import Path

os.environ["SDL_VIDEODRIVER"] = "dummy"
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "viewer"))
import imageio_ffmpeg  # noqa: E402
import numpy as np  # noqa: E402
import pygame  # noqa: E402
import sfx  # noqa: E402  (viewer/sfx.py: the procedural sound effects of the mp4 export)
from replay_viewer import CJK_FONTS, POST_TICKS, WIN_H, WIN_W, Viewer  # noqa: E402

NUM = "一二三四五六七八九十"


def main():
    out, speed, paths = sys.argv[1], float(sys.argv[2]), sys.argv[3:]
    fps = 30
    pygame.init()
    screen = pygame.display.set_mode((WIN_W, WIN_H))
    cjk = pygame.font.match_font(CJK_FONTS)
    big = pygame.font.Font(cjk, 60)
    mid = pygame.font.Font(cjk, 30)
    small = pygame.font.Font(cjk, 20)
    video_tmp = out + ".video.mp4"
    ff = subprocess.Popen(
        [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "rawvideo",
         "-pix_fmt", "rgb24", "-s", f"{WIN_W}x{WIN_H}", "-r", str(fps), "-i", "-",
         "-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p", "-crf", "26",
         video_tmp], stdin=subprocess.PIPE)
    audio = np.zeros(sfx.SR * 60 * 20, dtype=np.float32)   # room for 20 min
    frames = [0]

    def emit(n=1):
        data = pygame.image.tostring(screen, "RGB")
        for _ in range(n):
            ff.stdin.write(data)
        frames[0] += n

    def add_audio(track, at_frame):
        a0 = int(at_frame / fps * sfx.SR)
        b0 = min(len(audio), a0 + len(track))
        audio[a0:b0] += track[:b0 - a0]

    def center(font, txt, y, col):
        img = font.render(txt, True, col)
        screen.blit(img, (WIN_W // 2 - img.get_width() // 2, y))

    W, GOLD, RED, GREEN = (230, 235, 240), (250, 220, 120), (255, 110, 110), (130, 230, 150)
    for k, p in enumerate(paths):
        import json
        p, _, sub = p.partition("::")          # "replay.json::副标题" per match
        rep = json.load(open(p))
        res = rep.get("result") or {}
        mt = (res.get("metrics") or {}).get("smuggle") or {}
        screen.fill((8, 20, 32))
        center(big, os.environ.get("CARD", "缉私 · 第{n}局").format(n=NUM[k]), 220, W)
        sm0 = rep.get("smuggle") or {}
        n_m, mx0 = len(sm0.get("ships") or {}) or 10, sm0.get("max_leaks", 3)
        center(mid, os.environ.get("MATCHUP", f"舰队守西边禁区  vs  {n_m}艘走私母船 + 索马里快艇"),
               320, GOLD)
        center(small, os.environ.get("RULE", f"母船进禁区 = 漏网，漏网超过{mx0}艘算输（快艇不算）"),
               380, W)
        center(small, os.environ.get("FLEET_LINE",
                                     "狗子号 · 小狗子号×2 · 柯基号×2 · 猫猫号 · 狗粮袋子号×2"),
               420, (150, 165, 180))
        center(mid if sub else small,
               sub or os.environ.get("SUBTITLE", "舰队 = 训练过的模型；狗粮袋子号、走私母船、快艇 = 脚本"),
               450, GOLD if sub else (150, 165, 180))
        center(small, f"seed {rep['seed']}  ·  {speed:g}倍速", 490, (140, 150, 160))
        emit(int(fps * 2.5))
        v = Viewer(rep)
        v.show_radar = os.environ.get("RADAR", "0") == "1"   # rings clutter a 2000 px map
        if hasattr(v, "set_voice_speed"):
            v.set_voice_speed(speed)
        scale = WIN_W / rep["config"]["map_size"]
        step = speed / (fps * rep["config"]["dt"])
        # sound: the same sfx track the viewer's mp4 export uses (gun, hits,
        # missiles, torpedoes, sinks, crew voices), plus an alarm ping per leak
        tr = sfx.track(rep, speed)
        dt = float(rep["config"].get("dt") or 0.1)
        for i, tk in enumerate(rep["ticks"]):
            if any(e["type"] == "leak" for e in tk.get("events", ())):
                for d in (0.0, 0.18, 0.36):
                    a = int((i * dt / speed + d) * sfx.SR)
                    snd = sfx.SOUNDS["ping"]
                    b = min(len(tr), a + len(snd))
                    tr[a:b] += 0.8 * snd[:b - a]
        add_audio(0.45 * tr, frames[0])   # 5x playback stacks many sounds: keep headroom
        pos, last = 0.0, v.n - 1
        while True:
            v.i = min(last, int(pos))
            v.post = max(0, min(POST_TICKS, int(pos) - last))
            v.draw(screen, scale)
            emit()
            if v.post >= POST_TICKS:
                break
            pos += step if v.i < last else min(step, 1.0)
        win = res.get("winner") == "team_0"
        leaks, mx = mt.get("leaks", 0), mt.get("max_leaks", 3)
        shade = pygame.Surface((WIN_W, WIN_H), pygame.SRCALPHA)
        shade.fill((0, 0, 0, 170))
        screen.blit(shade, (0, 0))
        if sm0.get("duel"):      # pure duel: sunk / sunk / draw, no zone counters
            draw = res.get("winner") is None
            center(big, "平局" if draw else ("击沉母船！" if win else "我舰沉没…"), 250,
                   GOLD if draw else (GREEN if win else RED))
            hp = {s_["agent"]: s_["hp"] for s_ in rep["ticks"][-1]["ships"]} \
                if rep.get("ticks") else {}
            center(mid, f"我舰 {max(0, round(hp.get('f0', 0)))} 血   ·   母船 "
                        f"{max(0, round(hp.get('s0', 0)))} 血", 350, GOLD)
        else:
            center(big, "拦截成功！" if win else "走私得逞…", 250, GREEN if win else RED)
            center(mid, f"漏网 {leaks}/{mx}    拦截 {mt.get('intercepted', 0)}/{mt.get('total', 10)}",
                   350, GOLD)
        center(small, f"快艇击沉 {mt.get('skiffs_sunk', 0)}/{mt.get('skiffs_launched', 0)}   "
               f"用时 {res.get('metrics', {}).get('time_s', 0):.0f} 秒", 410, W)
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
