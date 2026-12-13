import os, sys, json
os.environ["SDL_VIDEODRIVER"] = "dummy"
sys.path.insert(0, os.environ.get('VIEWER', 'naval_rl/viewer'))
import pygame
from replay_viewer import Viewer, WIN_W, WIN_H
rep = json.load(open(sys.argv[1]))
pygame.init(); screen = pygame.display.set_mode((WIN_W, WIN_H))
v = Viewer(rep); scale = WIN_W / rep['config']['map_size']
ev = [(i, e['type']) for i, t in enumerate(rep['ticks']) for e in t['events'] if e['type'] in ('fire','hit','miss','sink')]
print(ev[:40], len(ev))
picks = [int(x) for x in sys.argv[2].split(',')]
tiles = []
for i in picks:
    v.i = min(i, v.n - 1); v.post = max(0, i - (v.n - 1)); v.draw(screen, scale); tiles.append(screen.copy())
sheet = pygame.Surface((WIN_W * 3, WIN_H * ((len(tiles) + 2) // 3)))
for k, t in enumerate(tiles): sheet.blit(t, ((k % 3) * WIN_W, (k // 3) * WIN_H))
pygame.image.save(pygame.transform.smoothscale(sheet, (sheet.get_width() // 2, sheet.get_height() // 2)), sys.argv[3])
