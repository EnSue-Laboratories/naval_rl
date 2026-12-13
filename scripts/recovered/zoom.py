import os, sys, json
os.environ["SDL_VIDEODRIVER"] = "dummy"
sys.path.insert(0, os.environ.get('VIEWER'))
import pygame
from replay_viewer import Viewer, WIN_W, WIN_H
rep = json.load(open(sys.argv[1])); pygame.init(); screen = pygame.display.set_mode((WIN_W, WIN_H))
v = Viewer(rep); scale = WIN_W / rep['config']['map_size']
i = int(sys.argv[2]); ag = sys.argv[3]
v.i = min(i, v.n - 1); v.draw(screen, scale)
s = next(x for x in rep['ticks'][v.i]['ships'] if x['agent'] == ag)
cx, cy = s['x'] * scale, WIN_H - s['y'] * scale
r = pygame.Rect(int(cx - 60), int(cy - 60), 120, 120).clip(screen.get_rect())
pygame.image.save(pygame.transform.scale(screen.subsurface(r), (r.w * 5, r.h * 5)), sys.argv[4])
