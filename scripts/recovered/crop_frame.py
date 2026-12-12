import os, sys, json
os.environ["SDL_VIDEODRIVER"] = "dummy"
sys.path.insert(0, os.environ.get('VIEWER'))
import pygame
from replay_viewer import Viewer, WIN_W, WIN_H
rep = json.load(open(sys.argv[1])); i = int(sys.argv[2])
pygame.init(); screen = pygame.display.set_mode((WIN_W, WIN_H))
v = Viewer(rep); scale = WIN_W / rep['config']['map_size']
v.i = min(i, v.n - 1); v.post = 0; v.draw(screen, scale)
sh = [s for s in rep['ticks'][v.i]['ships'] if s['agent'] == sys.argv[3]][0]
cx, cy = sh['x'] * scale, WIN_H - sh['y'] * scale
r = pygame.Rect(int(cx) - 110, int(cy) - 110, 220, 220).clip(screen.get_rect())
crop = screen.subsurface(r).copy()
pygame.image.save(pygame.transform.scale(crop, (crop.get_width() * 3, crop.get_height() * 3)), sys.argv[4])
pygame.image.save(screen, sys.argv[4].replace('.png', '_full.png'))
