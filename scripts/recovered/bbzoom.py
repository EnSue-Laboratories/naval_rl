import os, sys, json
os.environ["SDL_VIDEODRIVER"] = "dummy"
sys.path.insert(0, 'naval_sc/viewer')
import pygame
from replay_viewer import Viewer, WIN_W, WIN_H
rep = json.load(open(sys.argv[1])); i = int(sys.argv[2])
pygame.init(); screen = pygame.display.set_mode((WIN_W, WIN_H))
v = Viewer(rep); scale = WIN_W / rep['config']['map_size']
v.i = i; v.draw(screen, scale)
s = rep['ticks'][i]['ships'][0]
x, y = int(s['x'] * scale), int(s['y'] * scale)
r = pygame.Rect(x - 80, y - 80, 160, 160).clip(screen.get_rect())
pygame.image.save(pygame.transform.scale(screen.subsurface(r), (r.w * 4, r.h * 4)), sys.argv[3])
