import sys, json, os
os.environ["SDL_VIDEODRIVER"]="dummy"
sys.path.insert(0, sys.argv[1]+"/viewer"); sys.path.insert(0, sys.argv[1])
import pygame, replay_viewer as rv
rep=json.load(open(sys.argv[2])); pygame.init()
scr=pygame.display.set_mode((800,800)); v=rv.Viewer(rep)
for i in map(int, sys.argv[4].split(",")):
    v.i=min(i, v.n-1); v.draw(scr, 0.8)
    pygame.image.save(scr, f"{sys.argv[3]}_{i}.png")
