"""Play policy vs opponent, record replay, render viewer headless to mp4."""
import os, sys, json, dataclasses, subprocess
os.environ["SDL_VIDEODRIVER"] = "dummy"
sys.path.insert(0, 'naval_rl')
import numpy as np, torch, pygame, imageio_ffmpeg
from naval.config import MatchConfig
from naval.env import NavalParallelEnv, ACTION_SHAPE
from train.train_ppo import ActorCritic
sys.path.insert(0, 'naval_rl/viewer')
from replay_viewer import Viewer, WIN_W, WIN_H, POST_TICKS
ckpt, opp, seed, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
margin = float(sys.argv[5]) if len(sys.argv) > 5 else 100.0
pol = ActorCritic(); pol.load_state_dict(torch.load(ckpt, weights_only=True)['policy']); pol.eval()
cfg = dataclasses.replace(MatchConfig(), spawn_margin=margin, action_repeat=5)
env = NavalParallelEnv(cfg, record_replays=True, replays_dir='recs_dc'); env.reset(seed=seed, options={'loadouts': {'ship_0': dict(armor=40, speed=10, turret=10, range=30, reload=10)}, 'names': {'ship_0': 'Goz'}})
rng = np.random.default_rng(seed); torch.manual_seed(seed)
while env.agents:
    o = env._obs_cache
    with torch.no_grad():
        a0 = pol.sample(torch.tensor(o['ship_0'][None]))[0].numpy()[0]
        a1 = (pol.sample(torch.tensor(o['ship_1'][None]))[0].numpy()[0] if opp == 'self'
              else np.array([1, 1, 1, 0, 0]) if opp == 'static'
              else rng.integers(0, ACTION_SHAPE))
    _, _, _, _, info = env.step({'ship_0': a0, 'ship_1': a1})
print('result', info['ship_0'].get('winner'), info['ship_0'].get('reason'), 'steps', info['ship_0']['steps'])
rep = json.load(open(env.last_replay_path))
pygame.init(); screen = pygame.display.set_mode((WIN_W, WIN_H))
v = Viewer(rep); scale = WIN_W / rep['config']['map_size']
fps, speed = 30, float(os.environ.get('SPEED', 2.0))
step = speed / (fps * rep['config']['dt'])
ff = subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(), '-y', '-loglevel', 'error', '-f', 'rawvideo',
    '-pix_fmt', 'rgb24', '-s', f'{WIN_W}x{WIN_H}', '-r', str(fps), '-i', '-', '-c:v', 'libx264',
    '-pix_fmt', 'yuv420p', '-crf', '23', out], stdin=subprocess.PIPE)
pos = 0.0; last = v.n - 1
while True:
    v.i = min(last, int(pos)); v.post = max(0, min(POST_TICKS, int(pos) - last))
    v.draw(screen, scale)
    ff.stdin.write(pygame.image.tostring(screen, 'RGB'))
    if v.post >= POST_TICKS: break
    pos += step if v.i < last else min(step, 1.0)
for _ in range(fps * 2):
    ff.stdin.write(pygame.image.tostring(screen, 'RGB'))
ff.stdin.close(); ff.wait(); print('wrote', out)
