# Training — PPO self-play

`train_ppo.py` (CleanRL-style, torch only): one shared policy; `ship_1` is a
frozen copy refreshed every `--lag` iterations. Evaluates against the uniform
random policy every `--eval-every` iterations.

```bash
.venv/bin/pip install torch
.venv/bin/python train/train_ppo.py --iters 40
.venv/bin/python train/train_ppo.py --iters 100 --no-shaping --gamma 0.999 --name ppo-clean
.venv/bin/python scripts/eval_policy.py --ckpt train/checkpoints/ppo/final.pt
```

Reward phases: shaping on (±0.05 per damage point, terminal ±50) first, then
`--no-shaping` for the pure single win/lose rule.

Note: hits now require the right bearing **and** distance, so random play
almost never scores; early training may need many iterations (or a closer
`spawn_margin`) before the first hits show up.

Checkpoints from before the aimed-artillery change (50-dim obs, 4 range
levels) are not compatible.
