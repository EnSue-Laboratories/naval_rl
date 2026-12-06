# Training — PPO self-play with a distance curriculum

`train_ppo.py` (CleanRL-style, torch only): separate actor / critic MLPs;
`ship_1` is a frozen copy refreshed every `--lag` iterations. Decisions are
taken every `--action-repeat` ticks (default 5 = 2 per second).

```bash
.venv/bin/pip install torch
# curriculum: start close, move out as the bot beats random at each distance
.venv/bin/python train/train_ppo.py --iters 1000 --n-envs 16 \
    --curriculum 380,330,280,230,180,140,100 --advance-at 0.5 --name cur
# fixed distance
.venv/bin/python train/train_ppo.py --iters 300 --spawn-margin 380 --name close
# evaluate (action repeat is read from the checkpoint)
.venv/bin/python scripts/eval_policy.py --ckpt train/checkpoints/cur/final.pt --spawn-margin 380 --record
```

`spawn_margin` m puts the ships `1000 - 2m` apart (380 → 240, 100 → 800, the
real game). Each eval logs `vs_random_win_rate` at the current stage and
`vs_random_win_rate_full_game`; a stage ends when the former reaches
`--advance-at` (after at least `--min-stage-iters`).

## Rewards — why the defaults are small

Only a sink wins. While shaping is on, keep the terminal reward small
(`--win-reward 5`): a large win/lose reward decided by rare lucky hits is
noise that drowns the aiming signal (with ±50 the policy stayed ~uniform for
250 iterations). Shaping: hits ±0.05/damage, near misses up to +0.5, and
`--aim-reward` per tick for pointing the turret at a visible enemy with the
matching range level. Later: `--no-shaping --win-reward 50 --gamma 0.999`.

## Status (local runs, CPU)

150 iterations x 16 envs at the closest stage (gap 240): the policy's median
miss distance fell from ~450 px (random) to ~120 px and it lands hits, but it
does not yet sink a random opponent reliably (win rate ≤ 6 %), so the
curriculum had not advanced. Expect many hundreds of iterations.

Checkpoints from earlier versions are not compatible (observation is 83 dims,
separate critic).
