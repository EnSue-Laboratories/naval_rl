# Training — PPO self-play with a distance curriculum

`train_ppo.py` (CleanRL-style, torch only): separate actor / critic MLPs;
`ship_1` is a frozen copy refreshed every `--lag` iterations. Decisions are
taken every `--action-repeat` ticks (default 5 = 2 per second).

```bash
.venv/bin/pip install torch
# curriculum: start close, move out as the bot beats random at each distance
.venv/bin/python train/train_ppo.py --iters 400 --n-envs 16 \
    --curriculum 380,330,280,230,180,140,100 --name cur
# fixed distance
.venv/bin/python train/train_ppo.py --iters 300 --spawn-margin 380 --name close
# evaluate (action repeat is read from the checkpoint)
.venv/bin/python scripts/eval_policy.py --ckpt train/checkpoints/cur/final.pt --spawn-margin 380 --record
```

`spawn_margin` m puts the ships `1000 - 2m` apart (380 → 240, 100 → 800, the
real game). Each eval logs `vs_random_win_rate` at the current stage and
`vs_random_win_rate_full_game`; a stage ends when the former reaches
`--advance-at` (after at least `--min-stage-iters`).

## Phases

1. **Target practice** (`--static-until 0.7`): the enemy is a target ship that
   never moves or fires, at the first curriculum distance. Only `ship_0`'s
   transitions train the policy. Ends when it sinks the target in 70 % of
   eval matches (or after `--static-max-iters`). `--static-until 0` skips it.
2. **Self-play + distance curriculum**: lagged self-play; each stage ends at
   `--advance-at` (default 0.3) vs-random win rate.

## Self-play needs random opponents (important)

Pure self-play on the full map (ships start out of each other's radar) drifts
into both copies avoiding each other: every match a timeout draw, and the
policy stops looking for any enemy (0/64 vs random, also on `main` before
this change, and also with a draw penalty). `--random-opp 0.5` (default) gives
half of the envs a uniform-random opponent instead; those ship_1 transitions
are left out of the PPO batch. Result after 220 iterations from scratch:
**60/64 wins vs random on the full map** (0.25: 57/64).

Other defaults: `--draw-penalty 5` (both sides lose 5 on a timeout),
`--blind-fire-penalty 0.5` per salvo fired with no enemy in sight (blind
salvos 62 % → 26 %), `--torpedo-cost 0.3` / `--missile-cost 0.5` per torpedo /
missile launched (against spamming; 0 disables).

`--init CKPT` also works across the 83 → 88 → 107 → 125 observation changes
(and the new torpedo / missile action heads, which start biased to "hold"): the first
layer is padded with zeros for the new inputs (fleet1_best fine-tuned 150
iterations: 61/64).

## Rewards

Only a sink wins (`--win-reward 10`). Shaping:

- `--hit-reward 0.2` per damage point (+6 per 30-damage hit, − when hit):
  the signal that has to carry once the aim reward is gone.
- Near miss: up to +0.5 for a shell landing within 120 px.
- `--aim-reward 0.02` per tick for turret + range on a visible enemy, faded
  to 0 over `--aim-anneal-iters 150`. **Left on, the policy farms it**: it
  keeps the turret on the enemy for the whole match and never learns to
  sink (a 1000-iteration run scored +11.6 reward, 1/32 wins at gap 240).
- `--approach-reward 1.0` per 100 px of closing in while farther than
  `engage_dist` (300): potential-based, sums to (end − start), so it teaches
  searching for an enemy outside radar without being farmable.

A large terminal reward decided by rare lucky hits is noise that drowns the
shaping (with ±50 the policy stayed ~uniform for 250 iterations).

## Status (local run, CPU, 16 envs, ~2.3 s/iteration)

`--iters 400 --curriculum 380,330,280,230,180,140,100`:

| iteration | phase / gap | vs random (16 matches) |
|---|---|---|
| 30 | target practice done: 15/16 sinks | — |
| 40 | gap 240 | 69 % |
| 60 / 70 | gap 340 / 440 | 56 % / 63 % |
| 130 | gap 540 (beyond radar: must search) | 31 % |
| 140 / 150 | gap 640 / 720 | 44 % / 38 % |
| 200–400 | full game (gap 800) | 31–69 % |

`final.pt` over 64 matches vs random: **100 % at gap 240, 53 % at the full
game** (34 sinks, 30 timeouts, 0 losses); `iter_0350.pt` 67 %. Timeouts are
mostly matches where it does not find the enemy in time.

Before the rebalance (shells 180 px/s, ships up to 180 px/s) nothing could
hit a moving ship: a scripted bot with perfect lead won 0/20 vs a random
mover. Checkpoints from earlier versions are not compatible (new physics and
velocity normalization).
