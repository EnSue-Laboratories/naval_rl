# claude_sub — Claude (Opus) 猫猫号 (submarine)

Network: train_ppo `ActorCritic` actor (245 -> 256 -> 256 MLP, 7 heads),
sampled by the wrapper.

Training (30 min window, 1 process, 2 threads):

1. PPO fine-tune of `submarine_iter_0040` vs BB iter70 / fleet3 BB
   (`csub`, then `csub2`/`csub3` with a training-only shaping: -0.05..0.3
   per decision closer than ~520 px to the BB, +0.02..0.03 per decision
   alive): 0 % wins, the policy stayed on "charge in and die to the
   ASW rockets" (submerged speed 3.2 px/s vs BB 5-8 px/s). Abandoned.
2. Kite teacher (duel/kite_bc.py, training only, privileged state): stay
   submerged, orbit the BB at ~650 px, fire led torpedoes from outside
   its 500 px sonar. Teacher won 6/80 (mostly vs the weaker fleet3 BB).
   Behaviour-cloned with train/bc_scripted.py (80 episodes, 15 epochs)
   -> `runs/kite/bc.pt`.
3. `csub5`: PPO from the BC net, torpedo/blind-fire costs off, survival
   shaping (+0.02 alive, -0.1 inside 520 px), opponents BB iter70 x2,
   fleet3 BB x1, my own cbb iter138 x1. Win rate 0-11 % per iteration,
   ~1 torpedo hit per episode.

Final choice (20:51, before the 20:57:41 deadline): `runs/csub5/iter_0066.pt`
-> `models/claude_sub/policy.pt` (cp -p). Selection eval (seeds 7200+, both
sides): csub5 checkpoints vs BB iter70 16 matches / vs fleet3 BB 8 matches:

| ckpt | vs BB iter70 W-L-D | vs fleet3 BB W-L-D |
|---|---|---|
| BC kite | 1-7-0 (8) | - |
| iter 54 | 2-9-5 | 2-2-4 |
| **iter 66** | **3-10-3** | **6-0-2** |
| iter 126 | 4-10-2 | 5-2-1 |
| iter 150 | 0-15-1 | 4-3-1 |
| iter 198 | 0-16-0 | 0-7-1 |
| iter 210 | 4-10-2 | 3-3-2 |

Against hunting battleships (my own cbb iter138 / cbb2) every sub checkpoint
loses 0-8: submerged the sub makes 3.2 px/s vs the BB's 5-8, so it cannot
stay outside the 500 px sonar / auto-ASW-rocket reach; surfaced it dies to
missiles in ~5 s. Draws/wins come from BBs that do not hunt.
