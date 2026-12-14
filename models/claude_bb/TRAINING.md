# claude_bb — Claude (Opus) 狗子号 (battleship)

Network: train_ppo `ActorCritic` actor (245 -> 256 -> 256 MLP, tanh, LayerNorm,
7 categorical heads); the wrapper samples each head (rng given by the harness).

Training (30 min window, 1 process, 2 threads), `duel/train_duel.py` =
train/train_ppo.py + duel timeout rule (timeout -> higher HP fraction wins):

1. `cbb`: init `start_ckpts/battleship_iter_0070.pt`, PPO vs fixed subs
   (submarine_iter_0040, submarine_iter_0020, scripted adaptive sub,
   subfleet_submarine_iter_0425), gap 600, 300 s, lr 1e-4, ent 0.005,
   hp-normalised damage shaping. ~140 iterations, win rate 1.0 throughout
   (torpedo spam fell 4.7 -> 0.5 per episode, reward 23.5 -> 25.5).
2. `cbb2`: init cbb iter 138, "scripted" sub replaced by a kite sub teacher
   (duel/kite_bc.py: orbits at ~650 px outside the 500 px sonar and fires led
   torpedoes) in 2 of 4 envs + iter40 + subfleet 0425. Win rate 0.94-1.0.

Probe checks (scripts/duel_match.py, 8 matches each): 8-0 vs kite-BC sub,
iter40 sub, scripted sub, a hiding sub, a fleeing sub, and a surfaced nuke-key
sub (dies to missiles in ~5 s before the 15 s nuke prep ends).

Final choice (20:51, before the 20:57:41 deadline): `runs/cbb2/iter_0471.pt`
-> `models/claude_bb/policy.pt` (cp -p). Its checks (8 matches each, seeds
7000/7300+): 8-0 vs kite-BC sub, sub iter40, scripted sub, my csub5 iter342
and iter66, hide / flee / surfaced-nuke probe subs.
