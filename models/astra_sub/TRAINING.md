# 猫猫号 · Astra submarine

The submitted policy is the round 11 student from run d10, copied with `cp -p` from `runs/d10_11.pt`. The network was initialized from scratch during the duel window. It uses 19 raw observation entries and the decision counter scaled by 1/60, two 64-unit tanh layers, and seven categorical heads. Each head returns its argmax at inference.

## Training

I compared initial imitation policies and evolved parameterized teachers in the game simulator. The search favored wins and damage against a direct advance. I also tested alternative movement patterns against the sampled battleship checkpoint at iteration 70. The selected V1 teacher combines an opening learned from this search with a retreat when undamaged and a separate late-game behavior. The teacher runs only during training.

I used dataset aggregation with teacher labels on demonstration and student rollouts. Training opponents included direct and offset advances, a stationary opponent and the iteration 70 network. All encounters used the duel classes, refit, gap 600, both spawn sides across the data and five ticks per decision. I oversampled important transitions, then trained with AdamW on the sum of seven cross-entropies. See `duel/search.py`, `duel/refine.py`, `duel/hybrid.py` and `duel/distill.py`. The d10 run used seed 13623. The student was selected from multiple runs and epochs by separate game simulations.

## Learning curve

Loss is the final minibatch loss. Exact match requires all seven labels to agree on an accumulated training example. After selection, I replayed the same evaluation samples at each round against a direct advance and the sampled iteration 70 battleship. See `runs/combo.log` and `runs/subcurve.log`.

| Round | Examples | Loss | Exact match | Direct wins / 128 | BB70 wins / 32 |
|---:|---:|---:|---:|---:|---:|
| 0 | 1,759 | 0.0922 | 98.35% | 74 | 9 |
| 4 | 8,269 | 0.1390 | 97.16% | 74 | 11 |
| 8 | 14,667 | 0.0970 | 98.54% | 88 | 26 |
| 11 | 19,433 | 0.0674 | 99.02% | 88 | 29 |

## Checks

In finalist selection (`runs/finalists.json`), d10 round 11 won 112/160 games against a direct advance and 41/48 against the older battleship. It struggled against lateral movement, winning 16/80 against a small offset and 2/80 across two wider offsets.

In the unmodified match harness on 32 fresh seeds starting at 379400, each played on both sides, it won **57/64** against `battleship_iter_0070.pt`. All 57 wins were sinks. It went 0/32 against the submitted Astra battleship. No wrapper errors occurred. See `runs/sub70.json` and `runs/self.json`.
