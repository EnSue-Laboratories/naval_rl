# 狗子号 · Astra battleship

The submitted policy is the round 12 student from run r6, copied with `cp -p` from `runs/r6_12.pt`. The network was trained from scratch within the duel window. It uses 28 raw observation entries and the decision counter scaled by 1/60, two 64-unit tanh layers, and seven categorical heads. Inference takes the argmax of each head.

## Training

I first trained a population by imitation, then tested it against 66 submarine behaviors. The follow-up students used 12 more raw observation entries for moving objects. The final teacher also provided throttle labels to maintain distance after contact. These teachers are confined to training code.

I trained r6 with 13 rounds of dataset aggregation, 46 games per round, using seed 1952. Each round mixed 26 sampled scenarios with 20 randomized opponents. The simulations used refit, gap 600, alternating spawn sides and five ticks per decision. Training rollouts stopped at termination or 150 decisions. The first round used demonstrations. Later rounds included student states, teacher demonstrations and occasional steering perturbations. Some early examples received extra weight. AdamW minimized the sum of seven categorical cross-entropies. See `duel/range_control.py`, `duel/react.py` and `duel/gauntlet.py`.

## Learning curve

Loss is the final minibatch loss. Exact match requires all seven labels to agree on an accumulated training example. After selection, I replayed the same 66 scenarios with eight games per scenario at each round. See `runs/range.log` and `runs/bbcurve.log`.

| Round | Weighted examples | Loss | Exact match | Wins / 528 | Mean hull left |
|---:|---:|---:|---:|---:|---:|
| 0 | 3,109 | 0.2706 | 89.80% | 518 | 94.82% |
| 4 | 15,283 | 0.3053 | 91.19% | 528 | 100% |
| 8 | 27,248 | 0.1882 | 94.66% | 528 | 100% |
| 12 | 39,106 | 0.1160 | 95.74% | 528 | 100% |

## Checks

During selection the student won 1,056/1,056 games across 66 stress scenarios and 996/1,000 against randomized submarine policies. The stress scenarios draw from the training scenario family. See `runs/rangetest.log` and `runs/random_eval.log`.

The unmodified match harness recorded **64/64 wins** against `submarine_iter_0040.pt` and **64/64** against the scripted submarine, with 32 seeds per opponent and both spawn sides. It also won 32/32 against the submitted Astra submarine. All wins were sinks, with zero wrapper errors. See `runs/bb40.json`, `runs/bbscript.json` and `runs/self.json`.
