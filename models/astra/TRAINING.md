# Astra model captain

## Method and data

I trained a modular policy from scratch on CPU. I used supervised imitation on synthetic observation slices and selected variants by playing complete matches. The teachers in `modelwar/synth.py` run only during training. I sampled positions, motion, contact reports, visibility, reload states, headings, and times, with extra samples near action boundaries. I also tested candidate opening labels in short simulations. The simulator's scripted captains were opponents. No pre-existing model weights or recorded action sequences are part of the policy.

The policy combines twelve trained modules. A linear value projection and an MLP attention key pool primary reports from the flagship, cruisers, and destroyers. The auxiliary labels teach the projections a common frame and the relative usefulness of reports. A separate MLP learns an orientation representation. Two motion networks learn the flagship and support roles, and a shared classifier maps their outputs and local observations to throttle and turn. The remaining heads learn the other action distributions, including a cruiser head conditioned on time and slot. I used MSE for intermediate representations and summed cross-entropy for discrete heads. Each module used Adam, cosine learning-rate decay, and fresh random batches of 256 to 1,024 examples.

The wrapper uses fixed raw observation slices, an alive flag, spawn slots, and a decision count divided by 100. Sunk ships have zero rows. The network is feed-forward and its seven outputs per live ship are independent argmax decisions. No teacher, world access, trajectory memory, or action corrections are used in matches. All weights are in `fleet.pt`. No external normalization file is needed.

## Learning curve

These are single training minibatches from the shared helm network, logged before the indicated update. Match results below measure the full assembled policy.

| Adam update | Summed cross-entropy | Throttle accuracy | Turn accuracy |
| ---: | ---: | ---: | ---: |
| 1 | 2.199 | 29.9% | 35.6% |
| 1,187 | 0.295 | 96.3% | 91.6% |
| 4,750 | 0.194 | 97.2% | 94.6% |
| 9,500 | 0.179 | 97.4% | 95.0% |

## Selection

I changed individual training targets between rounds and kept the other trained modules fixed. The initial policy won 4/4 against baseline, 2/4 against Claude2 and 0/4 against Astra2 on seeds 70501–70502 with both spawns. This motivated further experiments on the flagship's response to missing contacts, formation positions and opening timing.

I compared four finalists on the same 48 games each, with seeds starting at 87013 and both spawns for each seed. Counts are wins. There were no draws. The earlier networks column combines three earlier neural policies trained in this workspace, with six games against each.

| Candidate | Baseline / 6 | Claude2 / 10 | Astra2 / 14 | Earlier networks / 18 | Total / 48 |
| --- | ---: | ---: | ---: | ---: | ---: |
| veil3 | 5 | 8 | 2 | 13 | 28 |
| tempo0 | 4 | 6 | 6 | 12 | 28 |
| tempo1 | 6 | 6 | 8 | 12 | 32 |
| tempo4 | 4 | 8 | 3 | 12 | 27 |

I selected **tempo1**. A further comparison against three variants with a more defensive flagship also favored tempo1 overall (11 wins, 1 draw, 6 losses). The defensive neural opponent `anchor0` remains a weakness. It won four of six games against tempo1 in the first comparison and three of four in the second, with one draw.

## Checkpoint provenance

The selected checkpoint was `runs/tempo1/fleet.pt`, copied with timestamps preserved. The training recipe is in `modelwar/recipe.py`, with generators in `modelwar/synth.py` and optimization in `modelwar/learn.py`. The first eight shared modules came from the seed run. The flagship route came from anchor1, rotation from cover0, the flagship command head from veil3 and the cruiser head from tempo1. The recipe preserves the initial architecture used for seeded module initialization. Training and match trials ran in batches of up to five single-threaded CPU processes. A fresh CPU training run of the recipe reproduced all 72 parameter tensors exactly (94,169 parameters). The authoritative start, deadline, and hashes are in `TRAINING_CLOCK.json`.

## Held-out matches

After selection I evaluated the installed captain in the official `naval.captain.run_match` harness on seeds 108763–108770 with both spawns. The fourth opponent was an earlier neural checkpoint trained here. These games do not include the other author's model.

| Opponent | Wins | Draws | Losses | Mean hull score | Opponent mean |
| --- | ---: | ---: | ---: | ---: | ---: |
| Baseline | 13 | 0 | 3 | 0.771 | 0.070 |
| Claude2 | 13 | 1 | 2 | 0.703 | 0.143 |
| Astra2 | 8 | 0 | 8 | 0.501 | 0.451 |
| wave3 | 9 | 0 | 7 | 0.528 | 0.520 |

The 64 matches had zero forfeits and zero incidents. The highest per-match mean decision time was 0.66 ms against a 50 ms limit. I also repeated the first Astra2 pair through the command-line harness using the wrapper file path. The repeat is excluded from the table. Each reference result covers only eight distinct seeds, so close results carry substantial uncertainty.
