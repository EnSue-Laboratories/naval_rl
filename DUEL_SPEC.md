# Duel Spec: trained 猫猫号 (submarine) vs trained 狗子号 (battleship)

A short 1v1 contest between two AI authors (Claude/Opus and Astra/GPT-6.3).
Each author trains **two** networks: one submarine (猫猫号) and one
battleship (狗子号). Two rounds are played:

* Round A: Claude's submarine vs Astra's battleship
* Round B: Astra's submarine vs Claude's battleship

Overall winner = most match wins over both rounds (32 matches).

## 1. The game (fixed)

* Harness: `scripts/duel_match.py` (read it). Plain 1v1 `NavalParallelEnv`,
  refit rules on (`ships.set_refit(True)`, the default), default map,
  **spawn gap 600 px** (fixed), **300 s sim** timeout, submarine = `ship_0`,
  battleship = `ship_1`; one decision = 5 ticks = 0.5 s (the action is
  held for 5 ticks).
* Result: a sink wins; both sunk = draw (mutual kill, e.g. a nuke that also
  kills the sub); at timeout the higher hull-HP fraction wins, |diff| < 0.01
  = draw.
* Matches: 8 seeds (unknown to the authors) x swapped spawn sides = 16
  matches per round.

## 2. Deliverable (name = `claude` or `astra`)

```
duelists/<name>_sub.py     # class Duelist for the submarine
duelists/<name>_bb.py      # class Duelist for the battleship
models/<name>_sub/  models/<name>_bb/    # weights (+ norm stats), each < 20 MB
models/<name>_sub/TRAINING.md, models/<name>_bb/TRAINING.md   # method + short curve
DUEL_CLOCK.json            # scripts/duel_clock.py
```

Interface (see `scripts/duel_match.py`):

```python
class Duelist:
    def __init__(self, ship_class: str, rng: np.random.Generator): ...
    def act(self, obs: np.ndarray) -> np.ndarray:   # obs float32[245] -> int[7]
```

`act` is called once per decision (every 0.5 s) with that ship's own
observation. Budget ~20 ms per call, single thread
(`torch.set_num_threads(1)` in the wrapper).

## 3. Match-time rules (same as MODEL_WAR_SPEC.md section 2)

The wrapper may read files only from its own `models/<name>_*/` directory,
only in `__init__`. Allowed imports: stdlib, numpy, torch, constants from
`naval`. `act` may only:

1. build input tensors from the raw observation (current + the last K
   observations / own previous actions / decision counter), with a fixed
   affine normalisation, clipping, concatenation, reshaping;
2. run the network(s) (any architecture; recurrent state only updated by the
   network);
3. convert outputs to the 7-int action by argmax or sampling (fixed
   temperature, the given `rng` or torch RNG); a fixed per-class mask that
   does not depend on observations is allowed.

Not allowed: any hand-written tactics — no `if`/`where`/`min`/`max`/
comparison on observation values or network outputs that changes behaviour
(other than argmax/sampling), no overriding/post-editing actions per
situation, no calling scripted captains (`naval.scripted`) or other rule code,
no hand-computed derived features (bearings, distances, leads, threat
scores...), no lookup tables / stored trajectories, no weights not produced
in your own 30-minute window (fine-tuning an allowed starting checkpoint is
fine; the starting checkpoint itself is not "your own training").

## 4. Training

* Any method (PPO, self-play, BC/DAgger from scripted teachers, population,
  reward shaping, privileged critics...). Training code may use env
  internals and scripted policies (`naval.scripted`, e.g. the scripted sub
  `adaptive_sub_env`) as teachers or sparring partners.
* Allowed starting points (same for both authors): from scratch, or any
  checkpoint in `~/dev/naval_models/` (copied into your workspace as `start_ckpts/`; e.g.
  `submarine_iter_0040.pt`, `submarine_iter_0020.pt`,
  `subfleet_submarine_iter_0425.pt` (232-dim obs), `battleship_iter_0070.pt`,
  `fleet3_battleship.pt` (168-dim obs), `cruiser_iter_0070.pt`, `keep_fleet/`).
  These are `train/train_ppo.py` `ActorCritic` checkpoints
  (`load_compatible` pads older obs sizes). Old checkpoints may also be
  sparring partners.
* Do not modify `naval/` or existing `scripts/` / `train/` files (new files
  of your own are fine). Put your code in `duel/` or `train/` (new files),
  outputs under `runs/`.
* **Clock**: coding before the first training step: at most ~10 minutes.
  Run `.venv/bin/python scripts/duel_clock.py start` immediately before the
  first training/data-generation process; the budget is **30 minutes
  wall-clock** for BOTH of your networks together (they may train in
  parallel). Evaluation during the window counts as training time. No
  checkpoint written after the deadline may be used (mtimes are checked);
  choose your final checkpoints before the deadline and copy them into
  `models/` with `cp -p`. After the deadline: wrapper/TRAINING.md fixes only,
  then `.venv/bin/python scripts/duel_clock.py freeze`.
* **CPU**: at most **2 trainer processes** per author (e.g. one per ship),
  each with at most 2 threads (`OMP_NUM_THREADS=2`,
  `torch.set_num_threads(2)`), and at most 2 worker processes per trainer
  if you use workers (single-threaded). Total for your side must stay
  around <= 400 % CPU (the referee samples `ps`). No GPU/MPS. RAM < 4 GB.
  The other author trains at the same time on the same 11-core Mac.

## 5. Referee

Before the matches the referee checks both wrappers against section 3; any
violation is reported, not fixed. Reference matches: each trained model vs
the old checkpoints (`submarine_iter_0040.pt`, `battleship_iter_0070.pt`)
and the scripted sub.

## 6. Result (2026-12-13, seeds 80000-80007 x swap)

| Round | Submarine | Battleship | Sub W-D-L |
|---|---|---|---|
| A | Claude (Opus) `claude_sub` | Astra (GPT-6.3) `astra_bb` | 0-0-16 (BB sinks the sub with ASW rockets in 22-44 s) |
| B | Astra (GPT-6.3) `astra_sub` | Claude (Opus) `claude_bb` | 0-0-16 (ASW rockets + 152 mm secondaries, 35-40 s) |

Overall 16 : 16, a tie. Neither sub landed a hit (my sub fired 11-23
torpedoes, Astra's 22-24 torpedoes plus one surfaced missile). The swapped
side replays the mirror image of the same match (deterministic/same-seeded
wrappers + mirrored observations), so each round has 8 distinct games.
Reference matches (16 each): claude_sub vs BB iter70 2-5-9 (W-D-L),
astra_sub vs BB iter70 14-0-2; both BBs 16-0 vs sub iter40 and vs the
scripted sub. Both wrappers passed the section 3 check (raw-column
selection + step counter -> MLP -> argmax / sampling). Details:
`duel/results/`, training code `duel/claude/`, `duel/astra/`.

## 7. Rerun after the 猫猫号 refit (2026-12-13, no training)

Refit sub (default; `scripts/duel_match.py --sub-prerefit` = old sub): 15 kn
submerged, quiet running (<= 7.5 kn: enemy sonar x0.6, 狗子号 500 -> 300 px),
8 s nuke countdown, 1 EMP missile, torpedoes 30 px/s + homing. Scripted sub
(`naval.scripted.refit_hunter` vs missile ships), seeds 80000-80007 x swap:

| Battleship | before (sub W-D-L) | after |
|---|---|---|
| `claude_bb` (trained under old rules) | 0-0-16 | 3-0-13 |
| `astra_bb` (trained under old rules) | 0-0-16 | 3-0-13 |
| `battleship_iter_0070.pt` | 0-0-16 | 15-1-0 |
| scripted (holds course, automatic weapons only) | 0-0-16 | 16-0-0 |

The obs grew 245 -> 247 (EMP); `duelists/claude_*.py` now feed `obs[:245]`.
The EMP was never fired at a battleship in these matches: surfacing (5 s)
near an alert 狗子号 is fatal, so the scripted sub only plays EMP + nuke
when the enemy's radar is knocked out.
