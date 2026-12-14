# Model War Spec (trained-network fleet captains)

A follow-up to the scripted captain contest (`CAPTAIN_SPEC.md`). Same game,
same harness (`naval/captain.py`, `scripts/captain_match.py`), same fleet
(BB + 2 cruisers + 2 corgis + supply + sub, slot order as in
`CAPTAIN_SPEC.md`), refit rules on, same observations, same actions, same
50 ms average time budget per `act` call. The difference: **the fleet is
driven by trained neural network(s) only.**

## 1. Deliverable: a "model captain"

```
captains/<name>_model.py      # the wrapper: class Captain (CAPTAIN_SPEC.md interface)
models/<name>/                 # weights + any normalisation stats / config (json/npz/pt)
models/<name>/TRAINING.md      # how it was trained + the learning curve (short)
TRAINING_CLOCK.json            # written by scripts/modelwar_clock.py (see 4.)
```

* The wrapper may read files **only** from its own `models/<name>/` directory,
  and only in `__init__`. Locate it relative to the wrapper file
  (`Path(__file__).resolve().parent.parent / "models" / "<name>"`).
* Allowed imports: stdlib, `numpy`, `torch`, and constants from `naval`
  (as in `CAPTAIN_SPEC.md`). Call `torch.set_num_threads(1)` in the wrapper
  (match time is single-threaded for both sides).
* All `CAPTAIN_SPEC.md` rules still apply (observations only, no env/world
  access, no introspection, no threads/subprocesses/network, 50 ms budget).
* Each weights file < 20 MB if it should go into git (bigger is allowed but
  is kept outside the repo).

## 2. What the wrapper may do at match time (exhaustive)

`act(obs_by_ship)` may only:

1. **Build input tensors** from the observations, using only:
   * the raw per-ship `float32[245]` observations of the current call;
   * **fleet stacking**: placing each own ship's observation in a fixed
     slot (by its position in `ship_ids`), with zeros and an alive flag (0/1)
     for sunk ships, and/or giving each ship's network input the other own
     ships' observations;
   * **history stacking**: the same tensors from the last K calls (K fixed),
     the wrapper's own previous actions (as one-hot or integers), and the
     decision counter / elapsed-time fraction;
   * a fixed **affine normalisation** (constants, or mean/std stored with the
     weights), clipping, concatenation, reshaping, one-hot of the ship's
     slot / class, dtype conversion.
   No other derived features: no hand-computed bearings, distances, leads,
   target choices, threat scores, counters of events, etc. (the network
   must learn those from the raw numbers).
2. **Run the network(s)**: any architecture (MLP, attention, GRU/LSTM with a
   hidden state carried between calls, per-class heads, one net per class,
   ensembles averaged with fixed weights). Hidden state may only be updated
   by the network itself.
3. **Convert outputs to actions**: per action head, `argmax` or sampling
   from the network's distribution (temperature fixed; use the `rng` given to
   `__init__` for sampling); reshaping into the 7-int action; a **fixed
   per-class mask** that does not depend on observations (e.g. the supply
   ship has no missile head) is allowed.

Not allowed at match time (any of these = rule violation):

* any `if`/`where`/`min`/`max`/comparison on observation values or network
  outputs that changes behaviour other than argmax/sampling (e.g. "fire if
  aim error < x", "dive if enemy near", "override turn when HP low");
* hand-written tactics of any kind, calling script captains / `naval.scripted`
  / any rule code, overriding or post-editing network actions per situation;
* lookup tables of actions or stored trajectories (the policy must be the
  trained network);
* observation-dependent action masks;
* any weights not produced by the side's own training within its 2 h window.

Crashes / budget overruns are handled by the harness exactly as in
`CAPTAIN_SPEC.md` (no-op steps, logged).

## 3. Training (free method)

* Any method: PPO / self-play / BC / DAgger / imitation / evolution /
  population ... Training code may use anything (env internals, privileged
  critics, reward shaping, the script captains as teachers or sparring
  partners: `captains/baseline.py`, `claude.py`, `astra.py`, `claude2.py`,
  `astra2.py`). Only the match-time wrapper is restricted (section 2).
* Do not modify `naval/`, `scripts/` (except new files of your own) or the
  script captains. Put training code under `train/` or `modelwar/` in your
  workspace, outputs under `runs/` (checkpoints, logs).

## 4. Budget and clock

* **2 hours wall-clock of training**, measured from the first training step
  (BC data generation counts as training; so does any evaluation run during
  the 2 h). Writing code before that: up to about 30 minutes; it does not
  count.
* Run `python scripts/modelwar_clock.py start` immediately before launching
  the first training/data-generation process. It writes
  `TRAINING_CLOCK.json` with the start time and the deadline (start + 2 h).
  `python scripts/modelwar_clock.py status` shows the time left.
* **Hard deadline**: no training step and no checkpoint written after the
  deadline counts. Weights in `models/<name>/` must come from a checkpoint
  file written before the deadline (mtimes are checked). Selecting among
  your checkpoints (evaluating them) must also happen before the deadline.
  Copy weights into `models/<name>/` with `cp -p` (keeps the checkpoint's
  mtime) or before the deadline.
  After the deadline you may still write/fix the wrapper code (no training,
  no new weights) and run `python scripts/modelwar_clock.py freeze`.
* **CPU limit per side: 5 threads.** At most 5 Python worker processes in
  total at any moment (training + data generation + evaluation), and at most
  5 CPU-busy threads at any moment (the referee samples `ps` CPU%; a side's
  total must stay <= ~500 %). Set `OMP_NUM_THREADS` / `torch.set_num_threads`
  accordingly: e.g. (a) 1 process with 5 threads; (b) 4-5 single-thread
  rollout workers + a learner that uses `torch.set_num_threads(5)` only
  while the workers are blocked (synchronous collect-then-learn); (c) 5
  single-thread workers.
  No GPU / MPS. RAM: stay under 8 GB.
* Both sides train at the same time on the same Mac (11 cores, 18 GB).

## 5. Match

* 8 seeds (unknown to both sides) x `--swap` = 16 matches,
  `scripts/captain_match.py --a captains/claude_model.py --b captains/astra_model.py`.
* Reference matches: each model vs `captains.baseline`, `captains/claude2.py`,
  `captains/astra2.py`.
* Before the match the referee checks both wrappers against section 2; any
  violation is reported (not silently fixed).
