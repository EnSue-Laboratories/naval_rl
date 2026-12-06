# Training stage (PPO self-play) — not yet implemented

Planned next step once the environment is validated with random vs random:

- **CleanRL-style PPO** (single file, no dependencies beyond `torch`):
  - actor network: 2x[256] MLP + layer-norm on the 50-dim observation,
    one policy head over `MultiDiscrete([3,3,3,4,2])` (per-dim logits,
    sample independently).
  - **self-play**: each iteration, collect rollouts against the *current*
    opponent (mirror agent, both policies trained on the same data,
    or a frozen copy updated every K iterations); log both reward streams.
- **Reward phases**:
  1. now: shaping on (`MatchConfig(shaping=True)`) — ±0.05 per damage
     point, terminal ±50.
  2. later: `MatchConfig(shaping=False)` — pure terminal ±50 / 0
     (single win/lose rule regardless of sink vs timeout).
- **Alternatives**: Stable-Baselines3 PPO via a PettingZoo->gymnasium
  wrapper (self-play by swapping the env's opponent policy mid-rollout).
- **Metrics to log**: win rate vs the initial random policy (sanity),
  win rate between successive checkpoints, avg match length,
  damage dealt/step.

No code here yet on purpose — build on top of `naval/env.py` +
`scripts/play_random.py` (the random baseline runner doubles as the
reference policy harness).
