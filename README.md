# naval_rl — top-down 2D naval combat for RL self-play

Deterministic, partially-observable 1v1 ship combat environment with a
PettingZoo **parallel** API, JSON replays + pygame viewer, and (next)
PPO self-play training.

## Project layout

```
naval_rl/
├── naval/
│   ├── config.py        # MatchConfig: every tunable constant (map, physics, radar, rewards)
│   ├── loadout.py       # 100-point loadout (armor/speed/turret/range/reload) + validation
│   ├── ships.py         # ship classes (舰种): patrol (default), supply (狗粮袋子号), cruiser (小狗子号)
│   ├── world.py         # deterministic simulation: ships, turrets, shells, torpedoes, missiles, islands
│   └── env.py           # NavalParallelEnv (PettingZoo AParallelEnv) + JSON replay recording
├── scripts/
│   └── play_random.py   # random-policy vs random-policy runner (env sanity check)
├── viewer/
│   └── replay_viewer.py # pygame replay viewer
├── tests/
│   └── test_env.py      # spaces / match / replay / determinism / rules tests
├── train/
│   └── README.md        # PPO self-play plan (next stage)
├── replays/             # generated JSON replays (gitignored)
├── requirements.txt
└── .gitignore
```

## Setup

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

## Quick start: `naval.py`

```bash
.venv/bin/pip install -r requirements.txt
.venv/bin/python naval.py train fleet2                  # general model (~15 min, 16 envs)
.venv/bin/python naval.py train goz --ship goz --from fleet2   # ship specialist (fine-tune)
.venv/bin/python naval.py eval goz                      # 64 matches vs random
.venv/bin/python naval.py duel goz fleet2               # model vs model, replays saved
.venv/bin/python naval.py watch goz                     # one match in the viewer
.venv/bin/python naval.py video goz --vs fleet2         # one match as an mp4
.venv/bin/python naval.py list                          # your models
.venv/bin/python naval.py train kibble --class supply   # supply ship 狗粮袋子号 (mirror self-play)
.venv/bin/python naval.py eval kibble --close            # classes come from the checkpoint
.venv/bin/python naval.py video kibble --vs kibble       # --class / --opp-class override
.venv/bin/python naval.py train cruiser3 --class cruiser --from cruiser2   # 小狗子号: 76 mm,
                                                         # torpedoes, missiles; vs patrol by default
.venv/bin/python naval.py eval cruiser1 --opp-class patrol   # vs a random patrol boat
```

A model is a name: `models/<name>.pt` (drop downloaded models there) or
`train/checkpoints/<name>/final.pt`. Ship presets: `goz` (armor 40, range 30,
speed/turret/reload 10) or any `armor=..,speed=..,turret=..,range=..,reload=..`.

## Random vs random

```bash
.venv/bin/python scripts/play_random.py --matches 5 --seed 1
.venv/bin/python viewer/replay_viewer.py        # newest replay
.venv/bin/python viewer/replay_viewer.py replays/naval_1.json
# viewer keys: SPACE pause, ←/→ step, R restart, 1-5 speed, O radar, A aim ✕, Q quit
.venv/bin/python -m pytest tests/ -q
```

Flags: `--no-shaping` (pure win/lose terminal rewards), `--islands`
(one central obstacle), `--timeout` (match clock in s).

## Rules

- Continuous 2D sea, square bounds `map_size` (default 1000²), optional
  circular island obstacles; tick = `dt` (0.1 s), match clock 120 s.
- **Real-world scale**: 1 px ≈ 1.3 m (map ≈ 1.3 km). Speeds follow a 76 mm
  gun vs a patrol boat: shells 500 px/s (≈ 650 m/s average), boats 12–18 px/s
  top speed (≈ 30–45 kn, set by the speed points). Shells are ~35× faster
  than ships, so dodging does little; accuracy and armor decide fights.
- Ships have inertia: thrust along the bow with linear drag; the bow
  turns at a fixed rate. Movement action: throttle (decel/hold/accel)
  + turn (left/hold/right).
- Turret heading is independent of the bow, rotates at a loadout-limited
  rate (turn/hold/turn action).
- Firing is **aimed artillery**: the shot goes along the current turret
  angle to an impact point at the selected **range level** (5 levels =
  50/62.5/75/87.5/100 % of the ship's max range, 350–550 px by loadout).
  The shell flies at a fixed `shell_speed` (500 px/s, ≤ 1.1 s of flight),
  so a moving target needs a little lead. It cannot hit anything mid-flight; it explodes at the impact
  point and damages any enemy hull within `splash_radius`. Islands still
  block shells in flight.
- Error depends only on the shooter's choices: bearing spread =
  `base_spread + spread_per_px·aim` (+ penalty if the turret is turning),
  distance spread = `range_spread_frac·aim`. Reload cooldown between shots.
- Ship hulls collide (pushed apart, no damage). Hits use a capsule hit box
  along the bow (`hull_half_len` 24, `hull_beam` 9 px; ~85 m ship), so a
  ship is easier to hit end-on than broadside.
- **Two turrets** (fore/aft, `turret_offset` 15 px) follow the same bearing
  and fire together: one fire action = a 2-shell salvo at one aim point,
  each shell with its own spread, 30 damage each.
- **Fire**: each hit has `fire_chance` (25 %) to set the target on fire for
  `fire_duration` (10 s) at `fire_dps` (2 HP/s), credited to the shooter; a
  new fire restarts the clock. **Magazine detonation**: each hit has
  `detonation_chance` (3 %) to sink the target at once.
- **Part damage**: each hit can knock out the engine (half thrust, 20 s),
  rudder (can't turn, 15 s), turret (can't rotate, 15 s), radar (sight drops
  to the 200 px visual range, 20 s) or flood the hull (1.5 HP/s, 20 % less
  thrust, 15 s); damage control halves the times. Every ship sees 200 px by
  eye. The observation includes the own part timers.
- **Damage control** (ships with more than 200 max HP, i.e. armor ≥ 34):
  fires burn half as long, half the detonation chance, and after 10 s
  without a hit and not burning the ship repairs 1 HP/s up to 80 % of max.
- Coordinates are y-up; "left" = counter-clockwise (the viewer flips y).
- Radar: enemy ships/relative state enter the observation only inside
  `radar_range` (450) — partially observable.
- Loadout: 100 points split across armor(10–40) / speed(10–30) /
  turret(10–30) / range(10–30) / reload(10–30), validated at match
  start (`Loadout.validate`), random per match or pinned via
  `reset(options={'loadouts': ...})`.
- **Single victory rule**: sinking the enemy is the only way to win;
  timeout = draw (`timeout_hp_win=True` restores "higher HP ratio wins").
  Terminal reward ±`reward_win` (draw 0).
- Shaping (optional, phased out with `MatchConfig(shaping=False)`):
  +`hit_reward_per_damage` per damage point dealt (− taken), up to +0.5 for
  a near miss within 120 px of the enemy, up to +`aim_reward` per tick while
  the turret points at a radar-visible enemy with the matching range level,
  and `approach_reward` × (potential change) for closing in while farther
  than `engage_dist` (potential-based, so it cannot be farmed).
- `action_repeat` (default 1; training uses 5): ticks per `env.step()`.
- **Ship classes** (`naval/ships.py`, `reset(options={"classes": {"ship_0": "supply"}})`,
  default `patrol` for both). A `ShipClass` fixes hull size, HP, speed, turn
  rate, gun (mounts × barrels, damage, reload, shell speed, max range, spread,
  turret rate), radar and support gear; damage control is still "max HP > 200".
  - `patrol` — the default boat above; stats from the 100-point loadout
    (`--loadout` only applies to it).
  - `supply` — **狗粮袋子号**: 300 HP (damage control), one twin **30 mm**
    mount (2 shells × 8 damage per salvo, reload 0.25 s, 770 px/s ≈ 1000 m/s,
    max range 250 px, so range levels are 125–250 px; per-hit fire / part /
    magazine chances scaled by 8/30), **no radar** (sees only the 200 px
    visual range), cargo hold: heals every *other* same-team ship within
    150 px by 5 HP/s from a 2000 HP pool; top speed 25 kn full → 40 kn empty,
    linear in cargo used. Teams: `options={"teams": {...}}`, default
    ship_0 = 0, ship_1 = 1 (so in 1v1 it never has anyone to heal).
  - Training: `train_ppo.py --ship-class supply [--opp-class ...]` (default
    mirror); for radar-less ships the approach shaping is flat only inside
    150 px and `naval.py train --class supply` starts the curriculum at gap 160.
  - `cruiser` — **小狗子号** (Little Goz): 450 HP (damage control, no armor
    reduction), 30 kn, hull half-length 30 / half-beam 10; ONE single 76 mm mount
    (1 shell × 30 per salvo, patrol ballistics, reload 4.4 s, max range 450 px);
    **6 torpedo tubes** at 0°, ±60°, ±120°, 180° from the bow; **satellite
    link**: sees every surface ship on the map (not torpedoes — they run under
    water), even with the radar knocked out; **90 VLS cells** (missiles, below);
    **1 CIWS** (close-in gun, below); **sonar 300 px** (hears enemy torpedoes).
- **Torpedoes** (v1, surface mode only): the launch action fires one torpedo
  along the **turret bearing** from the closest *loaded* tube within ±35° of it
  (with tubes every 60° there is always one in reach while it is loaded); each
  tube reloads on its own in 20 s (all start loaded). A torpedo runs straight
  at 20 px/s (~50 kn) for up to 600 px (30 s), then sinks harmlessly; islands
  and the map edge stop it too. It hits the first ship whose hull capsule it
  touches (within `hull_beam + 4` px) — **any ship except its launcher**, so
  friendly fire is possible — for **120 damage**, credited to the launcher (it
  counts as a hit for shaping), and rolls fire / part damage / magazine
  detonation at 1.5× a shell's chance (detonation capped at 6 %). Torpedoes are
  invisible to radar and satellite: a ship notices an **enemy torpedo only
  within 100 px** by eye, or within its **sonar** range if it has one
  (`ShipClass.sonar_range`: patrol / supply 0, cruiser **300 px**; detection
  radius = max(100, sonar)); its own torpedoes are always known. Launching with no enemy
  in sight costs the blind-fire penalty like a salvo.
- **Missiles** (v1, only the cruiser has a VLS): a medium anti-ship missile
  (~250 m/s = 190 px/s, full-map range, unlimited ammo) **homes** on the enemy it
  was locked on (pure pursuit, turns at most 1.2 rad/s) and hits its hull capsule
  (within `hull_beam + 4` px) for **150 damage**, credited to the launcher, with
  fire / part / detonation rolls at 1.5× (detonation capped at 6 %). **Lock
  required**: the missile action launches only at an enemy currently in the
  launcher's sight (radar / visual / satellite — so the cruiser can always lock);
  one missile per action, at most one every **2.5 s**. If its target sinks first
  it self-destructs; after 12 s of flight it falls into the sea.
- **Interception**: only missiles stop missiles, and it is **automatic** (not a
  policy action): a ship with a VLS fires an interceptor at the nearest enemy
  missile that comes within **400 px** and has no interceptor on it yet, the
  moment it is in range, then waits **0.8 s** (separate from the missile
  cooldown; optional `interceptor_stock` limits the number per match). The
  interceptor (300 px/s, homing) kills the missile with **70 %** (match RNG)
  when it reaches it; on a miss the missile can be chased again after the
  cooldown. **Salvos**: the policy picks hold / 1 / 2 / 4 / 8 / 16 / 32 / 90
  missiles; they ripple out every 0.8 s and the VLS is blocked for 2.5 s per
  missile from the salvo start. Ships without a VLS
  (patrol, supply) cannot intercept, so against a patrol boat every missile
  hits: one sinks a light boat, two sink any. Missiles are **visible** to radar /
  satellite / eyes (unlike torpedoes).
- **CIWS 近防炮** (close-in weapon system; `ShipClass.ciws` mounts, cruiser 1):
  **automatic**, not a policy action, and it shoots only incoming **enemy
  shells** — never missiles (only missiles stop missiles) or torpedoes. A
  shell that comes within **60 px** of the ship during a tick (`CIWS_RANGE`)
  and is aimed to land within **80 px** of it (`CIWS_GUARD`) gets one burst:
  **25 %** kill chance (`CIWS_P`, match RNG; shells of **≥ 400 mm** calibre:
  half), then that mount waits **1.0 s** (`CIWS_COOLDOWN`). Each shell is
  engaged at most once, soonest-to-land first; a killed shell vanishes in a
  small air-burst and never lands. Events `ciws_fire` (ship `x/y`, shell
  `sx/sy`) and `ciws_kill`. Guns carry a calibre (`GunSpec.calibre_mm`,
  76 / 30 mm).
- **Launch costs** (training shaping, `train_ppo.py --torpedo-cost 0.3
  --missile-cost 0.5` by default, 0 in a plain `MatchConfig`): every torpedo /
  missile launched costs that much reward, so the policy doesn't spam.
  `naval.py train NAME --class cruiser` trains against **patrol boats** by
  default (mirror cruiser self-play degenerated); `--opp-class` overrides it.
- Viewer: missiles are small light bodies with a fading grey smoke trail,
  interceptors thinner and white; an interception is a bright white flash with
  debris, a missile hit a big orange blast (`MISSILE! -150`); the HUD shows
  `VLS n.ns` / `VLS RDY`. Sounds `missile_launch` (rising whoosh) and
  `intercept` (sharp crack); crew lines "Missile away!", "Vampire, vampire!",
  "Splash one!" (`viewer/voice/README.md`).
- Viewer: a CIWS burst is a short stream of bright tracers from the ship to
  the shell (sound `ciws`, a fast "brrt"), a kill a tiny air-burst; ships with
  sonar get a faint light-blue dashed ring at sonar range, and the panel shows
  `SONAR` / `CIWS`.
- **Taunts 嘴炮** (Kira's idea; both voices): "Is that all you've got?"
  (taking a hit above 50 % HP — alternates with "We're hit!"), "Nice try!"
  (own CIWS kills a shell, or own interceptor kills a missile — alternates
  with "Splash one!"), "Just a scratch!" (HP first drops below 40 %),
  "GG, easy." (sank the enemy with more than 50 % HP left; otherwise "Enemy
  ship sunk!").

## Interface

**Action** — `MultiDiscrete([3, 3, 3, 5, 2, 2, 2])`:

| dim | meaning | values |
|---|---|---|
| 0 | throttle | 0 decel/brake, 1 hold, 2 accelerate |
| 1 | turn bow | 0 left, 1 hold, 2 right |
| 2 | turn turret | 0 left, 1 hold, 2 right |
| 3 | range level | 0..4 (aimed impact distance) |
| 4 | fire | 0 hold, 1 fire (if reload ready) |
| 5 | launch torpedo | 0 hold, 1 launch along the turret bearing (ignored without tubes) |
| 6 | launch missile | 0 hold, 1 launch at the nearest enemy in sight (needs a lock + ready VLS; ignored without a VLS) |

Old 5- / 6-int actions still work (no torpedo / no missile).

**Observation** — `Box((125,), float32)`, all normalized; layout table in
`naval/env.py` (`OBS_DOC`): own pos/vel/heading/hp/reload (8), turret
rel-angle + range level + max range (4), radar enemy block with
*relative* velocity and aim helpers (enemy bearing vs turret, distance,
distance minus selected aim distance) (11), up to 6 own shells and up to 6 enemy shells
within radar (5 each: position, impact point, time to impact), own part timers (5),
then the torpedo block (19): tubes loaded fraction, cos of the closest loaded
tube vs the turret bearing, time to the next loaded tube; up to 3 detected
enemy torpedoes (within 100 px, or the own sonar range; relative position / 300 px
and velocity); up to 2 own torpedoes
in the water (relative position); then the missile block (18): time to the
next VLS launch, lock-available flag, up to 3 enemy missiles in sight (relative
position, velocity), up to 2 own missiles in flight (relative position). The
east-side ship sees the world mirrored (every x component negated). New inputs are appended at the end, and
`train_ppo.py --init` / `eval_policy.py` adapt older checkpoints: zero weights
for the new inputs, and a new launch head that starts on "hold" (bias +2 / −2).

**State** — `Box((250,))`: concatenation of both agents' observations
(PPO self-play can train a single policy on `state()` if desired).

**Replays** — `replays/naval_<seed>.json` (version 2; old replays still
play): config, both loadouts, each agent's `class` (+ per-tick `cargo` for
support ships, `tubes` reload timers for torpedo ships), torpedoes per tick
(`id`, `owner`, `x`, `y`, `heading`), `torpedo_launch` / `torpedo_hit` /
`torpedo_end` events, missiles and interceptors per tick (`id`, `owner`,
`kind` = `missile` / `interceptor`, `x`, `y`, `heading`; ships with a VLS also
carry `vls` / `intercept` cooldowns), `missile_launch` / `missile_hit` /
`missile_end` / `intercept_launch` / `intercept_kill` / `intercept_miss` events,
`ciws_fire` / `ciws_kill` events, and
one record per tick (ship states, shells, fire/hit/splash/sink events)
+ final result. Fixed seed ⇒ fixed file ⇒ fully reproducible matches.

## Reproducibility

A match is fully determined by `(seed, action streams)`: the loadout
draws and every shell-spread draw come from one `np.random.default_rng(seed)`.
`tests/test_env.py::test_deterministic_seed` pins this.

## Training

`train/train_ppo.py`: CleanRL-style PPO with lagged self-play; evaluate
with `scripts/eval_policy.py`. See `train/README.md`.
