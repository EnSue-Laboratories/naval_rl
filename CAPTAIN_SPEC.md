# Fleet Captain Spec

A **captain** is one Python module that commands a whole fleet in a
fleet-vs-fleet match. Both sides get the same ships, the same rules and the
same information. Harness: `naval/captain.py` + `scripts/captain_match.py`.
Reference opponent: `captains/baseline.py`.

## Interface

```python
# captains/<name>.py
class Captain:
    def __init__(self, side: int, ship_ids: list[str], rng: np.random.Generator, info: dict):
        ...
    def act(self, obs_by_ship: dict[str, np.ndarray]) -> dict[str, "array-like of 7 ints"]:
        ...
```

* `side`: 0 or 1 (meaningless for tactics: every side sees itself starting
  in the WEST, see *Frame* below).
* `ship_ids`: your 7 ship ids (opaque strings).
* `rng`: a seeded numpy Generator; use it for any randomness.
* `info`: `{"map_size": 2000.0, "timeout_s": 600.0, "decision_dt": 0.5,
  "action_shape": (3, 3, 3, 5, 2, 2, 8), "fleet": [...],
  "classes": {ship_id: class_name}}`.
* `act` is called once per decision (every 0.5 s of game time) with the
  observation of each of your **live** ships (sunk ships are absent). Return
  `{ship_id: action}`; ships you omit get a no-op.
* Keep state on `self` as you like (memory, fleet picture, plans).

### What a captain may and may not use

* Input = only the observations passed to `act` (plus `info` and your own
  memory). No access to the environment, world, other captain, replays,
  files, network, threads or subprocesses; no introspection
  (`gc`, `inspect`, stack frames) to reach game state.
* Allowed imports: the Python standard library (math, collections, ...),
  `numpy`, and **constants** from `naval` (e.g. `naval.env` index constants,
  `naval.config` numbers, `naval.ships` class stats). Calling game code to
  peek at live state is not allowed.
* Must not mutate anything outside its own instance.

## Fleet (each side, same order)

| slot | class | name | HP | top speed | main gun | other kit |
|---|---|---|---|---|---|---|
| 0 | destroyer | 柯基号 (Corgi) | 350 | 13.85 px/s | 76 mm, 450 px, 0.5 s reload, 30 dmg | radar 600, sonar 600, ASW kit (ping / depth charges / ASW rocket pattern, rocket range 600), 8 torpedo tubes (±60..120°), 8 interceptors, 8 decoys, 16 anti-torpedo torpedoes, 2 Phalanx + 4 Gatlings (auto) |
| 1 | cruiser | 小狗子号 | 450 | 11.87 | 76 mm, 450 px, 0.5 s, 30 dmg | **satellite** (sees every surface ship on the map), sonar 300, VLS 90 cells (150-dmg missiles, salvo sizes 1/2/4/8/16/32/90, 2.5 s VLS per missile), 6 torpedo tubes (0, ±60, ±120, 180°), auto interceptors, 2 Phalanx + 4 Gatlings |
| 2 | supply | 狗粮袋子号 (Kibble Bag) | 300 | 9.89 (15.8 empty) | 30 mm, 250 px | heals allies within 150 px at 5 HP/s each from 2000 cargo; no radar (eyes 200 px); 2 Phalanx |
| 3 | battleship | 狗子号 (Goz) | 1500 | 8.71 | 406 mm ×3, 800 px, 15 s reload, 150 dmg + big splash | radar 800, sonar 500, armour (missiles/torpedoes ×0.7), 152 mm secondaries (auto), VLS 64 (medium salvos), 2 big-missile launchers (300 dmg, 30 s cooldown), 3 smoke screens, auto ASW rockets, 10 torpedo tubes (±60..120°, IFF), 8 decoys, 16 ATTs, 12 Phalanx + 16 Gatlings |
| 4 | submarine | 猫猫号 (Kitty) | 600 | 9.89 surfaced / 3.17 submerged | none | starts submerged; radar 700 (surfaced), sonar 400; 16 torpedo tubes all round; VLS 40 (100-dmg missiles: surfaced any salvo, submerged max 2 per salvo, 8 total); **1 nuclear missile** (15 s preparation surfaced; 100 % max-HP damage within 150 px, falling to 0 at 400 px, hits everyone incl. own ships); 6 decoys, 8 ATTs |
| 5 | cruiser | 小狗子号 | as slot 1 | | | |
| 6 | destroyer | 柯基号 | as slot 0 | | | |

Exact numbers: `naval/ships.py` (refit on, the default) and `naval/config.py`.
Torpedoes: 20 px/s, 1500 px run, 120 dmg, tube reload 20 s, launch along the
turret bearing from the closest loaded tube within ±35°. Missiles: 190 px/s,
homing, min launch range 300 px, max flight 12 s. Auto guns / interceptors /
CIWS / secondaries fire by themselves.

## Action (per ship) — `MultiDiscrete([3, 3, 3, 5, 2, 2, 8])`

| idx | meaning |
|---|---|
| 0 | throttle: 0 decelerate, 1 hold, 2 accelerate |
| 1 | turn: 0 left (CCW), 1 hold, 2 right (CW) |
| 2 | turret: 0 left (CCW), 1 hold, 2 right (CW) |
| 3 | range level 0..4: aimed impact distance = (0.5, 0.625, 0.75, 0.875, 1.0) × gun max range. **Submarine: 4 = nuclear key** (starts the 15 s launch prep when surfaced and locked) |
| 4 | fire main gun (1). **Submarine: 1 = be submerged, 0 = be surfaced** (switch takes 5 s) |
| 5 | launch one torpedo (1) |
| 6 | "missile head" — class specific: cruiser: 1..7 = salvo of 1/2/4/8/16/32/90 at an enemy in sight (target picked automatically: locked enemy with fewest inbound missiles, nearest on ties; large salvos spread over several locked targets). battleship: 1..5 = medium salvo (1/2/4/8/16), 6 = big-missile pair, 7 = smoke screen on own position. destroyer: 1 = active sonar ping, 2 = depth charge off the stern, 3 = ASW rocket pattern along the turret bearing (range level scales distance). submarine: 1..7 = missile salvo (surfaced; submerged ≤ 2 per salvo from 8). supply: ignored |

A **no-op** (used when a captain forfeits a step) = `[1, 1, 1, last range level, 0, 0, 0]`;
a submarine keeps its last dive order (never the nuke key).

## Observation (per ship) — `float32[245]`

Normalised, clipped to [-3, 3]; distances are divided by **R = 450 px**
(`cfg.radar_range`, a normaliser — each ship's real sensor range is in the
table above). Fleet slots (140..167, 193..228) list up to 4 OTHER ships
besides the primary enemy: allies (always known via data link) and enemies in
sight, nearest first. Full layout below (`naval.env.OBS_DOC`).

### Frame

Every ship of a side sees a **mirrored** world if its side spawned in the
east: x is flipped (position, velocities, headings, bearings) and its turn /
turret inputs are flipped back by the env. So a captain always "starts in the
west with the enemy to the east" (own-frame +x = towards the enemy start).
Headings: `atan2(obs[4], obs[5])` in that frame, y up, CCW positive.
Absolute own position = `obs[0:2] * 2000` (x already mirrored).

## Match rules

* Map 2000 × 2000 px, no land. Spawn: each side in a column at x = 100
  (west) / 1900 (east), ships at y = 250, 500, ..., 1750 in slot order,
  facing the enemy.
* Friendly fire ON (shells, splash, torpedoes, depth charges, nukes).
  Auto guns / BB torpedoes have IFF; your other torpedoes and shells do not.
* Decision every 0.5 s (5 ticks of 0.1 s). Match clock **600 s**.
* **Winner**: a side with no live ships loses (both = draw). At the timeout,
  score = mean over your 7 ships of hull HP fraction (sunk = 0); the higher
  score wins if the gap is ≥ 0.02, else draw.
* Contest format: N seeds, each played twice with spawn sides (and env
  processing order) swapped.

## Time limits and faults

* Budget: **50 ms per `act` call on average** — the harness allows
  `50 ms × calls so far + 2 s` of total `act` time. Beyond that, the call is
  skipped (all ships no-op) until you are back under budget.
* A single call over 1 s: its actions are dropped (no-op).
* An exception in `act` (or a non-dict return): that step is a no-op for
  every ship. An invalid action for one ship: that ship no-ops.
* An exception in `__init__`: the whole match is no-ops.
* Every incident is logged in the match JSON (`sides.<label>.incidents`).

## Harness

```bash
uv run -q --with numpy --with gymnasium --with pettingzoo --with torch \
  python scripts/captain_match.py --a captains/mine.py --b captains.baseline \
  --seeds 4 --swap [--record] [--json out.json]
```

Per match: winner + reason, sim time, wall time, and per side: spawn, ships
lost (+classes), score, damage dealt (enemy hull damage by your hits),
damage taken, friendly fire (your hits on your own ships), kills, ms/step,
forfeits, incidents. `--record` writes replays (viewer:
`viewer/replay_viewer.py`).

Tests: `uv run -q --with numpy --with gymnasium --with pettingzoo --with pytest --with torch python -m pytest tests -q`.

## Observation layout (naval.env.OBS_DOC)

```
index  dim  meaning (normalized, float32)
 0:1    self position (x, y) / map_size                          [0, 1]
 2:3    self velocity (vx, vy) / VEL_NORM
 4:5    sin / cos of own bow heading
 6      hull HP fraction (0..1)
 7      reload-ready fraction (0..1)
 8:9    sin / cos of (turret heading - bow heading)
10      selected range level / (RANGE_LEVELS - 1)                 [0, 1]
11      own (class gun) max range / radar_range
12      enemy detected flag (in own sight: radar or visual)       [0, 1]
13:14   enemy relative position (dx, dy) / radar_range (0 if undetected;
        a satellite ship sees the whole map, so up to ~2.2)
15:16   enemy relative velocity (enemy v - own v) / VEL_NORM
17:18   sin / cos of enemy bow heading
19:20   sin / cos of (enemy bearing - turret heading)   aim helper: 0 / 1 = on target
21      enemy distance / radar_range                     (> 1 only with a satellite)
22      (enemy distance - selected aim distance) / radar_range   aim helper: 0 = on range
23:52   up to MAX_SHELL_SLOTS OWN shells in flight, 5 dims each
53:82   up to MAX_SHELL_SLOTS ENEMY shells currently within radar, 5 dims each
        shell slot: current position (dx, dy) / radar_range,
                    impact point (dx, dy) / radar_range,
                    time to impact / FLIGHT_NORM            (slots zero-padded,
                    nearest-to-impact first)
83:87   own damaged parts: engine, rudder, turret, radar, flooding,
        time until fixed / full repair time                       [0, 1]
88      fraction of own torpedo tubes loaded (0 without tubes)    [0, 1]
89      cos(angle between turret bearing and the closest LOADED tube)
        (-1 if none is loaded, 0 without tubes); launch works at >= cos 35 deg
90      seconds until the next tube is loaded / torpedo_reload_s  [0, 1]
91:102  up to MAX_ENEMY_TORPS (3) detected enemy torpedoes: within
        max(TORPEDO_DETECT (100 px, eyes), own sonar_range (cruiser 300 px)),
        nearest first, 4 dims each: (dx, dy) / TORPEDO_OBS_NORM (300 px),
        relative velocity (torpedo v - own v) / torpedo_speed     (zero-padded)
103:106 up to MAX_OWN_TORPS (2) own torpedoes in the water (newest first),
        (dx, dy) / radar_range                                    (zero-padded)
107     seconds until the VLS can launch again / (8 x vls_per_missile), clipped to 1
        (0 = ready; 1 without a VLS)                              [0, 1]
108     missile lock available: has a VLS and an enemy is in sight [0, 1]
109:120 up to MAX_ENEMY_MISSILES (3) enemy missiles within own sight (radar /
        visual / satellite; interceptors not included), nearest first,
        4 dims each: (dx, dy) / radar_range, velocity (vx, vy) / missile_speed
                                                                  (zero-padded)
121:124 up to MAX_OWN_MISSILES (2) own missiles in flight (newest first),
        (dx, dy) / radar_range                                    (zero-padded)
125     own submarine submerged (1 = under water; 0 surfaced or switching)
126     own dive / surface switch time left / dive_time            [0, 1]
127     detected enemy is a submerged submarine (seen by sonar)    [0, 1]
128     nuclear alert: an enemy nuke is being prepared or in flight (map-wide) [0, 1]
129:130 that threat's position (dx, dy) / radar_range: the launcher while it
        prepares, the nuke once it flies                           (0 without one)
131     own nuclear missiles left (0 / 1)                          [0, 1]
132     own nuke launch preparation time left / nuke_prep          [0, 1]
133     own ASW ping cooldown left / ping_cooldown (0 = ready; 1 for
        classes without the ASW kit)                               [0, 1]
134     own active ping still revealing submarines (ping time left / reveal) [0, 1]
135     own depth-charge cooldown left / dc_cooldown (1 without the kit) [0, 1]
136     own ASW rocket cooldown left / rocket_cooldown (1 without the kit) [0, 1]
137     ping alert: an enemy's active sonar ping was heard (time left / reveal) [0, 1]
138:139 that pinger's position at the ping (dx, dy) / radar_range (0 without one)
140:167 fleet mode: up to FLEET_SLOTS (4) OTHER ships besides the primary enemy
        (block 12..22 = nearest live enemy, preferring one in sight), nearest
        first: live allies (always known, data link) and enemies in sight,
        7 dims each: present, is ally, (dx, dy) / radar_range,
        relative velocity / VEL_NORM, HP fraction        (all 0 in a 1v1)
168:175 own ship class one-hot (PROFILE_CLASSES: patrol, supply, cruiser,
        battleship, destroyer, steam, submarine, target)
176:183 primary enemy class one-hot (known once it has been seen this match)
184     primary enemy identified (seen at least once)               [0, 1]
185     primary enemy is submerged right now (and detected)          [0, 1]
186     last known enemy position available                          [0, 1]
187:188 last known enemy position (dx, dy) / radar_range (0 without one)
189     age of that sighting / 60 s, clipped to 1
190:191 search: nearest cell not yet visited (dx, dy) / map_size (0 when all
        visited); the map is a SEARCH_GRID x SEARCH_GRID grid
192     share of cells visited so far                                [0, 1]
193:228 fleet slots 140..167 again: class one-hot (8) + submerged flag per slot
229     primary enemy threat range (how far it can see / hit a surfaced
        sub: sight or weapon reach) / radar_range (0 until identified)
230     (distance - that threat range) / radar_range (0 until identified)
231     primary enemy is a radar + missile ship (VLS)                [0, 1]
232     v9 (狗子号 v2): share of big-missile launchers loaded          [0, 1]
233     smoke screens left / 3                                       [0, 1]
234     own ship inside a smoke screen                               [0, 1]
235     v10 (缉私): smuggle mode on                                    [0, 1]
236:237 protected zone centre (dx, dy) / 1000
238     zone radius / 1000
239     a mothership (arrived, not sunk / leaked) is in own sight    [0, 1]
240:241 most urgent such mothership (nearest the zone): (dx, dy) / 1000
242     its distance to the zone edge / 1000
243     its hull HP fraction
244     leaks so far / max leaks
```
(Indices 235..244 are the 缉私 block: always 0 in captain matches.)
