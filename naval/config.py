"""Match configuration and physical constants for naval combat.

Scale: 1 world unit (px) ~ 1.3 m, so the 1000 px map is ~1.3 km square.
Speeds follow a real 76 mm gun vs a patrol boat: shells average ~650 m/s
(500 px/s), boats make 30-45 kn (12-18 px/s) -> shells are ~35x faster,
so dodging does little and fights are decided by accuracy and armor.

All lengths are in "world units" on a square sea of size ``map_size``
(bounds [0, map_size]^2); all times are in seconds; one tick = ``dt`` seconds.
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass, field
from typing import Optional, Dict, Tuple

# ---- map / time ---------------------------------------------------------
MAP_SIZE = 1000.0
DT = 0.1                 # simulation seconds per tick
TIMEOUT_S = 120.0        # match clock; timeout decides by remaining-HP ratio

# ---- ship hull ----------------------------------------------------------
SHIP_RADIUS = 18.0      # collision radius (world units)
HULL_HALF_LEN = 24.0    # hit box: a capsule along the bow, centre line +-24 px ...
HULL_BEAM = 9.0         # ... and 9 px half-beam (ship ~66 px ~ 85 m long)
TURRET_OFFSET = 15.0    # fore / aft turret positions along the bow (+- px)
SHIP_TURN_RATE = 1.5    # rad/s bow turning (independent of loadout)
DRAG = 1.0              # 1/s linear drag on velocity (inertia)
BASE_THRUST = 9.0       # top speed = thrust / drag: 9 + 0.3 x (10..30) = 12..18 px/s
THRUST_PER_SPEED_PT = 0.3

# ---- turret / shells ----------------------------------------------------
# Range level = aimed landing distance, as a fraction of the ship's max range.
# A shell flies to that point and explodes there; only ships near the
# impact point are hit (no hits mid-flight), so firing means choosing a
# bearing AND a distance AND leading a moving target.
RANGE_LEVELS = 5
RANGE_LEVEL_FACTORS: Tuple[float, ...] = (0.5, 0.625, 0.75, 0.875, 1.0)
BASE_MAX_RANGE = 250.0         # px, max landing distance at 0 range points
MAX_RANGE_PER_PT = 10.0        # +px per range point (10..30 pts -> 350..550)
SHELL_SPEED = 500.0            # px/s (~650 m/s, 76 mm average); flight time = distance / speed
BASE_SPREAD = 0.015            # rad, bearing error at zero distance
SPREAD_PER_PX = 0.00005        # added rad of bearing error per px of aimed distance
RANGE_SPREAD_FRAC = 0.04       # std of distance error, as a fraction of aimed distance
TURN_SPREAD_PENALTY = 0.035    # extra rad when firing while rotating the turret
SPLASH_RADIUS = 25.0           # a ship is hit if its hull is within this of the impact
SHELL_DAMAGE = 30.0           # per shell; a salvo is 2 shells (fore + aft turret)
FIRE_CHANCE = 0.25             # per hit: chance the target catches fire
FIRE_DURATION = 10.0           # s a fire burns (a new fire on a burning ship restarts the clock)
FIRE_DPS = 2.0                 # HP lost per second while burning (credited to whoever set it)
DETONATION_CHANCE = 0.03       # per hit: magazine detonation, the ship sinks at once
# part damage: per hit, each part rolls its own chance; lasts the given seconds
# (halved with damage control). engine: half thrust; rudder: can't turn;
# turret: can't rotate (can still fire); radar: sight drops to VISUAL_RANGE;
# flooding: loses FLOOD_DPS HP/s and 20 % thrust.
PART_CHANCE = {"engine": 0.08, "rudder": 0.05, "turret": 0.05, "radar": 0.05, "flooding": 0.06}
PART_DURATION = {"engine": 20.0, "rudder": 15.0, "turret": 15.0, "radar": 20.0, "flooding": 15.0}
PARTS = ("engine", "rudder", "turret", "radar", "flooding")
FLOOD_DPS = 1.5
VISUAL_RANGE = 200.0           # px every ship can see by eye (radar down / no radar)
# damage control: ships with more than DC_MIN_HP max HP have a damage-control party
DC_MIN_HP = 200.0
DC_FIRE_FACTOR = 0.5           # fires burn half as long
DC_DETONATION_FACTOR = 0.5     # magazine flooding: half the detonation chance
DC_REPAIR_DELAY = 10.0         # s without being hit (and not burning) before repairs start
DC_REPAIR_RATE = 1.0           # HP per second
DC_REPAIR_CAP = 0.8            # repairs stop at this fraction of max HP
SHELL_RADIUS = 3.0

# ---- turret / reload loadout stats --------------------------------------
BASE_TURRET_RATE = 0.4
TURRET_RATE_PER_POINT = 0.03
RELOAD_S_MAX = 6.0
RELOAD_S_PER_POINT = 0.08

# ---- armor ----------------------------------------------------------------
BASE_HP = 100.0
HP_PER_ARMOR_PT = 3.0

ARMOR_MIN_MM = 200.0           # armoured ships (ShipClass.armor): shells below this calibre ...
ARMOR_FACTOR = 0.5             # ... do only this fraction of their damage

# ---- radar / rewards ----------------------------------------------------
RADAR_RANGE = 450.0
REWARD_WIN = 50.0
REWARD_LOSE = -50.0
HIT_REWARD_PER_DAMAGE = 0.05   # shaping: + per damage dealt, - per damage taken
NEAR_MISS_REWARD = 0.5         # shaping: up to + this for a shell landing close to the enemy
NEAR_MISS_RADIUS = 120.0       # px from the enemy hull centre; linear falloff to 0
AIM_REWARD = 0.01              # shaping, per tick: up to + this while the turret points at a
                               # radar-visible enemy AND the selected range matches its distance
APPROACH_REWARD = 0.0          # shaping: potential-based reward for closing the distance to the
                               # enemy while it is farther than ENGAGE_DIST (search / close in)
ENGAGE_DIST = 300.0            # px; inside this the approach potential is flat

# ---- observation normalization -------------------------------------------
VEL_NORM = 20.0         # px/s (~ship top speed)
FLIGHT_NORM = 1.5       # s, time-to-impact normalization (max flight ~550/500 s)
MAX_SHELL_SLOTS = 6     # in-flight shells tracked per side (own / enemy) per observation

# ---- torpedoes (v1: surface mode only) -------------------------------------
# Straight-running, ~50 kn, invisible to radar (and to the satellite: it runs
# under water); a ship only notices an enemy torpedo within TORPEDO_DETECT.
TORPEDO_SPEED = 20.0           # px/s (~50 kn)
TORPEDO_MAX_RUN = 1500.0       # px, then it sinks harmlessly (75 s; crosses the whole map — wpd: 游行距离不够)
TORPEDO_DAMAGE = 120.0
TORPEDO_HIT_PAD = 4.0          # hits a hull capsule within hull_beam + this
TORPEDO_EFFECT = 1.5           # x fire / part / detonation chances (big warhead)
TORPEDO_DET_CAP = 0.06         # cap on the per-hit magazine-detonation chance
TORPEDO_DETECT = 100.0         # px: an enemy torpedo is seen only this close
TORPEDO_RELOAD_S = 20.0        # per tube
TORPEDO_ARC_DEG = 35.0         # a tube launches only within +- this of the turret bearing
MAX_ENEMY_TORPS = 3            # detected enemy torpedoes per observation
MAX_OWN_TORPS = 2              # own torpedoes in the water per observation

# ---- missiles (v1: VLS anti-ship missiles + automatic interceptors) ---------
# A medium anti-ship missile (~250 m/s) homes on the enemy it was locked on
# (the enemy must be in the launcher's sight); only missiles stop missiles:
# a VLS ship automatically fires an interceptor at an enemy missile that
# comes within INTERCEPT_RANGE. Missiles are seen by radar / satellite.
MISSILE_SPEED = 190.0          # px/s (~250 m/s)
MISSILE_TURN_RATE = 1.2        # rad/s homing turn limit (pure pursuit, no lead)
MISSILE_DAMAGE = 150.0
MISSILE_HIT_PAD = 4.0          # hits the target's hull capsule within hull_beam + this
MISSILE_EFFECT = 1.5           # x fire / part / detonation chances (big warhead)
MISSILE_DET_CAP = 0.06         # cap on the per-hit magazine-detonation chance
MISSILE_MIN_RANGE = 300.0      # px (~390 m): too close to arm/home -> no launch (wpd: 太近了不能用)
MISSILE_MAX_FLIGHT = 12.0      # s (2280 px: the whole map, with room to turn)
SALVO_OPTIONS = (1, 2, 4, 8, 16, 32, 90)   # salvo sizes the policy chooses from
                               # (wpd: 包括连射的数量; 90 = empty the VLS)
SALVO_RIPPLE = 0.8             # s between the missiles of one salvo (wpd: 0.8 + 0.8)
VLS_PER_MISSILE = 2.5          # VLS cooldown per missile: a salvo of n blocks the VLS
                               # for n x 2.5 s from its start (same average rate)
SALVO_SPREAD = 0.0             # rad fan (rippled missiles already arrive apart)
INTERCEPT_RANGE = 400.0        # px: an enemy missile this close gets an interceptor
INTERCEPT_COOLDOWN = 0.8       # s between interceptor launches: fires the moment a missile
                               # is in range (秒射) but then needs 0.8 s (wpd: 加冷却).
                               # Tested with cruiser4, 4-missile salvos rippled 0.8 s:
                               # ~69 s cruiser duels with many exchanges, 2/16 draws
INTERCEPTOR_SPEED = 300.0      # px/s
INTERCEPTOR_TURN_RATE = 4.0    # rad/s
INTERCEPTOR_MAX_FLIGHT = 3.0   # s, then it self-destructs (a miss)
INTERCEPT_RADIUS = 8.0         # px: the interceptor reaches its missile ...
INTERCEPT_P = 0.7              # ... and kills it with this probability
INTERCEPTOR_STOCK = 0          # interceptors per ship per match (0 = unlimited; wpd chose
                               # a cooldown instead of a limited stock)
MAX_ENEMY_MISSILES = 3         # enemy missiles in sight per observation
MAX_OWN_MISSILES = 2           # own missiles in flight per observation

# ---- CIWS 近防炮 (close-in weapon system, automatic) --------------------------
# Shoots down incoming enemy SHELLS only (not missiles: only missiles stop
# missiles; not torpedoes: they run under water). A shell that comes within
# CIWS_RANGE of the ship during a tick, and is aimed to land within
# CIWS_GUARD of it, gets one burst: CIWS_P kill chance (halved for shells of
# CIWS_HEAVY_MM calibre and up), then that mount needs CIWS_COOLDOWN.
# Each shell is engaged at most once. A ship has ShipClass.ciws mounts.
CIWS_RANGE = 60.0              # px from the ship centre
CIWS_GUARD = 80.0              # px: only shells whose impact point is this close
CIWS_P = 0.25                  # kill chance per engagement
CIWS_HEAVY_MM = 400.0          # shells of this calibre and up: half the chance
CIWS_COOLDOWN = 1.0            # s per mount between engagements
# Surface mode (wpd: 近防炮也可以攻击水面目标): a mount with no shell to engage
# fires a 20 mm burst at the nearest enemy ship within CIWS_SURFACE_RANGE
# (aimed with lead); shells always come first. Armour halves it (< 200 mm).
CIWS_SURFACE_RANGE = 200.0     # px (~260 m)
CIWS_SURFACE_DAMAGE = 6.0      # per burst (one 20 mm "shell" standing for the burst)
CIWS_SURFACE_SPEED = 850.0     # px/s (~1100 m/s)
CIWS_SURFACE_SPREAD = 0.02     # rad
CIWS_SURFACE_COOLDOWN = 0.3    # s per mount after a surface burst (wpd: 近战冷却太长); shells keep CIWS_COOLDOWN

# ---- submarine 潜艇 (猫猫号) / nuclear missile 核导弹 ----------------------------
# ---- sailing (pirates): speed vs angle off the downwind direction -------
SAIL_FULL_DEG = 100.0          # 0..100 deg off downwind (run / broad reach): full speed
SAIL_CLOSE_DEG = 140.0         # 100..140: falls off linearly to close-hauled speed
SAIL_NOGO_DEG = 145.0          # beyond 145 (within 35 deg of the wind's eye): no-go zone
SAIL_CLOSE_FRAC = 0.30         # close-hauled: 6 kn of a 20 kn ship
SAIL_NOGO_FRAC = 0.20          # no-go zone: 4 kn (drifting / pinching)
BOARD_GAP = 30.0               # px between hulls
BOARD_TIME = 5.0               # s alongside to capture
BOARD_HP_FRAC = 0.30           # the target must be below 30 % of its max HP

# A submarine dives / surfaces on command; the switch takes DIVE_TIME and
# counts as surfaced (seen, hittable) until a dive completes. Submerged it is
# invisible to radar / satellite / eyes and seen only inside an enemy's sonar
# range; only torpedoes hit it (shells pass over, missiles lose their lock).
DIVE_TIME = 5.0                # s per dive or surface
# Nuke: one per match, launched surfaced + locked after NUKE_PREP s of
# preparation (a map-wide warning); flies like a missile, can be intercepted
# -- and detonates anyway where it is stopped (wpd: 核导弹拦截了也会炸).
# Blast (wpd, option A: percentage of max HP): every ship (friend, foe, the
# launcher) within NUKE_KILL_RADIUS takes 100 % of its MAX HP (a sure sink,
# even the 10000 HP target hulk); from there to NUKE_RADIUS the share falls
# linearly to 0 %. Submerged ships take NUKE_SUB_FACTOR of that.
# NUKE_MODE "abs" keeps the old v1 blast (NUKE_DAMAGE x (1 - d / NUKE_RADIUS)).
NUKE_PREP = 15.0               # s
# submerged missile launch (wpd 2026-12-07: 水下限制发射数量): a submarine
# may also launch while steady under water, but at most SUB_UW_SALVO per
# salvo and SUB_UW_STOCK in the whole match; on the surface: unchanged.
SUB_UW_SALVO = 2
NUKE_MODE = "pct"
NUKE_KILL_RADIUS = 150.0       # px: 100 % max HP inside
NUKE_RADIUS = 400.0            # px: 0 % at the edge
NUKE_DAMAGE = 800.0            # "abs" mode only
NUKE_SUB_FACTOR = 0.5
# 猫猫号 refit (wpd 2026-12-13). Quiet running: a submerged sub at or below
# its class quiet_kn is heard by enemy sonar only within QUIET_SONAR_MULT of
# that sonar's range (狗子号 500 -> 300 px; active pings unchanged).
QUIET_SONAR_MULT = 0.6
# EMP missile (1 per match on the refit sub, range level 3, surfaced + lock,
# no prep): flies like a missile; interceptors and Phalanx kill it with
# EMP_INTERCEPT_P per attempt and a shot-down EMP is gone (no pulse). Where it
# ends (hit, lost target, island, spent) it pulses: every ship within
# EMP_RADIUS (friend, foe, the launcher) is disabled for EMP_TIME s
# (EMP_SUB_TIME if submerged): radar / satellite off (eyes only), no gun /
# secondary / MG / CIWS / Phalanx / missile / interceptor / ASW-rocket /
# nuke / EMP launches (a salvo or nuke countdown in progress is cut off),
# top speed x EMP_SPEED_MULT. No damage. Sonar, torpedoes, decoys and
# anti-torpedo torpedoes keep working.
EMP_RADIUS = 300.0             # px
EMP_TIME = 15.0                # s
EMP_SUB_TIME = 7.0             # s for a ship submerged at the pulse
EMP_INTERCEPT_P = 0.0          # wpd 2026-12-13: EMP 很轻的, 可以让它无法被拦截
EMP_MISSILE_SPEED = 570.0      # px/s, 3x an ordinary missile (~750 m/s, Mach ~2.2;
#                                wpd: 速度做快一点, 最好是超音速)
EMP_MISSILE_TURN_RATE = 3.6    # rad/s: 3x, so the faster missile can still home
EMP_SPEED_MULT = 0.5
# homing torpedoes (refit sub): each tick the seeker picks the nearest enemy
# hull or enemy decoy within TORPEDO_SEEK_RANGE and +-TORPEDO_SEEK_CONE_DEG of
# the torpedo's heading and turns towards it at <= TORPEDO_SEEK_TURN rad/s
TORPEDO_SEEK_RANGE = 300.0     # px
TORPEDO_SEEK_CONE_DEG = 30.0
TORPEDO_SEEK_TURN = 0.25       # rad/s (turn circle ~120 px radius at 30 px/s)

# ---- aircraft carrier 鹈鹕号 + 小鹈鹕 (wpd 2026-12-13) -------------------------
# Planes are scripted entities (never driven by a policy): the carrier only
# says strike / hold / recall / loadout. A strike plane (小鹈鹕) takes off
# every PLANE_LAUNCH_S while striking, flies at PLANE_SPEED to its target,
# releases PLANE_MISSILES ordinary anti-ship missiles (PLANE_MISSILE_DAMAGE
# each, interceptable like any missile) at PLANE_STANDOFF px, flies home and
# lands; on deck it rearms for PLANE_REARM_S. Fuel: PLANE_RANGE px per sortie
# (it turns home early when the way back would not fit). A plane shot down,
# out of fuel or whose carrier sank is gone for the match.
PLANE_SPEED = 150.0            # px/s
PLANE_TURN_RATE = 2.0          # rad/s (turn circle 75 px radius)
PLANE_RANGE = 2000.0           # px flown per sortie, out and back
PLANE_LAUNCH_S = 2.0           # s between two launches (all catapults fire together);
                               # wpd 2026-12-13: 8 -> 2 s (4 planes per 2 s). Override per
                               # match with MatchConfig(plane_launch_s=...) or, for whole
                               # benchmark runs (worker processes too), the environment
                               # variable NAVAL_PLANE_LAUNCH_S (scripts: --launch-s)


def _plane_launch_s() -> float:
    v = os.environ.get("NAVAL_PLANE_LAUNCH_S")
    return float(v) if v else PLANE_LAUNCH_S
PLANE_REARM_S = 20.0           # s on deck after landing before it is ready again
PLANE_MISSILES = 2             # anti-ship missiles per strike plane
PLANE_MISSILE_DAMAGE = 150.0
PLANE_STANDOFF = 450.0         # px from the target: release (outside Phalanx 300)
PLANE_SIGHT = 600.0            # px: the plane's own radar keeps the target in view
PLANE_LAND_R = 100.0           # px from the carrier: trapped on deck (> the plane's 75 px
                               # turn radius, so pure pursuit cannot circle it forever)
PLANE_BINGO_PAD = 120.0        # px of reserve fuel kept for the way home
# anti-air (any ship with the weapon, against enemy aircraft): kill chance
# per engagement. Phalanx: one spare mount per plane within its missile range
# (300), cooldown ciws_cooldown. Gatlings: per burst cycle (mg reload x mult)
# within mg range. Secondaries (152 mm flak): one salvo per reload within their
# range when they have no ship to shoot. Interceptors (SAM mode): an enemy
# plane within PLANE_SAM_RANGE gets an interceptor (same cooldown as against
# missiles, missiles first) that kills it with intercept_p on reaching it.
PLANE_CIWS_P = 0.3
PLANE_MG_P = 0.02
PLANE_FLAK_P = 0.15
PLANE_SAM_RANGE = 400.0        # px (= the missile-defence intercept range)
# phase 2 loadouts (selected by the carrier, missile head 4 / 5 / 6):
# anti-sub 反潜 小鹈鹕: flies to the team's last sub contact (else a screen
# station PLANE_ASW_SCREEN px out from the carrier), searches there with its
# sonobuoys / MAD (submerged subs within PLANE_ASW_DETECT px; a surfaced sub
# by eye / radar within plane_sight), shares the contact (the carrier's side
# sees the sub for PLANE_ASW_SPOT_S s) and drops PLANE_ASW_CHARGES air-
# dropped depth bombs on it (PLANE_ASW_DAMAGE within PLANE_ASW_RADIUS of the
# predicted spot after PLANE_ASW_FUSE s; submerged subs only, like charges).
PLANE_ASW_RANGE = 3600.0       # px per sortie: drop tanks instead of missiles (a
                               # sub datum ~1600 px out is reachable with time to search)
PLANE_ASW_DETECT = 300.0       # px
PLANE_ASW_SCREEN = 450.0       # px from the carrier when there is no contact
PLANE_ASW_CHARGES = 2
PLANE_ASW_DAMAGE = 150.0
PLANE_ASW_RADIUS = 60.0        # px
PLANE_ASW_FUSE = 1.5           # s
PLANE_ASW_DROP_R = 40.0        # px from the aim point: drop
PLANE_ASW_COOLDOWN = 3.0       # s between drops
PLANE_ASW_SPOT_S = 10.0        # s the team keeps a sub contact after the plane loses it
# fighter 制空 小鹈鹕: combat air patrol PLANE_CAP_R px out from the carrier
# towards the threat; it chases enemy aircraft within PLANE_FIGHTER_DETECT
# and fires air-to-air missiles (PLANE_AAMS per sortie, one per
# PLANE_AAM_COOLDOWN s, PLANE_AAM_P kill chance within PLANE_AAM_RANGE).
PLANE_CAP_R = 350.0            # px
PLANE_FIGHTER_DETECT = 700.0   # px
PLANE_FIGHTER_LEASH = 1000.0   # px from its carrier: no chase beyond (no running into enemy CAP)
PLANE_AAMS = 4
PLANE_AAM_RANGE = 220.0        # px
PLANE_AAM_P = 0.6
PLANE_AAM_COOLDOWN = 2.0       # s
# AEW plane 预警机: one per carrier, airborne from the start, orbits the
# carrier at AEW_ORBIT_R. While it is up the carrier sees every SURFACE ship
# on the map (a satellite-like link; submerged subs still need sonar). Shot
# down (same AA rules as a strike plane) -> radar only; a new one launches
# AEW_RELAUNCH_S later.
AEW_ORBIT_R = 150.0            # px
AEW_SPEED = 100.0              # px/s
AEW_RELAUNCH_S = 120.0         # s

# ---- modernization round 2 ("refit2", wpd 2026-12-13; ships.set_refit2) ------
# Ship-to-air missiles (SAM, automatic with IFF, a class stock): a ready
# launcher (SAM_COOLDOWN s each) fires at the most urgent enemy aircraft in
# range that no SAM chases yet (armed strike planes first); with no aircraft
# to shoot, at an enemy anti-ship missile aimed at the ship (area SAM: at any
# ally in range) with SAM_P_MISSILE. Guidance needs the radar (knocked out:
# eyes only). Self-defence SAMs engage aircraft that target the ship, fly at
# it, or come within SAM_SELF_R; area SAMs any aircraft in range.
SAM_SPEED = 400.0              # px/s
SAM_TURN_RATE = 4.0            # rad/s
SAM_P_AIR = 0.7                # kill chance vs aircraft (planes, AEW, helicopters)
SAM_P_MISSILE = 0.5            # kill chance vs an anti-ship missile
SAM_COOLDOWN = 1.0             # s per launcher (2 launchers -> 2 launches/s)
SAM_RADIUS = 10.0              # px: reaches its target
SAM_SELF_R = 600.0             # px: any aircraft this close is a threat to the ship
# 鱼雷机 torpedo bomber (carrier loadout "torpedo"): drop tanks, one air-dropped
# torpedo released within PLANE_TORP_DROP px of the target (low and close:
# inside Phalanx / Gatling reach), a homing torpedo (decoys / ATTs can stop
# it, Phalanx cannot); a hit floods the ship for PLANE_TORP_FLOOD_S
PLANE_TORP_RANGE = 2800.0      # px per sortie
PLANE_TORP_DROP = 300.0        # px
PLANE_TORP_DAMAGE = 300.0
PLANE_TORP_SPEED = 30.0        # px/s
PLANE_TORP_RUN = 600.0         # px
PLANE_TORP_FLOOD_S = 30.0      # s of flooding (cfg.flood_dps; damage control halves it)
PLANE_TORP_FLOOD_DPS = 4.0     # HP/s while that flooding lasts (cfg.flood_dps = ordinary)
# 攻击机 attack plane (loadout "attack"): 30 mm cannon (PLANE_GUN_RANGE, one
# burst per PLANE_GUN_BURST s while pointed at the target: ~40 hull damage
# per pass on an armoured BB, deadly to boats; each burst may knock out an
# exposed Gatling / Phalanx mount or the radar) + PLANE_BOMBS bombs dropped
# from overhead (cannot be intercepted; big fire / part chances); a second
# strafing pass, then home.
PLANE_ATTACK_RANGE = 3000.0    # px per sortie
PLANE_GUN_RANGE = 300.0        # px
PLANE_GUN_DAMAGE = 8.0         # per burst (30 mm: the belt halves it)
PLANE_GUN_BURST = 0.2          # s
PLANE_GUN_BURSTS = 24          # bursts per sortie (two passes)
PLANE_GUN_ARC = 0.35           # rad: fires only pointed this close at the target
PLANE_BOMBS = 2
PLANE_BOMB_DAMAGE = 200.0
PLANE_BOMB_RADIUS = 6.0        # px beyond the hull beam
PLANE_BOMB_FUSE = 1.0          # s falling
PLANE_BOMB_SPREAD = 12.0       # px (std, per bomb)
PLANE_BOMB_DROP_R = 30.0       # px from the predicted spot: release
PLANE_BOMB_EFFECT = 2.0        # x fire / part / detonation chances
PLANE_PART_MG_P = 0.04         # per cannon burst: one Gatling mount out
PLANE_PART_CIWS_P = 0.03       # ... one Phalanx mount out
PLANE_PART_RADAR_P = 0.02      # ... the radar out (PART_DURATION)
AA_PART_DOWN_S = 90.0          # s a shot-up Gatling / Phalanx mount stays out
PLANE_EXTEND = 350.0           # px: run out after a pass before turning back
# 柯基号 ASW helicopter (scripted): patrols near its destroyer (<= HELO_LEASH),
# dipping sonar finds submerged subs within HELO_DETECT (shared with the
# team), drops HELO_TORPS light homing torpedoes, returns and rearms.
HELO_SPEED = 60.0              # px/s
HELO_TURN_RATE = 3.0           # rad/s
HELO_LEASH = 1200.0            # px from its destroyer
HELO_STATION = 350.0           # px out towards the threat when idle
HELO_DETECT = 300.0            # px
HELO_TORPS = 2
HELO_TORP_DAMAGE = 120.0
HELO_TORP_SPEED = 30.0         # px/s, homing
HELO_TORP_RUN = 500.0          # px
HELO_DROP_R = 150.0            # px from the sub: drop
HELO_DROP_COOLDOWN = 4.0       # s
HELO_REARM_S = 30.0            # s on deck
HELO_LAND_R = 30.0             # px

# ---- anti-submarine warfare 反潜 (柯基号 destroyer) ---------------------------
# Active sonar PING: for PING_REVEAL s the pinging ship sees every submerged
# submarine within PING_RANGE; but every submarine within PING_HEARD hears it
# and knows the pinger's position for PING_REVEAL s (counter-detection).
PING_RANGE = 800.0             # px
PING_HEARD = 1200.0            # px
PING_REVEAL = 3.0              # s
PING_COOLDOWN = 10.0           # s
# Depth charges roll off the stern and go off DC_FUSE s later at the drop
# point: DC_DAMAGE to every SUBMERGED submarine within DC_RADIUS.
DC_FUSE = 2.0                  # s
DC_RADIUS = 60.0               # px
DC_DAMAGE = 150.0
DC_COOLDOWN = 4.0              # s
# ASW rockets: a pattern thrown along the turret bearing to ROCKET_RANGE x the
# range-level factor (0.5..1.0 -> 150..300 px), lands after distance /
# ROCKET_SPEED s: ROCKET_DAMAGE to submerged submarines within ROCKET_RADIUS.
ROCKET_RANGE = 600.0           # px (柯基号 buff 2026-12-07: was 300)
ROCKET_SPEED = 200.0           # px/s
ROCKET_RADIUS = 50.0           # px
ROCKET_DAMAGE = 120.0
ROCKET_COOLDOWN = 10.0         # s (柯基号 buff: was 15; 狗子号 auto keeps AUTO_ROCKET_COOLDOWN)
AUTO_ROCKET_COOLDOWN = 15.0    # s
ROCKET_COUNT = 4               # 柯基号 rockets per pattern (was 1)
ROCKET_SPREAD = 40.0           # px: outer rockets around the aim point
# 狗子号 v2 automatic ASW rockets (wpd 2026-12-07): reach = towed sonar, 4 per salvo
AUTO_ROCKET_RANGE = 500.0      # px
AUTO_ROCKET_COUNT = 4          # rockets per salvo: one on the predicted spot + 3 around it
AUTO_ROCKET_SPREAD = 40.0      # px from the centre for the outer 3
# anti-torpedo defence (wpd: 诱饵 + 反鱼雷, both). Torpedoes run straight but
# their seekers can be decoyed; a ship hears an incoming torpedo within
# max(TORPEDO_DETECT, its sonar range).
DECOY_COOLDOWN = 10.0          # s between decoys
DECOY_TRIGGER = 250.0          # px: a torpedo on a collision course this close -> decoy
DECOY_OFFSET = 50.0            # px from the ship towards the torpedo
DECOY_MIN = 40.0               # px: a torpedo closer than this is too late to decoy
DECOY_RADIUS = 45.0            # px: torpedoes passing this close may take the decoy
DECOY_P = 0.6                  # once per torpedo per decoy
DECOY_LIFE = 20.0              # s
ATT_COOLDOWN = 3.0             # s between launches
ATT_RANGE = 150.0              # px: a torpedo on a collision course this close -> launch
ATT_SPEED = 60.0               # px/s, homing
ATT_P = 0.5                    # kill chance when it reaches the torpedo
ATT_MAX_FLIGHT = 5.0           # s
# skiff crews' light weapons (海盗快艇, automatic at the nearest enemy in sight)
AK_RANGE = 80.0                # px: AK-47 bursts (mostly flavour)
AK_DAMAGE = 1.0                # per burst (7.62 mm: armour halves it)
AK_RELOAD = 0.5                # s
AK_SPEED = 600.0               # px/s
RPG_RANGE = 120.0              # px
RPG_DAMAGE = 25.0
RPG_RELOAD = 8.0               # s
RPG_SPEED = 120.0              # px/s: slow (CIWS can shoot it down like a shell)
RPG_STOCK = 3                  # rockets per skiff
RPG_CALIBRE = 85.0             # mm: < armor_min_mm, so armour halves it
# 狗子号 v2 heavy machine guns (automatic, vs skiffs / boarders)
MG_RANGE = 200.0               # px
MG_DAMAGE = 4.0                # per burst per mount (25 mm: armour halves it)
MG_RELOAD = 0.15               # s (wpd 2026-12-07: was 0.3)
MG_SPEED = 700.0               # px/s
MG_PRIORITY_RANGE = 150.0      # px: skiffs / boarding ships this close come first
MG_CALIBRE = 25.0
# IFF for automatic weapons (refit 2026-12-13, classes with auto_iff /
# torpedo_iff): hold fire if a friendly hull is within IFF_CORRIDOR px of the
# line of fire or within splash_radius + IFF_MARGIN of the aim point; a
# torpedo launch is held if a friend is in the run cone (+-TORPEDO_IFF_DEG,
# widened by TORPEDO_IFF_PAD px + its hull) out to the max run
IFF_CORRIDOR = 10.0
IFF_MARGIN = 15.0
TORPEDO_IFF_DEG = 6.0
TORPEDO_IFF_PAD = 10.0
# smoke screen (狗子号 v2, missile head 7): blocks radar / eye sight lines
SMOKE_RADIUS = 80.0            # px
SMOKE_TIME = 30.0              # s
SMOKE_GAP = 5.0                # s: at least this between two screens of one ship

# ---- sonar 声呐 --------------------------------------------------------------
# An enemy torpedo is detected within max(TORPEDO_DETECT, own sonar_range);
# the observation normalizes torpedo offsets by this fixed value.
TORPEDO_OBS_NORM = 300.0       # px


@dataclass(frozen=True)
class MatchConfig:
    """Everything that defines a match. Defaults = the small 1v1 map."""

    map_size: float = MAP_SIZE
    dt: float = DT
    timeout_s: float = TIMEOUT_S

    ship_radius: float = SHIP_RADIUS
    hull_half_len: float = HULL_HALF_LEN
    hull_beam: float = HULL_BEAM
    turret_offset: float = TURRET_OFFSET
    ship_turn_rate: float = SHIP_TURN_RATE
    drag: float = DRAG
    base_thrust: float = BASE_THRUST
    thrust_per_speed_pt: float = THRUST_PER_SPEED_PT

    range_level_factors: Tuple[float, ...] = RANGE_LEVEL_FACTORS
    base_max_range: float = BASE_MAX_RANGE
    max_range_per_pt: float = MAX_RANGE_PER_PT
    shell_speed: float = SHELL_SPEED
    base_spread: float = BASE_SPREAD
    spread_per_px: float = SPREAD_PER_PX
    range_spread_frac: float = RANGE_SPREAD_FRAC
    turn_spread_penalty: float = TURN_SPREAD_PENALTY
    splash_radius: float = SPLASH_RADIUS
    shell_damage: float = SHELL_DAMAGE
    fire_chance: float = FIRE_CHANCE
    fire_duration: float = FIRE_DURATION
    fire_dps: float = FIRE_DPS
    detonation_chance: float = DETONATION_CHANCE
    dc_min_hp: float = DC_MIN_HP
    dc_fire_factor: float = DC_FIRE_FACTOR
    dc_detonation_factor: float = DC_DETONATION_FACTOR
    dc_repair_delay: float = DC_REPAIR_DELAY
    dc_repair_rate: float = DC_REPAIR_RATE
    dc_repair_cap: float = DC_REPAIR_CAP

    base_turret_rate: float = BASE_TURRET_RATE
    turret_rate_per_point: float = TURRET_RATE_PER_POINT
    reload_s_max: float = RELOAD_S_MAX
    reload_s_per_point: float = RELOAD_S_PER_POINT
    base_hp: float = BASE_HP
    hp_per_armor_pt: float = HP_PER_ARMOR_PT
    armor_min_mm: float = ARMOR_MIN_MM
    armor_factor: float = ARMOR_FACTOR

    radar_range: float = RADAR_RANGE
    visual_range: float = VISUAL_RANGE
    part_damage: bool = True
    flood_dps: float = FLOOD_DPS
    reward_win: float = REWARD_WIN
    reward_lose: float = REWARD_LOSE
    hit_reward_per_damage: float = HIT_REWARD_PER_DAMAGE
    near_miss_reward: float = NEAR_MISS_REWARD
    near_miss_radius: float = NEAR_MISS_RADIUS
    aim_reward: float = AIM_REWARD
    blind_fire_penalty: float = 0.0   # shaping: - this per salvo (or torpedo) fired with
                                      # no enemy in sight
    draw_penalty: float = 0.0         # shaping: both sides lose this on a timeout draw
    approach_reward: float = APPROACH_REWARD
    engage_dist: float = ENGAGE_DIST
    shaping: bool = True  # False = pure win/lose terminal reward only
    # damage shaping scale: "raw" = hit_reward_per_damage x HP (old default);
    # "hp" = shaping_hp_scale x (dealt / enemy max HP - taken / own max HP), so a
    # full kill is worth ~shaping_hp_scale whatever the hulls (10000 HP target
    # ship, 600 HP sub) and big hulls no longer drown the win reward.
    shaping_norm: str = "raw"
    shaping_hp_scale: float = 10.0
    # search shaping (opt-in, wpd: 没敌人时要会找): while no enemy is in sight,
    # + search_reward for every map cell (SEARCH_GRID x SEARCH_GRID) entered
    # for the first time this match, and - idle_penalty per tick spent nearly
    # stopped (< 2 px/s)
    search_reward: float = 0.0
    idle_penalty: float = 0.0
    timeout_hp_win: bool = False  # False: only a sink wins, timeout = draw.
                                  # True: on timeout the higher HP ratio wins.
    action_repeat: int = 1  # env.step() repeats an action this many ticks (decision rate)

    torpedo_speed: float = TORPEDO_SPEED
    torpedo_max_run: float = TORPEDO_MAX_RUN
    torpedo_damage: float = TORPEDO_DAMAGE
    torpedo_hit_pad: float = TORPEDO_HIT_PAD
    torpedo_effect: float = TORPEDO_EFFECT
    torpedo_det_cap: float = TORPEDO_DET_CAP
    torpedo_detect: float = TORPEDO_DETECT
    torpedo_reload_s: float = TORPEDO_RELOAD_S
    torpedo_arc_deg: float = TORPEDO_ARC_DEG

    torpedo_cost: float = 0.0         # shaping: - this per torpedo launched (train: 0.3)

    missile_speed: float = MISSILE_SPEED
    missile_min_range: float = MISSILE_MIN_RANGE
    missile_turn_rate: float = MISSILE_TURN_RATE
    missile_damage: float = MISSILE_DAMAGE
    missile_hit_pad: float = MISSILE_HIT_PAD
    missile_effect: float = MISSILE_EFFECT
    missile_det_cap: float = MISSILE_DET_CAP
    missile_max_flight: float = MISSILE_MAX_FLIGHT
    vls_per_missile: float = VLS_PER_MISSILE
    salvo_options: Tuple[int, ...] = SALVO_OPTIONS
    salvo_ripple: float = SALVO_RIPPLE
    interceptor_stock: int = INTERCEPTOR_STOCK
    salvo_spread: float = SALVO_SPREAD
    intercept_range: float = INTERCEPT_RANGE
    intercept_cooldown: float = INTERCEPT_COOLDOWN
    interceptor_speed: float = INTERCEPTOR_SPEED
    interceptor_turn_rate: float = INTERCEPTOR_TURN_RATE
    interceptor_max_flight: float = INTERCEPTOR_MAX_FLIGHT
    intercept_radius: float = INTERCEPT_RADIUS
    intercept_p: float = INTERCEPT_P
    missile_cost: float = 0.0         # shaping: - this per missile launched (train: 0.5)

    dive_time: float = DIVE_TIME
    nuke_prep: float = NUKE_PREP
    nuke_radius: float = NUKE_RADIUS
    nuke_kill_radius: float = NUKE_KILL_RADIUS
    nuke_mode: str = NUKE_MODE
    # submarines start the match already submerged (default since v1.1: a
    # surfaced start let a battleship's opening big missiles (2 x 300) sink
    # the 600 HP sub before its 5 s dive finished); False = v1 surfaced start
    sub_start_submerged: bool = True
    # multi-target salvos (wpd: 导弹锁定多个目标): with >= 2 locked enemies each
    # rippled missile re-picks its target and the salvo stops once all are covered
    salvo_retarget: bool = True
    # fleet mode: shells, torpedoes and ASW charges also hit allies (True,
    # realistic); False = they pass friendly hulls. (Nukes always hit all.)
    friendly_fire: bool = True
    nuke_damage: float = NUKE_DAMAGE
    nuke_sub_factor: float = NUKE_SUB_FACTOR
    quiet_sonar_mult: float = QUIET_SONAR_MULT
    emp_radius: float = EMP_RADIUS
    emp_time: float = EMP_TIME
    emp_sub_time: float = EMP_SUB_TIME
    emp_intercept_p: Optional[float] = EMP_INTERCEPT_P
    emp_missile_speed: float = EMP_MISSILE_SPEED
    emp_missile_turn_rate: float = EMP_MISSILE_TURN_RATE
    emp_speed_mult: float = EMP_SPEED_MULT
    torpedo_seek_range: float = TORPEDO_SEEK_RANGE
    torpedo_seek_cone_deg: float = TORPEDO_SEEK_CONE_DEG
    torpedo_seek_turn: float = TORPEDO_SEEK_TURN
    plane_speed: float = PLANE_SPEED
    plane_turn_rate: float = PLANE_TURN_RATE
    plane_range: float = PLANE_RANGE
    plane_launch_s: float = field(default_factory=_plane_launch_s)
    plane_rearm_s: float = PLANE_REARM_S
    plane_missiles: int = PLANE_MISSILES
    plane_missile_damage: float = PLANE_MISSILE_DAMAGE
    plane_standoff: float = PLANE_STANDOFF
    plane_sight: float = PLANE_SIGHT
    plane_land_r: float = PLANE_LAND_R
    plane_bingo_pad: float = PLANE_BINGO_PAD
    plane_ciws_p: float = PLANE_CIWS_P
    plane_mg_p: float = PLANE_MG_P
    plane_flak_p: float = PLANE_FLAK_P
    plane_sam_range: float = PLANE_SAM_RANGE
    plane_asw_range: float = PLANE_ASW_RANGE
    plane_asw_detect: float = PLANE_ASW_DETECT
    plane_asw_screen: float = PLANE_ASW_SCREEN
    plane_asw_charges: int = PLANE_ASW_CHARGES
    plane_asw_damage: float = PLANE_ASW_DAMAGE
    plane_asw_radius: float = PLANE_ASW_RADIUS
    plane_asw_fuse: float = PLANE_ASW_FUSE
    plane_asw_drop_r: float = PLANE_ASW_DROP_R
    plane_asw_cooldown: float = PLANE_ASW_COOLDOWN
    plane_asw_spot_s: float = PLANE_ASW_SPOT_S
    plane_cap_r: float = PLANE_CAP_R
    plane_fighter_detect: float = PLANE_FIGHTER_DETECT
    plane_fighter_leash: float = PLANE_FIGHTER_LEASH
    plane_aams: int = PLANE_AAMS
    plane_aam_range: float = PLANE_AAM_RANGE
    plane_aam_p: float = PLANE_AAM_P
    plane_aam_cooldown: float = PLANE_AAM_COOLDOWN
    aew_orbit_r: float = AEW_ORBIT_R
    aew_speed: float = AEW_SPEED
    aew_relaunch_s: float = AEW_RELAUNCH_S
    sam_speed: float = SAM_SPEED
    sam_turn_rate: float = SAM_TURN_RATE
    sam_p_air: float = SAM_P_AIR
    sam_p_missile: float = SAM_P_MISSILE
    sam_cooldown: float = SAM_COOLDOWN
    sam_radius: float = SAM_RADIUS
    sam_self_r: float = SAM_SELF_R
    plane_torp_range: float = PLANE_TORP_RANGE
    plane_torp_drop: float = PLANE_TORP_DROP
    plane_torp_damage: float = PLANE_TORP_DAMAGE
    plane_torp_speed: float = PLANE_TORP_SPEED
    plane_torp_run: float = PLANE_TORP_RUN
    plane_torp_flood_s: float = PLANE_TORP_FLOOD_S
    plane_torp_flood_dps: float = PLANE_TORP_FLOOD_DPS
    plane_attack_range: float = PLANE_ATTACK_RANGE
    plane_gun_range: float = PLANE_GUN_RANGE
    plane_gun_damage: float = PLANE_GUN_DAMAGE
    plane_gun_burst: float = PLANE_GUN_BURST
    plane_gun_bursts: int = PLANE_GUN_BURSTS
    plane_gun_arc: float = PLANE_GUN_ARC
    plane_bombs: int = PLANE_BOMBS
    plane_bomb_damage: float = PLANE_BOMB_DAMAGE
    plane_bomb_radius: float = PLANE_BOMB_RADIUS
    plane_bomb_fuse: float = PLANE_BOMB_FUSE
    plane_bomb_spread: float = PLANE_BOMB_SPREAD
    plane_bomb_drop_r: float = PLANE_BOMB_DROP_R
    plane_bomb_effect: float = PLANE_BOMB_EFFECT
    plane_part_mg_p: float = PLANE_PART_MG_P
    plane_part_ciws_p: float = PLANE_PART_CIWS_P
    plane_part_radar_p: float = PLANE_PART_RADAR_P
    aa_part_down_s: float = AA_PART_DOWN_S
    plane_extend: float = PLANE_EXTEND
    helo_speed: float = HELO_SPEED
    helo_turn_rate: float = HELO_TURN_RATE
    helo_leash: float = HELO_LEASH
    helo_station: float = HELO_STATION
    helo_detect: float = HELO_DETECT
    helo_torps: int = HELO_TORPS
    helo_torp_damage: float = HELO_TORP_DAMAGE
    helo_torp_speed: float = HELO_TORP_SPEED
    helo_torp_run: float = HELO_TORP_RUN
    helo_drop_r: float = HELO_DROP_R
    helo_drop_cooldown: float = HELO_DROP_COOLDOWN
    helo_rearm_s: float = HELO_REARM_S
    helo_land_r: float = HELO_LAND_R
    ping_range: float = PING_RANGE
    ping_heard: float = PING_HEARD
    ping_reveal: float = PING_REVEAL
    ping_cooldown: float = PING_COOLDOWN
    dc_fuse: float = DC_FUSE
    dc_radius: float = DC_RADIUS
    dc_damage: float = DC_DAMAGE
    dc_cooldown: float = DC_COOLDOWN
    rocket_range: float = ROCKET_RANGE
    rocket_speed: float = ROCKET_SPEED
    rocket_radius: float = ROCKET_RADIUS
    rocket_damage: float = ROCKET_DAMAGE
    rocket_cooldown: float = ROCKET_COOLDOWN
    auto_rocket_cooldown: float = AUTO_ROCKET_COOLDOWN
    rocket_count: int = ROCKET_COUNT
    sub_uw_salvo: int = SUB_UW_SALVO
    rocket_spread: float = ROCKET_SPREAD
    auto_rocket_range: float = AUTO_ROCKET_RANGE
    auto_rocket_count: int = AUTO_ROCKET_COUNT
    auto_rocket_spread: float = AUTO_ROCKET_SPREAD
    decoy_cooldown: float = DECOY_COOLDOWN
    decoy_trigger: float = DECOY_TRIGGER
    decoy_offset: float = DECOY_OFFSET
    decoy_min: float = DECOY_MIN
    decoy_radius: float = DECOY_RADIUS
    decoy_p: float = DECOY_P
    decoy_life: float = DECOY_LIFE
    att_cooldown: float = ATT_COOLDOWN
    att_range: float = ATT_RANGE
    att_speed: float = ATT_SPEED
    att_p: float = ATT_P
    att_max_flight: float = ATT_MAX_FLIGHT
    ak_range: float = AK_RANGE
    ak_damage: float = AK_DAMAGE
    ak_reload: float = AK_RELOAD
    ak_speed: float = AK_SPEED
    rpg_range: float = RPG_RANGE
    rpg_damage: float = RPG_DAMAGE
    rpg_reload: float = RPG_RELOAD
    rpg_speed: float = RPG_SPEED
    rpg_stock: int = RPG_STOCK
    rpg_calibre: float = RPG_CALIBRE
    mg_range: float = MG_RANGE
    mg_damage: float = MG_DAMAGE
    mg_reload: float = MG_RELOAD
    mg_speed: float = MG_SPEED
    mg_priority_range: float = MG_PRIORITY_RANGE
    mg_calibre: float = MG_CALIBRE
    smoke_radius: float = SMOKE_RADIUS
    smoke_time: float = SMOKE_TIME
    smoke_gap: float = SMOKE_GAP

    ciws_range: float = CIWS_RANGE
    ciws_guard: float = CIWS_GUARD
    ciws_p: float = CIWS_P
    ciws_heavy_mm: float = CIWS_HEAVY_MM
    ciws_cooldown: float = CIWS_COOLDOWN
    ciws_surface_range: float = CIWS_SURFACE_RANGE
    ciws_surface_damage: float = CIWS_SURFACE_DAMAGE
    ciws_surface_speed: float = CIWS_SURFACE_SPEED
    ciws_surface_spread: float = CIWS_SURFACE_SPREAD
    ciws_surface_cooldown: float = CIWS_SURFACE_COOLDOWN

    # ---- pirates (骷髅狗号) + gold freighter escort ---------------------
    # wind: direction the wind blows TOWARD (rad, world frame); None = drawn
    # per match (reset option ``wind`` / ``wind_cone`` can pin / bound it).
    # Sailing ships' top speed follows a polar curve of the angle between
    # their bow and the downwind direction (see ``sail_factor``).
    wind_dir: Optional[float] = None
    sail_full_deg: float = SAIL_FULL_DEG
    sail_close_deg: float = SAIL_CLOSE_DEG
    sail_nogo_deg: float = SAIL_NOGO_DEG
    sail_close_frac: float = SAIL_CLOSE_FRAC
    sail_nogo_frac: float = SAIL_NOGO_FRAC
    # boarding: a boarding-capable ship within ``board_gap`` px (hull gap,
    # centre distance minus two ship radii) of an enemy below
    # ``board_hp_frac`` of its max HP for ``board_time`` s captures it
    board_gap: float = BOARD_GAP
    board_time: float = BOARD_TIME
    board_hp_frac: float = BOARD_HP_FRAC

    islands: Tuple[Tuple[float, float, float], ...] = ()  # (x, y, radius)
    spawn_margin: float = 100.0

    def spawns(self) -> Dict[str, Tuple[Tuple[float, float], float]]:
        """{agent: ((x, y), heading)} — west/east midline, facing each other."""
        m = self.map_size
        return {
            "ship_0": ((self.spawn_margin, m / 2.0), 0.0),
            "ship_1": ((m - self.spawn_margin, m / 2.0), math.pi),
        }
