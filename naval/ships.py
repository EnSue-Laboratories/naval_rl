"""Ship classes (舰种): one frozen description per hull type.

A ``ShipClass`` fixes everything about a hull that the 100-point loadout
does not: hull size, speed, HP, gun, radar, and support gear (a healing
cargo hold). ``ShipClass.stats(cfg, loadout)`` turns it into the flat stats
dict that ``world.Ship`` is built from.

The default ``patrol`` boat is special: every field left as ``None`` is
taken from the ``MatchConfig`` / ``Loadout`` exactly as before the class
system existed, so matches without a class are bit-for-bit unchanged.

Adding a class later (battleship, submarine, ...) = one more ``ShipClass``
entry in ``SHIP_CLASSES``. Torpedo tubes (``torpedo_tubes``) and the
satellite link (``satellite``), the missile VLS (``vls_cells``), the CIWS
(``ciws``) and the sonar (``sonar_range``) exist since the cruiser (小狗子号);
submarines will need new fields (and new world code), not a new structure.

Units: lengths in px (1 px ~ 1.3 m), speeds in knots where the field name
says ``_kn`` (1 kn ~ 0.3957 px/s), otherwise px/s; times in seconds.
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

from .config import MatchConfig
from .loadout import Loadout

#: px/s per knot: 0.5144 m/s per kn / 1.3 m per px
PX_PER_KN = 0.514444 / 1.3


def knots_to_px(kn: float) -> float:
    """Knots -> world px/s."""
    return kn * PX_PER_KN


@dataclass(frozen=True)
class GunSpec:
    """One salvo-firing gun system (all its barrels share one bearing).

    ``mounts`` are positions along the bow (+ = forward, px); every mount
    fires ``barrels`` shells per salvo, all at the same aim point, each
    with its own spread. ``None`` fields come from the ``MatchConfig`` /
    loadout (the default patrol boat's twin 76 mm, fore + aft).
    """

    name: str = "76mm"
    mounts: Optional[Tuple[float, ...]] = None     # None: (+turret_offset, -turret_offset)
    barrels: int = 1                               # shells per mount per salvo
    barrel_gap: float = 0.0                        # px between the barrels of one mount
    shell_damage: Optional[float] = None
    reload_s: Optional[float] = None               # None: from the loadout
    shell_speed: Optional[float] = None            # px/s
    max_range: Optional[float] = None              # px; range levels = 5 factors of it
    base_spread: Optional[float] = None
    spread_per_px: Optional[float] = None
    range_spread_frac: Optional[float] = None
    turn_spread_penalty: Optional[float] = None
    turret_rate: Optional[float] = None            # rad/s; None: from the loadout
    calibre_mm: float = 76.0       # shell calibre (CIWS: >= 400 mm is harder to kill)
    effect_scale: float = 1.0      # x the per-hit fire / part / detonation chances
    rapid_fire: bool = False       # keep leftover reload time between salvos, so a
                                   # reload shorter than a few ticks averages right
    rangefinder: bool = False      # 测距仪 + 激光: the aimed distance snaps to the true
                                   # distance of the locked enemy (the policy still
                                   # picks the bearing; its range level is the fallback)
    fire_control_arc: float = 0.0  # rad: with the rangefinder, a locked enemy within
                                   # this of the turret bearing is auto-aimed (each
                                   # mount aims at its current position, no lead)


@dataclass(frozen=True)
class SecondarySpec:
    """副炮: an automatic secondary battery. Each mount sits at (along the
    bow, across: + = left) px; a salvo fires only the mounts on the side
    facing the target (across == 0: both sides). Fire control is automatic:
    it fires whenever reloaded at the nearest enemy in sight within
    ``max_range``, aiming at the predicted position (one-step lead)."""

    name: str = "127mm"
    mounts: Tuple[Tuple[float, float], ...] = ()
    barrels: int = 2
    barrel_gap: float = 2.0
    shell_damage: float = 20.0
    reload_s: float = 3.0
    shell_speed: float = 600.0
    max_range: float = 350.0
    base_spread: float = 0.012
    spread_per_px: float = 0.00005
    range_spread_frac: float = 0.04
    calibre_mm: float = 127.0
    effect_scale: float = 0.5


@dataclass(frozen=True)
class BroadsideSpec:
    """舷炮: a sailing ship's broadside — ``cannons`` guns per side along the
    hull, fixed on the beam (+-90 deg off the bow) with a small training arc.
    A side fires all its guns at once (the "fire" input; the turret bearing
    is the aim bearing, it must lie within ``arc_deg`` of that beam) and
    then reloads on its own for ``reload_s``."""

    cannons: int = 10
    shell_damage: float = 15.0
    reload_s: float = 20.0
    shell_speed: float = 300.0     # px/s: round shot, slow
    max_range: float = 250.0
    arc_deg: float = 25.0
    base_spread: float = 0.06      # rad: smoothbores, no sights
    spread_per_px: float = 0.0001
    range_spread_frac: float = 0.10
    calibre_mm: float = 120.0      # ~24-pounder round shot
    effect_scale: float = 0.3


@dataclass(frozen=True)
class ShipClass:
    """A hull type. ``None`` = take the value from MatchConfig / Loadout."""

    name: str                       # registry key, e.g. "supply"
    display_name: str               # shown in the viewer, e.g. "狗粮袋子号"
    en_name: str                    # ASCII fallback for fonts without CJK
    uses_loadout: bool = False      # stats come from the 100-point loadout (patrol)
    max_hp: Optional[float] = None
    top_speed_kn: Optional[float] = None   # full-cargo / normal top speed
    turn_rate: Optional[float] = None      # rad/s of bow turning
    hull_half_len: Optional[float] = None  # hit capsule: centre line +- this ...
    hull_beam: Optional[float] = None      # ... and this half-beam
    draw_half_len: Optional[float] = None  # drawn hull size in the viewer
    draw_beam: Optional[float] = None
    gun: GunSpec = GunSpec()
    radar_range: Optional[float] = None    # 0 = no radar (sees only cfg.visual_range)
    detonation_mult: float = 1.0           # x magazine-detonation chance when hit
    # support: heal same-team ships (never itself) from a finite cargo pool;
    # top speed goes linearly from top_speed_kn (full) to empty_speed_kn
    heal_radius: float = 0.0
    heal_rate: float = 0.0                 # HP/s to each ally in range
    cargo: float = 0.0                     # total HP of healing on board
    empty_speed_kn: Optional[float] = None
    # torpedo tubes: fixed directions relative to the bow (degrees, + = left);
    # each holds one torpedo and reloads on its own (cfg.torpedo_reload_s)
    torpedo_tubes: Tuple[float, ...] = ()
    # satellite data link: sees every surface ship on the map (not torpedoes,
    # they run under water), even with the radar knocked out
    satellite: bool = False
    # vertical launch system: anti-ship missiles (one per cfg.vls_interval,
    # unlimited ammo in v1) and automatic missile interceptors; 0 = none
    vls_cells: int = 0
    # CIWS 近防炮: automatic close-in guns against incoming enemy shells
    # (number of independent mounts, each with cfg.ciws_cooldown); 0 = none
    ciws: int = 0
    # sonar: detects enemy torpedoes within max(cfg.torpedo_detect, sonar_range)
    # px; 0 = eyes only. (Submarines later: sonar will also be the only way
    # to see a submerged submarine.)
    sonar_range: float = 0.0
    # telescope / masthead lookouts: eyes reach this far instead of
    # cfg.visual_range (0 = plain eyes). Radar, if any, still wins when longer.
    telescope: float = 0.0
    # armour belt: shells below cfg.armor_min_mm calibre do cfg.armor_factor
    # of their damage (missiles and torpedoes: ``heavy_armor``)
    armor: bool = False
    secondary: Optional[SecondarySpec] = None   # 副炮 (automatic)
    missile_damage: Optional[float] = None      # None: cfg.missile_damage
    vls_per_missile: Optional[float] = None     # VLS s per missile; None: cfg value
                                                # (a salvo is also capped at vls_cells)
    # automatic interceptors against incoming missiles (VLS ships; a
    # submarine's cells hold only anti-ship missiles)
    interceptors: bool = True
    # point defence without a VLS: a launcher of ``intercept_stock``
    # interceptors (auto-fired like the VLS ships', cfg intercept rules)
    point_defense: bool = False
    intercept_stock: int = 0      # 0 = cfg.interceptor_stock (0 = unlimited)
    # 狗子号 v2 万金油 refit: the missile head becomes 1-5 = medium salvo
    # (cfg.salvo_options[0..4]), 6 = big-missile pair, 7 = smoke screen
    big_launchers: int = 0        # big anti-ship missile launchers (0 = none)
    big_missile_damage: float = 300.0
    big_cooldown: float = 30.0    # s per launcher after a big launch
    smoke: int = 0                # smoke screens per match
    auto_asw: bool = False        # automatic ASW rockets at a detected submerged sub
    decoys: int = 0               # anti-torpedo decoys per match (automatic)
    uw_missiles: int = 0          # submarine: missiles it may launch submerged per match
    atts: int = 0                 # anti-torpedo torpedoes per match (automatic)
    heavy_armor: float = 1.0      # x damage from missiles and torpedoes
    shell_armor: float = 1.0      # x damage from every shell (any calibre)
    torpedo_armor: Optional[float] = None   # x torpedo damage (None: heavy_armor)
    light_arms: bool = False      # skiff crew: automatic AK-47 + RPG (cfg.ak_* / rpg_*)
    # heavy machine guns ((along, across) px; automatic, cfg.mg_*): the
    # mounts on the beam facing the target fire one burst each
    mg_mounts: Tuple[Tuple[float, float], ...] = ()
    mg_damage: Optional[float] = None   # per burst per mount (None: cfg.mg_damage)
    # 狗子号 refit (wpd 2026-12-13): per-class scales of the cfg auto-gun rules
    # (x cfg value, so cfg overrides such as ciws_surface_range=0 still work)
    mg_reload_mult: float = 1.0         # x cfg.mg_reload
    mg_range_mult: float = 1.0          # x cfg.mg_range
    ciws_p_mult: float = 1.0            # x cfg.ciws_p (shells; capped at 1)
    ciws_surface_mult: float = 1.0      # x cfg.ciws_surface_range
    ciws_surface_dmg_mult: float = 1.0  # x cfg.ciws_surface_damage
    # CIWS vs enemy missiles / nukes within ciws_missile_range: kill chance per
    # missile (each missile engaged once per ship); 0 = shells only
    ciws_missile_p: float = 0.0
    ciws_missile_range: float = 300.0   # px (Phalanx: the same 300 px as on ships)
    auto_iff: bool = False        # auto guns / ASW rockets hold fire if a friend is in the way
    torpedo_iff: bool = False     # torpedo launches held if a friend is in the run cone
    # submarine: dives / surfaces (action "fire" = 1 means "be submerged");
    # submerged top speed, and how many nuclear missiles it carries
    submarine: bool = False
    submerged_speed_kn: Optional[float] = None
    nukes: int = 0
    # 猫猫号 refit (wpd 2026-12-13): quiet running (submerged at or below
    # quiet_kn, enemy sonar hears it only within cfg.quiet_sonar_mult of its
    # range; 0 = never quiet), nuke preparation time (None: cfg.nuke_prep),
    # EMP missiles per match, torpedo speed multiplier and homing torpedoes
    quiet_kn: float = 0.0
    nuke_prep: Optional[float] = None
    emp_missiles: int = 0
    torpedo_speed_mult: float = 1.0
    torpedo_homing: bool = False
    # anti-submarine kit (柯基号): active sonar ping, depth charges, ASW
    # rockets — driven by the "missile" input (1 ping, 2 depth charge, 3 rocket)
    asw: bool = False
    # pirates (骷髅狗号): sails (top speed follows the wind, cfg.sail_*),
    # broadsides instead of a turret gun, and boarding (cfg.board_*)
    sail: bool = False
    broadside: Optional[BroadsideSpec] = None
    boarding: bool = False
    # aircraft carrier (鹈鹕号, wpd 2026-12-13): strike planes in the air wing
    # (scripted 小鹈鹕, cfg.plane_*) and an AEW plane (预警机, cfg.aew_*)
    air_wing: int = 0
    catapults: int = 1            # strike planes launched together every cfg.plane_launch_s
    aew: bool = False
    # modernization round 2 (refit2, wpd 2026-12-13; ``set_refit2``): ship-to-air
    # missiles (stock, range, launchers; ``sam_area`` = area air defence that
    # also covers allies; ``sam_name`` = the weapon name in events), an ASW
    # helicopter (柯基号) and the carrier's torpedo-bomber / attack loadouts
    sam_stock: int = 0
    sam_range: float = 0.0
    sam_launchers: int = 0
    sam_area: bool = False
    sam_name: str = "ship_sam"
    helo: int = 0
    strike2: bool = False

    def stats(self, cfg: MatchConfig, loadout: Optional[Loadout] = None) -> Dict:
        """Flat stats dict for ``world.Ship`` (``loadout`` needed iff
        ``uses_loadout``). Keys of ``Loadout.stats`` plus the class extras."""
        if self.uses_loadout:
            if loadout is None:
                raise ValueError(f"ship class {self.name!r} needs a loadout")
            st = dict(loadout.stats(cfg))
        else:
            st = {}
        g = self.gun

        def pick(v, default):
            return default if v is None else v

        if self.max_hp is not None:
            st["max_hp"] = float(self.max_hp)
        drag = cfg.drag
        if self.top_speed_kn is not None:
            st["thrust"] = knots_to_px(self.top_speed_kn) * drag   # top speed = thrust / drag
        if g.turret_rate is not None:
            st["turret_rate"] = g.turret_rate
        if g.max_range is not None:
            st["max_range"] = g.max_range
            st["shell_ranges"] = tuple(g.max_range * f for f in cfg.range_level_factors)
        if g.reload_s is not None:
            st["reload_s"] = g.reload_s
        missing = [k for k in ("max_hp", "thrust", "turret_rate", "max_range", "reload_s")
                   if k not in st]
        if missing:
            raise ValueError(f"ship class {self.name!r} leaves {missing} unset")
        st.update({
            "ship_class": self.name,
            "turn_rate": pick(self.turn_rate, cfg.ship_turn_rate),
            "hull_half_len": pick(self.hull_half_len, cfg.hull_half_len),
            "hull_beam": pick(self.hull_beam, cfg.hull_beam),
            "draw_half_len": pick(self.draw_half_len, pick(self.hull_half_len, cfg.hull_half_len)),
            "draw_beam": pick(self.draw_beam, pick(self.hull_beam, cfg.hull_beam)),
            "gun": g.name,
            "gun_mounts": tuple(pick(g.mounts, (cfg.turret_offset, -cfg.turret_offset))),
            "barrels": g.barrels,
            "barrel_gap": g.barrel_gap,
            "shell_damage": pick(g.shell_damage, cfg.shell_damage),
            "shell_speed": pick(g.shell_speed, cfg.shell_speed),
            "base_spread": pick(g.base_spread, cfg.base_spread),
            "spread_per_px": pick(g.spread_per_px, cfg.spread_per_px),
            "range_spread_frac": pick(g.range_spread_frac, cfg.range_spread_frac),
            "turn_spread_penalty": pick(g.turn_spread_penalty, cfg.turn_spread_penalty),
            "effect_scale": g.effect_scale,
            "rapid_fire": g.rapid_fire,
            "radar_range": pick(self.radar_range, cfg.radar_range),
            "detonation_mult": self.detonation_mult,
            "heal_radius": self.heal_radius,
            "heal_rate": self.heal_rate,
            "cargo": self.cargo,
            # thrust at empty cargo (= thrust when there is no cargo hold)
            "thrust_empty": (knots_to_px(self.empty_speed_kn) * drag
                             if self.empty_speed_kn is not None else st["thrust"]),
            "torpedo_tubes": tuple(float(a) for a in self.torpedo_tubes),
            "satellite": bool(self.satellite),
            "vls_cells": int(self.vls_cells),
            "calibre_mm": float(g.calibre_mm),
            "ciws": int(self.ciws),
            "sonar_range": float(self.sonar_range),
            "telescope": float(self.telescope),
            "rangefinder": bool(g.rangefinder),
            "fire_control_arc": float(g.fire_control_arc),
            "armor": bool(self.armor),
            "secondary": (None if self.secondary is None else {
                "name": self.secondary.name,
                "mounts": tuple(tuple(m) for m in self.secondary.mounts),
                "barrels": self.secondary.barrels,
                "barrel_gap": self.secondary.barrel_gap,
                "shell_damage": self.secondary.shell_damage,
                "reload_s": self.secondary.reload_s,
                "shell_speed": self.secondary.shell_speed,
                "max_range": self.secondary.max_range,
                "base_spread": self.secondary.base_spread,
                "spread_per_px": self.secondary.spread_per_px,
                "range_spread_frac": self.secondary.range_spread_frac,
                "calibre_mm": self.secondary.calibre_mm,
                "effect_scale": self.secondary.effect_scale,
            }),
            "missile_damage": pick(self.missile_damage, cfg.missile_damage),
            "vls_per_missile": pick(self.vls_per_missile, cfg.vls_per_missile),
            "interceptors": bool(self.interceptors),
            "point_defense": bool(self.point_defense),
            "intercept_stock": int(self.intercept_stock),
            "big_launchers": int(self.big_launchers),
            "big_missile_damage": float(self.big_missile_damage),
            "big_cooldown": float(self.big_cooldown),
            "smoke": int(self.smoke),
            "auto_asw": bool(self.auto_asw),
            "decoys": int(self.decoys),
            "uw_missiles": int(self.uw_missiles),
            "atts": int(self.atts),
            "heavy_armor": float(self.heavy_armor),
            "shell_armor": float(self.shell_armor),
            "torpedo_armor": (float(self.torpedo_armor) if self.torpedo_armor is not None
                              else float(self.heavy_armor)),
            "light_arms": bool(self.light_arms),
            "mg_mounts": tuple(tuple(m) for m in self.mg_mounts),
            "mg_damage": (float(self.mg_damage) if self.mg_damage is not None else None),
            "mg_reload_mult": float(self.mg_reload_mult),
            "mg_range_mult": float(self.mg_range_mult),
            "ciws_p_mult": float(self.ciws_p_mult),
            "ciws_surface_mult": float(self.ciws_surface_mult),
            "ciws_surface_dmg_mult": float(self.ciws_surface_dmg_mult),
            "ciws_missile_p": float(self.ciws_missile_p),
            "ciws_missile_range": float(self.ciws_missile_range),
            "auto_iff": bool(self.auto_iff),
            "torpedo_iff": bool(self.torpedo_iff),
            "submarine": bool(self.submarine),
            "thrust_submerged": (knots_to_px(self.submerged_speed_kn) * drag
                                 if self.submerged_speed_kn is not None else st["thrust"]),
            "nukes": int(self.nukes),
            "quiet_speed": knots_to_px(self.quiet_kn),
            "nuke_prep": (float(self.nuke_prep) if self.nuke_prep is not None
                          else float(cfg.nuke_prep)),
            "emp_missiles": int(self.emp_missiles),
            "torpedo_speed_mult": float(self.torpedo_speed_mult),
            "torpedo_homing": bool(self.torpedo_homing),
            "asw": bool(self.asw),
            "sail": bool(self.sail),
            "boarding": bool(self.boarding),
            "air_wing": int(self.air_wing),
            "catapults": int(self.catapults),
            "aew": bool(self.aew),
            "sam_stock": int(self.sam_stock),
            "sam_range": float(self.sam_range),
            "sam_launchers": int(self.sam_launchers),
            "sam_area": bool(self.sam_area),
            "sam_name": str(self.sam_name),
            "helo": int(self.helo),
            "strike2": bool(self.strike2),
            "broadside": (None if self.broadside is None else {
                "cannons": self.broadside.cannons,
                "shell_damage": self.broadside.shell_damage,
                "reload_s": self.broadside.reload_s,
                "shell_speed": self.broadside.shell_speed,
                "max_range": self.broadside.max_range,
                "arc_deg": self.broadside.arc_deg,
                "base_spread": self.broadside.base_spread,
                "spread_per_px": self.broadside.spread_per_px,
                "range_spread_frac": self.broadside.range_spread_frac,
                "calibre_mm": self.broadside.calibre_mm,
                "effect_scale": self.broadside.effect_scale,
            }),
        })
        return st

    @property
    def has_radar(self) -> bool:
        return self.radar_range is None or self.radar_range > 0.0


PATROL = ShipClass(
    name="patrol", display_name="Patrol", en_name="Patrol", uses_loadout=True,
)

SUPPLY = ShipClass(
    name="supply",
    display_name="狗粮袋子号",
    en_name="Kibble Bag",
    max_hp=300.0,                 # > dc_min_hp (200): has damage control
    top_speed_kn=25.0,            # full cargo; 40 kn when the hold is empty
    empty_speed_kn=40.0,
    turn_rate=1.2,                # a beamy cargo hull turns a bit slower
    hull_half_len=27.0,
    hull_beam=11.0,
    draw_half_len=27.0,
    draw_beam=11.0,
    # refit (wpd 2026-12-13): the 30 mm is gone (no mounts; the spec stays for
    # its range / aiming numbers), 2 Phalanx mounts instead, with IFF
    gun=GunSpec(
        name="30mm",
        mounts=(),                # was (16.0,): one twin mount on the foredeck
        barrels=2,
        barrel_gap=3.0,
        shell_damage=8.0,
        reload_s=0.25,
        shell_speed=770.0,        # ~1000 m/s
        max_range=250.0,
        base_spread=0.01,
        spread_per_px=0.00004,
        range_spread_frac=0.03,
        turn_spread_penalty=0.02,
        turret_rate=1.2,
        calibre_mm=30.0,
        effect_scale=8.0 / 30.0,  # fire / part / magazine chances scale with shell size
        rapid_fire=True,
    ),
    radar_range=0.0,              # no radar: eyes only (cfg.visual_range)
    heal_radius=150.0,
    heal_rate=5.0,
    cargo=2000.0,
    ciws=2,
    ciws_p_mult=1.6,
    ciws_surface_mult=1.5,
    ciws_surface_dmg_mult=10.0 / 6.0,
    ciws_missile_p=0.3,
    auto_iff=True,
)

CRUISER = ShipClass(
    name="cruiser",
    display_name="小狗子号",
    en_name="Little Goz",
    max_hp=450.0,                 # > dc_min_hp: damage control; no armor reduction
    top_speed_kn=30.0,
    hull_half_len=30.0,           # a bit longer and beamier than the patrol boat
    hull_beam=10.0,
    draw_half_len=30.0,
    draw_beam=10.0,
    gun=GunSpec(
        name="76mm",
        mounts=(18.0,),           # ONE single 76 mm mount on the foredeck
        barrels=1,
        shell_damage=30.0,        # same shell / ballistics as the patrol boat's 76 mm
        reload_s=0.5,             # rapid-fire 76 mm (Super Rapido-style, ~120 rds/min)
        rapid_fire=True,          # keep leftover reload so 0.5 s averages right
        max_range=450.0,          # like 20 range points
        turret_rate=1.0,          # like 20 turret points
    ),
    # 6 tubes: bow, +-60, +-120, stern
    torpedo_tubes=(0.0, 60.0, -60.0, 120.0, -120.0, 180.0),
    satellite=True,               # full-map sight for surface ships
    vls_cells=90,                 # medium anti-ship missiles + interceptors
    # refit (wpd 2026-12-13): 2 Phalanx (was 1 CIWS) + 4 Gatlings, IFF
    ciws=2,
    ciws_p_mult=1.6,
    ciws_surface_mult=1.5,
    ciws_surface_dmg_mult=10.0 / 6.0,
    ciws_missile_p=0.3,
    auto_iff=True,
    mg_mounts=((20.0, 8.0), (-12.0, 8.0), (20.0, -8.0), (-12.0, -8.0)),
    mg_damage=6.0,
    mg_reload_mult=0.08 / 0.15,
    mg_range_mult=1.25,
    sonar_range=300.0,            # hull sonar: enemy torpedoes within 300 px
)

V2_MG_MOUNTS = ((50.0, 9.0), (34.0, 15.0), (-6.0, 16.0), (-30.0, 15.0),
                (50.0, -9.0), (34.0, -15.0), (-6.0, -16.0), (-30.0, -15.0))
GATLING_MOUNTS = tuple((al, sd * ac) for sd in (1.0, -1.0)
                       for al, ac in ((52.0, 9.0), (42.0, 13.0), (30.0, 15.0), (16.0, 16.0),
                                      (-6.0, 16.0), (-20.0, 16.0), (-34.0, 15.0),
                                      (-48.0, 12.0)))

BATTLESHIP = ShipClass(
    name="battleship",
    display_name="狗子号",
    en_name="Goz",
    max_hp=1500.0,                # v2 (万金油): 1200 -> 1500
    armor=True,                   # shells under 200 mm: half damage
    top_speed_kn=22.0,
    turn_rate=0.7,                # a 270 m hull turns slowly
    # v2 (wpd: make it bigger to fit everything): 44 x 13 -> 60 x 17
    # (~155 m drawn; a bigger hit capsule = easier to hit, the price of the kit)
    hull_half_len=60.0,
    hull_beam=17.0,
    draw_half_len=60.0,
    draw_beam=17.0,
    gun=GunSpec(
        name="406mm",
        mounts=(44.0, 29.0, -22.0, -36.0),   # 4 triple turrets: 2 fore, 2 aft (v2 hull;
                                             # the stern is the helicopter deck)
        barrels=3,
        barrel_gap=2.5,
        shell_damage=150.0,
        reload_s=15.0,            # proposal was ~30 s: too slow vs cruiser6 (see ROADMAP)
        shell_speed=585.0,        # ~760 m/s
        max_range=800.0,          # out to the radar horizon
        base_spread=0.008,        # rangefinder + laser: tighter than the 76 mm
        spread_per_px=0.00002,
        range_spread_frac=0.02,
        turret_rate=0.4,
        calibre_mm=406.0,
        effect_scale=10.0 / 3.0,  # 406 mm: ~10 % detonation per hit (76 mm: 3 %)
        rangefinder=True,
        fire_control_arc=0.15,    # ~9 deg: point the turrets roughly, the director aims
    ),
    secondary=SecondarySpec(
        name="152mm",
        # 4 twin 152 mm, 2 per side, amidships (wpd: 副炮射程不够长 -> 152 mm,
        # outranges the 76 mm swarms; was 127 mm / 20 / 3 s / 350 px)
        # v2: 6 twin mounts, 3 per side
        mounts=((14.0, 14.0), (0.0, 14.0), (-14.0, 14.0),
                (14.0, -14.0), (0.0, -14.0), (-14.0, -14.0)),
        shell_damage=50.0,
        reload_s=4.0,
        max_range=600.0,
        calibre_mm=152.0,
        effect_scale=0.8,
    ),
    radar_range=800.0,            # big radar with lock boxes, not the whole map
    torpedo_tubes=(60.0, 75.0, 90.0, 105.0, 120.0, -60.0, -75.0, -90.0, -105.0, -120.0),
    # v2 (万金油, wpd): 64 VLS cells of medium missiles (cfg damage 150,
    # cfg reload per missile) + interceptors; the 2 big launchers stay
    vls_cells=64,
    big_launchers=2,              # missile head 6: the big pair (300 each)
    big_missile_damage=300.0,
    big_cooldown=30.0,
    smoke=3,                      # missile head 7: smoke screen (3 per match)
    ciws=12,                      # v2: 4 -> 12 (6 per side)
    sonar_range=500.0,            # v2: towed array 250 -> 500
    auto_asw=True,                # v2: automatic ASW rockets (<= 500 px, 4 per salvo)
    decoys=8,                     # anti-torpedo decoys (wpd 2026-12-07)
    atts=16,                      # anti-torpedo torpedoes
    heavy_armor=0.7,              # v2: missiles / torpedoes -30 %
    # refit (wpd 2026-12-13, 加): 16 Gatlings, 8 per beam along the deck edge
    # (was 8 heavy MGs: 4 dmg, 0.15 s, 200 px)
    mg_mounts=GATLING_MOUNTS,
    mg_damage=6.0,
    mg_reload_mult=0.08 / 0.15,   # 0.15 -> 0.08 s
    mg_range_mult=1.25,           # 200 -> 250 px
    # Phalanx: 12 mounts, shells 25 -> 40 %, surface 200 -> 300 px and 6 -> 10
    # per burst, and missiles (also a nuke: it still goes off where it is
    # shot down) at 30 % within the same 300 px
    ciws_p_mult=1.6,
    ciws_surface_mult=1.5,
    ciws_surface_dmg_mult=10.0 / 6.0,
    ciws_missile_p=0.3,
    auto_iff=True,
    torpedo_iff=True,
)

_STOCK_GUNS = dict(mg_damage=None, mg_reload_mult=1.0, mg_range_mult=1.0, ciws_p_mult=1.0,
                   ciws_surface_mult=1.0, ciws_surface_dmg_mult=1.0, ciws_missile_p=0.0,
                   auto_iff=False, torpedo_iff=False)

# 大靶船 (wpd: 专门挨打的厚血量靶船, 10000 血, 没有武器): a huge unarmed hulk
# for weapon tests. Its "gun" never reloads and it has no radar; play it with
# ``eval_policy.py --against idle`` (no model needed).
TARGET = ShipClass(
    name="target",
    display_name="大靶船",
    en_name="Target Hulk",
    max_hp=10000.0,
    top_speed_kn=10.0,
    turn_rate=0.5,
    hull_half_len=45.0,
    hull_beam=14.0,
    draw_half_len=45.0,
    draw_beam=14.0,
    gun=GunSpec(name="none", mounts=(), reload_s=1e9, max_range=1.0, turret_rate=0.1),
    radar_range=0.0,
    detonation_mult=0.0,          # no magazine on board
)

# 蒸汽战列舰 (wpd: 把大靶船做成蒸汽时代的战列舰, 只有主炮和副炮, 没有雷达,
# 只能用目视距离): the hulk with a 1890s pre-dreadnought battery (1000 HP; was 10000).
# No radar / missiles / torpedoes / CIWS; it sees only cfg.visual_range.
# No model: play it with ``eval_policy.py --against steam`` (a scripted captain).
STEAM = ShipClass(
    name="steam",
    display_name="蒸汽战列舰",
    en_name="Steam Battleship",
    max_hp=1000.0,                # wpd: 别让它1万血了 改回1000血 (was 10000)
    armor=True,                   # thick iron belt: shells under 200 mm do half
    top_speed_kn=16.0,
    turn_rate=0.5,
    hull_half_len=45.0,
    hull_beam=14.0,
    draw_half_len=45.0,
    draw_beam=14.0,
    gun=GunSpec(
        name="305mm",
        mounts=(25.0, -25.0),     # 2 twin 12-inch turrets, fore + aft
        barrels=2,
        barrel_gap=3.0,
        shell_damage=120.0,
        reload_s=30.0,            # slow hand-worked breech loaders
        shell_speed=450.0,        # ~600 m/s
        max_range=400.0,
        base_spread=0.02,         # no rangefinder / director: wide spread
        spread_per_px=0.00008,
        range_spread_frac=0.06,
        turret_rate=0.3,
        calibre_mm=305.0,
        effect_scale=2.0,
    ),
    secondary=SecondarySpec(
        name="152mm",
        # 6 casemate 6-inch guns, 3 per side
        mounts=((15.0, 12.0), (0.0, 12.0), (-15.0, 12.0),
                (15.0, -12.0), (0.0, -12.0), (-15.0, -12.0)),
        barrels=1,
        shell_damage=25.0,
        reload_s=5.0,
        shell_speed=500.0,
        max_range=300.0,
        base_spread=0.02,
        spread_per_px=0.00008,
        calibre_mm=152.0,
        effect_scale=0.6,
    ),
    radar_range=0.0,              # no radar ...
    telescope=400.0,              # ... but telescopes (wpd: 给它加个望远镜): sees out to its gun range
    detonation_mult=0.0,          # keep the fight about its HP
)

# 猫猫号 (Kira's nuclear submarine, v1 specs decided in the TG group): dives
# and surfaces (5 s), submerged only sonar sees it and only torpedoes hurt it;
# 16 tubes all round, 40 VLS cells of small missiles (surfaced only, policy
# picks the salvo 1..32 or 40), radar only surfaced, one nuclear missile.
SUBMARINE = ShipClass(
    name="submarine",
    display_name="猫猫号",
    en_name="Kitty",
    max_hp=600.0,
    top_speed_kn=25.0,            # surfaced
    # refit (wpd 2026-12-13 改装猫猫号): submerged 8 -> 15 kn (6 px/s), still
    # below 狗子号's 22 kn top speed; set_refit(False) gives the old 8 kn
    submerged_speed_kn=15.0,
    turn_rate=1.0,
    hull_half_len=26.0,           # teardrop hull
    hull_beam=7.0,
    draw_half_len=26.0,
    draw_beam=7.0,
    # no gun: the "fire" input is the dive switch; the turret is the
    # periscope / torpedo bearing
    gun=GunSpec(name="none", mounts=(), reload_s=1e9, max_range=1.0, turret_rate=1.2),
    radar_range=700.0,            # only while surfaced
    torpedo_tubes=tuple(22.5 * k for k in range(16)),   # 16 tubes, every 22.5 deg
    vls_cells=40,
    missile_damage=100.0,         # small missiles
    interceptors=False,
    sonar_range=400.0,
    submarine=True,
    nukes=1,
    uw_missiles=8,                # wpd: submerged launches per match (2 per salvo)
    decoys=6,                     # wpd 2026-12-07: 猫猫也可以反鱼雷
    atts=8,
    # refit (wpd 2026-12-13 改装猫猫号, items 2-5; set_refit(False) undoes all):
    quiet_kn=7.5,                 # quiet running at <= half the 15 kn submerged top speed
    nuke_prep=8.0,                # nuke countdown 15 -> 8 s
    emp_missiles=1,               # one EMP missile (range level 3, surfaced + lock)
    torpedo_speed_mult=1.5,       # her torpedoes run 20 -> 30 px/s ...
    torpedo_homing=True,          # ... and home gently (cfg.torpedo_seek_*)
)

# 柯基号 (anti-submarine destroyer, wpd: 做个专门反潜的驱逐舰): fast, thin-
# skinned, built to hunt 猫猫号. Passive sonar 450 (out-hears the sub's 400),
# active PING (800 reveal, but heard by subs within 1200), depth charges,
# ASW rockets, 2 beam torpedo tubes and one 76 mm rapid-fire gun; no
# missiles, no interceptors, no CIWS — it loses surface fights on purpose.
DESTROYER = ShipClass(
    name="destroyer",
    display_name="柯基号",
    en_name="Corgi",
    max_hp=350.0,                 # > dc_min_hp: damage control
    top_speed_kn=35.0,
    turn_rate=1.3,                # small, nimble hull
    hull_half_len=24.0,
    hull_beam=6.0,
    draw_half_len=24.0,
    draw_beam=6.0,
    # wpd (option 2): ASW + surface strike — 2 x 76 mm, 8 tubes, 1 CIWS
    gun=GunSpec(
        name="76mm",
        mounts=(14.0, -15.0),     # two rapid-fire 76 mm: foredeck + quarterdeck
        barrels=1,
        shell_damage=30.0,
        reload_s=0.5,
        rapid_fire=True,
        max_range=450.0,
        turret_rate=1.2,
    ),
    radar_range=600.0,
    # two quad launchers, one per beam: tubes at +-60, +-75, +-105, +-120 deg
    # (with the +-35 deg launch arc they cover 25..155 deg off the bow per side)
    torpedo_tubes=(60.0, 75.0, 105.0, 120.0, -60.0, -75.0, -105.0, -120.0),
    # refit (wpd 2026-12-13): 2 Phalanx (was 1 CIWS aft) + 4 Gatlings, IFF
    ciws=2,
    ciws_p_mult=1.6,
    ciws_surface_mult=1.5,
    ciws_surface_dmg_mult=10.0 / 6.0,
    ciws_missile_p=0.3,
    auto_iff=True,
    mg_mounts=((16.0, 5.0), (-10.0, 5.0), (16.0, -5.0), (-10.0, -5.0)),
    mg_damage=6.0,
    mg_reload_mult=0.08 / 0.15,
    mg_range_mult=1.25,
    sonar_range=600.0,            # passive (buff 2026-12-07: was 450)
    asw=True,
    decoys=8,                     # wpd 2026-12-07: anti-torpedo like 狗子号
    atts=16,
    # wpd (option 1): self-defence interceptors — 8 rounds, auto-fired like
    # the cruiser's (0.8 s cooldown, same p), still no anti-ship missiles
    point_defense=True,
    intercept_stock=8,
)

# 骷髅狗号 (pirate ship, wpd: 加点海盗船): a wooden square-rigger. No
# radar / missiles / torpedoes / CIWS / sonar; lookouts see 300 px. Its speed
# follows the wind (20 kn downwind or reaching, ~6 kn close-hauled, ~4 kn in
# the no-go zone), it fights with 10-gun broadsides per side and it wins by
# BOARDING: alongside a crippled enemy (< 30 % HP) for 5 s captures it.
PIRATE = ShipClass(
    name="pirate",
    display_name="骷髅狗号",
    en_name="Skull Dog",
    max_hp=600.0,
    top_speed_kn=20.0,            # with a fair wind (see cfg.sail_*)
    turn_rate=0.8,
    hull_half_len=24.0,
    hull_beam=8.0,
    draw_half_len=24.0,
    draw_beam=8.0,
    # no turret gun: the turret is the broadside aim bearing; "fire" fires a side
    gun=GunSpec(name="broadside", mounts=(), reload_s=1e9, max_range=250.0,
                turret_rate=1.5),
    radar_range=0.0,              # lookouts only ...
    telescope=300.0,              # ... out to 300 px
    sail=True,
    broadside=BroadsideSpec(),
    boarding=True,
)

# 索马里海盗快艇 (wpd: pirate skiff): a tiny, very fast, very agile speedboat
# with one 12.7 mm machine gun (a calibre the battleship's belt halves)
# that swarms crippled ships and boards them under the pirates' rule.
SKIFF = ShipClass(
    name="skiff",
    display_name="海盗快艇",
    en_name="Skiff",
    max_hp=80.0,                  # < dc_min_hp: no damage control
    top_speed_kn=55.0,                # wpd: 55 kn
    turn_rate=3.0,                # very agile
    hull_half_len=8.0,            # tiny hull: hard to hit
    hull_beam=3.0,
    draw_half_len=8.0,
    draw_beam=3.0,
    gun=GunSpec(
        name="12.7mm",
        mounts=(2.0,),
        barrels=1,
        shell_damage=3.0,         # one burst
        reload_s=0.3,
        shell_speed=450.0,
        max_range=150.0,
        base_spread=0.03,
        spread_per_px=0.0002,
        range_spread_frac=0.08,
        turret_rate=4.0,          # pintle mount: swings fast
        calibre_mm=12.7,
        effect_scale=0.05,        # bullets barely start fires
        rapid_fire=True,
    ),
    radar_range=0.0,
    telescope=250.0,              # eyes ~250 px
    boarding=True,                # same rule as 骷髅狗号 (cfg.board_*)
    light_arms=True,              # crew AK-47s + 3 RPGs (automatic)
)

# 金饭碗号 (gold freighter, wpd: 拉满黄金的货船，舰队要保护它): slow, fat,
# unarmed; in escort mode it steams for a port on the far edge — reaching
# it wins for the fleet, losing it (sunk or boarded) loses.
FREIGHTER = ShipClass(
    name="freighter",
    display_name="金饭碗号",
    en_name="Golden Bowl",
    max_hp=800.0,
    top_speed_kn=14.0,
    turn_rate=0.6,
    hull_half_len=32.0,
    hull_beam=11.0,
    draw_half_len=32.0,
    draw_beam=11.0,
    gun=GunSpec(name="none", mounts=(), reload_s=1e9, max_range=1.0, turret_rate=0.5),
    radar_range=0.0,              # eyes only
)

# 走私母船 (wpd 2026-12-12, 缉私 mode): a huge, slow, armoured smuggling
# mothership. A real cargo hull (2500 HP; shells and missiles do 70 %,
# torpedoes full), almost harmless (two heavy MGs for self-defence), no radar, and it
# launches Somali skiffs as escorts (``smuggle`` mode in the env). It wins by
# slipping into the fleet's protected zone. No magazine: no detonation.
# (The scripted prototype had 11500 HP; the real fleet deals less, see max_hp.)
SMUGGLER = ShipClass(
    name="smuggler",
    display_name="走私母船",
    en_name="Smuggler",
    max_hp=2500.0,                # wpd 2026-12-13: a cargo ship must not outlast 狗子号
                                  # (1500); the threat comes from numbers and skiffs
                                  # (was 7000; scripted prototype 11500)
    top_speed_kn=40.0,            # ~15.8 px/s: slow but steady
    turn_rate=0.25,
    hull_half_len=40.0,
    hull_beam=13.0,
    draw_half_len=40.0,
    draw_beam=13.0,
    gun=GunSpec(name="none", mounts=(), reload_s=1e9, max_range=1.0, turret_rate=0.5),
    radar_range=0.0,
    telescope=300.0,
    detonation_mult=0.0,
    heavy_armor=0.7,              # missiles x0.7 ...
    shell_armor=0.7,              # ... shells x0.7 ...
    torpedo_armor=1.0,            # ... torpedoes full (below the belt)
    mg_mounts=((0.0, 12.0), (0.0, -12.0)),   # one 12.7 mm MG per beam ...
    mg_damage=1.0,                # ... self-defence only (the warship MGs do 4)
)

# 海盗老窝 (wpd 2026-12-14, 捅海盗老窝 raid; round 2 numbers from wpd): the
# pirates' fortified harbour. A stationary structure (no engine, cannot
# turn), 20000 HP of concrete and breakwater: shells and missiles do 70 %,
# torpedoes nothing (it sits behind the breakwater). Defended by 10 MG nests
# (12.7 mm, cfg MG rules) and 8 coastal guns (automatic, all-round, 900 px
# so they out-range nothing but duel 狗子号's 800 px guns, 80 dmg / 6 s),
# with a 1000 px coastal radar. It pours out skiffs (raid mode in the env).
LAIR = ShipClass(
    name="lair",
    display_name="海盗老窝",
    en_name="Pirate Lair",
    max_hp=20000.0,
    top_speed_kn=0.0,             # a harbour does not move
    turn_rate=0.0,
    hull_half_len=70.0,
    hull_beam=45.0,
    draw_half_len=70.0,
    draw_beam=45.0,
    gun=GunSpec(name="none", mounts=(), reload_s=1e9, max_range=1.0, turret_rate=0.0),
    secondary=SecondarySpec(
        name="203mm coastal",
        mounts=((60.0, 0.0), (42.0, 0.0), (25.0, 0.0), (8.0, 0.0),
                (-8.0, 0.0), (-25.0, 0.0), (-42.0, 0.0), (-60.0, 0.0)),   # all-round
        barrels=1,
        shell_damage=80.0,
        reload_s=6.0,
        shell_speed=550.0,
        max_range=900.0,
        calibre_mm=203.0,
        effect_scale=1.0,
    ),
    radar_range=1000.0,           # coastal radar: sees out past its guns
    detonation_mult=0.0,
    heavy_armor=0.7,              # missiles x0.7 ...
    shell_armor=0.7,              # ... shells x0.7 ...
    torpedo_armor=0.0,            # ... torpedoes x0 (behind the breakwater)
    mg_mounts=((60.0, 40.0), (30.0, 45.0), (0.0, 45.0), (-30.0, 45.0), (-60.0, 40.0),
               (60.0, -40.0), (30.0, -45.0), (0.0, -45.0), (-30.0, -45.0),
               (-60.0, -40.0)),   # 10 MG nests
)

# 鹈鹕号 (Pelican, aircraft carrier; spec OK'd by wpd 2026-12-13): a big,
# clumsy flat-top with no main gun and no VLS. It fights with its air wing:
# 240 小鹈鹕 strike planes (4 catapults) (2 anti-ship missiles each, cfg.plane_*) and one AEW
# plane that gives it full-map sight of surface ships while it is up. Weak
# self-defence: 4 Phalanx + 8 Gatlings (the refit machinery), decoys.
CARRIER = ShipClass(
    name="carrier",
    display_name="鹈鹕号",
    en_name="Pelican",
    max_hp=1800.0,
    top_speed_kn=30.0,
    turn_rate=0.5,                # clumsy
    hull_half_len=75.0,           # longer than 狗子号 (60)
    hull_beam=20.0,
    draw_half_len=75.0,
    draw_beam=20.0,
    gun=GunSpec(name="none", mounts=(), reload_s=1e9, max_range=1.0, turret_rate=0.5),
    radar_range=900.0,
    ciws=4,                       # 4 Phalanx (refit numbers)
    ciws_p_mult=1.6,
    ciws_surface_mult=1.5,
    ciws_surface_dmg_mult=10.0 / 6.0,
    ciws_missile_p=0.3,
    auto_iff=True,
    mg_mounts=((62.0, 17.0), (25.0, 20.0), (-15.0, 20.0), (-55.0, 18.0),
               (62.0, -17.0), (25.0, -20.0), (-15.0, -20.0), (-55.0, -18.0)),
    mg_damage=6.0,
    mg_reload_mult=0.08 / 0.15,
    mg_range_mult=1.25,
    sonar_range=300.0,            # hull sonar: hears torpedoes within 300 px
    decoys=6,
    air_wing=240,                 # wpd 2026-12-13: 240 小鹈鹕 (draft said 24)
    catapults=4,                  # 4 per cfg.plane_launch_s (2 s: the whole wing is up in 2 min)
    aew=True,
)

#: registry: class name -> ShipClass
SHIP_CLASSES: Dict[str, ShipClass] = {c.name: c for c in (PATROL, SUPPLY, CRUISER,
                                                          BATTLESHIP, TARGET, STEAM, SUBMARINE,
                                                          DESTROYER, PIRATE, FREIGHTER, SKIFF,
                                                          SMUGGLER, CARRIER, LAIR)}
DEFAULT_CLASS = "patrol"
PRE_REFIT: Dict[str, ShipClass] = {
    "battleship": dataclasses.replace(BATTLESHIP, mg_mounts=V2_MG_MOUNTS, **_STOCK_GUNS),
    "cruiser": dataclasses.replace(CRUISER, ciws=1, mg_mounts=(), **_STOCK_GUNS),
    "destroyer": dataclasses.replace(DESTROYER, ciws=1, mg_mounts=(), **_STOCK_GUNS),
    "supply": dataclasses.replace(SUPPLY, ciws=0, gun=dataclasses.replace(
        SUPPLY.gun, mounts=(16.0,)), **_STOCK_GUNS),
    "submarine": dataclasses.replace(SUBMARINE, submerged_speed_kn=8.0, quiet_kn=0.0,
                                     nuke_prep=None, emp_missiles=0, torpedo_speed_mult=1.0,
                                     torpedo_homing=False),
}


# 灵活猫猫号 (wpd 2026-12-13: 猫猫号要更灵活), opt-in so old checkpoints and
# evals stay comparable: turn rate x1.5, submerged 8 -> 12 kn, dive / surface
# switch 5 -> 3 s (the switch time is MatchConfig.dive_time, for every sub).
AGILE_SUB_TURN_MULT = 1.5
AGILE_SUB_SUBMERGED_KN = 12.0
AGILE_SUB_DIVE_TIME = 3.0


def set_agile_submarine(on: bool = True) -> None:
    """Put the agile submarine (or the stock one) into the class registry.
    Pair it with ``MatchConfig(dive_time=AGILE_SUB_DIVE_TIME)``."""
    SHIP_CLASSES["submarine"] = (dataclasses.replace(
        SUBMARINE, turn_rate=SUBMARINE.turn_rate * AGILE_SUB_TURN_MULT,
        submerged_speed_kn=max(AGILE_SUB_SUBMERGED_KN, SUBMARINE.submerged_speed_kn))
        if on else SUBMARINE)


def set_refit(on: bool = True) -> None:
    """The 2026-12-13 refit (default: on) or the pre-refit classes in the
    registry (狗子号 8 MGs, 1 CIWS on 小狗子号 / 柯基号, 30 mm on 狗粮袋子号,
    no Gatlings / Phalanx / IFF; 猫猫号 8 kn submerged, no quiet running,
    15 s nuke countdown (cfg), no EMP, straight 20 px/s torpedoes)."""
    _REFIT["on"] = bool(on)
    _rebuild()


#: refit2 additions (wpd 2026-12-13, all ADDED on top of the existing kit:
#: no VLS cell, gun, tube or ASW item is traded away)
REFIT2_EXTRAS: Dict[str, Dict] = {
    # 狗子号: 32 SAMs, 1200 px, 2 launchers (<= 2 launches/s), self-defence
    "battleship": dict(sam_stock=32, sam_range=1200.0, sam_launchers=2, sam_name="bb_sam"),
    # 小狗子号: area air defence, 64 SAMs, 1500 px, covers allies; radar 1000
    "cruiser": dict(sam_stock=64, sam_range=1500.0, sam_launchers=2, sam_area=True,
                    sam_name="area_sam", radar_range=1000.0),
    # 柯基号: short-range SAM 16 x 800 px + one ASW helicopter
    "destroyer": dict(sam_stock=16, sam_range=800.0, sam_launchers=2, sam_name="sr_sam",
                      helo=1),
    # 鹈鹕号: torpedo-bomber and attack-plane loadouts
    "carrier": dict(strike2=True),
}
_REFIT = {"on": True, "on2": True}


def _rebuild() -> None:
    base = {c.name: c for c in (BATTLESHIP, CRUISER, DESTROYER, SUPPLY, SUBMARINE, CARRIER)}
    for name, c in base.items():
        if not _REFIT["on"] and name in PRE_REFIT:
            c = PRE_REFIT[name]
        if _REFIT["on2"] and name in REFIT2_EXTRAS:
            c = dataclasses.replace(c, **REFIT2_EXTRAS[name])
        SHIP_CLASSES[name] = c


def set_refit2(on: bool = True) -> None:
    """Modernization round 2 (default: on): SAMs on 狗子号 / 小狗子号 (area) /
    柯基号, the 柯基号 ASW helicopter, the carrier's torpedo-bomber and
    attack-plane loadouts. ``False`` = the classes as before (old benchmarks
    and checkpoints stay comparable). Independent of ``set_refit``."""
    _REFIT["on2"] = bool(on)
    _rebuild()


def refit2_on() -> bool:
    return _REFIT["on2"]


_rebuild()


def get_class(name: Optional[str]) -> ShipClass:
    """Look up a class by name (``None`` -> the default patrol boat)."""
    key = (name or DEFAULT_CLASS).strip().lower()
    if key not in SHIP_CLASSES:
        raise ValueError(f"unknown ship class {name!r}; known: {', '.join(SHIP_CLASSES)}")
    return SHIP_CLASSES[key]
