"""100-point ship loadout.

Split 100 points across armor / speed / turret / range / reload, each within
its own allowed range. Validated at match start (and on construction).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict

import numpy as np

from .config import MatchConfig

LOADOUT_ATTRS = ("armor", "speed", "turret", "range", "reload")
LOADOUT_RANGES: Dict[str, tuple] = {
    "armor": (10, 40),
    "speed": (10, 30),
    "turret": (10, 30),
    "range": (10, 30),
    "reload": (10, 30),
}
TOTAL_POINTS = 100

#: named ship presets: name -> (display name, points)
PRESETS: Dict[str, tuple] = {
    # wpd's flagship: maxed armor (220 HP) and range, slow, slow turret, slow reload
    "goz": ("Goz", dict(armor=40, speed=10, turret=10, range=30, reload=10)),
}
PRESETS["gouzi"] = PRESETS["goz"]   # alias


def parse_loadout(spec: str):
    """'goz' (a preset) or 'armor=40,speed=10,turret=10,range=30,reload=10'
    -> (display name, points dict). Validated."""
    spec = spec.strip()
    if spec.lower() in PRESETS:
        name, pts = PRESETS[spec.lower()]
        return name, dict(pts)
    pts = {}
    for part in spec.split(","):
        k, _, v = part.partition("=")
        if not v:
            raise ValueError(f"bad loadout spec {spec!r}: use a preset "
                             f"({', '.join(PRESETS)}) or k=v,k=v,...")
        pts[k.strip()] = int(v)
    Loadout.validate(**pts)
    return None, pts


@dataclass(frozen=True)
class Loadout:
    armor: int = 20
    speed: int = 20
    turret: int = 20
    range: int = 20
    reload: int = 20

    def __post_init__(self) -> None:
        for name, value in zip(
            LOADOUT_ATTRS, (self.armor, self.speed, self.turret, self.range, self.reload)
        ):
            lo, hi = LOADOUT_RANGES[name]
            if not (isinstance(value, int) and lo <= value <= hi):
                raise ValueError(
                    f"loadout {name}={value!r} outside allowed range [{lo}, {hi}]"
                )
        total = sum((self.armor, self.speed, self.turret, self.range, self.reload))
        if total != TOTAL_POINTS:
            raise ValueError(f"loadout points total {total}, must equal {TOTAL_POINTS}")

    @classmethod
    def validate(cls, **kwargs: int) -> "Loadout":
        """Build a Loadout from a plain dict (used by env reset options)."""
        missing = [a for a in LOADOUT_ATTRS if a not in kwargs]
        if missing:
            raise ValueError(f"loadout missing attrs: {missing}")
        extra = [k for k in kwargs if k not in LOADOUT_ATTRS]
        if extra:
            raise ValueError(f"loadout has unknown attrs: {extra}")
        return cls(**{a: int(kwargs[a]) for a in LOADOUT_ATTRS})

    @staticmethod
    def random(rng: np.random.Generator) -> "Loadout":
        """Random valid loadout: minimums first, then random allocation of the rest."""
        alloc = {a: LOADOUT_RANGES[a][0] for a in LOADOUT_ATTRS}
        remaining = TOTAL_POINTS - sum(alloc.values())
        while remaining > 0:
            cands = [a for a in LOADOUT_ATTRS if alloc[a] < LOADOUT_RANGES[a][1]]
            attr = str(rng.choice(cands))
            cap = min(remaining, LOADOUT_RANGES[attr][1] - alloc[attr])
            bump = int(rng.integers(1, cap + 1))
            alloc[attr] += bump
            remaining -= bump
        return Loadout(**alloc)

    def stats(self, cfg: MatchConfig) -> Dict:
        """Map loadout points to physical stats."""
        max_range = cfg.base_max_range + cfg.max_range_per_pt * self.range
        shell_ranges = tuple(max_range * f for f in cfg.range_level_factors)
        return {
            "max_hp": cfg.base_hp + cfg.hp_per_armor_pt * self.armor,
            "thrust": cfg.base_thrust + cfg.thrust_per_speed_pt * self.speed,
            "turret_rate": cfg.base_turret_rate + cfg.turret_rate_per_point * self.turret,
            "max_range": max_range,
            "shell_ranges": shell_ranges,
            "reload_s": cfg.reload_s_max - cfg.reload_s_per_point * self.reload,
        }

    def as_dict(self) -> Dict[str, int]:
        return asdict(self)
