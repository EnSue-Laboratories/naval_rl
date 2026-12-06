"""Naval combat RL environment (PettingZoo parallel API)."""
from .config import MatchConfig
from .env import ACTION_SHAPE, OBS_DIM, NavalParallelEnv

__all__ = ["MatchConfig", "NavalParallelEnv", "OBS_DIM", "ACTION_SHAPE"]
