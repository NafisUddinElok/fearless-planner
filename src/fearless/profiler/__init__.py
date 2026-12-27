"""Player & Opponent Pool Profiler: comfort, presence, empirical Bayes shrinkage, and scrim overrides."""

from fearless.profiler.pool_profiler import (
    ChampionProfileEntry,
    CoachOverride,
    PlayerPoolProfile,
    TeamPoolBundle,
    compute_empirical_bayes_k,
    load_champion_tags,
    profile_team_pools,
)

__all__ = [
    "ChampionProfileEntry",
    "CoachOverride",
    "PlayerPoolProfile",
    "TeamPoolBundle",
    "compute_empirical_bayes_k",
    "load_champion_tags",
    "profile_team_pools",
]
