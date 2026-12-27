"""Pydantic v2 boundary schemas for GRID ingestion and validation reports.

NOTE: Per .junie/guidelines.md, Pydantic is used ONLY at ingestion/config boundaries,
never inside the hot search loop of domain/ or adversary/.
"""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field

FearlessDetected = Literal["HARD", "SOFT", "NONE", "SINGLE_GAME"]
ActionType = Literal["BAN", "PICK"]
Role = Literal["TOP", "JNG", "MID", "BOT", "SUP"]


class TeamRecord(BaseModel):
    team_id: str
    name: str
    region: str = "PRO"


class PlayerRecord(BaseModel):
    player_id: str
    handle: str
    team_id: str
    primary_role: Role


class ChampionRecord(BaseModel):
    character_id: str
    name: str
    games_played: int = 0


class SeriesRecord(BaseModel):
    series_id: str
    event: str
    stage: str = "Regular Season"
    scheduled_start: datetime
    best_of: int = Field(ge=1, le=5)
    team_a_id: str
    team_b_id: str
    winner_team_id: str | None = None
    fearless_variant_detected: FearlessDetected = "HARD"


class GameRecord(BaseModel):
    game_id: str
    series_id: str
    game_number: int = Field(ge=1, le=5)
    started_at: datetime
    patch: str = "2026-S1"
    blue_team_id: str
    red_team_id: str
    first_pick_team_id: str
    winner_team_id: str
    duration_sec: int = Field(ge=300)
    session_valid: bool = True


class DraftActionRecord(BaseModel):
    game_id: str
    seq: int = Field(ge=1, le=20)
    action: ActionType
    team_id: str
    character_id: str


class ParticipantRecord(BaseModel):
    game_id: str
    team_id: str
    player_id: str
    position: Role
    character_id: str
    won: bool
    kills: int = 0
    deaths: int = 0
    assists: int = 0
    gold_at_15: int = 0
    gold_diff_at_15: int = 0
    gold_share: float = 0.2


class ObjectiveRecord(BaseModel):
    game_id: str
    team_id: str
    objective_type: Literal[
        "FIRST_BLOOD",
        "FIRST_TOWER",
        "FIRST_DRAGON",
        "FIRST_VOIDGRUBS",
        "FIRST_HERALD",
        "FIRST_BARON",
    ]
    time_sec: int = Field(ge=0)


class DataValidationReport(BaseModel):
    """Binary 10-point data gate report matching project docs §7.2."""

    source: str
    total_series: int
    total_games: int
    bo5_fearless_series: int
    bo3_plus_fearless_series: int
    hard_fearless_ratio: float
    ordered_draft_coverage: float
    position_coverage: float
    median_games_per_player: float
    objective_coverage: float
    checks: dict[str, bool]

    @property
    def passed_core_gate(self) -> bool:
        return self.checks.get("parsed_games", False) and self.checks.get("ten_picks_per_game", False)
