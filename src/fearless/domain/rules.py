"""Pure, immutable, bitset-backed Fearless Draft rules engine.

Zero Pydantic overhead in this module: all states are frozen dataclasses with Python `int`
bitmasks for microsecond-level state transitions during Adversary beam search.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import yaml

FearlessMode = Literal["HARD", "SOFT", "NONE"]
ActionKind = Literal["BAN", "PICK"]
Role = Literal["TOP", "JNG", "MID", "BOT", "SUP"]

ROLES: tuple[Role, ...] = ("TOP", "JNG", "MID", "BOT", "SUP")


class IllegalDraftActionError(ValueError):
    """Raised when a draft action violates Fearless or tournament draft rules."""


@dataclass(frozen=True, slots=True)
class DraftSlot:
    """One step in the 20-step tournament draft sequence.

    `actor_slot == 0` is the first-pick team (`first_pick_team_id`).
    `actor_slot == 1` is the second-pick team.
    """

    seq: int
    action: ActionKind
    actor_slot: Literal[0, 1]
    phase: Literal["BAN_1", "PICK_1", "BAN_2", "PICK_2"]


# Exact 20-step tournament draft order:
# Ban 1 : F S F S F S
# Pick 1: F | S S | F F | S
# Ban 2 : S F S F
# Pick 2: S | F F | S
DRAFT_ORDER_20: tuple[DraftSlot, ...] = (
    DraftSlot(1, "BAN", 0, "BAN_1"),
    DraftSlot(2, "BAN", 1, "BAN_1"),
    DraftSlot(3, "BAN", 0, "BAN_1"),
    DraftSlot(4, "BAN", 1, "BAN_1"),
    DraftSlot(5, "BAN", 0, "BAN_1"),
    DraftSlot(6, "BAN", 1, "BAN_1"),
    DraftSlot(7, "PICK", 0, "PICK_1"),
    DraftSlot(8, "PICK", 1, "PICK_1"),
    DraftSlot(9, "PICK", 1, "PICK_1"),
    DraftSlot(10, "PICK", 0, "PICK_1"),
    DraftSlot(11, "PICK", 0, "PICK_1"),
    DraftSlot(12, "PICK", 1, "PICK_1"),
    DraftSlot(13, "BAN", 1, "BAN_2"),
    DraftSlot(14, "BAN", 0, "BAN_2"),
    DraftSlot(15, "BAN", 1, "BAN_2"),
    DraftSlot(16, "BAN", 0, "BAN_2"),
    DraftSlot(17, "PICK", 1, "PICK_2"),
    DraftSlot(18, "PICK", 0, "PICK_2"),
    DraftSlot(19, "PICK", 0, "PICK_2"),
    DraftSlot(20, "PICK", 1, "PICK_2"),
)


@dataclass(frozen=True, slots=True)
class Ruleset:
    """Configurable series ruleset supporting Hard/Soft/None Fearless and Bo1/Bo3/Bo5."""

    name: str = "Pro Bo5 Hard Fearless"
    fearless_mode: FearlessMode = "HARD"
    best_of: int = 5
    bans_per_game: int = 10
    final_game_reset: bool = False
    loser_chooses_side: bool = True

    def __post_init__(self) -> None:
        if self.best_of not in (1, 3, 5):
            raise ValueError(f"best_of must be 1, 3, or 5; got {self.best_of}")

    @property
    def wins_needed(self) -> int:
        return (self.best_of // 2) + 1


class ChampionIndex:
    """Bijective mapping between champion IDs and compact bitset indices `0..N-1`."""

    def __init__(self, champion_ids: Iterable[str]) -> None:
        ordered = sorted(set(champion_ids))
        self._id_to_idx: dict[str, int] = {cid: i for i, cid in enumerate(ordered)}
        self._idx_to_id: tuple[str, ...] = tuple(ordered)

    def __len__(self) -> int:
        return len(self._idx_to_id)

    def bit(self, champion_id: str) -> int:
        return 1 << self._id_to_idx[champion_id]

    def has(self, champion_id: str) -> bool:
        return champion_id in self._id_to_idx

    def mask_from_ids(self, champion_ids: Iterable[str]) -> int:
        mask = 0
        for cid in champion_ids:
            idx = self._id_to_idx.get(cid)
            if idx is not None:
                mask |= 1 << idx
        return mask

    def ids_from_mask(self, mask: int) -> list[str]:
        out: list[str] = []
        m = mask
        while m:
            lsb = m & -m
            idx = lsb.bit_length() - 1
            if idx < len(self._idx_to_id):
                out.append(self._idx_to_id[idx])
            m ^= lsb
        return out

    @property
    def all_ids(self) -> tuple[str, ...]:
        return self._idx_to_id


@dataclass(frozen=True, slots=True)
class DraftStepRecord:
    seq: int
    action: ActionKind
    team_id: str
    champion_bit: int


@dataclass(frozen=True, slots=True)
class GameDraftState:
    """Immutable state of a single game's 20-step draft.

    Note: `blue_team_id` and `first_pick_team_id` are stored independently so rulesets
    that decouple side selection from pick order are natively supported.
    """

    game_number: int
    blue_team_id: str
    red_team_id: str
    first_pick_team_id: str
    step: int = 0
    banned_mask: int = 0
    team_a_picks_mask: int = 0
    team_b_picks_mask: int = 0
    action_log: tuple[DraftStepRecord, ...] = field(default_factory=tuple)

    @property
    def second_pick_team_id(self) -> str:
        return self.red_team_id if self.first_pick_team_id == self.blue_team_id else self.blue_team_id

    @property
    def is_complete(self) -> bool:
        return self.step >= len(DRAFT_ORDER_20)

    @property
    def current_slot(self) -> DraftSlot | None:
        if self.is_complete:
            return None
        return DRAFT_ORDER_20[self.step]

    @property
    def current_acting_team_id(self) -> str | None:
        slot = self.current_slot
        if slot is None:
            return None
        return self.first_pick_team_id if slot.actor_slot == 0 else self.second_pick_team_id

    @property
    def all_picked_mask(self) -> int:
        return self.team_a_picks_mask | self.team_b_picks_mask

    def remaining_bans_for(self, team_id: str) -> int:
        """Number of bans `team_id` still has left in the current game."""
        count = 0
        for slot in DRAFT_ORDER_20[self.step :]:
            if slot.action == "BAN":
                actor = self.first_pick_team_id if slot.actor_slot == 0 else self.second_pick_team_id
                if actor == team_id:
                    count += 1
        return count


@dataclass(frozen=True, slots=True)
class SeriesState:
    """Immutable multi-game Fearless series state using bitmasks for O(1) transitions."""

    ruleset: Ruleset
    team_a_id: str
    team_b_id: str
    current_game: GameDraftState
    team_a_wins: int = 0
    team_b_wins: int = 0
    locked_by_a_mask: int = 0
    locked_by_b_mask: int = 0
    completed_games: tuple[GameDraftState, ...] = field(default_factory=tuple)

    @classmethod
    def new_series(
        cls,
        ruleset: Ruleset,
        team_a_id: str,
        team_b_id: str,
        game1_blue_team_id: str | None = None,
        game1_first_pick_team_id: str | None = None,
    ) -> SeriesState:
        blue = game1_blue_team_id or team_a_id
        red = team_b_id if blue == team_a_id else team_a_id
        first_pick = game1_first_pick_team_id or blue
        g1 = GameDraftState(
            game_number=1,
            blue_team_id=blue,
            red_team_id=red,
            first_pick_team_id=first_pick,
        )
        return cls(ruleset=ruleset, team_a_id=team_a_id, team_b_id=team_b_id, current_game=g1)

    @property
    def is_series_over(self) -> bool:
        return (
            self.team_a_wins >= self.ruleset.wins_needed
            or self.team_b_wins >= self.ruleset.wins_needed
        )

    @property
    def max_remaining_games(self) -> int:
        """Maximum games still possible in this series, including the current game."""
        if self.is_series_over:
            return 0
        rem_a = self.ruleset.wins_needed - self.team_a_wins
        rem_b = self.ruleset.wins_needed - self.team_b_wins
        return rem_a + rem_b - 1

    def opponent_of(self, team_id: str) -> str:
        if team_id == self.team_a_id:
            return self.team_b_id
        if team_id == self.team_b_id:
            return self.team_a_id
        raise ValueError(f"Unknown team_id {team_id!r} for series ({self.team_a_id}, {self.team_b_id})")

    def locked_mask_for(self, team_id: str) -> int:
        """Series-level Fearless lockout mask for `team_id` in the current game.

        IMPORTANT: Bans NEVER enter `locked_by_a_mask` or `locked_by_b_mask`.
        """
        if self.ruleset.fearless_mode == "NONE":
            return 0
        if self.ruleset.final_game_reset and self.current_game.game_number == self.ruleset.best_of:
            return 0
        if self.ruleset.fearless_mode == "HARD":
            return self.locked_by_a_mask | self.locked_by_b_mask
        # SOFT Fearless: team cannot repeat its own earlier picks
        if team_id == self.team_a_id:
            return self.locked_by_a_mask
        return self.locked_by_b_mask

    def unavailable_mask_for(self, team_id: str) -> int:
        """All champions unavailable to `team_id` right now (series lockouts + current game bans/picks)."""
        return (
            self.locked_mask_for(team_id)
            | self.current_game.banned_mask
            | self.current_game.all_picked_mask
        )

    def is_legal_action(self, champion_bit: int) -> bool:
        if self.is_series_over or self.current_game.is_complete:
            return False
        if champion_bit <= 0 or (champion_bit & (champion_bit - 1)) != 0:
            return False
        actor = self.current_game.current_acting_team_id
        assert actor is not None
        return (self.unavailable_mask_for(actor) & champion_bit) == 0

    def apply_action(self, champion_bit: int) -> SeriesState:
        """Apply the next legal BAN or PICK in the 20-step tournament draft order."""
        if self.is_series_over:
            raise IllegalDraftActionError("Series is already over.")
        slot = self.current_game.current_slot
        if slot is None:
            raise IllegalDraftActionError("Current game draft is already complete (20/20 steps).")
        actor = self.current_game.current_acting_team_id
        assert actor is not None
        if not self.is_legal_action(champion_bit):
            raise IllegalDraftActionError(
                f"Champion bit {champion_bit} is unavailable for {actor} at step {slot.seq} ({slot.action})."
            )

        g = self.current_game
        banned = g.banned_mask
        a_picks = g.team_a_picks_mask
        b_picks = g.team_b_picks_mask

        if slot.action == "BAN":
            banned |= champion_bit
        elif actor == self.team_a_id:
            a_picks |= champion_bit
        else:
            b_picks |= champion_bit

        new_game = GameDraftState(
            game_number=g.game_number,
            blue_team_id=g.blue_team_id,
            red_team_id=g.red_team_id,
            first_pick_team_id=g.first_pick_team_id,
            step=g.step + 1,
            banned_mask=banned,
            team_a_picks_mask=a_picks,
            team_b_picks_mask=b_picks,
            action_log=g.action_log + (DraftStepRecord(slot.seq, slot.action, actor, champion_bit),),
        )
        return SeriesState(
            ruleset=self.ruleset,
            team_a_id=self.team_a_id,
            team_b_id=self.team_b_id,
            current_game=new_game,
            team_a_wins=self.team_a_wins,
            team_b_wins=self.team_b_wins,
            locked_by_a_mask=self.locked_by_a_mask,
            locked_by_b_mask=self.locked_by_b_mask,
            completed_games=self.completed_games,
        )

    def finish_game(
        self,
        winner_team_id: str,
        next_blue_team_id: str | None = None,
        next_first_pick_team_id: str | None = None,
    ) -> SeriesState:
        """Complete the current game: lock ONLY picked champions, reset bans, advance series."""
        if not self.current_game.is_complete:
            raise IllegalDraftActionError("Cannot finish game before all 20 draft steps are complete.")
        if winner_team_id not in (self.team_a_id, self.team_b_id):
            raise ValueError(f"winner_team_id must be {self.team_a_id} or {self.team_b_id}")

        a_wins = self.team_a_wins + (1 if winner_team_id == self.team_a_id else 0)
        b_wins = self.team_b_wins + (1 if winner_team_id == self.team_b_id else 0)

        # CRITICAL FEARLESS RULE: ONLY picks are added to locked masks; bans reset to 0!
        new_locked_a = self.locked_by_a_mask | self.current_game.team_a_picks_mask
        new_locked_b = self.locked_by_b_mask | self.current_game.team_b_picks_mask
        new_completed = self.completed_games + (self.current_game,)

        series_done = a_wins >= self.ruleset.wins_needed or b_wins >= self.ruleset.wins_needed
        if series_done:
            next_game = self.current_game
        else:
            loser_id = self.opponent_of(winner_team_id)
            blue = next_blue_team_id or (loser_id if self.ruleset.loser_chooses_side else self.current_game.red_team_id)
            red = self.opponent_of(blue)
            first_pick = next_first_pick_team_id or blue
            next_game = GameDraftState(
                game_number=self.current_game.game_number + 1,
                blue_team_id=blue,
                red_team_id=red,
                first_pick_team_id=first_pick,
                step=0,
                banned_mask=0,  # Bans strictly reset every game
                team_a_picks_mask=0,
                team_b_picks_mask=0,
            )

        return SeriesState(
            ruleset=self.ruleset,
            team_a_id=self.team_a_id,
            team_b_id=self.team_b_id,
            current_game=next_game,
            team_a_wins=a_wins,
            team_b_wins=b_wins,
            locked_by_a_mask=new_locked_a,
            locked_by_b_mask=new_locked_b,
            completed_games=new_completed,
        )


def load_rulesets(yaml_path: Path) -> dict[str, Ruleset]:
    """Load coach-editable Fearless ruleset presets from YAML."""
    raw = yaml.safe_load(yaml_path.read_text(encoding="utf-8")) or {}
    presets = raw.get("presets", {})
    return {
        key: Ruleset(
            name=str(cfg.get("name", key)),
            fearless_mode=cfg.get("fearless_mode", "HARD"),
            best_of=int(cfg.get("best_of", 5)),
            bans_per_game=int(cfg.get("bans_per_game", 10)),
            final_game_reset=bool(cfg.get("final_game_reset", False)),
            loser_chooses_side=bool(cfg.get("loser_chooses_side", True)),
        )
        for key, cfg in presets.items()
    }
