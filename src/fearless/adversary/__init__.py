"""Style-Cloned Adversary Mode ('Devil's Draft') & held-out pro draft validation."""

from fearless.adversary.coach import (
    AdversaryCoach,
    AdversaryMove,
    AdversaryValidationReport,
    TeamDraftStyle,
    learn_team_draft_style,
    validate_adversary_hit_rate,
)

__all__ = [
    "AdversaryCoach",
    "AdversaryMove",
    "AdversaryValidationReport",
    "TeamDraftStyle",
    "learn_team_draft_style",
    "validate_adversary_hit_rate",
]
