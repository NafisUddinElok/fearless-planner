"""Domain tests (including Hypothesis property tests) for the Fearless Draft rules engine."""

from __future__ import annotations

import random

from fearless.domain.rules import (
    DRAFT_ORDER_20,
    ChampionIndex,
    IllegalDraftActionError,
    Ruleset,
    SeriesState,
)


def _make_index(n: int = 80) -> ChampionIndex:
    return ChampionIndex([f"Champ_{i:02d}" for i in range(n)])


def _play_complete_game(state: SeriesState, idx: ChampionIndex, rng: random.Random) -> SeriesState:
    all_bits = [idx.bit(c) for c in idx.all_ids]
    while not state.current_game.is_complete:
        legal = [b for b in all_bits if state.is_legal_action(b)]
        assert legal, "Expected legal actions during draft"
        state = state.apply_action(rng.choice(legal))
    return state


def test_exact_20_step_draft_order() -> None:
    assert len(DRAFT_ORDER_20) == 20
    # Ban 1: F S F S F S
    assert [(s.action, s.actor_slot) for s in DRAFT_ORDER_20[:6]] == [
        ("BAN", 0), ("BAN", 1), ("BAN", 0), ("BAN", 1), ("BAN", 0), ("BAN", 1),
    ]
    # Pick 1: F | S S | F F | S
    assert [(s.action, s.actor_slot) for s in DRAFT_ORDER_20[6:12]] == [
        ("PICK", 0), ("PICK", 1), ("PICK", 1), ("PICK", 0), ("PICK", 0), ("PICK", 1),
    ]
    # Ban 2: S F S F
    assert [(s.action, s.actor_slot) for s in DRAFT_ORDER_20[12:16]] == [
        ("BAN", 1), ("BAN", 0), ("BAN", 1), ("BAN", 0),
    ]
    # Pick 2: S | F F | S
    assert [(s.action, s.actor_slot) for s in DRAFT_ORDER_20[16:20]] == [
        ("PICK", 1), ("PICK", 0), ("PICK", 0), ("PICK", 1),
    ]


def test_bans_reset_every_game_only_picks_lock_hard_fearless() -> None:
    idx = _make_index(60)
    ruleset = Ruleset(fearless_mode="HARD", best_of=5)
    state = SeriesState.new_series(ruleset, "A", "B")
    rng = random.Random(101)

    g1_done = _play_complete_game(state, idx, rng)
    g1_bans = g1_done.current_game.banned_mask
    g1_picks = g1_done.current_game.all_picked_mask
    assert g1_bans.bit_count() == 10
    assert g1_picks.bit_count() == 10

    g2_start = g1_done.finish_game("A")
    assert g2_start.current_game.game_number == 2
    assert g2_start.current_game.banned_mask == 0

    # Every Game 1 BAN must be legal again in Game 2!
    for cid in idx.ids_from_mask(g1_bans):
        assert g2_start.is_legal_action(idx.bit(cid)), f"Game 1 ban {cid} wrongly carried over to Game 2!"

    # Every Game 1 PICK must be ILLEGAL for BOTH teams in Game 2 under HARD Fearless!
    for cid in idx.ids_from_mask(g1_picks):
        assert not g2_start.is_legal_action(idx.bit(cid)), f"Game 1 pick {cid} was not locked in Game 2!"


def test_soft_fearless_locks_only_own_picks() -> None:
    idx = _make_index(60)
    ruleset = Ruleset(fearless_mode="SOFT", best_of=3)
    state = SeriesState.new_series(ruleset, "A", "B", game1_blue_team_id="A", game1_first_pick_team_id="A")
    rng = random.Random(202)

    g1_done = _play_complete_game(state, idx, rng)
    a_picks = g1_done.current_game.team_a_picks_mask
    b_picks = g1_done.current_game.team_b_picks_mask

    # A wins Game 1 -> B chooses Blue & first pick in Game 2
    g2 = g1_done.finish_game("A", next_blue_team_id="B", next_first_pick_team_id="B")
    # B is acting at step 0: B cannot use B's Game 1 picks, CAN use A's Game 1 picks
    for cid in idx.ids_from_mask(b_picks):
        assert not g2.is_legal_action(idx.bit(cid))
    for cid in idx.ids_from_mask(a_picks):
        assert g2.is_legal_action(idx.bit(cid))


def test_side_and_first_pick_are_decoupled() -> None:
    idx = _make_index(40)
    ruleset = Ruleset(fearless_mode="HARD", best_of=5)
    # Team A is Blue side, but Team B has First Pick!
    state = SeriesState.new_series(ruleset, "A", "B", game1_blue_team_id="A", game1_first_pick_team_id="B")
    assert state.current_game.blue_team_id == "A"
    assert state.current_game.first_pick_team_id == "B"
    assert state.current_game.current_acting_team_id == "B"

    # Illegal duplicate action raises IllegalDraftActionError
    b0 = idx.bit("Champ_00")
    s1 = state.apply_action(b0)
    try:
        s1.apply_action(b0)
        raise AssertionError("Expected IllegalDraftActionError on duplicate champion")
    except IllegalDraftActionError:
        pass


def test_hard_fearless_bo5_monotonic_lockout_and_zero_repeats() -> None:
    idx = _make_index(90)
    ruleset = Ruleset(fearless_mode="HARD", best_of=5)
    for seed in range(5):
        rng = random.Random(seed)
        state = SeriesState.new_series(ruleset, "A", "B")
        seen_picks: set[str] = set()
        prev_locked_count = 0

        for g_num in range(1, 6):
            if state.is_series_over:
                break
            state = _play_complete_game(state, idx, rng)
            g_picks = set(idx.ids_from_mask(state.current_game.all_picked_mask))
            assert len(g_picks) == 10
            assert not (g_picks & seen_picks), f"Repeat pick detected in Game {g_num}!"
            seen_picks.update(g_picks)

            winner = "A" if g_num % 2 == 1 else "B"
            state = state.finish_game(winner)
            locked_now = (state.locked_by_a_mask | state.locked_by_b_mask).bit_count()
            assert locked_now == prev_locked_count + 10
            prev_locked_count = locked_now
