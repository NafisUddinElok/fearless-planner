"""End-to-end integration tests across all 6 modules + GRID rollback detection."""

from __future__ import annotations

from datetime import UTC, datetime

from fearless.adversary.coach import (
    AdversaryCoach,
    learn_team_draft_style,
    validate_adversary_hit_rate,
)
from fearless.audit.pool_burn_audit import audit_series_pool_burn, compute_league_fearless_insights
from fearless.domain.rules import ChampionIndex, Ruleset, SeriesState
from fearless.export.prep_pack import render_prep_pack_markdown
from fearless.ingest.grid_loader import detect_fearless_variant
from fearless.macro.dossier import build_macro_dossier
from fearless.planner.budget_optimizer import optimize_series_budget
from fearless.planner.feasibility import evaluate_series_feasibility
from fearless.profiler.pool_profiler import CoachOverride, profile_team_pools
from fearless.store.as_of_store import AsOfStore
from fearless.synthetic.generator import generate_synthetic_league


def test_detect_fearless_variant_hard_soft_none() -> None:
    hard = [
        {"A": {"Vi", "Ahri"}, "B": {"Sejuani", "Azir"}},
        {"A": {"Maokai", "Orianna"}, "B": {"XinZhao", "Sylas"}},
    ]
    soft = [
        {"A": {"Vi", "Ahri"}, "B": {"Sejuani", "Azir"}},
        {"A": {"Sejuani", "Orianna"}, "B": {"Vi", "Sylas"}},
    ]
    none_mode = [
        {"A": {"Vi", "Ahri"}, "B": {"Sejuani", "Azir"}},
        {"A": {"Vi", "Orianna"}, "B": {"XinZhao", "Sylas"}},
    ]
    assert detect_fearless_variant(hard) == "HARD"
    assert detect_fearless_variant(soft) == "SOFT"
    assert detect_fearless_variant(none_mode) == "NONE"


def test_full_pipeline_on_synthetic_league() -> None:
    records = generate_synthetic_league(seed=42)
    store = AsOfStore(source_name="Synthetic Test")
    store.load_records(records)

    # 1. 10-point binary data gate passes all checks
    gate = store.validate()
    assert gate.passed_core_gate
    assert all(gate.checks.values()), f"Failed checks: {gate.checks}"

    # 2. As-of time-travel strictly prevents look-ahead leakage
    cutoff = datetime(2026, 11, 15, 0, 0, tzinfo=UTC)
    early_games = store.games(as_of=cutoff)
    assert not early_games.empty
    assert (early_games["started_at"] < cutoff).all()

    # 3. Pool profiling + Coach Scrim Override immediately expands viable pool
    own_b = profile_team_pools(store, "T_C9S")
    opp_b = profile_team_pools(store, "T_APX")
    jng_pid = own_b.players_by_role["JNG"].player_id
    ov = CoachOverride(player_id=jng_pid, character_id="Ivern", status="Pocket", confidence=5)
    own_with_ov = profile_team_pools(store, "T_C9S", overrides=[ov])
    assert "Ivern" in own_with_ov.players_by_role["JNG"].viable_champions

    # 4. Macro Dossier & Draft Link-Ups
    dossier = build_macro_dossier(store, "T_APX", own_bundle=own_b)
    assert dossier.total_games > 0
    assert len(dossier.side_stats) == 2
    assert len(dossier.objective_stats) >= 4

    # 5. Adversary Mode move (<500ms) & Held-Out Validation
    idx = ChampionIndex(store.champions()["character_id"].astype(str).tolist())
    state = SeriesState.new_series(Ruleset(fearless_mode="HARD", best_of=5), "T_C9S", "T_APX")
    style = learn_team_draft_style(store, "T_APX")
    coach = AdversaryCoach(style=style, beam_width=4)
    mv = coach.choose_move(state, idx, opp_b, own_b)
    assert mv is not None
    assert mv.action == "BAN"
    assert mv.elapsed_ms < 500.0

    val_rep = validate_adversary_hit_rate(store, max_series=3)
    assert val_rep.decisions_evaluated > 0

    # 6. Pool Burn Audit & League Fearless Insights
    insights = compute_league_fearless_insights(store)
    assert insights.hard_fearless_series_count >= 20
    assert insights.bo5_reaching_g4_plus >= 5

    bo5_id = str(store.series()[store.series()["best_of"] == 5].iloc[-1]["series_id"])
    audit = audit_series_pool_burn(store, bo5_id)
    assert audit.fearless_verified

    # 7. Prep Pack Markdown Export
    feas = evaluate_series_feasibility(own_b.viable_pools_by_role(), set(), remaining_games=5)
    plan = optimize_series_budget(own_b, opp_b, set(), start_game=1, total_games_to_plan=5)
    md = render_prep_pack_markdown(own_b, opp_b, dossier, feas, plan)
    assert "# Fearless Prep Pack:" in md
    assert "Opponent Macro Dossier" in md
