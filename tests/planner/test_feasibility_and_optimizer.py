"""Unit tests for Max-Flow Series Feasibility, Hall Bottlenecks, Ban-Out Risk & MILP Optimizer."""

from __future__ import annotations

from datetime import UTC, datetime

from fearless.domain.rules import ROLES, ChampionIndex, Role, Ruleset, SeriesState
from fearless.planner.budget_optimizer import optimize_series_budget
from fearless.planner.feasibility import evaluate_series_feasibility, score_candidates
from fearless.profiler.pool_profiler import ChampionProfileEntry, PlayerPoolProfile, TeamPoolBundle


def test_max_flow_catches_flex_double_counting_hall_violation() -> None:
    """TOP and JNG share the exact same 3 flex champions for 2 remaining games (need 4 slots -> INFEASIBLE!)."""
    pools: dict[Role, set[str]] = {
        "TOP": {"Poppy", "Gragas", "Aurora"},
        "JNG": {"Poppy", "Gragas", "Aurora"},
        "MID": {"Azir", "Orianna", "Ahri", "Sylas"},
        "BOT": {"Varus", "Kalista", "Ashe", "Kaisa"},
        "SUP": {"Rell", "Nautilus", "Rakan", "Alistar"},
    }
    res = evaluate_series_feasibility(pools, locked_champions=set(), remaining_games=2)
    assert not res.feasible
    assert res.max_assignable_slots == 9  # 3 from TOP+JNG + 2+2+2 = 9 < 10
    assert res.role_slack["TOP"] == -1
    assert res.role_slack["JNG"] == -1
    assert res.role_slack["MID"] == 2
    assert any(set(v.roles) == {"TOP", "JNG"} and v.margin == -1 for v in res.hall_violations)


def test_feasibility_is_monotonic_when_locking_more_champions() -> None:
    pools: dict[Role, set[str]] = {
        "TOP": {"KSante", "Rumble", "Gnar", "Poppy"},
        "JNG": {"Vi", "Sejuani", "Maokai", "Poppy"},
        "MID": {"Azir", "Orianna", "Ahri", "Sylas"},
        "BOT": {"Varus", "Kalista", "Ashe", "Kaisa"},
        "SUP": {"Rell", "Nautilus", "Rakan", "Alistar"},
    }
    base = evaluate_series_feasibility(pools, locked_champions=set(), remaining_games=3)
    after = evaluate_series_feasibility(pools, locked_champions={"Poppy", "Vi"}, remaining_games=3)
    assert after.max_assignable_slots <= base.max_assignable_slots
    for r in ROLES:
        assert after.role_slack[r] <= base.role_slack[r]


def _make_dummy_bundle(team_id: str, pools: dict[Role, set[str]]) -> TeamPoolBundle:
    players = {}
    for r in ROLES:
        entries = tuple(
            ChampionProfileEntry(c, c, 5, 3, 4.0, 0.85, 0.4, 0.55, 0.45, 0.65, True, "GRID")
            for c in sorted(pools[r])
        )
        players[r] = PlayerPoolProfile(
            player_id=f"P_{team_id}_{r}",
            handle=f"{team_id}_{r}",
            team_id=team_id,
            role=r,
            entries=entries,
            viable_champions=frozenset(pools[r]),
            quality_map={c: 0.85 for c in pools[r]},
            pick_share_map={c: 0.2 for c in pools[r]},
        )
    return TeamPoolBundle(team_id, team_id, datetime.now(UTC), 60.0, "test", players)


def test_ban_scoring_has_zero_series_slack_impact() -> None:
    pools: dict[Role, set[str]] = {
        "TOP": {"KSante", "Rumble", "Gnar", "Jax", "Ornn"},
        "JNG": {"Vi", "Sejuani", "Maokai", "XinZhao", "Wukong"},
        "MID": {"Azir", "Orianna", "Ahri", "Sylas", "Yone"},
        "BOT": {"Varus", "Kalista", "Ashe", "Kaisa", "Ezreal"},
        "SUP": {"Rell", "Nautilus", "Rakan", "Alistar", "Leona"},
    }
    all_c = set().union(*pools.values())
    idx = ChampionIndex(all_c)
    bundle_a = _make_dummy_bundle("A", pools)
    bundle_b = _make_dummy_bundle("B", pools)
    state = SeriesState.new_series(Ruleset(fearless_mode="HARD", best_of=5), "A", "B")

    # Step 0 is BAN_1 for team A
    bans = score_candidates(state, idx, bundle_a, bundle_b, top_n=5)
    assert bans
    for b in bans:
        assert b.action == "BAN"
        assert b.own_slack_delta == 0.0
        assert b.opp_slack_delta == 0.0
        assert not b.breaks_own_feasibility


def test_milp_budget_optimizer_enforces_fearless_uniqueness() -> None:
    pools: dict[Role, set[str]] = {
        "TOP": {"KSante", "Rumble", "Gnar", "Jax", "Ornn", "Poppy"},
        "JNG": {"Vi", "Sejuani", "Maokai", "XinZhao", "Wukong", "Poppy"},
        "MID": {"Azir", "Orianna", "Ahri", "Sylas", "Yone", "Galio"},
        "BOT": {"Varus", "Kalista", "Ashe", "Kaisa", "Ezreal", "Xayah"},
        "SUP": {"Rell", "Nautilus", "Rakan", "Alistar", "Leona", "Galio"},
    }
    own_b = _make_dummy_bundle("A", pools)
    opp_b = _make_dummy_bundle("B", pools)
    plan = optimize_series_budget(own_b, opp_b, locked_champions=set(), start_game=1, total_games_to_plan=5)
    assert plan.feasible
    assert len(plan.assignments) == 25  # 5 games * 5 roles
    # Every champion used at most ONCE across all 5 games!
    used = [a.character_id for a in plan.assignments]
    assert len(used) == len(set(used))
