"""Pool Burn Audit & League Fearless Insights.

Strictly enforces all 7 defensible structural-regret rules from project docs §6.7:
1. Pools computed strictly as-of series start date (no look-ahead leakage).
2. Near-substitute c' existed in game g and was NOT used later in the series.
3. Later game k forced player off-pool/low-quality OR broke team series feasibility.
4. Saved champion c would have been available in game k (not picked by opp, not banned in k).
5. Opponent draft held fixed (explicitly disclosed).
6. Tested across 3 (eps, tau_low) settings -> 'robust' badge if >= 2/3 pass.
7. Strictly structural claims — NEVER 'would have won'.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import UTC

import numpy as np
from scipy.stats import beta as beta_dist

from fearless.domain.rules import ROLES, Role
from fearless.planner.feasibility import evaluate_series_feasibility
from fearless.profiler.pool_profiler import profile_team_pools
from fearless.store.as_of_store import AsOfStore


@dataclass(frozen=True, slots=True)
class StructuralRegretFlag:
    team_id: str
    team_name: str
    role: Role
    player_handle: str
    early_game: int
    spent_champion: str
    spent_quality: float
    substitute_champion: str
    substitute_quality: float
    late_game: int
    forced_champion: str
    forced_quality: float
    robust: bool
    settings_passed: int
    explanation: str


@dataclass(frozen=True, slots=True)
class SeriesAuditResult:
    series_id: str
    event: str
    team_a_name: str
    team_b_name: str
    games_played: int
    fearless_verified: bool
    regret_flags: tuple[StructuralRegretFlag, ...]
    disclaimer: str


@dataclass(frozen=True, slots=True)
class RoleDepletionPoint:
    game_number: int
    role: Role
    avg_remaining_viable: float
    off_pool_pick_rate: float
    sample_n: int


@dataclass(frozen=True, slots=True)
class LeagueFearlessInsights:
    hard_fearless_series_count: int
    bo5_reaching_g4_plus: int
    first_bottleneck_role_share: dict[Role, float]
    depletion_curve: tuple[RoleDepletionPoint, ...]
    infeasible_g5_win_rate: float | None
    infeasible_g5_n: int
    infeasible_g5_cri: tuple[float, float] | None
    headline_finding: str


def audit_series_pool_burn(store: AsOfStore, series_id: str) -> SeriesAuditResult:
    """Audit one real Hard Fearless series for statistically defensible structural regrets."""
    s_df = store.series()
    srow_df = s_df[s_df["series_id"] == series_id]
    if srow_df.empty:
        raise ValueError(f"Series {series_id!r} not found in store.")
    srow = srow_df.iloc[0]

    fearless_ok = str(srow["fearless_variant_detected"]) == "HARD"
    as_of_dt = srow["scheduled_start"].to_pydatetime()
    if as_of_dt.tzinfo is None:
        as_of_dt = as_of_dt.replace(tzinfo=UTC)

    team_a = str(srow["team_a_id"])
    team_b = str(srow["team_b_id"])
    bundle_a = profile_team_pools(store, team_a, as_of=as_of_dt)
    bundle_b = profile_team_pools(store, team_b, as_of=as_of_dt)
    bundles = {team_a: bundle_a, team_b: bundle_b}

    g_df = store.games()
    p_df = store.participants()
    d_df = store.draft_actions()

    sgames = g_df[g_df["series_id"] == series_id].sort_values("game_number")
    n_games = len(sgames)
    disclaimer = (
        "Structural audit only (pools strictly as-of series start; opponent draft held fixed; "
        "competitive data only — excludes private scrim pools; no causal win claims)."
    )

    if not fearless_ok or n_games < 3:
        return SeriesAuditResult(
            series_id=series_id,
            event=str(srow["event"]),
            team_a_name=bundle_a.team_name,
            team_b_name=bundle_b.team_name,
            games_played=n_games,
            fearless_verified=fearless_ok,
            regret_flags=(),
            disclaimer=disclaimer,
        )

    # Collect per-game picks, bans, and cumulative locked champions
    game_picks: dict[int, dict[tuple[str, Role], str]] = {}
    game_opp_picks: dict[int, dict[str, set[str]]] = {}
    game_bans: dict[int, set[str]] = {}
    locked_before_game: dict[int, set[str]] = {}
    all_used_in_series: set[str] = set()

    running_locked: set[str] = set()
    for _, grow in sgames.iterrows():
        gnum = int(grow["game_number"])
        gid = str(grow["game_id"])
        locked_before_game[gnum] = set(running_locked)
        gp = p_df[p_df["game_id"] == gid]
        gd = d_df[d_df["game_id"] == gid]

        game_picks[gnum] = {}
        game_opp_picks[gnum] = {team_a: set(), team_b: set()}
        for _, prow in gp.iterrows():
            tid = str(prow["team_id"])
            role: Role = prow["position"]
            cid = str(prow["character_id"])
            game_picks[gnum][(tid, role)] = cid
            opp = team_b if tid == team_a else team_a
            game_opp_picks[gnum][opp].add(cid)
            running_locked.add(cid)
            all_used_in_series.add(cid)
        game_bans[gnum] = set(gd[gd["action"] == "BAN"]["character_id"].astype(str))

    # 3 robustness threshold pairs: (eps_substitute_gap, tau_low_quality)
    threshold_grid = [(0.15, 0.40), (0.22, 0.50), (0.30, 0.55)]
    flags: list[StructuralRegretFlag] = []

    for tid in (team_a, team_b):
        bundle = bundles[tid]
        for role in ROLES:
            prof = bundle.players_by_role.get(role)
            if prof is None:
                continue
            q_map = prof.quality_map

            # Check late games (k >= 3) where player landed on a low-quality / off-pool pick
            for late_g in range(3, n_games + 1):
                forced_c = game_picks[late_g].get((tid, role))
                if not forced_c:
                    continue
                forced_q = q_map.get(forced_c, 0.0)

                best_flag: StructuralRegretFlag | None = None
                for early_g in range(1, late_g):
                    spent_c = game_picks[early_g].get((tid, role))
                    if not spent_c:
                        continue
                    spent_q = q_map.get(spent_c, 0.0)
                    if spent_q <= forced_q + 0.15:
                        continue

                    # Rule 4: spent_c must NOT have been picked by opp before late_g or banned in late_g
                    opp_took_before = any(spent_c in game_opp_picks[g][tid] for g in range(1, late_g))
                    if opp_took_before or spent_c in game_bans[late_g]:
                        continue

                    # Rule 2: find best near-substitute c' available in early_g & never used later
                    unavail_early = locked_before_game[early_g] | game_bans[early_g]
                    candidates = [
                        (c_alt, q_map.get(c_alt, 0.0))
                        for c_alt in prof.viable_champions
                        if c_alt != spent_c
                        and c_alt not in unavail_early
                        and c_alt not in all_used_in_series
                    ]
                    if not candidates:
                        continue
                    sub_c, sub_q = max(candidates, key=lambda kv: kv[1])

                    # Rule 6: check how many of the 3 (eps, tau_low) settings trigger
                    passed = sum(
                        1
                        for eps, tau_low in threshold_grid
                        if (sub_q >= spent_q - eps) and (forced_q < tau_low)
                    )
                    if passed >= 1:
                        cand_flag = StructuralRegretFlag(
                            team_id=tid,
                            team_name=bundle.team_name,
                            role=role,
                            player_handle=prof.handle,
                            early_game=early_g,
                            spent_champion=spent_c,
                            spent_quality=round(spent_q, 2),
                            substitute_champion=sub_c,
                            substitute_quality=round(sub_q, 2),
                            late_game=late_g,
                            forced_champion=forced_c,
                            forced_quality=round(forced_q, 2),
                            robust=passed >= 2,
                            settings_passed=passed,
                            explanation=(
                                f"In Game {early_g}, {prof.handle} ({role}) spent {spent_c} (quality {spent_q:.2f}) "
                                f"while unused substitute {sub_c} (quality {sub_q:.2f}) was open. "
                                f"By Game {late_g}, {prof.handle} dropped to {forced_c} (quality {forced_q:.2f}); "
                                f"{spent_c} was neither opponent-picked nor banned in Game {late_g}."
                            ),
                        )
                        if best_flag is None or cand_flag.settings_passed > best_flag.settings_passed:
                            best_flag = cand_flag

                if best_flag is not None:
                    flags.append(best_flag)

    flags.sort(key=lambda f: (f.robust, f.spent_quality - f.forced_quality), reverse=True)
    return SeriesAuditResult(
        series_id=series_id,
        event=str(srow["event"]),
        team_a_name=bundle_a.team_name,
        team_b_name=bundle_b.team_name,
        games_played=n_games,
        fearless_verified=True,
        regret_flags=tuple(flags),
        disclaimer=disclaimer,
    )


def compute_league_fearless_insights(store: AsOfStore) -> LeagueFearlessInsights:
    """Aggregate Fearless pool depletion curves and bottleneck frequencies across the league."""
    s_df = store.series()
    g_df = store.games()
    p_df = store.participants()

    hard_s = s_df[(s_df["fearless_variant_detected"] == "HARD") & (s_df["best_of"] >= 3)].sort_values(
        "scheduled_start"
    )
    if hard_s.empty:
        return LeagueFearlessInsights(0, 0, {r: 0.0 for r in ROLES}, (), None, 0, None, "No Hard Fearless series.")

    rem_counts: dict[tuple[int, Role], list[int]] = defaultdict(list)
    off_pool_flags: dict[tuple[int, Role], list[int]] = defaultdict(list)
    first_bn_counter: Counter[Role] = Counter()
    bo5_g4_plus = 0
    infeas_g5_wins = 0
    infeas_g5_total = 0

    # Skip earliest 15% of series so teams have warm as-of histories
    warm_start = max(0, len(hard_s) // 6)
    for _, srow in hard_s.iloc[warm_start:].iterrows():
        sid = str(srow["series_id"])
        as_of_dt = srow["scheduled_start"].to_pydatetime()
        if as_of_dt.tzinfo is None:
            as_of_dt = as_of_dt.replace(tzinfo=UTC)

        team_a = str(srow["team_a_id"])
        team_b = str(srow["team_b_id"])
        bundles = {
            team_a: profile_team_pools(store, team_a, as_of=as_of_dt),
            team_b: profile_team_pools(store, team_b, as_of=as_of_dt),
        }

        sgames = g_df[g_df["series_id"] == sid].sort_values("game_number")
        if int(srow["best_of"]) == 5 and len(sgames) >= 4:
            bo5_g4_plus += 1

        locked: set[str] = set()
        recorded_first_bn: set[str] = set()

        for _, grow in sgames.iterrows():
            gnum = int(grow["game_number"])
            gid = str(grow["game_id"])
            gp = p_df[p_df["game_id"] == gid]
            rem_g = max(1, int(srow["best_of"]) - gnum + 1)

            for tid in (team_a, team_b):
                b = bundles[tid]
                pools = b.viable_pools_by_role()
                feas = evaluate_series_feasibility(pools, locked, rem_g)

                if gnum == 5 and not feas.feasible:
                    infeas_g5_total += 1
                    if str(grow["winner_team_id"]) == tid:
                        infeas_g5_wins += 1

                if tid not in recorded_first_bn:
                    tight_roles = [r for r, sl in feas.role_slack.items() if sl <= 0]
                    if tight_roles:
                        first_bn_counter[tight_roles[0]] += 1
                        recorded_first_bn.add(tid)

                for r in ROLES:
                    avail = len(pools.get(r, set()) - locked)
                    rem_counts[(gnum, r)].append(avail)

            for _, prow in gp.iterrows():
                tid = str(prow["team_id"])
                r: Role = prow["position"]
                cid = str(prow["character_id"])
                b = bundles.get(tid)
                if b and r in b.players_by_role:
                    is_off = 1 if cid not in b.players_by_role[r].viable_champions else 0
                    off_pool_flags[(gnum, r)].append(is_off)
                locked.add(cid)

    curve: list[RoleDepletionPoint] = []
    for gnum in range(1, 6):
        for r in ROLES:
            vals = rem_counts.get((gnum, r), [])
            if not vals:
                continue
            offs = off_pool_flags.get((gnum, r), [])
            curve.append(
                RoleDepletionPoint(
                    game_number=gnum,
                    role=r,
                    avg_remaining_viable=round(float(np.mean(vals)), 2),
                    off_pool_pick_rate=round(float(np.mean(offs)), 3) if offs else 0.0,
                    sample_n=len(vals),
                )
            )

    tot_bn = sum(first_bn_counter.values()) or 1
    bn_share = {r: round(first_bn_counter.get(r, 0) / tot_bn, 3) for r in ROLES}
    top_bn_role = max(bn_share.items(), key=lambda kv: kv[1])[0]

    g5_wr: float | None = None
    g5_cri: tuple[float, float] | None = None
    if infeas_g5_total > 0:
        g5_wr = round(infeas_g5_wins / infeas_g5_total, 3)
        lo, hi = beta_dist.ppf([0.10, 0.90], infeas_g5_wins + 1.0, (infeas_g5_total - infeas_g5_wins) + 1.0)
        g5_cri = (round(float(lo), 3), round(float(hi), 3))

    headline = (
        f"Across {len(hard_s)} Hard Fearless series ({bo5_g4_plus} Bo5s reaching Game 4+), "
        f"{top_bn_role} was the first role to hit zero slack in {bn_share[top_bn_role]:.0%} of bottlenecks."
    )

    return LeagueFearlessInsights(
        hard_fearless_series_count=len(hard_s),
        bo5_reaching_g4_plus=bo5_g4_plus,
        first_bottleneck_role_share=bn_share,
        depletion_curve=tuple(curve),
        infeasible_g5_win_rate=g5_wr,
        infeasible_g5_n=infeas_g5_total,
        infeasible_g5_cri=g5_cri,
        headline_finding=headline,
    )
