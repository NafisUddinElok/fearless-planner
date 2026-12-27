"""Exact Series Feasibility Engine (Max-Flow), Ban-Out Risk & Candidate Pick/Ban Scoring.

Solves: "Given locked champions L and G remaining games, can this team still field
5 distinct viable champions in every remaining game without reusing any champion?"
Handles flex champions exactly via NetworkX maximum flow and Hall's Marriage Theorem.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import networkx as nx

from fearless.domain.rules import ROLES, ChampionIndex, Role, SeriesState
from fearless.profiler.pool_profiler import TeamPoolBundle


@dataclass(frozen=True, slots=True)
class HallBottleneck:
    roles: tuple[Role, ...]
    available_champions: int
    required_slots: int
    margin: int

    @property
    def explanation(self) -> str:
        role_str = " + ".join(self.roles)
        if self.margin < 0:
            return (
                f"INFEASIBLE: {role_str} share only {self.available_champions} viable champions "
                f"for {self.required_slots} remaining slots (short by {-self.margin})."
            )
        return (
            f"Tightest bottleneck: {role_str} share {self.available_champions} viable champions "
            f"for {self.required_slots} remaining slots (slack +{self.margin})."
        )


@dataclass(frozen=True, slots=True)
class FeasibilityResult:
    remaining_games: int
    required_total_slots: int
    max_assignable_slots: int
    feasible: bool
    role_slack: dict[Role, int]
    expected_role_slack: dict[Role, float]
    tightest_bottleneck: HallBottleneck
    hall_violations: tuple[HallBottleneck, ...]


@dataclass(frozen=True, slots=True)
class BanOutRisk:
    role: Role
    player_handle: str
    available_now: int
    opponent_bans_remaining: int
    at_risk: bool
    available_champions: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class CandidateScore:
    character_id: str
    action: str
    total_score: float
    this_game_quality: float
    own_slack_delta: float
    opp_slack_delta: float
    breaks_own_feasibility: bool
    breaks_opp_feasibility: bool
    best_role: Role | None
    rationale: str


def evaluate_series_feasibility(
    viable_pools: dict[Role, set[str]],
    locked_champions: set[str],
    remaining_games: int,
    opponent_deny_probs: dict[str, float] | None = None,
) -> FeasibilityResult:
    """Exact max-flow series feasibility and Hall-subset slack analysis.

    Graph:
      SOURCE -> champ c (cap 1) for every c in union(viable_pools) - locked_champions
      champ c -> role r (cap 1) for every c in viable_pools[r] - locked_champions
      role r -> SINK (cap G)
    """
    g = max(0, remaining_games)
    req_total = 5 * g
    if g == 0:
        zero_slack = {r: 0 for r in ROLES}
        zero_exp = {r: 0.0 for r in ROLES}
        bn = HallBottleneck(roles=ROLES, available_champions=0, required_slots=0, margin=0)
        return FeasibilityResult(0, 0, 0, True, zero_slack, zero_exp, bn, ())

    avail_by_role: dict[Role, set[str]] = {
        r: set(viable_pools.get(r, set())) - locked_champions for r in ROLES
    }
    all_avail: set[str] = set().union(*avail_by_role.values())

    graph = nx.DiGraph()
    source, sink = "__SRC__", "__SNK__"
    graph.add_node(source)
    graph.add_node(sink)
    for c in all_avail:
        graph.add_edge(source, f"c:{c}", capacity=1)
    for r in ROLES:
        graph.add_edge(f"r:{r}", sink, capacity=g)
        for c in avail_by_role[r]:
            graph.add_edge(f"c:{c}", f"r:{r}", capacity=1)

    flow_val, _ = nx.maximum_flow(graph, source, sink)
    feasible = flow_val == req_total

    # Find connected components of roles via shared champions so disjoint roles
    # don't inherit another component's deficit in `role_slack[r]`.
    role_adj: dict[Role, set[Role]] = {r: {r} for r in ROLES}
    for r1, r2 in combinations(ROLES, 2):
        if avail_by_role[r1] & avail_by_role[r2]:
            role_adj[r1].add(r2)
            role_adj[r2].add(r1)

    role_component: dict[Role, frozenset[Role]] = {}
    for r in ROLES:
        if r in role_component:
            continue
        comp: set[Role] = set()
        stack = [r]
        while stack:
            cur = stack.pop()
            if cur not in comp:
                comp.add(cur)
                stack.extend(role_adj[cur] - comp)
        frozen_comp = frozenset(comp)
        for member in frozen_comp:
            role_component[member] = frozen_comp

    # Exact Hall subset margins across connected role subsets (at most 31 subsets total)
    subset_bottlenecks: list[HallBottleneck] = []
    role_slack: dict[Role, int] = {r: 999 for r in ROLES}

    for size in range(1, len(ROLES) + 1):
        for subset in combinations(ROLES, size):
            union_c = set().union(*(avail_by_role[r] for r in subset))
            req = g * size
            margin = len(union_c) - req
            bn = HallBottleneck(
                roles=subset,
                available_champions=len(union_c),
                required_slots=req,
                margin=margin,
            )
            subset_bottlenecks.append(bn)
            # Only attribute subset margin to role `r` if all roles in `subset` share a component with `r`
            subset_set = set(subset)
            for r in subset:
                if subset_set.issubset(role_component[r]) and margin < role_slack[r]:
                    role_slack[r] = margin

    violations = tuple(
        sorted((b for b in subset_bottlenecks if b.margin < 0), key=lambda b: (b.margin, len(b.roles)))
    )
    tightest = min(subset_bottlenecks, key=lambda b: (b.margin, len(b.roles)))

    deny_map = opponent_deny_probs or {}
    expected_slack: dict[Role, float] = {}
    for r in ROLES:
        exp_loss = sum(deny_map.get(c, 0.0) for c in avail_by_role[r])
        expected_slack[r] = round(role_slack[r] - exp_loss, 2)

    return FeasibilityResult(
        remaining_games=g,
        required_total_slots=req_total,
        max_assignable_slots=int(flow_val),
        feasible=feasible,
        role_slack=role_slack,
        expected_role_slack=expected_slack,
        tightest_bottleneck=tightest,
        hall_violations=violations,
    )


def evaluate_ban_out_risk(
    state: SeriesState,
    champ_index: ChampionIndex,
    team_bundle: TeamPoolBundle,
) -> list[BanOutRisk]:
    """Within-game Ban-Out Risk: can opponent's remaining bans eliminate a player's pool this game?"""
    opp_id = state.opponent_of(team_bundle.team_id)
    opp_bans_left = state.current_game.remaining_bans_for(opp_id)
    unavail = set(champ_index.ids_from_mask(state.unavailable_mask_for(team_bundle.team_id)))

    risks: list[BanOutRisk] = []
    for role in ROLES:
        prof = team_bundle.players_by_role.get(role)
        if prof is None:
            continue
        avail_now = sorted(prof.viable_champions - unavail)
        at_risk = opp_bans_left > 0 and len(avail_now) <= opp_bans_left
        risks.append(
            BanOutRisk(
                role=role,
                player_handle=prof.handle,
                available_now=len(avail_now),
                opponent_bans_remaining=opp_bans_left,
                at_risk=at_risk,
                available_champions=tuple(avail_now),
            )
        )
    return risks


def _aggregate_slack_penalty(role_slack: dict[Role, int]) -> float:
    """Convex penalty on thin slack: phi(s) = max(0, 2 - s)^2."""
    return float(sum(max(0, 2 - s) ** 2 for s in role_slack.values()))


def score_candidates(
    state: SeriesState,
    champ_index: ChampionIndex,
    acting_bundle: TeamPoolBundle,
    opp_bundle: TeamPoolBundle,
    top_n: int = 12,
    aggression: float = 0.5,
) -> list[CandidateScore]:
    """Score candidate picks or bans with strict domain separation between pick and ban levers.

    - PICK: affects this-game quality AND locks the champion across future games (series slack).
    - BAN: affects ONLY this-game opponent quality (bans reset next game; zero series slack impact).
    """
    slot = state.current_game.current_slot
    if slot is None or state.is_series_over:
        return []

    acting_id = acting_bundle.team_id
    unavail_mask = state.unavailable_mask_for(acting_id)
    unavail_ids = set(champ_index.ids_from_mask(unavail_mask))

    own_pools = acting_bundle.viable_pools_by_role()
    opp_pools = opp_bundle.viable_pools_by_role()
    own_qual = acting_bundle.quality_by_role()
    opp_qual = opp_bundle.quality_by_role()

    # Candidate universe: union of both teams' known pools minus unavailable
    cand_ids = (
        set().union(*own_pools.values(), *opp_pools.values())
        | set().union(*(set(q.keys()) for q in own_qual.values()))
        | set().union(*(set(q.keys()) for q in opp_qual.values()))
    ) - unavail_ids

    if slot.action == "BAN":
        # Bans target opponent's THIS-GAME comfort & ban-out pressure (zero series lockout effect!)
        opp_unavail = set(champ_index.ids_from_mask(state.unavailable_mask_for(opp_bundle.team_id)))
        scored_bans: list[CandidateScore] = []
        for cid in cand_ids:
            best_r: Role | None = None
            best_opp_q = 0.0
            ban_out_bonus = 0.0
            for r in ROLES:
                q = opp_qual.get(r, {}).get(cid, 0.0)
                if q > best_opp_q:
                    best_opp_q = q
                    best_r = r
                if cid in opp_pools.get(r, set()):
                    rem_this_game = len(opp_pools[r] - opp_unavail)
                    if rem_this_game <= 3:
                        ban_out_bonus = max(ban_out_bonus, 0.35 * (4 - rem_this_game))
            total = best_opp_q + ban_out_bonus
            if total <= 0:
                continue
            rationale = (
                f"Banning {cid} strips opponent's {best_r or 'flex'} comfort for this game "
                f"(quality {best_opp_q:.2f}; bans reset next game)."
            )
            if ban_out_bonus > 0 and best_r:
                rationale += f" Pushes opponent {best_r} toward a single-game ban-out."
            scored_bans.append(
                CandidateScore(
                    character_id=cid,
                    action="BAN",
                    total_score=round(total, 3),
                    this_game_quality=round(best_opp_q, 3),
                    own_slack_delta=0.0,
                    opp_slack_delta=0.0,
                    breaks_own_feasibility=False,
                    breaks_opp_feasibility=False,
                    best_role=best_r,
                    rationale=rationale,
                )
            )
        scored_bans.sort(key=lambda s: s.total_score, reverse=True)
        return scored_bans[:top_n]

    # PICK scoring: includes future games' Fearless lockout impact!
    # Future games remaining AFTER current game finishes:
    future_g = max(0, state.max_remaining_games - 1)
    own_locked_now = set(champ_index.ids_from_mask(state.locked_mask_for(acting_id))) | set(
        champ_index.ids_from_mask(state.current_game.all_picked_mask)
    )
    opp_locked_now = set(champ_index.ids_from_mask(state.locked_mask_for(opp_bundle.team_id))) | set(
        champ_index.ids_from_mask(state.current_game.all_picked_mask)
    )

    base_own = evaluate_series_feasibility(own_pools, own_locked_now, future_g)
    base_opp = evaluate_series_feasibility(opp_pools, opp_locked_now, future_g)
    base_own_pen = _aggregate_slack_penalty(base_own.role_slack)
    base_opp_pen = _aggregate_slack_penalty(base_opp.role_slack)

    scored_picks: list[CandidateScore] = []
    for cid in cand_ids:
        best_r = None
        best_q = 0.0
        for r in ROLES:
            q = own_qual.get(r, {}).get(cid, 0.0)
            if q > best_q:
                best_q = q
                best_r = r
        if best_q <= 0.05:
            continue

        # Under HARD Fearless, picking `cid` locks it for BOTH teams in future games.
        # Under SOFT Fearless, it locks only for the picking team.
        next_own_locked = own_locked_now | {cid} if state.ruleset.fearless_mode != "NONE" else own_locked_now
        next_opp_locked = opp_locked_now | {cid} if state.ruleset.fearless_mode == "HARD" else opp_locked_now

        after_own = evaluate_series_feasibility(own_pools, next_own_locked, future_g)
        after_opp = evaluate_series_feasibility(opp_pools, next_opp_locked, future_g)

        own_pen_delta = _aggregate_slack_penalty(after_own.role_slack) - base_own_pen
        opp_pen_delta = _aggregate_slack_penalty(after_opp.role_slack) - base_opp_pen

        # Negative own_slack_delta means we hurt our own future slack; positive opp_slack_delta means we pinched opponent
        own_slack_term = -0.25 * own_pen_delta
        opp_slack_term = 0.25 * (0.5 + aggression) * opp_pen_delta
        breaks_own = base_own.feasible and not after_own.feasible
        breaks_opp = base_opp.feasible and not after_opp.feasible

        total = best_q + own_slack_term + opp_slack_term - (1.5 if breaks_own else 0.0)
        parts = [f"Comfort quality {best_q:.2f} ({best_r})."]
        if breaks_own:
            parts.append(f"WARNING: Makes future games infeasible ({after_own.tightest_bottleneck.explanation})")
        elif own_pen_delta > 0:
            parts.append(f"Reduces own future slack (penalty +{own_pen_delta:.1f}).")
        if breaks_opp:
            parts.append("Series denial: forces opponent into infeasible late-series pool!")
        elif opp_pen_delta > 0:
            parts.append(f"Denies opponent series pool (pinch +{opp_pen_delta:.1f}).")

        scored_picks.append(
            CandidateScore(
                character_id=cid,
                action="PICK",
                total_score=round(total, 3),
                this_game_quality=round(best_q, 3),
                own_slack_delta=round(own_slack_term, 3),
                opp_slack_delta=round(opp_slack_term, 3),
                breaks_own_feasibility=breaks_own,
                breaks_opp_feasibility=breaks_opp,
                best_role=best_r,
                rationale=" ".join(parts),
            )
        )

    scored_picks.sort(key=lambda s: s.total_score, reverse=True)
    return scored_picks[:top_n]
