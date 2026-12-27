"""Series Budget Optimizer using SciPy MILP (Mixed-Integer Linear Programming).

Answers the pre-series coaching question:
  "Which comfort champions should we SPEND in Game 1-2, and which should we PROTECT for Games 4-5?"
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

from fearless.domain.rules import ROLES, Role
from fearless.profiler.pool_profiler import TeamPoolBundle

BudgetScenario = Literal["Balanced", "Must-Win Next Game", "Protect Game 5"]


@dataclass(frozen=True, slots=True)
class BudgetAssignment:
    game_number: int
    role: Role
    character_id: str
    quality: float
    availability_prob: float


@dataclass(frozen=True, slots=True)
class BudgetPlan:
    feasible: bool
    scenario: BudgetScenario
    objective_value: float
    assignments: tuple[BudgetAssignment, ...]
    spend_early: tuple[str, ...]
    protect_late: tuple[str, ...]
    flex_reserves: tuple[str, ...]
    note: str


def optimize_series_budget(
    own_bundle: TeamPoolBundle,
    opp_bundle: TeamPoolBundle | None,
    locked_champions: set[str],
    start_game: int,
    total_games_to_plan: int,
    scenario: BudgetScenario = "Balanced",
) -> BudgetPlan:
    """Solve the multi-game Fearless champion allocation integer program."""
    g_count = max(1, total_games_to_plan)
    game_nums = list(range(start_game, start_game + g_count))

    # Game weights by scenario preset
    if scenario == "Must-Win Next Game":
        w_game = [1.45 if i == 0 else max(0.75, 1.0 - 0.1 * i) for i in range(g_count)]
    elif scenario == "Protect Game 5":
        w_game = [0.85 + 0.15 * i for i in range(g_count)]
    else:
        w_game = [1.0 for _ in range(g_count)]

    viable_by_role = own_bundle.viable_pools_by_role()
    qual_by_role = own_bundle.quality_by_role()
    opp_deny_1g = opp_bundle.opponent_deny_probs(1) if opp_bundle is not None else {}

    # Build variable index: (c, g_idx, role)
    vars_meta: list[tuple[str, int, Role, float, float]] = []
    for g_idx in range(g_count):
        for role in ROLES:
            cands = sorted(viable_by_role.get(role, set()) - locked_champions)
            for c in cands:
                q = max(0.1, qual_by_role.get(role, {}).get(c, 0.5))
                p_deny = opp_deny_1g.get(c, 0.0)
                avail = float((1.0 - p_deny) ** g_idx)
                vars_meta.append((c, g_idx, role, q, avail))

    n_vars = len(vars_meta)
    if n_vars == 0:
        return BudgetPlan(False, scenario, 0.0, (), (), (), (), "No viable champions available.")

    # Objective: maximize sum(w_g * avail * quality * x) -> minimize negative
    c_obj = np.array(
        [-(w_game[g_idx] * avail * q) for (_, g_idx, _, q, avail) in vars_meta],
        dtype=float,
    )

    # Constraints:
    # 1) Exactly 1 champion per (game, role): sum_c x[c, g, r] == 1
    # 2) Fearless: each champion used at most once across all (g, r): sum_{g,r} x[c, g, r] <= 1
    slot_keys = [(g_idx, r) for g_idx in range(g_count) for r in ROLES]
    slot_idx_map = {k: i for i, k in enumerate(slot_keys)}
    unique_champs = sorted({v[0] for v in vars_meta})
    champ_idx_map = {c: i for i, c in enumerate(unique_champs)}

    n_slot_rows = len(slot_keys)
    n_champ_rows = len(unique_champs)
    A = np.zeros((n_slot_rows + n_champ_rows, n_vars), dtype=float)
    lb = np.zeros(n_slot_rows + n_champ_rows, dtype=float)
    ub = np.zeros(n_slot_rows + n_champ_rows, dtype=float)

    for j, (c, g_idx, role, _, _) in enumerate(vars_meta):
        A[slot_idx_map[(g_idx, role)], j] = 1.0
        A[n_slot_rows + champ_idx_map[c], j] = 1.0

    # Equality == 1 for (game, role) slots
    lb[:n_slot_rows] = 1.0
    ub[:n_slot_rows] = 1.0
    # Inequality <= 1 for each champion
    lb[n_slot_rows:] = 0.0
    ub[n_slot_rows:] = 1.0

    res = milp(
        c=c_obj,
        integrality=np.ones(n_vars, dtype=int),
        bounds=Bounds(0.0, 1.0),
        constraints=LinearConstraint(A, lb, ub),
    )

    if not res.success or res.x is None:
        return BudgetPlan(
            feasible=False,
            scenario=scenario,
            objective_value=0.0,
            assignments=(),
            spend_early=(),
            protect_late=(),
            flex_reserves=(),
            note="No Fearless-feasible allocation exists for the remaining games with current viable pools.",
        )

    assignments: list[BudgetAssignment] = []
    for j, val in enumerate(res.x):
        if val > 0.5:
            c, g_idx, role, q, avail = vars_meta[j]
            assignments.append(
                BudgetAssignment(
                    game_number=game_nums[g_idx],
                    role=role,
                    character_id=c,
                    quality=round(q, 3),
                    availability_prob=round(avail, 3),
                )
            )
    assignments.sort(key=lambda a: (a.game_number, ROLES.index(a.role)))

    early_cutoff = start_game + max(0, (g_count // 2) - 1)
    spend_early = tuple(a.character_id for a in assignments if a.game_number <= early_cutoff)
    protect_late = tuple(a.character_id for a in assignments if a.game_number > early_cutoff)

    # Flex reserves: assigned champions that are viable in 2+ roles on this roster
    champ_role_count: dict[str, int] = {}
    for r in ROLES:
        for c in viable_by_role.get(r, set()):
            champ_role_count[c] = champ_role_count.get(c, 0) + 1
    flex_reserves = tuple(
        sorted({a.character_id for a in assignments if champ_role_count.get(a.character_id, 0) >= 2})
    )

    return BudgetPlan(
        feasible=True,
        scenario=scenario,
        objective_value=round(float(-res.fun), 3),
        assignments=tuple(assignments),
        spend_early=spend_early,
        protect_late=protect_late,
        flex_reserves=flex_reserves,
        note=f"Optimal Fearless budget across {g_count} remaining game(s) under '{scenario}' weights.",
    )
