# AI-Powered Workflow Story — Building Fearless Planner with PyCharm & Junie

> **Bonus Prize Entry:** Best AI-Powered Workflow Story (\$1,000) — Cloud9 x JetBrains: Sky's The Limit Hackathon 2026–2027

## 1. Spec-First Collaboration (`.junie/guidelines.md`)
Instead of prompting an AI agent ad-hoc, we maintained [`.junie/guidelines.md`](./.junie/guidelines.md) from Day 1 as a living architectural contract:
- Exact 20-step tournament draft order (`BAN_1`, `PICK_1`, `BAN_2`, `PICK_2`)
- Hard vs. Soft Fearless invariants (**bans reset every game; only picks lock**)
- Performance contract: Pydantic v2 strictly at ingestion boundaries, frozen dataclasses + Python `int` bitmasks inside `domain/` and `adversary/`
- Zero-GRID-commit compliance rule enforced by `tests/compliance/test_no_grid_data_leaked.py`

## 2. How PyCharm + Junie Accelerated Each Layer

| Engineering Task | Delegated to Junie / AI Agent | Human Review & IDE Verification | Outcome |
|---|---|---|---|
| **GRID `.jsonl.zst` Streaming Parser** | Scaffolded `zstandard` + `orjson` envelope parser with `!` rollback reversal and `(title == 'lol', id)` joins | Verified edge cases in PyCharm debugger against `meta/games.csv` `session_valid` flags | Clean, streaming ingestion with zero memory spikes |
| **Bitset `SeriesState` & 20-Step Order** | Refactored draft state into immutable `int` bitmasks | Ran PyCharm pytest + coverage runner | Sub-millisecond transitions for 2-ply beam search |
| **Max-Flow Feasibility & MILP Optimizer** | Implemented NetworkX max-flow + 31-subset Hall bottleneck detector + `scipy.optimize.milp` | Hand-crafted flex-champion double-counting unit tests (`TOP` + `JNG` sharing 3 champs for 2 games) | Exact mathematical proof of infeasibility |
| **Streamlit War Room UI** | Scaffolded 4-tab layout (Prep, Stage Day, Audit, Overrides) | Tuned custom CSS and 1-click Prep Pack export using PyCharm Run Configurations | Clean, judge-ready UI with zero Riot artwork |

## 3. The Bug Story: Catching a Fearless Domain Flaw with Tests
Early in design, an initial draft rationale described *banning* a champion as shrinking an opponent's series-long pool from 3 to 1. In Fearless Draft, **bans reset every game**—only **picks** carry over!
- We encoded this invariant directly into `.junie/guidelines.md` and `tests/domain/test_fearless_rules.py::test_bans_reset_every_game_only_picks_lock_hard_fearless` plus `tests/planner/test_feasibility_and_optimizer.py::test_ban_scoring_has_zero_series_slack_impact`.
- Every subsequent AI-assisted refactor was gated by PyCharm's test runner, guaranteeing the pick-vs-ban distinction could never regress.
