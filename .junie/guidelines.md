# Junie & JetBrains Air Engineering Guidelines — Fearless Planner

This file is the living architectural contract for AI coding agents working in this repository.

## 1. Non-Negotiable Fearless Draft Domain Rules
1. **Bans DO NOT carry over between games.** Only **picks** are locked in subsequent games of a series.
2. **Hard Fearless (`HARD`):** Any champion picked in games `1..g-1` is locked out for **both** teams in game `g`.
3. **Soft Fearless (`SOFT`):** A team cannot re-pick its own earlier picks; the opponent may still pick them.
4. **Exact 20-Step Tournament Draft Order** (where `F` = first-pick team, `S` = second-pick team):
   - Ban Phase 1 (6): `F, S, F, S, F, S`
   - Pick Phase 1 (6): `F, S, S, F, F, S`
   - Ban Phase 2 (4): `S, F, S, F`
   - Pick Phase 2 (4): `S, F, F, S`
5. **Identity & Side Independence:** Always key player pools and stats by `(team_id, player_id)`, NEVER by side ("Blue Jungle"). Store `blue_team_id` and `first_pick_team_id` independently per game.
6. **Flex Roles:** Draft picks are champions; role assignments may be flex-resolved and must never double-count shared champions across roles.

## 2. Performance & Architecture Contracts
- **No Pydantic in hot search loops.** Use Pydantic v2 strictly at ingestion/config boundaries (`ingest/`, `profiler/overrides.py`). Use frozen dataclasses + Python `int` bitmasks in `domain/` and `adversary/`.
- **Zero Look-Ahead Leakage.** Every profiler, macro, adversary, and audit function MUST accept an `as_of: datetime` cutoff and only read games with `started_at < as_of`.
- **Statistical Honesty.** Rank proficiency by recency-weighted comfort; shrunk win rates are secondary with 80% credible intervals. Never output single-number win probability predictions.

## 3. GRID Data License Compliance
- **NEVER commit** `.zst`, `.jsonl`, `.parquet`, `.duckdb`, `.sqlite`, or raw/derived GRID datasets.
- All GRID ingestion reads from an external directory (`GRID_DATA_DIR`, default `../stl-hackathon-2026-grid-starter`).
- Filter every `meta/*.csv` join on `(title == 'lol', id)` and `session_valid == True`.
- Always reverse `!`-prefixed rollback events (e.g., `team-!picked-character`, `series-!started-game`).
- `tests/compliance/test_no_grid_data_leaked.py` must stay green on every commit.

## 4. Testing Discipline
- Every rule change in `src/fearless/domain/` requires a corresponding Hypothesis property test in `tests/domain/`.
- Run `pytest`, `ruff check .`, and `mypy src/fearless/domain src/fearless/planner src/fearless/profiler` before completing any task.
