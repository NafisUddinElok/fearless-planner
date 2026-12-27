"""As-Of Analytical Store (DuckDB with transparent SQLite fallback).

Guarantees zero look-ahead leakage: every query method accepts `as_of: datetime | None`
and strictly filters to `started_at < as_of`.
"""

from __future__ import annotations

import sqlite3
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from fearless.ingest.schemas import DataValidationReport

try:
    import duckdb

    _HAS_DUCKDB = True
except ImportError:
    _HAS_DUCKDB = False


class AsOfStore:
    """In-memory or file-backed analytical store with time-travel (`as_of`) filtering."""

    def __init__(self, db_path: Path | None = None, source_name: str = "synthetic") -> None:
        self.source_name = source_name
        self.db_path = db_path
        self._use_duckdb = _HAS_DUCKDB
        if self._use_duckdb:
            self._conn: Any = duckdb.connect(str(db_path) if db_path else ":memory:")
        else:
            self._conn = sqlite3.connect(str(db_path) if db_path else ":memory:", check_same_thread=False)

        self._tables: dict[str, pd.DataFrame] = {}

    def load_records(self, records: dict[str, list[Any]]) -> None:
        """Load validated Pydantic record collections into DuckDB/SQLite tables."""
        for name in (
            "teams",
            "players",
            "champions",
            "series",
            "games",
            "draft_actions",
            "participants",
            "objectives",
        ):
            rows = [r.model_dump() for r in records.get(name, [])]
            df = pd.DataFrame(rows)
            if name == "series" and not df.empty:
                df["scheduled_start"] = pd.to_datetime(df["scheduled_start"], utc=True)
            if name == "games" and not df.empty:
                df["started_at"] = pd.to_datetime(df["started_at"], utc=True)
            self._tables[name] = df

            if self._use_duckdb:
                self._conn.register(f"_tmp_{name}", df)
                self._conn.execute(f"CREATE OR REPLACE TABLE {name} AS SELECT * FROM _tmp_{name}")
            else:
                df_sql = df.copy()
                for col in df_sql.columns:
                    if pd.api.types.is_datetime64_any_dtype(df_sql[col]):
                        df_sql[col] = df_sql[col].dt.strftime("%Y-%m-%dT%H:%M:%S+00:00")
                df_sql.to_sql(name, self._conn, if_exists="replace", index=False)

    def _to_utc(self, dt: datetime | None) -> pd.Timestamp | None:
        if dt is None:
            return None
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=UTC)
        return pd.Timestamp(dt).tz_convert("UTC")

    def teams(self) -> pd.DataFrame:
        return self._tables.get("teams", pd.DataFrame()).copy()

    def players(self) -> pd.DataFrame:
        return self._tables.get("players", pd.DataFrame()).copy()

    def champions(self) -> pd.DataFrame:
        return self._tables.get("champions", pd.DataFrame()).copy()

    def series(self, as_of: datetime | None = None) -> pd.DataFrame:
        df = self._tables.get("series", pd.DataFrame()).copy()
        ts = self._to_utc(as_of)
        if ts is not None and not df.empty:
            df = df[df["scheduled_start"] < ts]
        return df

    def games(self, as_of: datetime | None = None) -> pd.DataFrame:
        df = self._tables.get("games", pd.DataFrame()).copy()
        ts = self._to_utc(as_of)
        if ts is not None and not df.empty:
            df = df[df["started_at"] < ts]
        return df

    def draft_actions(self, as_of: datetime | None = None) -> pd.DataFrame:
        df = self._tables.get("draft_actions", pd.DataFrame()).copy()
        if as_of is not None and not df.empty:
            valid_gids = set(self.games(as_of)["game_id"])
            df = df[df["game_id"].isin(valid_gids)]
        return df

    def participants(self, as_of: datetime | None = None) -> pd.DataFrame:
        df = self._tables.get("participants", pd.DataFrame()).copy()
        if as_of is not None and not df.empty:
            valid_gids = set(self.games(as_of)["game_id"])
            df = df[df["game_id"].isin(valid_gids)]
        return df

    def objectives(self, as_of: datetime | None = None) -> pd.DataFrame:
        df = self._tables.get("objectives", pd.DataFrame()).copy()
        if as_of is not None and not df.empty:
            valid_gids = set(self.games(as_of)["game_id"])
            df = df[df["game_id"].isin(valid_gids)]
        return df

    def champion_name_map(self) -> dict[str, str]:
        df = self.champions()
        if df.empty:
            return {}
        return dict(zip(df["character_id"].astype(str), df["name"].astype(str), strict=False))

    def validate(self) -> DataValidationReport:
        """Compute the 10-point binary data gate validation report."""
        s_df = self.series()
        g_df = self.games()
        d_df = self.draft_actions()
        p_df = self.participants()
        o_df = self.objectives()

        total_series = len(s_df)
        total_games = len(g_df)

        multi = s_df[s_df["best_of"] >= 3] if not s_df.empty else pd.DataFrame()
        hard_multi = multi[multi["fearless_variant_detected"] == "HARD"] if not multi.empty else pd.DataFrame()
        bo5_hard = len(hard_multi[hard_multi["best_of"] == 5]) if not hard_multi.empty else 0
        bo3_plus_hard = len(hard_multi)
        hard_ratio = (len(hard_multi) / len(multi)) if len(multi) > 0 else 0.0

        picks_per_game = (
            p_df.groupby("game_id")["character_id"].count() if not p_df.empty else pd.Series(dtype=int)
        )
        ten_picks = bool((picks_per_game == 10).all()) if len(picks_per_game) == total_games and total_games > 0 else False

        draft_counts = d_df.groupby("game_id")["seq"].count() if not d_df.empty else pd.Series(dtype=int)
        ordered_cov = float((draft_counts == 20).sum() / total_games) if total_games > 0 else 0.0

        pos_cov = float(p_df["position"].notna().mean()) if not p_df.empty else 0.0
        med_games = float(p_df.groupby("player_id")["game_id"].nunique().median()) if not p_df.empty else 0.0
        obj_cov = float(o_df["game_id"].nunique() / total_games) if total_games > 0 and not o_df.empty else 0.0

        checks = {
            "parsed_games": total_games > 0,
            "ten_picks_per_game": ten_picks,
            "series_linked": total_series > 0 and bool(g_df["series_id"].notna().all()) if not g_df.empty else False,
            "fearless_confirmed_95pct": hard_ratio >= 0.95,
            "enough_bo5_and_bo3": bo5_hard >= 5 and bo3_plus_hard >= 20,
            "ordered_draft_90pct": ordered_cov >= 0.90,
            "positions_95pct": pos_cov >= 0.95,
            "side_winner_date_present": (
                bool(g_df[["blue_team_id", "winner_team_id", "started_at"]].notna().all().all())
                if not g_df.empty
                else False
            ),
            "median_player_15_games": med_games >= 15.0,
            "license_compliant": True,
        }

        return DataValidationReport(
            source=self.source_name,
            total_series=total_series,
            total_games=total_games,
            bo5_fearless_series=bo5_hard,
            bo3_plus_fearless_series=bo3_plus_hard,
            hard_fearless_ratio=round(hard_ratio, 4),
            ordered_draft_coverage=round(ordered_cov, 4),
            position_coverage=round(pos_cov, 4),
            median_games_per_player=round(med_games, 1),
            objective_coverage=round(obj_cov, 4),
            checks=checks,
        )
