"""Empirical Pool Profiler with recency-weighted comfort, Beta-Binomial shrinkage & scrim overrides.

All computations strictly respect `as_of: datetime` to prevent look-ahead leakage.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
import yaml
from pydantic import BaseModel, Field
from scipy.stats import beta as beta_dist

from fearless.domain.rules import ROLES, Role
from fearless.store.as_of_store import AsOfStore

OverrideStatus = Literal["Scrim-Ready", "Practising", "Pocket", "Do Not Play"]


class CoachOverride(BaseModel):
    """Coach-supplied private scrim pool override (validated at input boundary)."""

    player_id: str
    character_id: str
    status: OverrideStatus = "Scrim-Ready"
    confidence: int = Field(default=4, ge=1, le=5)


@dataclass(frozen=True, slots=True)
class ChampionProfileEntry:
    character_id: str
    name: str
    games: int
    wins: int
    comfort: float
    quality: float
    presence: float
    shrunk_win_rate: float
    cri_low: float
    cri_high: float
    viable: bool
    source: Literal["GRID", "SCRIM_OVERRIDE", "GRID+SCRIM"]


@dataclass(frozen=True, slots=True)
class PlayerPoolProfile:
    player_id: str
    handle: str
    team_id: str
    role: Role
    entries: tuple[ChampionProfileEntry, ...]
    viable_champions: frozenset[str]
    quality_map: dict[str, float]
    pick_share_map: dict[str, float]


@dataclass(frozen=True, slots=True)
class TeamPoolBundle:
    team_id: str
    team_name: str
    as_of: datetime
    empirical_bayes_k: float
    win_rate_signal_note: str
    players_by_role: dict[Role, PlayerPoolProfile]
    position_shares: dict[str, dict[Role, float]] = field(default_factory=dict)
    flex_champions: frozenset[str] = field(default_factory=frozenset)

    def viable_pools_by_role(self) -> dict[Role, set[str]]:
        return {r: set(self.players_by_role[r].viable_champions) for r in ROLES if r in self.players_by_role}

    def quality_by_role(self) -> dict[Role, dict[str, float]]:
        return {r: dict(self.players_by_role[r].quality_map) for r in ROLES if r in self.players_by_role}

    def opponent_deny_probs(self, remaining_games: int) -> dict[str, float]:
        """Probability each champion is picked by this team across `remaining_games`."""
        all_champs: set[str] = set()
        for prof in self.players_by_role.values():
            all_champs.update(prof.pick_share_map.keys())
        probs: dict[str, float] = {}
        g = max(1, remaining_games)
        for c in all_champs:
            survive = 1.0
            for prof in self.players_by_role.values():
                s = min(0.95, max(0.0, prof.pick_share_map.get(c, 0.0)))
                survive *= (1.0 - s) ** g
            probs[c] = round(1.0 - survive, 4)
        return probs


def load_champion_tags(tags_path: Path) -> tuple[str, dict[str, dict[str, object]]]:
    """Load coach-editable functional tags (used for explanations & macro archetypes only)."""
    if not tags_path.exists():
        return "unknown", {}
    raw = yaml.safe_load(tags_path.read_text(encoding="utf-8")) or {}
    return str(raw.get("patch", "unknown")), dict(raw.get("champions", {}))


def compute_empirical_bayes_k(
    participants_df: pd.DataFrame,
    min_games: int = 3,
    k_bounds: tuple[float, float] = (10.0, 60.0),
) -> tuple[float, str]:
    """Estimate Beta-Binomial shrinkage strength `k` via method of moments.

    Returns (k, explanation_note). At pro sample sizes, between-pair variance `tau^2`
    is typically ~0, meaning raw player-champion win rates are indistinguishable from noise.
    """
    if participants_df.empty:
        return k_bounds[1], "No historical games available; using maximum shrinkage."

    grouped = (
        participants_df.groupby(["player_id", "character_id"], as_index=False)
        .agg(n=("won", "count"), w=("won", "sum"))
    )
    grouped = grouped[grouped["n"] >= min_games]
    if len(grouped) < 5:
        return k_bounds[1], "Too few player-champion pairs (n>=3) for variance estimation; win rate heavily shrunk."

    raw_rates = grouped["w"].to_numpy(dtype=float) / grouped["n"].to_numpy(dtype=float)
    ns = grouped["n"].to_numpy(dtype=float)
    mu = float(np.mean(raw_rates))
    sampling_var = float(np.mean(mu * (1.0 - mu) / ns))
    raw_var = float(np.var(raw_rates, ddof=1))
    tau_sq = raw_var - sampling_var

    if tau_sq <= 1e-4:
        return (
            k_bounds[1],
            f"Method-of-moments τ²≈0 (raw var {raw_var:.4f} ≤ sampling noise {sampling_var:.4f}): "
            "pro player-champion win rates carry minimal signal beyond comfort; ranked by comfort.",
        )

    k_est = (mu * (1.0 - mu) / tau_sq) - 1.0
    k_clamped = float(np.clip(k_est, k_bounds[0], k_bounds[1]))
    return (
        round(k_clamped, 1),
        f"Estimated empirical Bayes prior strength k={k_clamped:.1f} (τ²={tau_sq:.4f}).",
    )


def profile_team_pools(
    store: AsOfStore,
    team_id: str,
    as_of: datetime | None = None,
    half_life_days: float = 45.0,
    comfort_threshold: float = 1.25,
    overrides: list[CoachOverride] | None = None,
) -> TeamPoolBundle:
    """Build complete empirically profiled champion pools for a team's 5-role roster as of `as_of`."""
    if as_of is None:
        all_g = store.games(as_of=None)
        if not all_g.empty:
            ref_dt = (all_g["started_at"].max() + pd.Timedelta(seconds=1)).to_pydatetime()
        else:
            ref_dt = datetime.now(UTC)
    else:
        ref_dt = as_of
    if ref_dt.tzinfo is None:
        ref_dt = ref_dt.replace(tzinfo=UTC)
    ref_ts = pd.Timestamp(ref_dt).tz_convert("UTC")

    games_df = store.games(as_of=ref_dt)
    parts_df = store.participants(as_of=ref_dt)
    drafts_df = store.draft_actions(as_of=ref_dt)
    players_df = store.players()
    teams_df = store.teams()
    name_map = store.champion_name_map()

    team_row = teams_df[teams_df["team_id"] == team_id]
    team_name = str(team_row["name"].iloc[0]) if not team_row.empty else team_id

    k_val, signal_note = compute_empirical_bayes_k(parts_df)

    # Champion-level pro win rate prior (shrunk toward 0.5 with prior weight 8)
    champ_prior_wr: dict[str, float] = {}
    if not parts_df.empty:
        c_agg = parts_df.groupby("character_id")["won"].agg(["count", "sum"])
        for cid, row in c_agg.iterrows():
            champ_prior_wr[str(cid)] = (float(row["sum"]) + 4.0) / (float(row["count"]) + 8.0)

    # Meta presence (P+B%) across all games before as_of
    total_games = max(1, len(games_df))
    presence_map: dict[str, float] = {}
    if not drafts_df.empty:
        pb_games = drafts_df.groupby("character_id")["game_id"].nunique()
        for cid, cnt in pb_games.items():
            presence_map[str(cid)] = float(cnt) / total_games
    elif not parts_df.empty:
        p_games = parts_df.groupby("character_id")["game_id"].nunique()
        for cid, cnt in p_games.items():
            presence_map[str(cid)] = float(cnt) / total_games

    # Empirical position shares per champion -> automatic flex detection
    position_shares: dict[str, dict[Role, float]] = {}
    flex_set: set[str] = set()
    if not parts_df.empty:
        pos_ct = parts_df.groupby(["character_id", "position"]).size().unstack(fill_value=0)
        for cid, row in pos_ct.iterrows():
            tot = float(row.sum()) or 1.0
            shares: dict[Role, float] = {}
            viable_roles = 0
            for r in ROLES:
                sh = float(row.get(r, 0)) / tot
                if sh > 0:
                    shares[r] = round(sh, 3)
                if sh >= 0.15:
                    viable_roles += 1
            position_shares[str(cid)] = shares
            if viable_roles >= 2:
                flex_set.add(str(cid))

    # Merge game dates onto participants for recency decay
    if not parts_df.empty and not games_df.empty:
        p_dated = parts_df.merge(games_df[["game_id", "started_at"]], on="game_id", how="left")
        age_days = (ref_ts - p_dated["started_at"]).dt.total_seconds().clip(lower=0) / 86400.0
        p_dated["decay_w"] = np.power(2.0, -age_days / max(1.0, half_life_days))
    else:
        p_dated = pd.DataFrame(columns=["player_id", "character_id", "won", "decay_w", "team_id", "position"])

    # Index overrides by (player_id, character_id)
    ov_map: dict[tuple[str, str], CoachOverride] = {}
    for ov in overrides or []:
        ov_map[(ov.player_id, ov.character_id)] = ov

    team_players = players_df[players_df["team_id"] == team_id]
    players_by_role: dict[Role, PlayerPoolProfile] = {}

    for role in ROLES:
        # Pick the player with the highest recent activity for this team & role (handles roster swaps!)
        role_sub = p_dated[(p_dated["team_id"] == team_id) & (p_dated["position"] == role)] if not p_dated.empty else pd.DataFrame()
        if not role_sub.empty:
            pid_scores = role_sub.groupby("player_id")["decay_w"].sum()
            pid = str(pid_scores.idxmax())
            p_match = players_df[players_df["player_id"] == pid]
            handle = str(p_match["handle"].iloc[0]) if not p_match.empty else pid
        else:
            prow = team_players[team_players["primary_role"] == role]
            if prow.empty:
                continue
            pid = str(prow["player_id"].iloc[0])
            handle = str(prow["handle"].iloc[0])

        sub = p_dated[p_dated["player_id"] == pid] if not p_dated.empty else pd.DataFrame()
        raw_entries: dict[str, dict[str, float]] = {}
        total_player_games = max(1, len(sub))

        if not sub.empty:
            agg = sub.groupby("character_id", as_index=False).agg(
                games=("won", "count"),
                wins=("won", "sum"),
                comfort=("decay_w", "sum"),
            )
            for _, r in agg.iterrows():
                cid = str(r["character_id"])
                raw_entries[cid] = {
                    "games": float(r["games"]),
                    "wins": float(r["wins"]),
                    "comfort": float(r["comfort"]),
                }

        # Include override-only champions
        for ov_pid, ov_cid in ov_map:
            if ov_pid == pid and ov_cid not in raw_entries:
                raw_entries[ov_cid] = {"games": 0.0, "wins": 0.0, "comfort": 0.0}

        max_comfort = max((v["comfort"] for v in raw_entries.values()), default=1.0) or 1.0
        entries: list[ChampionProfileEntry] = []
        viable_champs: set[str] = set()
        quality_map: dict[str, float] = {}
        pick_share_map: dict[str, float] = {}

        for cid, vals in raw_entries.items():
            n_g = int(vals["games"])
            w_g = int(vals["wins"])
            comfort = float(vals["comfort"])
            base_q = comfort / max_comfort if max_comfort > 0 else 0.0

            ov_entry = ov_map.get((pid, cid))
            source: Literal["GRID", "SCRIM_OVERRIDE", "GRID+SCRIM"] = "GRID"
            viable = comfort >= comfort_threshold
            quality = base_q

            if ov_entry is not None:
                source = "GRID+SCRIM" if n_g > 0 else "SCRIM_OVERRIDE"
                if ov_entry.status == "Do Not Play":
                    viable = False
                    quality = 0.0
                elif ov_entry.status in ("Scrim-Ready", "Pocket"):
                    viable = True
                    quality = max(base_q, ov_entry.confidence / 5.0)
                elif ov_entry.status == "Practising":
                    quality = max(base_q, (ov_entry.confidence / 5.0) * 0.75)

            mu_c = champ_prior_wr.get(cid, 0.5)
            alpha = w_g + k_val * mu_c
            beta_p = (n_g - w_g) + k_val * (1.0 - mu_c)
            shrunk_wr = alpha / (alpha + beta_p)
            cri_lo, cri_hi = beta_dist.ppf([0.10, 0.90], alpha, beta_p)

            entry = ChampionProfileEntry(
                character_id=cid,
                name=name_map.get(cid, cid),
                games=n_g,
                wins=w_g,
                comfort=round(comfort, 3),
                quality=round(float(np.clip(quality, 0.0, 1.0)), 3),
                presence=round(presence_map.get(cid, 0.0), 3),
                shrunk_win_rate=round(float(shrunk_wr), 3),
                cri_low=round(float(cri_lo), 3),
                cri_high=round(float(cri_hi), 3),
                viable=viable,
                source=source,
            )
            entries.append(entry)
            if viable:
                viable_champs.add(cid)
            quality_map[cid] = entry.quality
            if n_g > 0 or (ov_entry is not None and ov_entry.status in ("Scrim-Ready", "Pocket")):
                pick_share_map[cid] = max(n_g / total_player_games, 0.08 if ov_entry is not None else 0.0)

        entries.sort(key=lambda e: (e.viable, e.quality, e.comfort), reverse=True)
        players_by_role[role] = PlayerPoolProfile(
            player_id=pid,
            handle=handle,
            team_id=team_id,
            role=role,
            entries=tuple(entries),
            viable_champions=frozenset(viable_champs),
            quality_map=quality_map,
            pick_share_map=pick_share_map,
        )

    return TeamPoolBundle(
        team_id=team_id,
        team_name=team_name,
        as_of=ref_dt,
        empirical_bayes_k=k_val,
        win_rate_signal_note=signal_note,
        players_by_role=players_by_role,
        position_shares=position_shares,
        flex_champions=frozenset(flex_set),
    )
