"""Opponent Macro Dossier: side splits, objectives, tempo, archetypes, and draft link-ups."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime

from scipy.stats import beta as beta_dist

from fearless.domain.rules import ROLES, Role
from fearless.profiler.pool_profiler import TeamPoolBundle
from fearless.store.as_of_store import AsOfStore


@dataclass(frozen=True, slots=True)
class SideStat:
    side: str
    games: int
    wins: int
    win_rate: float
    cri_low: float
    cri_high: float


@dataclass(frozen=True, slots=True)
class ObjectiveStat:
    objective_type: str
    games_with_data: int
    secured_count: int
    control_rate: float
    win_rate_when_secured: float
    avg_time_sec: int


@dataclass(frozen=True, slots=True)
class MacroDraftLinkup:
    severity: str  # "HIGH" | "MEDIUM" | "INFO"
    macro_finding: str
    draft_implication: str


@dataclass(frozen=True, slots=True)
class MacroDossier:
    team_id: str
    team_name: str
    as_of: datetime
    total_games: int
    overall_win_rate: float
    avg_duration_sec: int
    short_game_wr: float
    short_game_n: int
    long_game_wr: float
    long_game_n: int
    side_stats: tuple[SideStat, ...]
    objective_stats: tuple[ObjectiveStat, ...]
    gold_share_by_role: dict[Role, float]
    avg_gd15_by_role: dict[Role, int]
    early_skirmish_share: float
    engage_frontline_share: float
    draft_linkups: tuple[MacroDraftLinkup, ...]


def _beta_cri80(wins: int, n: int) -> tuple[float, float]:
    lo, hi = beta_dist.ppf([0.10, 0.90], wins + 1.0, (n - wins) + 1.0)
    return round(float(lo), 3), round(float(hi), 3)


def build_macro_dossier(
    store: AsOfStore,
    opponent_team_id: str,
    own_bundle: TeamPoolBundle | None = None,
    locked_champions: set[str] | None = None,
    tags: dict[str, dict[str, object]] | None = None,
    as_of: datetime | None = None,
) -> MacroDossier:
    """Build an as-of Opponent Macro Dossier and link findings to our remaining Fearless pool."""
    ref_dt = as_of or datetime.now(UTC)
    games_df = store.games(as_of=ref_dt)
    parts_df = store.participants(as_of=ref_dt)
    objs_df = store.objectives(as_of=ref_dt)
    teams_df = store.teams()

    trow = teams_df[teams_df["team_id"] == opponent_team_id]
    team_name = str(trow["name"].iloc[0]) if not trow.empty else opponent_team_id

    opp_games = games_df[
        (games_df["blue_team_id"] == opponent_team_id) | (games_df["red_team_id"] == opponent_team_id)
    ].copy()
    total_g = len(opp_games)
    if total_g == 0:
        return MacroDossier(
            team_id=opponent_team_id,
            team_name=team_name,
            as_of=ref_dt,
            total_games=0,
            overall_win_rate=0.5,
            avg_duration_sec=1800,
            short_game_wr=0.5,
            short_game_n=0,
            long_game_wr=0.5,
            long_game_n=0,
            side_stats=(),
            objective_stats=(),
            gold_share_by_role={r: 0.2 for r in ROLES},
            avg_gd15_by_role={r: 0 for r in ROLES},
            early_skirmish_share=0.0,
            engage_frontline_share=0.0,
            draft_linkups=(),
        )

    opp_games["opp_won"] = opp_games["winner_team_id"] == opponent_team_id
    overall_wr = float(opp_games["opp_won"].mean())
    avg_dur = int(opp_games["duration_sec"].mean())

    short_df = opp_games[opp_games["duration_sec"] < 1740]  # < 29 min
    long_df = opp_games[opp_games["duration_sec"] >= 1740]
    short_wr = float(short_df["opp_won"].mean()) if len(short_df) > 0 else 0.5
    long_wr = float(long_df["opp_won"].mean()) if len(long_df) > 0 else 0.5

    # Side stats
    side_stats: list[SideStat] = []
    for side_label, col in (("Blue", "blue_team_id"), ("Red", "red_team_id")):
        sub = opp_games[opp_games[col] == opponent_team_id]
        n = len(sub)
        w = int(sub["opp_won"].sum()) if n > 0 else 0
        lo, hi = _beta_cri80(w, n)
        side_stats.append(SideStat(side_label, n, w, round(w / n, 3) if n > 0 else 0.5, lo, hi))

    # Objective stats
    opp_gids = set(opp_games["game_id"])
    win_lookup = dict(zip(opp_games["game_id"], opp_games["opp_won"], strict=False))
    obj_stats: list[ObjectiveStat] = []
    if not objs_df.empty:
        sub_obj = objs_df[objs_df["game_id"].isin(opp_gids)]
        for obj_type in (
            "FIRST_BLOOD",
            "FIRST_VOIDGRUBS",
            "FIRST_DRAGON",
            "FIRST_TOWER",
            "FIRST_HERALD",
            "FIRST_BARON",
        ):
            o_sub = sub_obj[sub_obj["objective_type"] == obj_type]
            n_g = o_sub["game_id"].nunique()
            if n_g == 0:
                continue
            sec = o_sub[o_sub["team_id"] == opponent_team_id]
            sec_n = len(sec)
            sec_wins = sum(1 for gid in sec["game_id"] if win_lookup.get(gid, False))
            avg_t = int(sec["time_sec"].mean()) if sec_n > 0 else int(o_sub["time_sec"].mean())
            obj_stats.append(
                ObjectiveStat(
                    objective_type=obj_type,
                    games_with_data=n_g,
                    secured_count=sec_n,
                    control_rate=round(sec_n / n_g, 3),
                    win_rate_when_secured=round(sec_wins / sec_n, 3) if sec_n > 0 else 0.5,
                    avg_time_sec=avg_t,
                )
            )

    # Role resource focus & archetype shares
    opp_parts = parts_df[(parts_df["game_id"].isin(opp_gids)) & (parts_df["team_id"] == opponent_team_id)]
    gold_share: dict[Role, float] = {}
    gd15: dict[Role, int] = {}
    for r in ROLES:
        rp = opp_parts[opp_parts["position"] == r]
        gold_share[r] = round(float(rp["gold_share"].mean()), 3) if not rp.empty else 0.2
        gd15[r] = int(rp["gold_diff_at_15"].mean()) if not rp.empty else 0

    tag_map = tags or {}
    norm_tags = {
        "".join(ch for ch in str(k).lower() if ch.isalnum()): v
        for k, v in tag_map.items()
    }

    def _tag_for(cid: str) -> dict[str, object]:
        return norm_tags.get("".join(ch for ch in cid.lower() if ch.isalnum()), {})

    if not opp_parts.empty and norm_tags:
        skirmish_flags = [bool(_tag_for(str(c)).get("early_skirmish", False)) for c in opp_parts["character_id"]]
        front_flags = [
            bool(_tag_for(str(c)).get("engage", False) and _tag_for(str(c)).get("frontline", False))
            for c in opp_parts["character_id"]
        ]
        skirmish_share = round(sum(skirmish_flags) / len(skirmish_flags), 3)
        front_share = round(sum(front_flags) / len(front_flags), 3)
    else:
        skirmish_share = 0.0
        front_share = 0.0

    # Draft Link-Ups connecting Opponent Macro -> Our Remaining Fearless Pool
    linkups: list[MacroDraftLinkup] = []
    locked = locked_champions or set()

    grub_stat = next((o for o in obj_stats if o.objective_type == "FIRST_VOIDGRUBS"), None)
    if grub_stat and grub_stat.control_rate >= 0.55 and grub_stat.games_with_data >= 5:
        implication = "Prioritize early jungle-mid skirmish priority in Games 1-3."
        if own_bundle and "JNG" in own_bundle.players_by_role:
            rem_jng = sorted(own_bundle.players_by_role["JNG"].viable_champions - locked)
            early_jng = [c for c in rem_jng if _tag_for(c).get("early_skirmish", False)]
            if len(early_jng) <= 2:
                implication = (
                    f"Your remaining Jungle pool has only {len(early_jng)} early-skirmish option(s) left "
                    f"({', '.join(early_jng) or 'none'}). Protect them for high-leverage games!"
                )
        linkups.append(
            MacroDraftLinkup(
                severity="HIGH",
                macro_finding=(
                    f"{team_name} secures First Voidgrubs in {grub_stat.control_rate:.0%} of games "
                    f"(n={grub_stat.games_with_data}, {grub_stat.win_rate_when_secured:.0%} WR when secured)."
                ),
                draft_implication=implication,
            )
        )

    blue_s = next((s for s in side_stats if s.side == "Blue"), None)
    red_s = next((s for s in side_stats if s.side == "Red"), None)
    if blue_s and red_s and blue_s.games >= 4 and red_s.games >= 4:
        diff = blue_s.win_rate - red_s.win_rate
        if abs(diff) >= 0.12:
            fav = "Blue" if diff > 0 else "Red"
            linkups.append(
                MacroDraftLinkup(
                    severity="MEDIUM",
                    macro_finding=(
                        f"Strong {fav}-side skew: Blue {blue_s.win_rate:.0%} (n={blue_s.games}) "
                        f"vs Red {red_s.win_rate:.0%} (n={red_s.games})."
                    ),
                    draft_implication=f"Expect {team_name} to choose {fav} side after a loss; plan counter-pick flexes accordingly.",
                )
            )

    if own_bundle and "SUP" in own_bundle.players_by_role and norm_tags:
        rem_sup = sorted(own_bundle.players_by_role["SUP"].viable_champions - locked)
        eng_sup = [c for c in rem_sup if _tag_for(c).get("engage", False)]
        if len(eng_sup) <= 2:
            linkups.append(
                MacroDraftLinkup(
                    severity="HIGH",
                    macro_finding=f"{team_name} averages {avg_dur // 60}m{avg_dur % 60:02d}s games (n={total_g}).",
                    draft_implication=(
                        f"Only {len(eng_sup)} engage Support(s) remain in your viable pool "
                        f"({', '.join(eng_sup) or 'none'}). Avoid burning engage support early."
                    ),
                )
            )

    return MacroDossier(
        team_id=opponent_team_id,
        team_name=team_name,
        as_of=ref_dt,
        total_games=total_g,
        overall_win_rate=round(overall_wr, 3),
        avg_duration_sec=avg_dur,
        short_game_wr=round(short_wr, 3),
        short_game_n=len(short_df),
        long_game_wr=round(long_wr, 3),
        long_game_n=len(long_df),
        side_stats=tuple(side_stats),
        objective_stats=tuple(obj_stats),
        gold_share_by_role=gold_share,
        avg_gd15_by_role=gd15,
        early_skirmish_share=skirmish_share,
        engage_frontline_share=front_share,
        draft_linkups=tuple(linkups),
    )
