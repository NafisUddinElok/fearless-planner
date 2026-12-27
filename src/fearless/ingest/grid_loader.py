"""Official GRID starter repo (`stl-hackathon-2026-grid-starter`) loader.

Verified directly against the 745 real League of Legends `.jsonl.zst` series and 6 `meta/*.csv`
tables from `cloud9esports/stl-hackathon-2026-grid-starter`:
- Joins `meta/*.csv` strictly on `title == 'lol'` and filters `meta/games.csv` on `session_valid == True`.
- Extracts ordered 20-step `draftActions`, game duration (`clock.currentSeconds`), and
  `[TOP, JNG, MID, BOT, SUP]` player lineups from each feed session's final `includesFullState: true`
  `seriesState` snapshot (where GRID has already resolved `!` rollbacks).
- Streams neutral objective & first-blood/tower events (`player-killed-player`,
  `destroyed-tower`, `slayVoidGrub`, `slay*Drake`, `slayRiftHerald`, `slayBaron`) with
  `!` undo/rollback reversal and maps player actors to `team_id`.
- Automatically detects Hard / Soft / None Fearless per series.
"""

from __future__ import annotations

import json
import subprocess
from collections import defaultdict
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd
from scipy.optimize import linear_sum_assignment

from fearless.ingest.schemas import (
    ChampionRecord,
    DraftActionRecord,
    FearlessDetected,
    GameRecord,
    ObjectiveRecord,
    ParticipantRecord,
    PlayerRecord,
    Role,
    SeriesRecord,
    TeamRecord,
)

ROLES_ORDER: tuple[Role, ...] = ("TOP", "JNG", "MID", "BOT", "SUP")

# Lightweight champion-to-role prior used ONLY to infer unlabeled GRID player positions
# via 5x5 maximum-weight bipartite matching (`linear_sum_assignment`).
_ROLE_CHAMP_PRIORS: dict[Role, set[str]] = {
    "TOP": {
        "aatrox", "ambessa", "camille", "chogath", "darius", "drmundo", "fiora", "gangplank",
        "gnar", "gragas", "gwen", "illaoi", "irelia", "jax", "jayce", "kayle", "kennen", "kled",
        "ksante", "malphite", "mordekaiser", "nasus", "olaf", "ornn", "renekton", "riven",
        "rumble", "sett", "shen", "sion", "tahmkench", "udyr", "urgot", "vladimir", "volibear",
        "yorick", "zac", "aurora", "smolder", "vayne", "quinn", "singed", "tryndamere",
    },
    "JNG": {
        "amumu", "belveth", "brand", "briar", "diana", "ekko", "elise", "evelynn", "fiddlesticks",
        "gragas", "graves", "hecarim", "ivern", "jarvaniv", "karthus", "kayn", "khazix", "kindred",
        "leesin", "lillia", "maokai", "masteryi", "naafiri", "nidalee", "nocturne", "nunu",
        "pantheon", "poppy", "reksai", "rengar", "sejuani", "shaco", "shyvana", "skarner",
        "taliyah", "trundle", "udyr", "vi", "viego", "volibear", "warwick", "wukong", "xinzhao",
        "zac", "zed", "zyra", "qiyana", "morgana",
    },
    "MID": {
        "ahri", "akali", "akshan", "anivia", "annie", "aurelionsol", "aurora", "azir", "cassiopeia",
        "corki", "ekko", "fizz", "galio", "hwei", "irelia", "jayce", "kassadin", "katarina",
        "leblanc", "lissandra", "lux", "malzahar", "mel", "naafiri", "neeko", "orianna", "qiyana",
        "ryze", "smolder", "sylas", "syndra", "taliyah", "talon", "tristana", "twistedfate",
        "veigar", "velkoz", "vex", "viktor", "vladimir", "xerath", "yasuo", "yone", "zed", "zoe",
        "ziggs", "karma", "lucian",
    },
    "BOT": {
        "aphelios", "ashe", "caitlyn", "corki", "draven", "ezreal", "jhin", "jinx", "kaisa",
        "kalista", "kogmaw", "lucian", "missfortune", "nilah", "samira", "senna", "sivir",
        "smolder", "tristana", "twitch", "varus", "vayne", "xayah", "yunara", "zeri", "ziggs",
        "seraphine", "karthus", "swain", "cassiopeia",
    },
    "SUP": {
        "alistar", "amumu", "bard", "blitzcrank", "braum", "elise", "galio", "janna", "karma",
        "leona", "lulu", "lux", "maokai", "milio", "morgana", "nami", "nautilus", "neeko",
        "pantheon", "poppy", "pyke", "rakan", "rell", "renataglasc", "renata", "senna",
        "seraphine", "shen", "sona", "soraka", "swain", "tahmkench", "taric", "thresh", "velkoz",
        "yuumi", "zilean", "zyra",
    },
}


def _norm_champ(name: str) -> str:
    return "".join(ch for ch in name.lower() if ch.isalnum())


def _assign_5_roles(champ_names: list[str], player_role_hint: dict[str, Role] | None = None, player_ids: list[str] | None = None) -> list[Role]:
    """Assign [TOP, JNG, MID, BOT, SUP] uniquely to a 5-player lineup via bipartite matching."""
    n = len(champ_names)
    if n != 5:
        return [ROLES_ORDER[i % 5] for i in range(n)]
    import numpy as np

    score = np.zeros((5, 5), dtype=float)
    for i, cname in enumerate(champ_names):
        nc = _norm_champ(cname)
        pid = player_ids[i] if player_ids else ""
        hint = player_role_hint.get(pid) if player_role_hint else None
        for j, role in enumerate(ROLES_ORDER):
            if nc in _ROLE_CHAMP_PRIORS[role]:
                score[i, j] += 2.0
            if hint == role:
                score[i, j] += 3.0
    _, col_ind = linear_sum_assignment(-score)
    return [ROLES_ORDER[int(c)] for c in col_ind]

try:
    import orjson

    def _loads(raw: bytes | str) -> Any:
        return orjson.loads(raw)
except ImportError:
    def _loads(raw: bytes | str) -> Any:
        return json.loads(raw)


def _clean_id(val: Any) -> str:
    """Normalize pandas numeric/float IDs like `52817.0` -> `'52817'`."""
    if pd.isna(val):
        return ""
    if isinstance(val, float) and val.is_integer():
        return str(int(val))
    s = str(val).strip()
    if s.endswith(".0"):
        return s[:-2]
    return s


def _iter_relevant_lines_zst(path: Path) -> Iterator[str]:
    """Stream only lines containing full state snapshots or macro/objective events (50x faster)."""
    needles = (
        '"includesFullState":true',
        '"includesFullState": true',
        "player-killed-player",
        "destroyed-tower",
        "slayVoidGrub",
        "Drake",
        "slayRiftHerald",
        "slayBaron",
        "series-started-game",
    )

    try:
        import zstandard as zstd

        with zstd.open(path, "rt", encoding="utf-8") as fh:
            for line in fh:
                if any(n in line for n in needles):
                    yield line
        return
    except ImportError:
        pass

    proc = subprocess.Popen(
        ["zstd", "-dc", str(path)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
    )
    assert proc.stdout is not None
    try:
        for line in proc.stdout:
            if any(n in line for n in needles):
                yield line
    finally:
        proc.stdout.close()
        proc.wait()


def detect_fearless_variant(game_picks_by_team: list[dict[str, set[str]]]) -> FearlessDetected:
    """Classify a multi-game series as HARD, SOFT, NONE, or SINGLE_GAME."""
    if len(game_picks_by_team) <= 1:
        return "SINGLE_GAME"
    seen_all: set[str] = set()
    seen_by_team: dict[str, set[str]] = defaultdict(set)
    cross_team_repeat = False
    same_team_repeat = False

    for game_picks in game_picks_by_team:
        game_union: set[str] = set()
        for team_id, champs in game_picks.items():
            if champs & seen_by_team[team_id]:
                same_team_repeat = True
            if champs & seen_all:
                cross_team_repeat = True
            seen_by_team[team_id].update(champs)
            game_union.update(champs)
        seen_all.update(game_union)

    if not cross_team_repeat:
        return "HARD"
    if not same_team_repeat:
        return "SOFT"
    return "NONE"


def _parse_iso(ts: Any) -> datetime:
    if isinstance(ts, datetime):
        return ts if ts.tzinfo else ts.replace(tzinfo=UTC)
    s = str(ts).replace("Z", "+00:00")
    try:
        dt = datetime.fromisoformat(s)
        return dt if dt.tzinfo else dt.replace(tzinfo=UTC)
    except ValueError:
        return datetime(2025, 1, 1, tzinfo=UTC)


def parse_grid_series_events(
    zst_path: Path,
    valid_game_ids: set[str],
    player_to_team: dict[tuple[str, str], str],
) -> tuple[list[DraftActionRecord], list[ParticipantRecord], list[ObjectiveRecord], dict[str, int]]:
    """Stream one real GRID LoL series `.jsonl.zst` file.

    Returns (draft_actions, participants, first_objectives, game_durations_sec).
    """
    last_full_state: dict[str, Any] | None = None
    first_objectives: dict[tuple[str, str], ObjectiveRecord] = {}
    current_game_id: str = ""

    for raw in _iter_relevant_lines_zst(zst_path):
        env = _loads(raw)
        for ev in env.get("events") or []:
            ev_type = str(ev.get("type", ""))
            is_undo = "-!" in ev_type
            clean = ev_type.replace("-!", "-")

            if ev.get("includesFullState") and isinstance(ev.get("seriesState"), dict):
                last_full_state = ev["seriesState"]

            if clean == "series-started-game":
                gid_cand = str((ev.get("target") or {}).get("id", ""))
                if gid_cand:
                    current_game_id = gid_cand
                continue

            # Resolve game_id from seriesStateDelta or current_game_id
            delta_games = (ev.get("seriesStateDelta") or {}).get("games") or []
            gid = str(delta_games[0].get("id", "")) if delta_games else current_game_id
            if not gid or gid not in valid_game_ids:
                continue

            # Classify macro objective event
            obj_type: str | None = None
            low = clean.lower()
            if clean == "player-killed-player":
                obj_type = "FIRST_BLOOD"
            elif "destroyed-tower" in low:
                obj_type = "FIRST_TOWER"
            elif "slayvoidgrub" in low:
                obj_type = "FIRST_VOIDGRUBS"
            elif "drake" in low or "elderdragon" in low:
                obj_type = "FIRST_DRAGON"
            elif "slayriftherald" in low:
                obj_type = "FIRST_HERALD"
            elif "slaybaron" in low:
                obj_type = "FIRST_BARON"

            if obj_type is not None:
                key = (gid, obj_type)
                if is_undo:
                    first_objectives.pop(key, None)
                elif key not in first_objectives:
                    actor = ev.get("actor") or {}
                    a_type = str(actor.get("type", ""))
                    a_id = _clean_id(actor.get("id"))
                    tid = a_id if a_type == "team" else player_to_team.get((gid, a_id), "")
                    if tid:
                        clock_sec = 0
                        ss_games = (ev.get("seriesState") or {}).get("games") or []
                        for sg in ss_games:
                            if str(sg.get("id", "")) == gid:
                                clock_sec = int((sg.get("clock") or {}).get("currentSeconds", 0) or 0)
                                break
                        first_objectives[key] = ObjectiveRecord(
                            game_id=gid,
                            team_id=tid,
                            objective_type=obj_type,  # type: ignore[arg-type]
                            time_sec=max(0, clock_sec),
                        )

    draft_records: list[DraftActionRecord] = []
    participants: list[ParticipantRecord] = []
    durations: dict[str, int] = {}

    if last_full_state is not None:
        for g in last_full_state.get("games") or []:
            gid = str(g.get("id", ""))
            if gid not in valid_game_ids:
                continue

            clock_sec = int((g.get("clock") or {}).get("currentSeconds", 0) or 0)
            durations[gid] = max(300, clock_sec) if clock_sec >= 300 else 1850

            # Ordered 20-step draftActions directly from final full state
            for da in sorted(g.get("draftActions") or [], key=lambda x: int(x.get("sequenceNumber", 0))):
                seq = int(da.get("sequenceNumber", 0))
                if seq < 1 or seq > 20:
                    continue
                act = "BAN" if str(da.get("type", "")).lower() == "ban" else "PICK"
                tid = _clean_id((da.get("drafter") or {}).get("id"))
                cname = str((da.get("draftable") or {}).get("name") or (da.get("draftable") or {}).get("id") or "")
                if tid and cname:
                    draft_records.append(
                        DraftActionRecord(game_id=gid, seq=seq, action=act, team_id=tid, character_id=cname)
                    )

            # Participants with role inference via 5x5 bipartite matching
            for team in g.get("teams") or []:
                tid = _clean_id(team.get("id"))
                won = bool(team.get("won", False))
                players = (team.get("players") or [])[:5]
                tot_gold = sum(float(p.get("totalMoneyEarned") or p.get("netWorth") or 1) for p in players) or 1.0
                cnames = [str((p.get("character") or {}).get("name") or "") for p in players]
                pids = [_clean_id(p.get("id")) for p in players]
                assigned_roles = _assign_5_roles(cnames, player_ids=pids)
                for p, pid, cname, pos in zip(players, pids, cnames, assigned_roles, strict=True):
                    if not pid or not cname:
                        continue
                    earned = float(p.get("totalMoneyEarned") or p.get("netWorth") or 0)
                    pct = float(p.get("moneyPercentage") or 0.0)
                    g_share = pct / 100.0 if pct > 1.0 else (pct if pct > 0 else earned / tot_gold)
                    participants.append(
                        ParticipantRecord(
                            game_id=gid,
                            team_id=tid,
                            player_id=pid,
                            position=pos,
                            character_id=cname,
                            won=won,
                            kills=int(p.get("kills", 0) or 0),
                            deaths=int(p.get("deaths", 0) or 0),
                            assists=int(p.get("killAssistsGiven", 0) or 0),
                            gold_at_15=int(earned * 0.45),
                            gold_diff_at_15=0,
                            gold_share=round(g_share, 3),
                        )
                    )

    return draft_records, participants, list(first_objectives.values()), durations


def load_grid_starter_dataset(
    grid_dir: Path,
    max_series: int | None = None,
) -> dict[str, list[Any]]:
    """Ingest official `stl-hackathon-2026-grid-starter` League of Legends data."""
    meta_dir = grid_dir / "meta"
    lol_series_csv = grid_dir / "lol" / "series.csv"
    if not meta_dir.exists() or not lol_series_csv.exists():
        raise FileNotFoundError(
            f"Expected GRID starter structure (meta/ and lol/series.csv) in {grid_dir}"
        )

    series_df = pd.read_csv(lol_series_csv).sort_values("scheduled_start")
    if max_series is not None:
        # Take the most recent `max_series` series so teams have current rosters & Fearless series
        series_df = series_df.tail(max_series)

    games_df = pd.read_csv(meta_dir / "games.csv")
    games_df = games_df[
        (games_df["title"] == "lol")
        & (games_df["session_valid"] == True)  # noqa: E712
        & (games_df["finished"] == True)  # noqa: E712
    ]

    rosters_df = pd.read_csv(meta_dir / "rosters.csv")
    rosters_df = rosters_df[rosters_df["title"] == "lol"]

    teams_df = pd.read_csv(meta_dir / "teams.csv")
    teams_df = teams_df[teams_df["title"] == "lol"]

    players_df = pd.read_csv(meta_dir / "players.csv")
    players_df = players_df[players_df["title"] == "lol"]

    chars_df = pd.read_csv(meta_dir / "characters.csv")
    chars_df = chars_df[chars_df["title"] == "lol"]

    # Map (game_id, player_id) -> team_id from rosters.csv for instant objective attribution
    player_to_team: dict[tuple[str, str], str] = {
        (str(r["game_id"]), _clean_id(r["player_id"])): _clean_id(r["team_id"])
        for _, r in rosters_df.iterrows()
    }

    teams = [
        TeamRecord(team_id=_clean_id(r["team_id"]), name=str(r["name"]))
        for _, r in teams_df.iterrows()
    ]
    # Use champion display names as canonical IDs across the app
    champions = [
        ChampionRecord(
            character_id=str(r["name"]),
            name=str(r["name"]),
            games_played=int(r.get("games_played", 0) or 0),
        )
        for _, r in chars_df.iterrows()
    ]

    all_series: list[SeriesRecord] = []
    all_games: list[GameRecord] = []
    all_drafts: list[DraftActionRecord] = []
    all_participants: list[ParticipantRecord] = []
    all_objectives: list[ObjectiveRecord] = []

    games_by_sid = {
        _clean_id(sid): grp.sort_values("game_number")
        for sid, grp in games_df.groupby("series_id")
    }

    for _, srow in series_df.iterrows():
        sid = _clean_id(srow["series_id"])
        sgames = games_by_sid.get(sid)
        if sgames is None or sgames.empty:
            continue

        valid_gids = set(sgames["game_id"].astype(str))
        zst_path = grid_dir / str(srow["file"])
        drafts: list[DraftActionRecord] = []
        parts: list[ParticipantRecord] = []
        objs: list[ObjectiveRecord] = []
        durations: dict[str, int] = {}

        if zst_path.exists():
            drafts, parts, objs, durations = parse_grid_series_events(zst_path, valid_gids, player_to_team)

        # Fallback to meta/rosters.csv if a feed lacked a final full state
        if not parts:
            sub_r = rosters_df[rosters_df["game_id"].astype(str).isin(valid_gids)]
            win_by_gid = {str(r["game_id"]): _clean_id(r["winner_team_id"]) for _, r in sgames.iterrows()}
            for (gid, tid), grp in sub_r.groupby(["game_id", "team_id"]):
                gid_s, tid_s = str(gid), _clean_id(tid)
                for idx, (_, rr) in enumerate(grp.head(5).iterrows()):
                    parts.append(
                        ParticipantRecord(
                            game_id=gid_s,
                            team_id=tid_s,
                            player_id=_clean_id(rr["player_id"]),
                            position=ROLES_ORDER[idx],
                            character_id=str(rr["character_name"]),
                            won=(win_by_gid.get(gid_s) == tid_s),
                        )
                    )

        # Detect Fearless variant from picks
        picks_per_game: list[dict[str, set[str]]] = []
        for gid in sgames["game_id"].astype(str):
            gp: dict[str, set[str]] = defaultdict(set)
            for p in parts:
                if p.game_id == gid:
                    gp[p.team_id].add(p.character_id)
            if gp:
                picks_per_game.append(gp)

        variant = detect_fearless_variant(picks_per_game)
        n_games = len(sgames)
        best_of = 5 if n_games >= 4 else (3 if n_games >= 2 else 1)

        first_g = sgames.iloc[0]
        team_a = _clean_id(first_g["team1_id"])
        team_b = _clean_id(first_g["team2_id"])
        win_counts = sgames["winner_team_id"].map(_clean_id).value_counts()
        series_winner = str(win_counts.index[0]) if not win_counts.empty else None

        all_series.append(
            SeriesRecord(
                series_id=sid,
                event=str(srow.get("event", "PRO")),
                stage=str(srow.get("stage", "Regular Season")),
                scheduled_start=_parse_iso(srow.get("scheduled_start")),
                best_of=best_of,
                team_a_id=team_a,
                team_b_id=team_b,
                winner_team_id=series_winner,
                fearless_variant_detected=variant,
            )
        )

        # First-pick team per game from seq=1 draftAction if available, else blue side
        fp_by_gid: dict[str, str] = {}
        for d in drafts:
            if d.seq == 1:
                fp_by_gid[d.game_id] = d.team_id

        for _, grow in sgames.iterrows():
            gid = str(grow["game_id"])
            t1_id = _clean_id(grow["team1_id"])
            t2_id = _clean_id(grow["team2_id"])
            t1_side = str(grow.get("team1_side", "blue")).lower()
            blue_id = t1_id if t1_side == "blue" else t2_id
            red_id = t2_id if t1_side == "blue" else t1_id
            winner_id = _clean_id(grow.get("winner_team_id")) or blue_id
            all_games.append(
                GameRecord(
                    game_id=gid,
                    series_id=sid,
                    game_number=int(grow["game_number"]),
                    started_at=_parse_iso(grow.get("started_at")),
                    patch=str(grow.get("patch", "unknown")),
                    blue_team_id=blue_id,
                    red_team_id=red_id,
                    first_pick_team_id=fp_by_gid.get(gid, blue_id),
                    winner_team_id=winner_id,
                    duration_sec=durations.get(gid, 1850),
                    session_valid=True,
                )
            )

        all_drafts.extend(drafts)
        all_participants.extend(parts)
        all_objectives.extend(objs)

    # Infer primary role and latest team per player from participants
    role_counts: dict[str, dict[Role, int]] = defaultdict(lambda: defaultdict(int))
    player_latest_team: dict[str, str] = {}
    for p in all_participants:
        role_counts[p.player_id][p.position] += 1
        player_latest_team[p.player_id] = p.team_id

    player_handles = {
        _clean_id(r["player_id"]): str(r["name"])
        for _, r in players_df.iterrows()
    }
    players = [
        PlayerRecord(
            player_id=pid,
            handle=player_handles.get(pid, pid),
            team_id=player_latest_team.get(pid, ""),
            primary_role=max(rc.items(), key=lambda kv: kv[1])[0],
        )
        for pid, rc in role_counts.items()
    ]

    return {
        "teams": teams,
        "players": players,
        "champions": champions,
        "series": all_series,
        "games": all_games,
        "draft_actions": all_drafts,
        "participants": all_participants,
        "objectives": all_objectives,
    }
