"""100% Synthetic Pro League Fixture Generator (Zero GRID Data).

Generates a realistic 8-team, 48-series (18 Bo5 + 30 Bo3) Hard Fearless pro season
with exact 20-step tournament drafts, flex champions, team-specific macro identities,
and realistic Game 1-2 pool-burn decisions for testing and license-compliant public demos.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any

import numpy as np

from fearless.ingest.schemas import (
    ChampionRecord,
    DraftActionRecord,
    GameRecord,
    ObjectiveRecord,
    ParticipantRecord,
    PlayerRecord,
    Role,
    SeriesRecord,
    TeamRecord,
)

ROLES: tuple[Role, ...] = ("TOP", "JNG", "MID", "BOT", "SUP")

# Exact 20-step tournament draft order: (action, slot) where slot 0 = first-pick, 1 = second-pick
DRAFT_SEQUENCE_20: tuple[tuple[str, int], ...] = (
    ("BAN", 0), ("BAN", 1), ("BAN", 0), ("BAN", 1), ("BAN", 0), ("BAN", 1),
    ("PICK", 0), ("PICK", 1), ("PICK", 1), ("PICK", 0), ("PICK", 0), ("PICK", 1),
    ("BAN", 1), ("BAN", 0), ("BAN", 1), ("BAN", 0),
    ("PICK", 1), ("PICK", 0), ("PICK", 0), ("PICK", 1),
)

# Role champion pools (intentionally includes flex champions like Poppy, Gragas, Aurora, Galio, Pantheon)
ROLE_META_POOLS: dict[Role, list[str]] = {
    "TOP": ["KSante", "Rumble", "Renekton", "Gnar", "Jax", "Aatrox", "Ornn", "Ambessa", "Sion", "Gwen", "Jayce", "Camille", "Gragas", "Aurora", "Poppy"],
    "JNG": ["Vi", "Sejuani", "Maokai", "XinZhao", "Wukong", "Skarner", "Zyra", "Brand", "Lillia", "Nidalee", "LeeSin", "Viego", "Nocturne", "JarvanIV", "Pantheon", "Poppy", "Gragas"],
    "MID": ["Azir", "Orianna", "Ahri", "Sylas", "Yone", "Corki", "Tristana", "Akali", "LeBlanc", "Syndra", "Viktor", "Hwei", "Aurora", "Galio", "Neeko"],
    "BOT": ["Varus", "Kalista", "Ashe", "Kaisa", "Xayah", "Ezreal", "Jhin", "Lucian", "Zeri", "Jinx", "MissFortune", "Caitlyn", "Sivir", "Ziggs"],
    "SUP": ["Rell", "Nautilus", "Rakan", "Alistar", "Leona", "Braum", "Renata", "Nami", "Lulu", "Thresh", "Bard", "TahmKench", "Poppy", "Galio", "Pantheon"],
}

SYNTHETIC_TEAMS: list[dict[str, Any]] = [
    {"id": "T_C9S", "name": "Cloudline Nine", "region": "LTA", "early_aggro": 0.72, "target_role": "JNG", "blue_bias": 0.58},
    {"id": "T_APX", "name": "Apex Titans", "region": "LCK", "early_aggro": 0.78, "target_role": "SUP", "blue_bias": 0.62},
    {"id": "T_SOL", "name": "Solaris Gaming", "region": "LCK", "early_aggro": 0.42, "target_role": "MID", "blue_bias": 0.54},
    {"id": "T_VGD", "name": "Vanguard Esports", "region": "LEC", "early_aggro": 0.65, "target_role": "JNG", "blue_bias": 0.55},
    {"id": "T_KST", "name": "Kestrel Five", "region": "LEC", "early_aggro": 0.51, "target_role": "BOT", "blue_bias": 0.50},
    {"id": "T_IRN", "name": "Ironclad", "region": "LTA", "early_aggro": 0.46, "target_role": "TOP", "blue_bias": 0.53},
    {"id": "T_NVA", "name": "Nova Pulse", "region": "LCS", "early_aggro": 0.60, "target_role": "SUP", "blue_bias": 0.56},
    {"id": "T_DRF", "name": "Driftworks", "region": "LCS", "early_aggro": 0.38, "target_role": "JNG", "blue_bias": 0.49},
]

PLAYER_HANDLES: dict[str, tuple[str, str, str, str, str]] = {
    "T_C9S": ("ThanatosX", "BlaberX", "LokiX", "ZvenX", "VulcanX"),
    "T_APX": ("Kaelen", "Rivenor", "Chovix", "Peyzra", "Delightor"),
    "T_SOL": ("Zeuron", "Oneris", "Fakero", "Gumayus", "Keriak"),
    "T_VGD": ("BrokenB", "Yikez", "Capso", "HansS", "Mikyv"),
    "T_KST": ("Oscarin", "Razorko", "Humano", "Noahk", "Junix"),
    "T_IRN": ("Impacto", "Umtix", "Apax", "Yeono", "CoreJ"),
    "T_NVA": ("Bwipox", "Inspirx", "Quado", "Massux", "BusioX"),
    "T_DRF": ("DhoklaX", "ContractX", "Palafox", "TacticalX", "HuhiX"),
}


def generate_synthetic_league(seed: int = 42, ref_end: datetime | None = None) -> dict[str, list[Any]]:
    """Generate a deterministic, 100% synthetic Hard Fearless pro league dataset."""
    rng = np.random.default_rng(seed)
    end_dt = ref_end or datetime(2026, 12, 26, 18, 0, tzinfo=UTC)
    start_dt = end_dt - timedelta(days=95)

    teams = [TeamRecord(team_id=t["id"], name=t["name"], region=t["region"]) for t in SYNTHETIC_TEAMS]
    team_meta = {t["id"]: t for t in SYNTHETIC_TEAMS}

    players: list[PlayerRecord] = []
    team_roster: dict[str, dict[Role, str]] = {}
    player_comfort_order: dict[str, list[str]] = {}

    for t in SYNTHETIC_TEAMS:
        tid = t["id"]
        team_roster[tid] = {}
        for role, handle in zip(ROLES, PLAYER_HANDLES[tid], strict=True):
            pid = f"P_{tid}_{role}"
            players.append(PlayerRecord(player_id=pid, handle=handle, team_id=tid, primary_role=role))
            team_roster[tid][role] = pid
            # Give each player a distinct comfort ranking (narrower for JNG/SUP to reflect pro Fearless pressure)
            pool = ROLE_META_POOLS[role].copy()
            rng.shuffle(pool)
            # Keep top 5-7 as core comfort picks, rest as situational
            player_comfort_order[pid] = pool

    # Schedule: 30 Bo3 regular season + 18 Bo5 playoffs (48 series total)
    schedule: list[tuple[str, str, int, str]] = []
    t_ids = [t["id"] for t in SYNTHETIC_TEAMS]
    # Round robin Bo3 (28) + 2 tiebreakers = 30 Bo3
    for i in range(len(t_ids)):
        for j in range(i + 1, len(t_ids)):
            schedule.append((t_ids[i], t_ids[j], 3, "Regular Season"))
    schedule.append((t_ids[0], t_ids[1], 3, "Regular Season"))
    schedule.append((t_ids[2], t_ids[3], 3, "Regular Season"))

    # 18 Bo5 Playoff / Invitational series
    bo5_pairs = [
        (0, 1), (0, 2), (1, 2), (0, 3), (1, 3), (2, 3),
        (0, 4), (1, 5), (2, 6), (3, 7), (4, 5), (6, 7),
        (0, 1), (0, 2), (1, 3), (0, 3), (2, 4), (1, 2),
    ]
    for a_i, b_i in bo5_pairs:
        schedule.append((t_ids[a_i], t_ids[b_i], 5, "Playoffs"))

    series_list: list[SeriesRecord] = []
    games_list: list[GameRecord] = []
    drafts_list: list[DraftActionRecord] = []
    participants_list: list[ParticipantRecord] = []
    objectives_list: list[ObjectiveRecord] = []
    champ_counts: dict[str, int] = {}

    total_s = len(schedule)
    for s_idx, (team_a, team_b, best_of, stage) in enumerate(schedule):
        sid = f"SYN_S{s_idx + 1:03d}"
        s_dt = start_dt + timedelta(days=(90.0 * s_idx / max(1, total_s - 1)))
        wins_needed = (best_of // 2) + 1
        wins = {team_a: 0, team_b: 0}
        locked_champs: set[str] = set()

        blue_team, red_team = (team_a, team_b) if s_idx % 2 == 0 else (team_b, team_a)
        game_num = 0
        # Force several Bo5s to go to Game 4-5 so Fearless depletion is rich
        force_long = best_of == 5 and (s_idx % 2 == 0)

        while wins[team_a] < wins_needed and wins[team_b] < wins_needed:
            game_num += 1
            gid = f"{sid}_G{game_num}"
            g_dt = s_dt + timedelta(minutes=50 * (game_num - 1))
            patch = "2026.1" if s_idx < 20 else ("2026.2" if s_idx < 36 else "2026.3")

            banned: set[str] = set()
            picked_this_game: set[str] = set()
            team_picks: dict[str, dict[Role, str]] = {blue_team: {}, red_team: {}}
            slot_teams = (blue_team, red_team)

            for seq_idx, (act, slot) in enumerate(DRAFT_SEQUENCE_20, start=1):
                acting_team = slot_teams[slot]
                opp_team = slot_teams[1 - slot]
                unavailable = locked_champs | banned | picked_this_game

                if act == "BAN":
                    # Style-driven ban: target opponent's signature role 55% of the time
                    target_role = team_meta[acting_team]["target_role"]
                    if rng.random() < 0.55:
                        opp_pid = team_roster[opp_team][target_role]
                        cands = [c for c in player_comfort_order[opp_pid][:6] if c not in unavailable]
                    else:
                        r_pick = ROLES[int(rng.integers(0, 5))]
                        opp_pid = team_roster[opp_team][r_pick]
                        cands = [c for c in player_comfort_order[opp_pid][:6] if c not in unavailable]
                    if not cands:
                        all_c = [c for pool in ROLE_META_POOLS.values() for c in pool if c not in unavailable]
                        cands = all_c[:5]
                    chosen = cands[0]
                    banned.add(chosen)
                    drafts_list.append(
                        DraftActionRecord(game_id=gid, seq=seq_idx, action="BAN", team_id=acting_team, character_id=chosen)
                    )
                else:
                    # Pick an unfilled role; prefer JNG/SUP/MID early like pro meta
                    unfilled = [r for r in ("JNG", "MID", "SUP", "BOT", "TOP") if r not in team_picks[acting_team]]
                    role_choice = unfilled[0]
                    pid = team_roster[acting_team][role_choice]
                    avail = [c for c in player_comfort_order[pid] if c not in unavailable]
                    if not avail:
                        avail = [c for c in ROLE_META_POOLS[role_choice] if c not in unavailable]
                    if not avail:
                        # Role pool completely exhausted by Game 5 Fearless -> off-meta flex pick!
                        avail = [c for pool in ROLE_META_POOLS.values() for c in pool if c not in unavailable]
                    # Pick top comfort with slight stochasticity
                    top_k = avail[: min(3, len(avail))]
                    weights = np.array([0.65, 0.25, 0.10][: len(top_k)], dtype=float)
                    weights /= weights.sum()
                    chosen = str(rng.choice(top_k, p=weights))
                    picked_this_game.add(chosen)
                    team_picks[acting_team][role_choice] = chosen
                    drafts_list.append(
                        DraftActionRecord(game_id=gid, seq=seq_idx, action="PICK", team_id=acting_team, character_id=chosen)
                    )

            # Hard Fearless: lock all 10 picked champions for the rest of the series (bans reset!)
            locked_champs.update(picked_this_game)
            for c in picked_this_game:
                champ_counts[c] = champ_counts.get(c, 0) + 1

            # Determine winner (with slight comfort & blue-side edge, or alternating for long Bo5s)
            if force_long and game_num <= 4:
                winner = blue_team if game_num % 2 == 1 else red_team
            else:
                blue_p = team_meta[blue_team]["blue_bias"]
                winner = blue_team if rng.random() < blue_p else red_team
            loser = red_team if winner == blue_team else blue_team
            wins[winner] += 1

            # Game duration & macro objectives tied to team early_aggro
            aggro_avg = 0.5 * (team_meta[blue_team]["early_aggro"] + team_meta[red_team]["early_aggro"])
            dur_sec = int(np.clip(rng.normal(2050 - 320 * aggro_avg, 210), 1320, 2900))

            games_list.append(
                GameRecord(
                    game_id=gid,
                    series_id=sid,
                    game_number=game_num,
                    started_at=g_dt,
                    patch=patch,
                    blue_team_id=blue_team,
                    red_team_id=red_team,
                    first_pick_team_id=blue_team,
                    winner_team_id=winner,
                    duration_sec=dur_sec,
                    session_valid=True,
                )
            )

            # Macro objectives
            for obj_type, base_t in (
                ("FIRST_BLOOD", 280),
                ("FIRST_VOIDGRUBS", 390),
                ("FIRST_DRAGON", 460),
                ("FIRST_TOWER", 820),
                ("FIRST_HERALD", 920),
                ("FIRST_BARON", 1450),
            ):
                p_blue = 0.5 + 0.35 * (team_meta[blue_team]["early_aggro"] - team_meta[red_team]["early_aggro"])
                p_blue += 0.14 if winner == blue_team else -0.14
                p_blue = float(np.clip(p_blue, 0.12, 0.88))
                obj_team = blue_team if rng.random() < p_blue else red_team
                objectives_list.append(
                    ObjectiveRecord(
                        game_id=gid,
                        team_id=obj_team,
                        objective_type=obj_type,  # type: ignore[arg-type]
                        time_sec=max(90, int(rng.normal(base_t, 55))),
                    )
                )

            # Participants
            gold_shares = {"TOP": 0.21, "JNG": 0.19, "MID": 0.23, "BOT": 0.25, "SUP": 0.12}
            for tid in (blue_team, red_team):
                won_flag = tid == winner
                for role in ROLES:
                    pid = team_roster[tid][role]
                    cid = team_picks[tid][role]
                    gd15 = int(rng.normal(380 if won_flag else -380, 420))
                    participants_list.append(
                        ParticipantRecord(
                            game_id=gid,
                            team_id=tid,
                            player_id=pid,
                            position=role,
                            character_id=cid,
                            won=won_flag,
                            kills=int(max(0, rng.poisson(4.5 if won_flag else 2.1))),
                            deaths=int(max(0, rng.poisson(1.8 if won_flag else 4.2))),
                            assists=int(max(0, rng.poisson(7.0 if won_flag else 3.5))),
                            gold_at_15=5200 + gd15 // 2,
                            gold_diff_at_15=gd15,
                            gold_share=gold_shares[role],
                        )
                    )

            # Loser chooses side for next game (typically picks Blue)
            blue_team, red_team = loser, winner

        series_winner = team_a if wins[team_a] > wins[team_b] else team_b
        series_list.append(
            SeriesRecord(
                series_id=sid,
                event="Synthetic Pro Circuit 2026",
                stage=stage,
                scheduled_start=s_dt,
                best_of=best_of,
                team_a_id=team_a,
                team_b_id=team_b,
                winner_team_id=series_winner,
                fearless_variant_detected="HARD",
            )
        )

    all_champs = sorted({c for pool in ROLE_META_POOLS.values() for c in pool})
    champions = [
        ChampionRecord(character_id=c, name=c, games_played=champ_counts.get(c, 0))
        for c in all_champs
    ]

    return {
        "teams": teams,
        "players": players,
        "champions": champions,
        "series": series_list,
        "games": games_list,
        "draft_actions": drafts_list,
        "participants": participants_list,
        "objectives": objectives_list,
    }
