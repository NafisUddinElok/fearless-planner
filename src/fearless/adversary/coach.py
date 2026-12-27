"""Style-Cloned Adversary Mode (2-ply Beam Search) and Top-5 Hit-Rate Validation.

Correct Fearless levers:
- BAN moves optimize within-game opponent quality loss + opponent ban-style prior (bans reset next game).
- PICK moves optimize two-player series slack denial + own comfort + opponent pick-style prior.
"""

from __future__ import annotations

import math
import time
from collections import Counter
from dataclasses import dataclass
from datetime import UTC, datetime

from scipy.stats import beta as beta_dist

from fearless.domain.rules import ChampionIndex, Ruleset, SeriesState
from fearless.planner.feasibility import score_candidates
from fearless.profiler.pool_profiler import TeamPoolBundle, profile_team_pools
from fearless.store.as_of_store import AsOfStore


@dataclass(frozen=True, slots=True)
class TeamDraftStyle:
    team_id: str
    games_observed: int
    ban_probs: dict[str, float]
    pick_probs: dict[str, float]
    first_pick_probs: dict[str, float]


@dataclass(frozen=True, slots=True)
class AdversaryMove:
    character_id: str
    action: str
    score: float
    rationale: str
    this_game_term: float
    series_denial_term: float
    style_term: float
    elapsed_ms: float
    top_alternatives: tuple[tuple[str, float], ...]


@dataclass(frozen=True, slots=True)
class AdversaryValidationReport:
    decisions_evaluated: int
    presence_baseline_top5: float
    comfort_baseline_top5: float
    generic_adversary_top5: float
    style_cloned_adversary_top5: float
    style_cri_low: float
    style_cri_high: float
    note: str


def learn_team_draft_style(
    store: AsOfStore,
    team_id: str,
    as_of: datetime | None = None,
) -> TeamDraftStyle:
    """Learn an opponent team's historical drafting priors strictly before `as_of`."""
    drafts = store.draft_actions(as_of=as_of)
    if drafts.empty:
        return TeamDraftStyle(team_id, 0, {}, {}, {})

    sub = drafts[drafts["team_id"] == team_id]
    n_games = int(sub["game_id"].nunique())
    if n_games == 0:
        return TeamDraftStyle(team_id, 0, {}, {}, {})

    ban_counts = Counter(sub[sub["action"] == "BAN"]["character_id"].astype(str))
    pick_counts = Counter(sub[sub["action"] == "PICK"]["character_id"].astype(str))
    fp_counts = Counter(sub[(sub["action"] == "PICK") & (sub["seq"].isin([7, 8, 9]))]["character_id"].astype(str))

    total_b = sum(ban_counts.values()) + 5.0
    total_p = sum(pick_counts.values()) + 5.0
    total_fp = sum(fp_counts.values()) + 5.0

    return TeamDraftStyle(
        team_id=team_id,
        games_observed=n_games,
        ban_probs={c: (cnt + 0.25) / total_b for c, cnt in ban_counts.items()},
        pick_probs={c: (cnt + 0.25) / total_p for c, cnt in pick_counts.items()},
        first_pick_probs={c: (cnt + 0.25) / total_fp for c, cnt in fp_counts.items()},
    )


class AdversaryCoach:
    """Fast, deterministic 2-ply beam-search sparring partner with opponent style cloning."""

    def __init__(
        self,
        style: TeamDraftStyle | None = None,
        beam_width: int = 5,
        aggression: float = 0.65,
        style_weight: float = 0.35,
    ) -> None:
        self.style = style
        self.beam_width = beam_width
        self.aggression = aggression
        self.style_weight = style_weight

    def _style_bonus(self, cid: str, action: str, seq: int) -> float:
        if self.style is None or self.style.games_observed == 0 or self.style_weight <= 0:
            return 0.0
        if action == "BAN":
            p = self.style.ban_probs.get(cid, 0.005)
        elif seq in (7, 8, 9):
            p = max(self.style.first_pick_probs.get(cid, 0.005), self.style.pick_probs.get(cid, 0.005))
        else:
            p = self.style.pick_probs.get(cid, 0.005)
        return self.style_weight * (math.log(max(p, 0.005)) + 5.3) * 0.2

    def rank_moves(
        self,
        state: SeriesState,
        champ_index: ChampionIndex,
        adv_bundle: TeamPoolBundle,
        user_bundle: TeamPoolBundle,
        top_k: int = 8,
    ) -> list[AdversaryMove]:
        """Rank legal adversary moves with 2-ply opponent-reply anticipation (<200ms)."""
        t0 = time.perf_counter()
        slot = state.current_game.current_slot
        if slot is None or state.is_series_over:
            return []

        ply1 = score_candidates(
            state=state,
            champ_index=champ_index,
            acting_bundle=adv_bundle,
            opp_bundle=user_bundle,
            top_n=max(top_k, self.beam_width + 3),
            aggression=self.aggression,
        )
        if not ply1:
            return []

        moves: list[AdversaryMove] = []
        for idx, cand in enumerate(ply1):
            style_b = self._style_bonus(cand.character_id, cand.action, slot.seq)
            reply_penalty = 0.0

            # 2-ply lookahead on top `beam_width` moves: anticipate user's immediate best reply
            if idx < self.beam_width and champ_index.has(cand.character_id):
                next_state = state.apply_action(champ_index.bit(cand.character_id))
                next_slot = next_state.current_game.current_slot
                if next_slot is not None and not next_state.is_series_over:
                    next_actor = next_state.current_game.current_acting_team_id
                    if next_actor == user_bundle.team_id:
                        replies = score_candidates(
                            state=next_state,
                            champ_index=champ_index,
                            acting_bundle=user_bundle,
                            opp_bundle=adv_bundle,
                            top_n=2,
                            aggression=0.5,
                        )
                        if replies:
                            reply_penalty = 0.25 * replies[0].total_score

            final_score = cand.total_score + style_b - reply_penalty

            # Build plain-English rationale grounded strictly in the correct Fearless lever
            if cand.action == "BAN":
                rationale = (
                    f"Banned {cand.character_id} to strip your {cand.best_role or 'flex'} comfort "
                    f"for this game (quality {cand.this_game_quality:.2f}; bans reset next game)."
                )
            else:
                rationale = (
                    f"Picked {cand.character_id} ({cand.best_role or 'flex'}, comfort {cand.this_game_quality:.2f}): "
                    + (
                        "permanently denies your pool and pushes your remaining series infeasible!"
                        if cand.breaks_opp_feasibility
                        else (
                            f"locks it out for both teams and pinches your remaining slack (+{cand.opp_slack_delta:.2f})."
                            if cand.opp_slack_delta > 0
                            else "secures high comfort while preserving our late-series slack."
                        )
                    )
                )
            if style_b > 0.12 and self.style is not None:
                rationale += f" Matches {adv_bundle.team_name}'s historical draft style."

            moves.append(
                AdversaryMove(
                    character_id=cand.character_id,
                    action=cand.action,
                    score=round(final_score, 3),
                    rationale=rationale,
                    this_game_term=cand.this_game_quality,
                    series_denial_term=cand.opp_slack_delta,
                    style_term=round(style_b, 3),
                    elapsed_ms=0.0,
                    top_alternatives=(),
                )
            )

        moves.sort(key=lambda m: m.score, reverse=True)
        elapsed = round((time.perf_counter() - t0) * 1000.0, 2)
        alts = tuple((m.character_id, m.score) for m in moves[:5])
        return [
            AdversaryMove(
                character_id=m.character_id,
                action=m.action,
                score=m.score,
                rationale=m.rationale,
                this_game_term=m.this_game_term,
                series_denial_term=m.series_denial_term,
                style_term=m.style_term,
                elapsed_ms=elapsed,
                top_alternatives=alts,
            )
            for m in moves[:top_k]
        ]

    def choose_move(
        self,
        state: SeriesState,
        champ_index: ChampionIndex,
        adv_bundle: TeamPoolBundle,
        user_bundle: TeamPoolBundle,
    ) -> AdversaryMove | None:
        ranked = self.rank_moves(state, champ_index, adv_bundle, user_bundle, top_k=5)
        return ranked[0] if ranked else None


def validate_adversary_hit_rate(
    store: AsOfStore,
    max_series: int = 8,
) -> AdversaryValidationReport:
    """Validate Adversary Top-5 Hit Rate on held-out pro drafts (strictly as-of data)."""
    s_df = store.series().sort_values("scheduled_start")
    g_df = store.games()
    d_df = store.draft_actions()
    c_df = store.champions()
    if s_df.empty or d_df.empty:
        return AdversaryValidationReport(0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, "No draft data.")

    champ_index = ChampionIndex(c_df["character_id"].astype(str).tolist())
    # Evaluate on the most recent `max_series` series so each has rich prior history
    eval_series = s_df.tail(max_series)

    total_decisions = 0
    hits_presence = 0
    hits_comfort = 0
    hits_generic = 0
    hits_styled = 0

    for _, srow in eval_series.iterrows():
        sid = str(srow["series_id"])
        as_of_dt = srow["scheduled_start"].to_pydatetime()
        if as_of_dt.tzinfo is None:
            as_of_dt = as_of_dt.replace(tzinfo=UTC)

        team_a = str(srow["team_a_id"])
        team_b = str(srow["team_b_id"])
        bundle_a = profile_team_pools(store, team_a, as_of=as_of_dt)
        bundle_b = profile_team_pools(store, team_b, as_of=as_of_dt)
        style_a = learn_team_draft_style(store, team_a, as_of=as_of_dt)
        style_b = learn_team_draft_style(store, team_b, as_of=as_of_dt)

        # Global presence ranking strictly before series date
        prior_d = store.draft_actions(as_of=as_of_dt)
        pres_order = [
            str(cid) for cid in prior_d["character_id"].value_counts().index.tolist()
        ] if not prior_d.empty else list(champ_index.all_ids)

        sgames = g_df[g_df["series_id"] == sid].sort_values("game_number")
        ruleset = Ruleset(fearless_mode="HARD", best_of=int(srow["best_of"]))
        first_g = sgames.iloc[0]
        state = SeriesState.new_series(
            ruleset=ruleset,
            team_a_id=team_a,
            team_b_id=team_b,
            game1_blue_team_id=str(first_g["blue_team_id"]),
            game1_first_pick_team_id=str(first_g["first_pick_team_id"]),
        )

        for _, grow in sgames.iterrows():
            gid = str(grow["game_id"])
            gdraft = d_df[d_df["game_id"] == gid].sort_values("seq")
            if len(gdraft) < 20:
                break
            for _, drow in gdraft.iterrows():
                actual_cid = str(drow["character_id"])
                if not champ_index.has(actual_cid):
                    break
                slot = state.current_game.current_slot
                actor_id = state.current_game.current_acting_team_id
                if slot is None or actor_id is None:
                    break

                # Evaluate on key decisions (Ban 1 first 2, Pick 1 first 3, Pick 2 first 2) for speed
                if slot.seq in (1, 2, 7, 8, 9, 17, 18):
                    act_bundle = bundle_a if actor_id == team_a else bundle_b
                    opp_bundle = bundle_b if actor_id == team_a else bundle_a
                    act_style = style_a if actor_id == team_a else style_b
                    unavail = set(champ_index.ids_from_mask(state.unavailable_mask_for(actor_id)))

                    # 1) Presence-only top-5
                    pres_top5 = [c for c in pres_order if c not in unavail][:5]
                    if actual_cid in pres_top5:
                        hits_presence += 1

                    # 2) Comfort-only top-5 (target opp comfort for bans, own comfort for picks)
                    q_source = opp_bundle.quality_by_role() if slot.action == "BAN" else act_bundle.quality_by_role()
                    best_q: dict[str, float] = {}
                    for r_map in q_source.values():
                        for c, q in r_map.items():
                            if c not in unavail and q > best_q.get(c, 0.0):
                                best_q[c] = q
                    comf_top5 = [c for c, _ in sorted(best_q.items(), key=lambda kv: kv[1], reverse=True)[:5]]
                    if actual_cid in comf_top5:
                        hits_comfort += 1

                    # 3) Generic Adversary (style_weight=0)
                    gen_coach = AdversaryCoach(style=None, beam_width=3, aggression=0.6, style_weight=0.0)
                    gen_top5 = [m.character_id for m in gen_coach.rank_moves(state, champ_index, act_bundle, opp_bundle, top_k=5)]
                    if actual_cid in gen_top5:
                        hits_generic += 1

                    # 4) Style-Cloned Adversary
                    sty_coach = AdversaryCoach(style=act_style, beam_width=3, aggression=0.6, style_weight=0.45)
                    sty_top5 = [m.character_id for m in sty_coach.rank_moves(state, champ_index, act_bundle, opp_bundle, top_k=5)]
                    if actual_cid in sty_top5:
                        hits_styled += 1

                    total_decisions += 1

                bit = champ_index.bit(actual_cid)
                if not state.is_legal_action(bit):
                    break
                state = state.apply_action(bit)

            if state.current_game.is_complete and not state.is_series_over:
                state = state.finish_game(str(grow["winner_team_id"]))

    if total_decisions == 0:
        return AdversaryValidationReport(0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, "No valid decisions evaluated.")

    lo, hi = beta_dist.ppf([0.10, 0.90], hits_styled + 1.0, (total_decisions - hits_styled) + 1.0)
    return AdversaryValidationReport(
        decisions_evaluated=total_decisions,
        presence_baseline_top5=round(hits_presence / total_decisions, 3),
        comfort_baseline_top5=round(hits_comfort / total_decisions, 3),
        generic_adversary_top5=round(hits_generic / total_decisions, 3),
        style_cloned_adversary_top5=round(hits_styled / total_decisions, 3),
        style_cri_low=round(float(lo), 3),
        style_cri_high=round(float(hi), 3),
        note="Evaluated strictly as-of each series start date (zero look-ahead leakage).",
    )
