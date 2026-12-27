"""Fearless Planner — Interactive Streamlit War Room (Prep, Stage Day, Review & Overrides)."""

from __future__ import annotations

import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from fearless.adversary.coach import (  # noqa: E402
    AdversaryCoach,
    learn_team_draft_style,
    validate_adversary_hit_rate,
)
from fearless.audit.pool_burn_audit import audit_series_pool_burn, compute_league_fearless_insights  # noqa: E402
from fearless.domain.rules import ROLES, ChampionIndex, Ruleset, SeriesState, load_rulesets  # noqa: E402
from fearless.export.prep_pack import render_prep_pack_markdown  # noqa: E402
from fearless.ingest.grid_loader import load_grid_starter_dataset  # noqa: E402
from fearless.macro.dossier import build_macro_dossier  # noqa: E402
from fearless.planner.budget_optimizer import BudgetScenario, optimize_series_budget  # noqa: E402
from fearless.planner.feasibility import (  # noqa: E402
    evaluate_ban_out_risk,
    evaluate_series_feasibility,
    score_candidates,
)
from fearless.profiler.pool_profiler import CoachOverride, load_champion_tags, profile_team_pools  # noqa: E402
from fearless.store.as_of_store import AsOfStore  # noqa: E402
from fearless.synthetic.generator import generate_synthetic_league  # noqa: E402

TAGS_PATH = PROJECT_ROOT / "data" / "tags.yaml"
RULESETS_PATH = PROJECT_ROOT / "data" / "rulesets.yaml"

st.set_page_config(
    page_title="Fearless Planner — LoL Series Preparation System",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Original, clean esports war-room styling (zero Riot artwork)
st.markdown(
    """
    <style>
      .stApp { background-color: #0B1120; color: #E2E8F0; }
      .fp-banner {
        background: linear-gradient(90deg, #0F172A 0%, #0C2B46 100%);
        border-left: 4px solid #00AEEF;
        padding: 0.9rem 1.2rem;
        border-radius: 8px;
        margin-bottom: 1rem;
      }
      .fp-pill-ok { background:#064E3B; color:#6EE7B7; padding:2px 8px; border-radius:999px; font-weight:600; font-size:0.82rem; }
      .fp-pill-warn { background:#78350F; color:#FCD34D; padding:2px 8px; border-radius:999px; font-weight:600; font-size:0.82rem; }
      .fp-pill-bad { background:#7F1D1D; color:#FCA5A5; padding:2px 8px; border-radius:999px; font-weight:600; font-size:0.82rem; }
      .fp-card {
        background: #111827;
        border: 1px solid #1E293B;
        border-radius: 8px;
        padding: 0.9rem 1rem;
        margin-bottom: 0.8rem;
      }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Loading analytical store...")
def load_store(grid_dir_str: str | None) -> tuple[AsOfStore, bool]:
    if grid_dir_str:
        p = Path(grid_dir_str).expanduser()
        if p.exists() and (p / "meta").exists() and (p / "lol" / "series.csv").exists():
            records = load_grid_starter_dataset(p, max_series=120)
            store = AsOfStore(source_name=f"GRID Official ({p.name})")
            store.load_records(records)
            return store, True
    records = generate_synthetic_league(seed=42)
    store = AsOfStore(source_name="Synthetic Pro Circuit 2026 (Zero GRID Data)")
    store.load_records(records)
    return store, False


def _slack_color(val: int) -> str:
    if val < 0:
        return "background-color: #7F1D1D; color: #FECACA; font-weight: 700;"
    if val == 0:
        return "background-color: #78350F; color: #FDE68A; font-weight: 700;"
    if val == 1:
        return "background-color: #1E3A8A; color: #BFDBFE;"
    return "background-color: #064E3B; color: #A7F3D0;"


def main() -> None:
    # Sidebar: data source, teams, ruleset
    st.sidebar.title("Fearless Planner v2")
    st.sidebar.caption("Exact Series Feasibility · Budget Optimizer · Macro Scouting · Adversary")

    default_grid = os.environ.get("GRID_DATA_DIR", str(PROJECT_ROOT.parent / "stl-hackathon-2026-grid-starter"))
    use_grid = st.sidebar.checkbox("Use local GRID starter repo (if cloned)", value=Path(default_grid).exists())
    grid_input = st.sidebar.text_input("GRID_DATA_DIR", value=default_grid) if use_grid else None

    store, is_real_grid = load_store(grid_input)
    _, tags = load_champion_tags(TAGS_PATH)
    rulesets = load_rulesets(RULESETS_PATH)

    if is_real_grid:
        st.sidebar.success(f"Loaded: {store.source_name}")
    else:
        st.sidebar.info("Public/Demo Mode: 100% synthetic pro league (zero GRID data). Point GRID_DATA_DIR at a local clone of stl-hackathon-2026-grid-starter for 745 real series.")

    teams_df = store.teams()
    # Keep teams that actually have profiled games in the loaded store
    active_tids = set(store.participants()["team_id"].astype(str).unique()) if not store.participants().empty else set()
    if active_tids:
        teams_df = teams_df[teams_df["team_id"].astype(str).isin(active_tids)].sort_values("name")
    team_options = dict(zip(teams_df["name"].astype(str), teams_df["team_id"].astype(str), strict=False))
    team_names = list(team_options.keys())

    c9_idx = next((i for i, n in enumerate(team_names) if "cloud9" in n.lower() or "cloudline" in n.lower()), 0)
    own_name = st.sidebar.selectbox("Your Team", team_names, index=c9_idx)
    opp_default_idx = (c9_idx + 1) % len(team_names) if len(team_names) > 1 else 0
    opp_name = st.sidebar.selectbox("Opponent Team", team_names, index=opp_default_idx)
    own_id = team_options[own_name]
    opp_id = team_options[opp_name]

    ruleset_key = st.sidebar.selectbox(
        "Fearless Ruleset",
        list(rulesets.keys()),
        format_func=lambda k: rulesets[k].name,
        index=0,
    )
    ruleset: Ruleset = rulesets[ruleset_key]

    if "coach_overrides" not in st.session_state:
        st.session_state["coach_overrides"] = []
    overrides: list[CoachOverride] = st.session_state["coach_overrides"]

    own_bundle = profile_team_pools(store, own_id, overrides=overrides)
    opp_bundle = profile_team_pools(store, opp_id)
    champ_index = ChampionIndex(store.champions()["character_id"].astype(str).tolist())

    # Initialize or reset interactive SeriesState when teams or ruleset change
    state_sig = (own_id, opp_id, ruleset.name, ruleset.fearless_mode, ruleset.best_of)
    if st.session_state.get("series_sig") != state_sig or "series_state" not in st.session_state:
        st.session_state["series_sig"] = state_sig
        st.session_state["series_state"] = SeriesState.new_series(
            ruleset=ruleset,
            team_a_id=own_id,
            team_b_id=opp_id,
            game1_blue_team_id=own_id,
            game1_first_pick_team_id=own_id,
        )
        st.session_state["state_history"] = []
        st.session_state["last_adv_move"] = None

    state: SeriesState = st.session_state["series_state"]
    own_locked = set(champ_index.ids_from_mask(state.locked_mask_for(own_id)))
    opp_locked = set(champ_index.ids_from_mask(state.locked_mask_for(opp_id)))
    rem_g = max(1, state.max_remaining_games)

    own_feas = evaluate_series_feasibility(
        own_bundle.viable_pools_by_role(),
        own_locked,
        remaining_games=rem_g,
        opponent_deny_probs=opp_bundle.opponent_deny_probs(rem_g),
    )
    opp_feas = evaluate_series_feasibility(
        opp_bundle.viable_pools_by_role(),
        opp_locked,
        remaining_games=rem_g,
        opponent_deny_probs=own_bundle.opponent_deny_probs(rem_g),
    )

    # Top Header Banner
    feas_badge = (
        '<span class="fp-pill-ok">SERIES FEASIBLE</span>'
        if own_feas.feasible
        else '<span class="fp-pill-bad">SERIES INFEASIBLE</span>'
    )
    st.markdown(
        f"""
        <div class="fp-banner">
          <div style="display:flex; justify-content:space-between; align-items:center;">
            <div>
              <h2 style="margin:0; color:#F8FAFC;">Fearless Planner — {own_name} vs {opp_name}</h2>
              <div style="color:#94A3B8; font-size:0.9rem;">
                {ruleset.name} · Game {state.current_game.game_number} (Score {state.team_a_wins}–{state.team_b_wins}) ·
                {own_feas.tightest_bottleneck.explanation}
              </div>
            </div>
            <div>{feas_badge}</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    tab_prep, tab_stage, tab_audit, tab_overrides = st.tabs(
        [
            "1. Prep: Macro Dossier & Budget Plan",
            "2. Stage Day: Series Board & Adversary",
            "3. Review: Pool Burn Audit & League Insights",
            "4. Coach Scrim Overrides & Validation",
        ]
    )

    # ------------------------------------------------------------------
    # TAB 1: PREP (MACRO DOSSIER + SERIES BUDGET OPTIMIZER + PREP PACK)
    # ------------------------------------------------------------------
    with tab_prep:
        dossier = build_macro_dossier(
            store, opp_id, own_bundle=own_bundle, locked_champions=own_locked, tags=tags
        )

        c1, c2, c3, c4 = st.columns(4)
        c1.metric(f"{opp_name} Games (As-Of)", dossier.total_games)
        c2.metric("Overall Win Rate", f"{dossier.overall_win_rate:.0%}")
        c3.metric("Avg Game Duration", f"{dossier.avg_duration_sec // 60}m {dossier.avg_duration_sec % 60:02d}s")
        c4.metric("Early-Skirmish Share", f"{dossier.early_skirmish_share:.0%}")

        col_l, col_r = st.columns([1.15, 1.0])
        with col_l:
            st.subheader(f"Opponent Macro Dossier — {opp_name}")
            if dossier.draft_linkups:
                st.markdown("**Macro → Draft Link-Ups**")
                for lk in dossier.draft_linkups:
                    icon = "🔴" if lk.severity == "HIGH" else "🟡"
                    st.warning(f"{icon} **{lk.macro_finding}**  \n→ {lk.draft_implication}")

            if dossier.side_stats:
                side_df = pd.DataFrame(
                    [
                        {
                            "Side": s.side,
                            "Games": s.games,
                            "Wins": s.wins,
                            "Win Rate": f"{s.win_rate:.0%}",
                            "80% CrI": f"[{s.cri_low:.0%}, {s.cri_high:.0%}]",
                        }
                        for s in dossier.side_stats
                    ]
                )
                st.dataframe(side_df, use_container_width=True, hide_index=True)

            if dossier.objective_stats:
                obj_df = pd.DataFrame(
                    [
                        {
                            "Objective": o.objective_type,
                            "n": o.games_with_data,
                            "Control %": f"{o.control_rate:.0%}",
                            "WR When Secured": f"{o.win_rate_when_secured:.0%}",
                            "Avg Time": f"{o.avg_time_sec // 60}:{o.avg_time_sec % 60:02d}",
                        }
                        for o in dossier.objective_stats
                    ]
                )
                st.dataframe(obj_df, use_container_width=True, hide_index=True)

        with col_r:
            st.subheader("Series Budget Optimizer (MILP)")
            scenario: BudgetScenario = st.radio(
                "Budget Scenario",
                ["Balanced", "Must-Win Next Game", "Protect Game 5"],
                horizontal=True,
            )  # type: ignore[assignment]
            plan = optimize_series_budget(
                own_bundle=own_bundle,
                opp_bundle=opp_bundle,
                locked_champions=own_locked,
                start_game=state.current_game.game_number,
                total_games_to_plan=rem_g,
                scenario=scenario,
            )

            if plan.feasible:
                st.success(plan.note)
                st.markdown(f"**Spend Early (G1–G2):** `{', '.join(plan.spend_early) or '—'}`")
                st.markdown(f"**Protect Late (G4–G5):** `{', '.join(plan.protect_late) or '—'}`")
                st.markdown(f"**Flex Reserves:** `{', '.join(plan.flex_reserves) or 'None'}`")

                plan_df = pd.DataFrame(
                    [
                        {
                            "Game": f"Game {a.game_number}",
                            "Role": a.role,
                            "Champion": a.character_id,
                            "Comfort": a.quality,
                            "Avail. Prob": f"{a.availability_prob:.0%}",
                        }
                        for a in plan.assignments
                    ]
                )
                st.dataframe(plan_df, use_container_width=True, hide_index=True)
            else:
                st.error(plan.note)

            prep_md = render_prep_pack_markdown(own_bundle, opp_bundle, dossier, own_feas, plan)
            st.download_button(
                "Download Coach Prep Pack (Markdown)",
                data=prep_md,
                file_name=f"prep_pack_{own_id}_vs_{opp_id}.md",
                mime="text/markdown",
                use_container_width=True,
            )

        st.caption(f"Statistical Honesty: {own_bundle.win_rate_signal_note}")

    # ------------------------------------------------------------------
    # TAB 2: STAGE DAY (RESOURCE GRID + INTERACTIVE BOARD + ADVERSARY)
    # ------------------------------------------------------------------
    with tab_stage:
        st.subheader("Series Resource Grid (Exact Max-Flow Role Slack)")
        grid_rows = []
        for role in ROLES:
            own_p = own_bundle.players_by_role.get(role)
            opp_p = opp_bundle.players_by_role.get(role)
            row = {
                "Role": role,
                f"{own_name} Player": own_p.handle if own_p else "—",
                f"{own_name} Slack": own_feas.role_slack[role],
                f"{own_name} Exp. Slack": own_feas.expected_role_slack[role],
                f"{opp_name} Player": opp_p.handle if opp_p else "—",
                f"{opp_name} Slack": opp_feas.role_slack[role],
            }
            grid_rows.append(row)
        res_df = pd.DataFrame(grid_rows)
        st.dataframe(
            res_df.style.map(_slack_color, subset=[f"{own_name} Slack", f"{opp_name} Slack"]),
            use_container_width=True,
            hide_index=True,
        )

        # Ban-out risk strip (within-game)
        ban_risks = evaluate_ban_out_risk(state, champ_index, own_bundle)
        at_risk = [b for b in ban_risks if b.at_risk]
        if at_risk:
            for b in at_risk:
                st.error(
                    f"Single-Game Ban-Out Risk — **{b.role} ({b.player_handle})**: only "
                    f"**{b.available_now}** viable champion(s) open this game while {opp_name} still has "
                    f"**{b.opponent_bans_remaining}** ban(s) left!"
                )

        # Controls + Adversary Mode
        col_board, col_ai = st.columns([1.2, 1.0])
        with col_board:
            g = state.current_game
            slot = g.current_slot
            st.markdown(
                f"### Game {g.game_number} Draft Board "
                f"(`Blue: {own_name if g.blue_team_id == own_id else opp_name}` · "
                f"`Step {g.step}/20`)"
            )
            if own_locked:
                st.caption(f"Fearless Locked Champions ({len(own_locked)}): {', '.join(sorted(own_locked))}")

            if state.is_series_over:
                st.success(f"Series Complete! Final Score: {own_name} {state.team_a_wins} – {state.team_b_wins} {opp_name}")
            elif g.is_complete:
                st.info("Draft complete (20/20). Record the game winner to advance (ONLY picks lock; bans reset!).")
                w_col1, w_col2 = st.columns(2)
                if w_col1.button(f"{own_name} Won Game {g.game_number}", use_container_width=True):
                    st.session_state["state_history"].append(state)
                    st.session_state["series_state"] = state.finish_game(own_id)
                    st.rerun()
                if w_col2.button(f"{opp_name} Won Game {g.game_number}", use_container_width=True):
                    st.session_state["state_history"].append(state)
                    st.session_state["series_state"] = state.finish_game(opp_id)
                    st.rerun()
            else:
                assert slot is not None
                actor_id = g.current_acting_team_id
                actor_name = own_name if actor_id == own_id else opp_name
                st.markdown(f"**Current Turn:** `{slot.phase}` — **{actor_name}** to **{slot.action}** (Step {slot.seq}/20)")

                unavail = set(champ_index.ids_from_mask(state.unavailable_mask_for(actor_id or own_id)))
                legal_champs = [c for c in champ_index.all_ids if c not in unavail]
                chosen_c = st.selectbox("Select Champion", legal_champs, key=f"pick_box_{g.game_number}_{g.step}")

                b1, b2, b3 = st.columns(3)
                if b1.button(f"Lock {slot.action}: {chosen_c}", type="primary", use_container_width=True):
                    st.session_state["state_history"].append(state)
                    st.session_state["series_state"] = state.apply_action(champ_index.bit(chosen_c))
                    st.rerun()
                if b2.button("Undo Last Action", use_container_width=True, disabled=not st.session_state["state_history"]):
                    st.session_state["series_state"] = st.session_state["state_history"].pop()
                    st.rerun()
                if b3.button("Reset Series", use_container_width=True):
                    st.session_state.pop("series_state", None)
                    st.rerun()

            # Show current game picks & bans
            a_picks = champ_index.ids_from_mask(g.team_a_picks_mask)
            b_picks = champ_index.ids_from_mask(g.team_b_picks_mask)
            bans_now = champ_index.ids_from_mask(g.banned_mask)
            st.markdown(f"**{own_name} Picks:** `{', '.join(a_picks) or '—'}`")
            st.markdown(f"**{opp_name} Picks:** `{', '.join(b_picks) or '—'}`")
            st.markdown(f"**Current Game Bans (reset next game):** `{', '.join(bans_now) or '—'}`")

        with col_ai:
            st.markdown("### Devil's Draft — Style-Cloned Adversary & Scorer")
            aggression = st.slider("Aggression (Comfort ↔ Series Denial)", 0.0, 1.0, 0.65, 0.05)
            style_weight = st.slider("Opponent Style-Cloning Strength", 0.0, 0.8, 0.35, 0.05)

            if not state.is_series_over and not state.current_game.is_complete:
                actor_id = state.current_game.current_acting_team_id
                act_b = own_bundle if actor_id == own_id else opp_bundle
                other_b = opp_bundle if actor_id == own_id else own_bundle

                if st.button("Let Style-Cloned Adversary Play This Turn", use_container_width=True):
                    style = learn_team_draft_style(store, actor_id or opp_id)
                    coach = AdversaryCoach(style=style, beam_width=5, aggression=aggression, style_weight=style_weight)
                    mv = coach.choose_move(state, champ_index, act_b, other_b)
                    if mv is not None:
                        st.session_state["last_adv_move"] = mv
                        st.session_state["state_history"].append(state)
                        st.session_state["series_state"] = state.apply_action(champ_index.bit(mv.character_id))
                        st.rerun()

                last_mv = st.session_state.get("last_adv_move")
                if last_mv is not None:
                    st.info(
                        f"**Last Adversary Move ({last_mv.elapsed_ms:.1f} ms):** "
                        f"{last_mv.action} **{last_mv.character_id}** (score {last_mv.score:+.2f})  \n"
                        f"{last_mv.rationale}"
                    )

                cands = score_candidates(state, champ_index, act_b, other_b, top_n=8, aggression=aggression)
                if cands:
                    cand_df = pd.DataFrame(
                        [
                            {
                                "Champion": c.character_id,
                                "Role": c.best_role or "Flex",
                                "Total": c.total_score,
                                "Comfort": c.this_game_quality,
                                "Own ΔSlack": c.own_slack_delta,
                                "Opp Pinch": c.opp_slack_delta,
                                "Alert": "BREAKS FEASIBILITY" if c.breaks_own_feasibility else ("PINCHES OPP" if c.breaks_opp_feasibility else ""),
                            }
                            for c in cands
                        ]
                    )
                    st.dataframe(cand_df, use_container_width=True, hide_index=True)

    # ------------------------------------------------------------------
    # TAB 3: REVIEW (POOL BURN AUDIT & LEAGUE FEARLESS INSIGHTS)
    # ------------------------------------------------------------------
    with tab_audit:
        st.subheader("League Fearless Insights")
        insights = compute_league_fearless_insights(store)
        st.info(insights.headline_finding)

        ic1, ic2, ic3 = st.columns(3)
        ic1.metric("Hard Fearless Series", insights.hard_fearless_series_count)
        ic2.metric("Bo5 Reaching Game 4+", insights.bo5_reaching_g4_plus)
        if insights.infeasible_g5_win_rate is not None and insights.infeasible_g5_cri is not None:
            ic3.metric(
                f"Infeasible G5 WR (n={insights.infeasible_g5_n})",
                f"{insights.infeasible_g5_win_rate:.0%}",
                delta=f"80% CrI [{insights.infeasible_g5_cri[0]:.0%}, {insights.infeasible_g5_cri[1]:.0%}]",
            )
        else:
            ic3.metric("Infeasible G5 Cases", insights.infeasible_g5_n)

        if insights.depletion_curve:
            dep_df = pd.DataFrame(
                [
                    {
                        "Game": d.game_number,
                        "Role": d.role,
                        "Avg Viable Remaining": d.avg_remaining_viable,
                        "Off-Pool Pick Rate": f"{d.off_pool_pick_rate:.0%}",
                        "n": d.sample_n,
                    }
                    for d in insights.depletion_curve
                ]
            )
            piv = dep_df.pivot(index="Game", columns="Role", values="Avg Viable Remaining")
            st.markdown("**Average Viable Champions Remaining by Game Number**")
            st.line_chart(piv)

        st.divider()
        st.subheader("Pool Burn Audit (Defensible Structural Regret)")
        s_df = store.series()
        bo5_df = s_df[(s_df["best_of"] >= 3) & (s_df["fearless_variant_detected"] == "HARD")].sort_values(
            "scheduled_start", ascending=False
        )
        if not bo5_df.empty:
            s_labels = {
                f"{r['series_id']} ({r['stage']}, Bo{r['best_of']}, {str(r['scheduled_start'])[:10]})": str(r["series_id"])
                for _, r in bo5_df.head(20).iterrows()
            }
            sel_label = st.selectbox("Select Historical Series to Audit", list(s_labels.keys()))
            audit = audit_series_pool_burn(store, s_labels[sel_label])
            st.caption(audit.disclaimer)
            if audit.regret_flags:
                for f in audit.regret_flags:
                    badge = "ROBUST (≥2/3 thresholds)" if f.robust else "Borderline (1/3)"
                    st.warning(f"**[{badge}] {f.team_name} · {f.player_handle} ({f.role})**  \n{f.explanation}")
            else:
                st.success("No structural pool-burn regrets detected under strict as-of criteria for this series.")

    # ------------------------------------------------------------------
    # TAB 4: COACH SCRIM OVERRIDES, ADVERSARY VALIDATION & DATA GATE
    # ------------------------------------------------------------------
    with tab_overrides:
        col_ov, col_val = st.columns([1.0, 1.1])
        with col_ov:
            st.subheader(f"Coach Scrim Pool Overrides ({own_name})")
            st.caption("GRID only sees stage games. Add scrim-ready or pocket picks here to update feasibility live.")
            role_sel = st.selectbox("Role", list(ROLES))
            prof = own_bundle.players_by_role.get(role_sel)
            if prof:
                champ_sel = st.selectbox("Champion", list(champ_index.all_ids), key="ov_champ")
                status_sel = st.selectbox("Status", ["Scrim-Ready", "Pocket", "Practising", "Do Not Play"])
                conf_sel = st.slider("Coach Confidence", 1, 5, 4)
                if st.button("Add / Update Scrim Override", type="primary"):
                    new_ov = CoachOverride(
                        player_id=prof.player_id,
                        character_id=champ_sel,
                        status=status_sel,  # type: ignore[arg-type]
                        confidence=conf_sel,
                    )
                    existing = [
                        o for o in st.session_state["coach_overrides"]
                        if not (o.player_id == new_ov.player_id and o.character_id == new_ov.character_id)
                    ]
                    existing.append(new_ov)
                    st.session_state["coach_overrides"] = existing
                    st.rerun()

            if overrides:
                st.dataframe(
                    pd.DataFrame([o.model_dump() for o in overrides]),
                    use_container_width=True,
                    hide_index=True,
                )
                if st.button("Clear All Overrides"):
                    st.session_state["coach_overrides"] = []
                    st.rerun()

        with col_val:
            st.subheader("Adversary Top-5 Hit-Rate Validation (As-Of Held-Out Drafts)")
            if st.button("Run Held-Out Pro Draft Validation", type="primary"):
                with st.spinner("Evaluating Adversary vs Presence & Comfort baselines (strictly as-of)..."):
                    val_rep = validate_adversary_hit_rate(store, max_series=6)
                st.session_state["val_rep"] = val_rep

            val_rep = st.session_state.get("val_rep")
            if val_rep is not None:
                st.dataframe(
                    pd.DataFrame(
                        [
                            {"Model": "Presence-Only Baseline", "Top-5 Hit Rate": f"{val_rep.presence_baseline_top5:.1%}"},
                            {"Model": "Comfort-Only Baseline", "Top-5 Hit Rate": f"{val_rep.comfort_baseline_top5:.1%}"},
                            {"Model": "Generic Adversary (β=0)", "Top-5 Hit Rate": f"{val_rep.generic_adversary_top5:.1%}"},
                            {
                                "Model": "Style-Cloned Adversary",
                                "Top-5 Hit Rate": f"{val_rep.style_cloned_adversary_top5:.1%} (80% CrI {val_rep.style_cri_low:.1%}–{val_rep.style_cri_high:.1%})",
                            },
                        ]
                    ),
                    use_container_width=True,
                    hide_index=True,
                )
                st.caption(f"Evaluated n={val_rep.decisions_evaluated} draft decisions. {val_rep.note}")

            st.divider()
            st.subheader("10-Point Binary Data Gate Report")
            gate = store.validate()
            gate_df = pd.DataFrame(
                [{"Check": k, "Status": "PASS" if ok else "FAIL"} for k, ok in gate.checks.items()]
            )
            st.dataframe(gate_df, use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()
