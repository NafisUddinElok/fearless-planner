# Fearless Planner (v2)

> **Cloud9 x JetBrains: Sky's The Limit Hackathon 2026–2027**
> **Category 2:** League of Legends (Macro Scouting & Draft Management) · **Bonus Target:** Best AI-Powered Workflow Story (\$1,000)

**"The pick that wins Game 1 can make Game 5 impossible. Fearless Planner sees it coming."**

Fearless Planner is a quantitative **Series Preparation System** built for pro League of Legends coaching staffs competing under **Best-of-3 and Best-of-5 Fearless Draft** rules. Instead of treating draft as a single-game pick optimizer, Fearless Planner models Fearless Draft as a **two-player, multi-game depleting-resource problem**, combining:

1. **Exact Series Feasibility Engine (Max-Flow + Hall Bottlenecks):** Answers *"Can our roster still field 5 distinct viable champions in every remaining game without reusing any champion?"* Handles flex champions without double-counting and emits exact bottleneck explanations (e.g., *"Jungle + Support share only 4 viable champions for 6 remaining slots"*).
2. **Series Budget Optimizer (MILP):** Integer program (`scipy.optimize.milp`) that plans which comfort picks to **Spend Early (G1–G2)** vs. **Protect Late (G4–G5)** across scenarios (*Balanced*, *Must-Win Next Game*, *Protect Game 5*).
3. **Opponent Macro Dossier + Draft Link-Ups:** Side splits (with 80% CrI), objective control (First Blood, Voidgrubs, Dragon, Tower, Herald, Baron), tempo, and explicit rules connecting opponent macro identity to your remaining Fearless pool.
4. **Style-Cloned Adversary Mode ("Devil's Draft"):** Fast, deterministic 2-ply beam search over bitset-backed `SeriesState` with opponent style cloning, strict separation of **pick** (series lockout) vs. **ban** (single-game) levers, and held-out **Top-5 Hit-Rate Validation** vs. Presence and Comfort baselines.
5. **Pool Burn Audit & League Fearless Insights:** Strictly as-of (zero look-ahead leakage) structural regret auditing with robustness badges and league-wide role depletion curves.
6. **Coach Scrim Overrides & Prep Pack Export:** Lets coaching staffs layer private scrim pools (`Scrim-Ready`, `Pocket`, `Practising`, `Do Not Play`) on top of competitive GRID history and export a 1-click Markdown Prep Pack.

---

## Quick Start (Zero-Friction Judge Run)

### 1. Install
```bash
cd fearless-planner
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

### 2. Run the Interactive War Room (Synthetic Demo Mode — Zero GRID Data Required)
```bash
streamlit run app/main.py
```

### 3. Run Against Official GRID Data (`stl-hackathon-2026-grid-starter`)
Per GRID's strict zero-redistribution license, **clone `stl-hackathon-2026-grid-starter` side-by-side (never inside this repo!)**:
```bash
git clone https://github.com/cloud9esports/stl-hackathon-2026-grid-starter.git ../stl-hackathon-2026-grid-starter
export GRID_DATA_DIR=../stl-hackathon-2026-grid-starter
fearless validate-data
streamlit run app/main.py
```

### 4. Run Tests, Compliance Guard & Static Checks
```bash
pytest -v
ruff check .
mypy src/fearless/domain src/fearless/planner src/fearless/profiler
```

---

## Built with JetBrains (PyCharm + Junie / Air)

- **Committed PyCharm Run Configurations:** `.idea/runConfigurations/` (with `workspace.xml` cleanly gitignored).
- **Spec-Driven Agent Contract:** [`.junie/guidelines.md`](./.junie/guidelines.md) enforces Fearless domain invariants (bans reset per game, exact 20-step draft order, no Pydantic in hot loops, zero GRID data commits).
- **Full Workflow Story:** See [`AI_SHOWCASE.md`](./AI_SHOWCASE.md) and [`docs/methodology.md`](./docs/methodology.md).

## License & Compliance
- Code released under the **MIT License** ([`LICENSE`](./LICENSE)).
- Zero copyrighted Riot artwork or logos; champion names come strictly as text.
- Automated `tests/compliance/test_no_grid_data_leaked.py` guarantees zero raw or derived GRID data is ever committed.
