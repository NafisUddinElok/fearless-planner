# Fearless Planner — Mathematical & Statistical Methodology

## 1. Zero Look-Ahead Leakage (`AsOfStore`)
Every profiler, macro dossier, adversary style model, and historical audit accepts an explicit `as_of: datetime` cutoff and queries only games with `started_at < as_of`. This prevents future match outcomes or picks from leaking into historical evaluations.

## 2. Comfort & Empirical Bayes Shrinkage
- **Recency-Weighted Comfort (Primary Signal):**
  $$\text{comfort}_{p,c} = \sum_{g:\, p\text{ played }c,\, t_g < t} 2^{-(t - t_g)/h}, \quad h = 45\text{ days}$$
  Normalized within player to `quality[p, c] in [0, 1]`. Coach scrim overrides (`Scrim-Ready`, `Pocket`, `Practising`, `Do Not Play`) merge cleanly on top of competitive GRID comfort.
- **Shrunk Win Rate (Secondary, Tooltip Only):**
  $$\hat\theta_{p,c} = \frac{W_{p,c} + k\mu_c}{N_{p,c} + k}, \quad \text{80\% CrI from }\mathrm{Beta}(W + k\mu_c, N - W + k(1-\mu_c))$$
  where prior strength $k \in [10, 60]$ is estimated via method of moments across player-champion pairs ($\tau^2 = s^2_{\text{raw}} - \overline{\mu(1-\mu)/N}$). At pro sample sizes, $\tau^2 \approx 0$, confirming that raw player-champion win rates are mostly noise—so we rank by comfort and report win rates only with intervals.

## 3. Exact Series Feasibility (Max-Flow & Hall's Theorem)
Given remaining games $G$ and locked set $L$, we build a flow network:
- `SOURCE -> champ c` (capacity 1, for $c \notin L$)
- `champ c -> role r` (capacity 1, for $c \in V_r \setminus L$)
- `role r -> SINK` (capacity $G$)

The series is **feasible** iff `max_flow == 5 * G`. Exact role slack and minimal **Hall bottlenecks** are computed over all $2^5 - 1 = 31$ non-empty role subsets $S$:
$$\text{margin}(S) = \left|\bigcup_{r \in S} (V_r \setminus L)\right| - G\cdot|S|$$
This handles flex champions exactly without double-counting.

## 4. Series Budget Optimizer (MILP)
Solved with `scipy.optimize.milp`:
- Binary variables $x_{c,g,r} \in \{0, 1\}$ assigning champion $c$ to role $r$ in remaining game $g$.
- Maximize $\sum w_g \cdot \text{avail}_{c,g} \cdot \text{quality}_{r,c} \cdot x_{c,g,r}$ subject to $\sum_c x_{c,g,r} = 1$ (fill every slot) and $\sum_{g,r} x_{c,g,r} \le 1$ (Hard Fearless uniqueness).

## 5. Adversary Mode & Defensible Pool Burn Audit
- **Levers:** Bans affect only the current game (bans reset every game); picks lock champions across the remaining series.
- **Validation:** Held-out Top-5 Hit Rate evaluated strictly as-of each series start date against Presence-only and Comfort-only baselines.
- **Pool Burn Audit:** Flags structural regret only when all 7 criteria hold (as-of pools, unused near-substitute, later forced off-pool pick, saved pick not opponent-picked/banned, opponent draft held fixed, robustness across $\ge 2/3$ threshold settings, and strictly structural—never causal win—claims).
