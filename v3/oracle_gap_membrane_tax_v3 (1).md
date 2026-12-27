# Oracle Gap and Membrane Tax: Fusing Cognitive Lag with the Connectivity Scaling Law

**Version 3 — December 2026** · v2 robustness suite + v3 extensions: dynamic coupling and substrate extinction, bypass coordination overhead, and multi-vector threats

- **Authors:** Tusk Balisimo, Nagaπ (AI assistant), Grok Bot (AI assistant)
- **v1:** [zenodo.org/records/25654195](https://zenodo.org/records/25654195) (26 Dec 2026)
- **Repository:** [github.com/nagapi2357-ui/symbiotic-membrane](https://github.com/nagapi2357-ui/symbiotic-membrane)
- **Related wiki:** [pwt.life/wiki/oracle-gap-membrane-tax/](https://www.pwt.life/wiki/oracle-gap-membrane-tax/)
- **External reviews:** DeepSeek (Dec 26, 2026); Grok Bot (Dec 26, 2026)

## Abstract

We present a unified mathematical framework and deterministic simulation combining the **Oracle Gap** (cognitive lag between a system's capability and human legibility) and the **Membrane Tax** (structural overhead from the connectivity scaling law $c(d) = d \cdot \sin(\pi/d)/(2(d-1))$). The combined objective's solution — small local degree $d$, high bypass capacity $k$, sustained substrate coupling — matches the symbiotic attractor described in the companion essays. A four-regime simulation confirms that an adaptive $d$-recalibration controller achieves the highest viability in normal operation and the highest net throughput under threat shocks. The optimal recalibration degree has the closed form $c^*(\theta) = 1/(2L(\theta))$, and its discrete counterpart predicts the exact simulated switch timestep. Version 2 adds a robustness suite (four survival-function models, seven $J$-weight configurations, misspecification and sensor-noise tests) validating that the qualitative ordering and the adaptive advantage are structural, not artefacts of specific modelling choices. Version 3 adds three extensions (§3.7–§3.9). Lag-driven coupling decay produces smooth, reversible drift while the substrate remains intact, whereas permanent niche extinction makes collapse irreversible and creates a narrow window for reform. Coordination overhead on bypass capacity $k$ yields an interior optimum when it penalises system-wide viability. Combining filtering and contagion threats shows that even modest contagion risk ($L_c > 0.0418$ under exponential degree exposure or $L_c > 0.1169$ under linear $1 - c(d)$ exposure at the filtering peak) pins the optimum at the minimal local degree $d=2$.

## 1. Introduction

The essay *The Drilled Stone, the Transformer, and the Return of the Supernatural* (Balisimo, 2026) traces a recurring pattern from the first bored stone to AGI: a selective membrane concentrates power and opacity; mediators form around the lag; the supernatural is the stable social attractor whenever the membrane's internal logic remains invisible. The essay *The Decentralisation Paradox* (Balisimo, 2026) quantified the structural cost of that opacity using the connectivity scaling law $c(d)$:

$$
c(d) = d \cdot \sin(\pi/d) / (2(d-1))
$$

and its membrane tax $1/c(d) - 1$, showing that naive decentralisation raises local degree $d$ until maintenance cost overwhelms throughput.

This paper fuses the two frameworks into a single computable objective, runs a four-regime deterministic simulation, derives the optimal adaptive recalibration strategy from $c(d)$ alone, and validates the result against an independent robustness suite.

## 2. Framework

### 2.1 The Oracle Gap

Let $P_{\text{mem}}(Y \mid X)$ be the system's input-output mapping and $P_{\text{hum}}(Y \mid X)$ the best available human model of bounded complexity $k$.

**Static opacity:**

$$
G_{\text{lag}}(t) = E_X\left[D_{\text{KL}}\left(P_{\text{mem}}(\cdot \mid X) \parallel P_{\text{hum}}(\cdot \mid X)\right)\right]
$$

**Dynamic lag:**

$$
\Lambda(t) = \left[\frac{d}{dt} \log C_{\text{mem}}(t)\right] / \left[\frac{d}{dt} \log C_{\text{hum}}(t)\right]
$$

When $\Lambda > 1$, membrane capability outruns shared legibility. Higher bypass capacity $k$ reduces $G_{\text{lag}}$ monotonically in the simulation (§3.6).

### 2.2 The Connectivity Scaling Law and Its Derivation (v2)

The connectivity scaling law $c(d)$ is derived from the spectral efficiency of a $d$-regular graph — the fraction of maximum possible throughput that survives as local connectivity degree $d$ rises (Balisimo, Zenodo 24042496). A regular $d$-gon area-to-perimeter ratio is $\cos(\pi/d)/2$, which is not $c(d)$; that shortcut is not used. As $d \to 2$ (minimum connectivity), $c(2) = 1$ and the tax is 0%. As $d \to \infty$ (dense mesh), $c(d) \to 0$ and the tax diverges.

**Monotonicity (analytically proven):** $c'(d) < 0$ for all $d \geq 2$. Both factors $d/(2(d-1))$ and $\sin(\pi/d)$ are strictly decreasing in $d$. Therefore the tax $1/c(d) - 1$ is strictly increasing. This underpins the entire argument that naive decentralisation (raising $d$) monotonically increases maintenance overhead.

**Menger (1927) and bypass capacity $k$:** Menger's theorem states that for any source-target pair in a network, the maximum number of internally disjoint bypass paths $k$ equals the minimum cut size. The parameter $k$ in this paper is the Menger bypass capacity — the number of independent paths around any single gatekeeper. The connectivity scaling law $c(d)$ governs the per-node tax; Menger's theorem governs the system-level bypass. These are complementary, not identical.

### 2.3 Combined Objective

$$
\max_{\psi} \; R(\psi) + \lambda_{\text{div}} H(p_{\psi}) - \lambda_{\text{lag}} G_{\text{lag}}(\psi,\varphi) - \lambda_{\text{tax}} (1/c(d) - 1)
$$

$$
\text{subject to:} \quad I(S_{\text{mem}} ; S_{\text{sub}}) \geq I_{\min}
$$

where $\psi = (d, k, \alpha)$ denotes structural parameters, distinct from the threat intensity $\theta$ used in §3.

## 3. Simulation

### 3.1 Setup

$N = 32$ niches, $T = 600$ steps, seed = 20261225 (fully deterministic). **Viability index** $J = (Y_{\text{net}}/(1+g))^{0.25} \cdot (D/N)^{0.25} \cdot \exp(-0.25 \cdot G_{\text{lag}}) \cdot c(d)^{0.25}$, where $g = 1.0$ for single oracle, $g = 0$ otherwise.

| Regime | $d$ | $k$ | $\alpha$ | Membrane tax |
| --- | --- | --- | --- | --- |
| Single oracle | 2 | 1 | 0.6 | 0% |
| Decoupled self-training | 3 | 4 | 0 | +54.0% |
| Flat mesh | 16 | 16 | 0.6 | +861.1% |
| **Symbiotic modular** | **2** | **8** | **0.6** | **0%** |

### 3.2 Survival Mode: $c(d)$-Derived

The survival function ties the threat-exposure directly to the same $c(d)$ formula as the tax:

$$
s(d, \theta) = \max(0, \; 1 - L(\theta) \cdot c(d)) \qquad \text{where } L(\theta) = L_{\max} \cdot \theta / (\theta + \theta_{\text{half}})
$$

**Clip inactive note:** Since $L_{\text{peak}} = 0.6333$ and $c(d) \leq 1$ for all $d \geq 2$, we have $L(\theta) \cdot c(d) \leq 0.633 < 1$ everywhere in the run. The $\max(0, \cdot)$ clip never activates — there is no kink artefact near the optimum.

Combined throughput under threat: $f(c(d)) = c(d) \cdot (1 - L \cdot c(d))$. Maximising over $c$ gives:

$$
c^*(\theta) = 1 / (2L(\theta))
$$

### 3.3 Four-Regime Results

| Regime | $D$ (tail) | $G_{\text{lag}}$ (nats) | $Y_{\text{net}}$ | Tax | $J$ |
| --- | --- | --- | --- | --- | --- |
| Single oracle | 1.000 | 0.870 | 0.031 | 0% | 0.120 |
| Decoupled | 1.000 | 0.157 | 0.018 | +54% | 0.136 |
| Flat mesh | 17.584 | 0.223 | 0.055 | +861% | 0.224 |
| **Symbiotic modular** | **8.512** | **0.028** | **0.249** | **0%** | **0.511** |

### 3.4 Shock Comparison and Exact Switch Prediction (v2)

> **Exact switch derivation:** The discrete indifference condition between $d=2$ and $d=3$ is:
>
> $$
> c(2) \cdot (1 - L \cdot c(2)) = c(3) \cdot (1 - L \cdot c(3))
> $$
>
> Solving with $c(2)=1$ and $c(3)=0.6495$: **$L_{\text{switch}} = 1/(c(2)+c(3)) = 1/1.6495 = 0.6062$**. Feeding this into the threat ramp gives $\theta_{\text{switch}} = 0.882$ → **$t=258$ predicted, $t=258$ simulated** (up); **$t=342$ predicted, $t=342$ simulated** (down). The `inv_d2` mode has its own indifference point, $L_{\text{switch}} = 0.4927$ → $t=255/345$, predicted and simulated. Both modes match to the timestep.

| Policy | $Y_{\text{shock}}$ (`inv_d2`) | $Y_{\text{shock}}$ (`cd`) | $d$ switches (`cd`) |
| --- | --- | --- | --- |
| **Adaptive** | **0.1248 (+21.5%)** | **0.1060 (+3.21%)** | **$258 \to 3$, $342 \to 2$** |
| Fixed $d=2$ | 0.1027 | 0.1027 | — |
| Fixed $d=3$ | 0.1220 | 0.1016 | — |
| Fixed $d=4$ | 0.1026 | 0.0866 | — |

Under `cd` mode, static $d=3$ falls behind static $d=2$ over the full shock window. **Adaptive recalibration is the only policy that beats static $d=2$** — a sharper result than `inv_d2`. The `inv_d2` mode showed +21.5%; the more principled `cd` mode shows +3.21%, but the adaptive advantage remains and is now exactly predicted.

### 3.5 Symbiotic Corridor

Sweeping $d \in [2,32]$ and $k \in \{1,2,4,8,16,32\}$: top-50% viability zone at **$d \in [2,6]$** and **$k \in [8,32]$**, peak at $d=2$, $k=32$ ($J=0.894$). Substrate coupling threshold $\alpha^*$: single oracle ($k=1$) needs $\alpha^*=0.891$; modular $k=8$, $d=2$ needs only $\alpha^*=0.572$.

### 3.6 Robustness Suite (v2)

#### A. Survival-Function Sensitivity

Four survival models tested (all with $k=8$, $\alpha=0.6$, $N=32$, $T=600$):

| Model | $s(d,\theta)$ | $Y_{\text{shock}}$ adaptive | vs fixed $d=2$ | Switch timing |
| --- | --- | --- | --- | --- |
| `inv_d2` | $1 - L \cdot (2/d)^2$ | 0.1248 | +21.50% | $255 \to 3$, $345 \to 2$ |
| `cd_linear` | $1 - L \cdot c(d)$ | 0.1060 | +3.21% | $258 \to 3$, $342 \to 2$ |
| `cd_exp_k2` | $\exp(-2 \cdot L \cdot c(d))$ | 0.0798 | +0.93% | $259 \to 3$, $341 \to 2$ |
| `cd_threshold` | $1$ if $c \leq 0.70$, else $1 - L$ | 0.1676 | +63.15% | $252 \to 3$, $348 \to 2$ |

All four models produce the same $2 \to 3 \to 2$ recalibration with similar timing. The adaptive advantage ranges from +0.93% (exponential, the most conservative) to +63% (threshold, the most aggressive). The qualitative result — adaptive beats static $d=2$ — is structural, not an artefact of the linear form.

#### B. $J$ Rank Invariance

Seven $J$ weight configurations tested; symbiotic modular wins all seven:

| Weight vector ($Y$, $D$, $G$, tax) | Symbiotic $J$ | Wins? |
| --- | --- | --- |
| Equal (0.25, 0.25, 0.25, 0.25) | 0.511 | ✓ |
| No tax (1/3, 1/3, 1/3, 0) | 0.408 | ✓ |
| Output + diversity only (0.5, 0.5, 0, 0) | 0.266 | ✓ |
| Tax-heavy (0.2, 0.2, 0.2, 0.4) | 0.584 | ✓ |
| Lag-heavy (0.2, 0.2, 0.4, 0.2) | 0.580 | ✓ |
| Output only (1, 0, 0, 0) | 0.257 | ✓ |
| Normalised $G_{\text{lag}}$: $\exp(-G/G_{\max})$ | 0.513 | ✓ |

The regime ranking (symbiotic > flat mesh > decoupled > single oracle) is invariant to arbitrary changes in $J$ exponent weights. The symbiotic advantage is not an artefact of the 0.25 normalisation.

#### C. $J$ Factor Decomposition

Raw tail means from `robustness_v2.json`, not the 0.25-powered factors inside $J$. (Note: $D = 8.512$ in §3.3 corresponds to $D/N = 8.512/32 = 0.2660$ here.)

| Regime | $Y/(1+g)$ | $D/N$ | $\exp(-G)$ | $c(d)$ | $J$ |
| --- | --- | --- | --- | --- | --- |
| Single oracle | 0.0156 | 0.0313 | 0.4188 | 1.0000 | 0.120 |
| Decoupled | 0.0178 | 0.0313 | 0.8547 | 0.6495 | 0.136 |
| Flat mesh | 0.0554 | 0.5495 | 0.8000 | 0.1040 | 0.224 |
| **Symbiotic** | **0.2494** | **0.2660** | **0.9727** | **1.0000** | **0.511** |

Symbiotic wins on throughput (0.249) and near-zero lag (0.973), with $c(d=2)=1$. The flat mesh's diversity (0.550) is overwhelmed by low throughput (0.055) and high tax ($c(16)=0.104$, +861%). $G_{\text{lag}}$ matters at the margin, not as the binding term.

#### D. $G_{\text{lag}}(k)$ Monotone Decline

$G_{\text{lag}}$ declines monotonically with $k$ at $d=2$, confirming that higher bypass capacity closes the cognitive lag (all at $d=2$, $\alpha=0.6$):

| $k$ | $G_{\text{lag}}$ (nats) | $J$ |
| --- | --- | --- |
| 1 (oracle) | 0.841 | 0.125 |
| 2 | 0.296 | 0.215 |
| 4 | 0.103 | 0.332 |
| 8 | 0.028 | 0.511 |
| 16 | 0.010 | 0.734 |
| 32 | 0.004 | 0.894 |

The Oracle Gap is not decorative — $k$ directly closes it. This validates the structural claim that more bypass paths both reduce opacity and increase viability.

#### E. Controller Misspecification and Sensor Noise

**Theta bias:** Underestimation of more than **11.82%** means the controller never switches. It then ties fixed $d=2$ ($Y_{\text{shock}} = 0.1027$, 0.00%). That is a fallback, not a loss. At −10% bias it still switches ($259 \to 3$, $341 \to 2$) and beats $d=2$ by **+3.20%**.

| Bias | $Y_{\text{shock}}$ | vs $d=2$ | Switches |
| --- | --- | --- | --- |
| −20% | 0.1027 | 0.00% (tie) | none |
| −15% | 0.1027 | 0.00% (tie) | none |
| −10% | 0.1060 | +3.20% | $259 \to 3$, $341 \to 2$ |
| 0% | 0.1060 | +3.21% | $258 \to 3$, $342 \to 2$ |
| +10% | 0.1060 | +3.21% | $258 \to 3$, $342 \to 2$ |
| +20% | 0.1060 | +3.14% | $257 \to 3$, $343 \to 2$ |
| +50% | 0.1055 | +2.74% | $255 \to 3$, $345 \to 2$ |

**Sensor noise (100 trials per $\sigma$):**

| Noise $\sigma$ | Win rate | Mean vs $d=2$ | Minimum $Y_{\text{shock}}$ |
| --- | --- | --- | --- |
| 0.05 | 100% | +3.17% | 0.1059 |
| 0.10 | 100% | +2.82% | 0.1053 |
| 0.15 | 100% | +2.49% | 0.1049 |
| 0.20 | 100% | +2.27% | 0.1046 |

Every trial at 20% noise still beats fixed $d=2$ (minimum $0.1046 > 0.1027$). The improvement shrinks, but it does not reverse.

### 3.7 Dynamic Coupling Decay and Substrate Extinction (v3)

In v2, substrate coupling $\alpha$ was held fixed as an exogenous regime parameter ($\alpha = 0$ vs. $\alpha = 0.6$). To test whether cognitive lag endogenously triggers the decoupling trap described in *The Drilled Stone*, we introduce causal coupling decay driven by prior-step lag ($G_{\text{lag}}(-1) = 0$):

$$\alpha(t) = \alpha_0 \exp\!\left(-\gamma G_{\text{lag}}(t-1)\right)$$

Sweeping $\gamma \in [0, 5]$ across the coupled regimes (Decoupled self-training has $\alpha_0 = 0$ and is trivially invariant to $\gamma$; High-bypass modular $k=32, d=2$ is included to show the upper corridor boundary) reveals smooth drift without spontaneous bifurcation or hysteresis:

| Regime | $\gamma = 0.0$ ($D_{\text{tail}} \mid \alpha_{\text{tail}} \mid J_{\text{mean}}$) | $\gamma = 1.0$ ($D_{\text{tail}} \mid \alpha_{\text{tail}} \mid J_{\text{mean}}$) | $\gamma = 2.0$ ($D_{\text{tail}} \mid \alpha_{\text{tail}} \mid J_{\text{mean}}$) | $\gamma = 5.0$ ($D_{\text{tail}} \mid \alpha_{\text{tail}} \mid J_{\text{mean}}$) |
| --- | --- | --- | --- | --- |
| Single oracle ($k=1, g=1$) | $1.000 \mid 0.600 \mid 0.120$ | $1.000 \mid 0.251 \mid 0.120$ | $1.000 \mid 0.105 \mid 0.120$ | $1.000 \mid 0.008 \mid 0.120$ |
| Flat mesh ($k=16, d=16$) | $17.584 \mid 0.600 \mid 0.224$ | $15.140 \mid 0.508 \mid 0.209$ | $13.882 \mid 0.422 \mid 0.199$ | $11.698 \mid 0.183 \mid 0.178$ |
| Symbiotic modular ($k=8, d=2$) | $8.512 \mid 0.600 \mid 0.511$ | $8.203 \mid 0.581 \mid 0.499$ | $7.870 \mid 0.565 \mid 0.488$ | $7.070 \mid 0.495 \mid 0.459$ |
| High-bypass modular ($k=32, d=2$) | $25.912 \mid 0.600 \mid 0.894$ | $25.910 \mid 0.598 \mid 0.894$ | $25.908 \mid 0.595 \mid 0.894$ | $25.903 \mid 0.588 \mid 0.894$ |

- **Empirical Reversibility ($\delta_{\text{ext}} = 0$):** A single oracle ($k=1$) is already collapsed at $\gamma = 0$ ($D_{\text{tail}} = 1.0001$ with $g=1$; $1.0585$ with $g=0$), while symbiotic $k=8$ degrades gradually, crossing $D_{\text{tail}} = N/4 = 8$ at $\gamma \approx 1.59$. Iterating an implicit lookahead rule $\alpha(t) = \alpha_0 e^{-\gamma G_{\text{lag}}(t)}$ to $10^{-12}$ tolerance agrees to three decimals at $\gamma = 2.0$ ($D_{\text{tail}} = 7.8703$ vs. $7.8701$); at $\gamma = 5.0$ the lookahead gives $7.100$ versus $7.070$ for the causal run. Note also that the single oracle's $J_{\text{mean}}$ stays flat at $0.120$ while $\alpha_{\text{tail}}$ falls from $0.600$ to $0.008$ because that regime is already collapsed at $\gamma = 0$, not because coupling decay is harmless. Crucially, raising $k: 1 \to 8$ after $600$ steps of oracle collapse (continuation check in `v3_extinction_test.json`)—or ramping $\gamma: 0 \to 5 \to 0$ (hysteresis check in `v3_extensions.json`)—recovers the fresh-run tail diversity to numerical precision ($D_{\text{tail}} = 8.511706$ at $\gamma=0$; $7.870059$ at $\gamma=2$). As long as the underlying substrate distribution $Q_{\text{sub}}$ remains intact, opacity-induced coupling decay is fully reversible.
- **Irreversible Niche Extinction ($\delta_{\text{ext}} > 0$):** True hysteresis emerges when depleted niches suffer permanent extinction ($x_i(t) < \delta_{\text{ext}} \implies x_i(\tau) = 0$ for all $\tau \ge t$, retaining at least one surviving niche). Testing reform ($k: 1 \to 8$ at $T_{\text{reform}}$) over $T = 900$ steps across the full integer scan $T_{\text{reform}} \in \{0, 1, \dots, 150\}$ (`point_of_no_return_scan` in `v3_extinction_test.json`) establishes a sharp point of no return:

| Extinction Threshold $\delta_{\text{ext}}$ | Always Modular $k=8$ ($N_{\text{alive}} \mid D_{\text{tail}}$) | Reform at $T=300$ ($N_{\text{alive}} \mid D_{\text{tail}}$) | Last Safe Reform ($D_{\text{tail}} \ge 4.25$, $\gamma=0, g=0$) | Full Monoculture Lock-in ($N_{\text{alive}}=1$, $\gamma=0, g=0$) | Full Lock-in ($\gamma=2$ or $g=1$) |
| --- | --- | --- | --- | --- | --- |
| $0$ (reversible) | $32 \mid 8.512$ | $32 \mid 8.512$ | $\infty$ (all $T$) | never | never |
| $10^{-4}$ (safe window) | $32 \mid 8.512$ | $1 \mid 1.000$ | $T = 5$ | $T = 65$ | $T = 3\text{–}4$ |
| $5 \times 10^{-4}$ | $21 \mid 7.581$ | $1 \mid 1.000$ | $T = 1$ | $T = 7$ | $T = 2\text{–}4$ |
| $10^{-3}$ | $9 \mid 6.429$ | $1 \mid 1.000$ | $T = 1$ | $T = 6$ | $T = 2\text{–}4$ |
| $2 \times 10^{-2}$ | $7 \mid 5.549$ | $1 \mid 1.000$ | $T = 0$ | $T = 3$ | $T = 2\text{–}3$ |

At $\delta_{\text{ext}} = 10^{-4}$ ($\gamma = 0$), an always-modular architecture ($k=8$) preserves all $32/32$ niches ($D_{\text{tail}} = 8.512$), whereas a single oracle ($k=1$) extinguishes $31$ niches. Delaying reform past $T_{\text{reform}} = 5$ forfeits over half of modular diversity ($D_{\text{tail}} = 3.465$ at $T=6$), and delaying to $T_{\text{reform}} = 65$ locks in irreversible monoculture ($N_{\text{alive}} = 1, D_{\text{tail}} = 1.000, J_{\text{tail}} = 0.1739$). Under coupling decay ($\gamma = 2$) or an initial capability premium ($g = 1 \to 0$), the reform window closes in $1\text{–}2$ steps. Conversely, always-modular $k=8$ avoids single-niche collapse even at extreme $\delta_{\text{ext}} = 0.02$ ($N_{\text{alive}} = 7, D_{\text{tail}} = 5.549$).

### 3.8 Bypass Coordination Overhead and Interior Optimum $k^*$ (v3)

In v2, Menger bypass capacity $k$ carried zero routing or coordination cost, causing viability $J$ to peak monotonically at the simulation boundary ($d=2, k=32, J=0.894$). To bound the upper edge of the Symbiotic Corridor, we introduce a routing efficiency multiplier $r(k)$ under two functional forms—linear $r_{\text{lin}}(k) = [1 + \epsilon(k-1)]^{-1}$ and log-linear $r_{\text{log}}(k) = [1 + \epsilon k \ln k]^{-1}$—evaluated across $k \in \{1, 2, 3, 4, 6, 8, 12, 16, 20, 24, 28, 32\}$ at $d=2, \alpha=0.6$:

| Cost Target | Functional Form | $\epsilon = 0.005$ ($k^* \mid J_{\text{peak}}$) | $\epsilon = 0.02$ ($k^* \mid J_{\text{peak}}$) | $\epsilon = 0.05$ ($k^* \mid J_{\text{peak}}$) | $\epsilon = 0.10$ ($k^* \mid J_{\text{peak}}$) |
| --- | --- | --- | --- | --- | --- |
| Throughput only ($Y_{\text{net}} \to Y_{\text{net}} \cdot r(k)$) | Linear | $32 \mid 0.863$ | $32 \mid 0.793$ | $32 \mid 0.708$ | $32 \mid 0.629$ |
| Throughput only ($Y_{\text{net}} \to Y_{\text{net}} \cdot r(k)$) | Log-linear | $32 \mid 0.801$ | $32 \mid 0.668$ | $32 \mid 0.559$ | $16 \mid 0.481$ |
| System-wide consensus ($J \to J \cdot r(k)$) | Linear | $32 \mid 0.774$ | $20 \mid 0.565$ | $16 \mid 0.419$ | $12 \mid 0.301$ |
| System-wide consensus ($J \to J \cdot r(k)$) | Log-linear | $16 \mid 0.601$ | $12 \mid 0.396$ | $6 \mid 0.282$ | $4 \mid 0.213$ |

- **Geometric-Mean Dampening of Bandwidth Costs:** Because $J$ is a four-factor geometric mean, a routing multiplier applied solely to net throughput $Y_{\text{net}}$ enters $J$ as $r(k)^{0.25}$. Consequently, raw packet/bandwidth overhead is easily outpaced by the combined diversity, throughput, and lag gains ($J(32)/J(1) = 0.894424/0.124956 = 7.1579$): solving $(1 + 31\epsilon)^{0.25} = 7.1579$ gives the closed-form crossover $\epsilon = (7.1579^4 - 1)/31 \approx 84.65$ (the discrete integer-$k$ sweep crosses at $\epsilon \approx 84.96$), where the optimum jumps discontinuously from $k^* = 32$ to $k^* = 1$ because $J(k) \cdot r_{\text{lin}}(k)^{0.25}$ is non-concave across $k$ and the endpoints cross before any interior peak forms. Under log-linear $Y_{\text{net}}$ cost, $k^*$ enters the interior at $\epsilon \approx 0.094$ ($k^* = 16$ at $\epsilon = 0.10$).
- **Governance Overhead Bounds $k^*$:** When coordination overhead taxes system-wide viability directly ($J \to J \cdot r(k)$), clean interior optima emerge inside the Symbiotic Corridor across standard $\epsilon$ values ($k^* \in \{12, 16, 20\}$ for linear $\epsilon \in [0.02, 0.10]$; $k^* \in \{6, 12, 16\}$ for log-linear $\epsilon \in [0.005, 0.05]$). Parallel bypasses are nearly free in raw transport bandwidth, but bounded by global consensus and legibility overhead.

### 3.9 Multi-Vector Threats: Filtering vs. Contagion Shocks (v3)

In v2, external threats acted strictly as filtering/scarcity shocks $s_f(d, L_f) = \max(0, 1 - L_f c(d))$, where increasing local connectivity $d$ reduces $c(d)$ and shields the node. In physical and institutional networks, higher local degree $d$ simultaneously expands the node's attack surface to contagion and cascade failures. We decompose survival into $s(d, t) = s_f(d, L_f(t)) \cdot s_c(d, L_c(t))$, testing both exponential degree exposure $s_c = \exp(-L_c(d-2))$ and linear composite exposure $s_c = \max(0, 1 - L_c(1 - c(d)))$ across $d \in \{2, 3, 4, 6\}$ ($k=8, \alpha=0.6$):

| Scenario | $(L_{f,\text{peak}}, L_{c,\text{peak}})$ | Adaptive $Y_{\text{shock}}$ | Fixed $d=2$ $Y_{\text{shock}}$ | Fixed $d=3$ $Y_{\text{shock}}$ | Fixed $d=4$ $Y_{\text{shock}}$ | Fixed $d=6$ $Y_{\text{shock}}$ | Adaptive Switches |
| --- | --- | --- | --- | --- | --- | --- | --- |
| (a) Pure filtering | $(0.633, 0.00)$ | $0.1060$ ($+3.21\%$) | $0.1027$ | $0.1016$ | $0.0866$ | $0.0630$ | $258 \to 3,\; 342 \to 2$ |
| (b) Pure contagion (exp) | $(0.000, 0.30)$ | $0.2560$ ($0.00\%$) | $0.2560$ | $0.1253$ | $0.0687$ | $0.0252$ | none (stays $d=2$) |
| (c) Balanced mixed (exp) | $(0.633, 0.15)$ | $0.1027$ ($0.00\%$) | $0.1027$ | $0.0884$ | $0.0655$ | $0.0360$ | none (stays $d=2$) |
| (d) Heavy contagion (exp) | $(0.633, 0.30)$ | $0.1027$ ($0.00\%$) | $0.1027$ | $0.0770$ | $0.0497$ | $0.0209$ | none (stays $d=2$) |
| (c') Balanced mixed (lin) | $(0.633, 0.15)$ | $0.1027$ ($0.00\%$) | $0.1027$ | $0.0966$ | $0.0802$ | $0.0568$ | none (stays $d=2$) |

- **Closed-Form Contagion Phase Boundary:** Equating effective throughput $c(2)s(2, L_f, L_c) = c(3)s(3, L_f, L_c)$ yields the exact critical contagion threshold $L_c^{\text{crit}}(L_f)$ above which $d=2$ strictly dominates $d=3$:

$$L_c^{\text{crit}}(L_f) = \begin{cases} -\ln\!\left(\dfrac{c(2)(1 - L_f c(2))}{c(3)(1 - L_f c(3))}\right) & \text{(exponential degree exposure)} \\[10pt] \dfrac{1 - \dfrac{c(2)(1 - L_f c(2))}{c(3)(1 - L_f c(3))}}{1 - c(3)} & \text{(linear } 1 - c(d) \text{ exposure)} \end{cases}$$

- **Steep Dominance of $d=2$:** At the v2 filtering peak ($L_f = 0.6333$), the critical contagion threshold is remarkably small: $L_c^{\text{crit}} = 0.0418$ under exponential degree exposure and $L_c^{\text{crit}} = 0.1169$ under linear exposure. Across the entire $(L_f, L_c) \in [0, 1] \times [0, 0.6]$ phase plane ($60,491$ grid points in `v3_extensions.json`), $d^* = 2$ wins $74.3\%$ ($44,941$ points) under exponential contagion and $67.1\%$ ($40,564$ points) under linear contagion, while $d^* = 6$ wins $0$ points in both. Multi-vector threats reinforce the $d=2$ resting state: raising local connectivity above $d=2$ is only viable when scarcity shocks occur in near-total isolation from cascade risk.

## 4. Discussion

The combined v2 and v3 simulations ground the entire qualitative essay series in exact structural invariants:

- **Oracle collapse and the extinction race ($k=1$):** One un-bypassable gate concentrates opacity ($G_{\text{lag}} = 0.870$ nats)—the drilled-stone shaman, unscaled. Extension 1 and the extinction suite sharpen *The Drilled Stone* thesis into a two-phase law: as long as the substrate remains intact ($\delta_{\text{ext}} = 0$), opacity-driven coupling decay ($\alpha(t) = \alpha_0 e^{-\gamma G_{\text{lag}}}$) is fully reversible by re-opening bypass paths ($k: 1 \to 8$). Irreversible collapse occurs only when monopoly capture actively extinguishes substrate niches ($\delta_{\text{ext}} > 0$), creating an acute reform window ($T_{\text{reform}} \le 5$ steps at $\delta_{\text{ext}} = 10^{-4}, \gamma = 0$; $T_{\text{reform}} \le 1\text{–}2$ steps under decay or capability premium) before terminal monoculture locks in.
- **Decoupled self-training ($\alpha=0$):** Model collapse ($D = 1.000, J = 0.136$). An AGI training recursively on its own outputs severs the substrate coupling $I(S_{\text{mem}}; S_{\text{sub}})$ required to keep computation open.
- **Flat mesh ($d=16$):** $+861\%$ membrane tax starves net throughput ($Y_{\text{net}} = 0.055$) despite high nominal diversity—the Roman limes consuming the interior it was built to protect.
- **Symbiotic modular ($d=2, k \in [8, 32], \alpha = 0.6$):** Zero local membrane tax, near-zero cognitive lag ($G_{\text{lag}} = 0.028$ nats at $k=8$), and sustained substrate coupling ($J = 0.511$—$2.3\times$ the flat mesh and $4.3\times$ the oracle).

Together, v2 and v3 answer both open governance questions posed in *The Decentralisation Paradox* and *The Gate-Keeping Tax*. First, the closed form $c^*(\theta) = 1/(2L(\theta))$ defines the exact protocol for recalibrating local degree $d$ under scarcity shocks, while Extension 3 shows (under both tested exposure forms) that even modest contagion risk ($L_c > 0.0418$ exponential; $L_c > 0.1169$ linear) pins the optimal architecture at $d=2$. Second, Extension 2 clarifies when modular bypass capacity $k$ has an interior ceiling: packet routing costs on $Y_{\text{net}}$ alone are dampened by the geometric mean ($r(k)^{0.25}$) and remain at $k^* = 32$ until $\epsilon \approx 85$ (linear) or $\epsilon \approx 0.094$ (log-linear), whereas system-wide consensus and legibility overhead ($J \to J \cdot r(k)$) pulls the optimum into the interior (e.g., $k^* \in [12, 20]$ for linear $\epsilon \in [0.02, 0.10]$, though still $k^* = 32$ at $\epsilon = 0.005$). Under such system-wide coordination costs, healthy scaling lives inside a bounded corridor: minimal local degree ($d=2$), modular bypasses ($k \in [8, 32]$, bounded above by $\epsilon$), and continuous substrate coupling ($\alpha > \alpha^*$)—the architecture of biological compartments and the planetary water-cycle transformer.


### 4.1 Limitations (Updated)

The robustness suite retires three of the v1 objections:

- **Survival function:** All four functional forms (linear, exponential, threshold, and `inv_d2`) produce the same qualitative ordering and the same $2 \to 3 \to 2$ recalibration. The result is structural, not form-specific. §4.1 objection retired.
- **Clip artefact:** $L_{\text{peak}} \cdot c(d) \leq 0.633 < 1$ for all $(d,\theta)$ in the run. The $\max(0,\cdot)$ clip never activates. No kink near the optimum.
- **$J$ weights:** Seven weight configurations tested; symbiotic wins all seven. The ranking is not an artefact of the 0.25 normalisation.

Remaining limitations: $\beta$ (selection sharpness) and $\theta_{\text{half}}$ are fixed, not derived from $c(d)$. The $(d, k, \alpha)$ viability surface is swept at fixed $\alpha=0.6$; a full $(d, k, \alpha)$ map would clarify the corridor boundaries. The model is a structural toy for qualitative reasoning, now with validated ordering and an exact controller prediction.

The v3 extensions (§3.7–§3.9) introduce additional modelling choices: the coupling-decay rate $\gamma$, the extinction threshold $\delta_{\text{ext}}$, the coordination-cost coefficient $\epsilon$ and its functional form, and the contagion exposure forms are specified exogenously. The location of the interior optimum $k^*$ depends on whether coordination overhead acts on net throughput alone or on system-wide viability.

## 5. Conclusion

Version 2's six structural results (1–6) carry forward:

1. The **exact switch prediction** — `cd` mode: $L_{\text{switch}} = 0.6062$ → $t=258/342$, predicted and simulated. `inv_d2` mode: $L_{\text{switch}} = 0.4927$ → $t=255/345$, predicted and simulated.
2. The **clip-inactive note** — the $\max(0,\cdot)$ safeguard never activates; no kink artefact.
3. **Four survival models** — all show adaptive beats static; qualitative result is structural.
4. **$J$ rank invariance** across seven weight configurations — symbiotic wins all seven.
5. **$G_{\text{lag}}(k)$ monotone decline** — bypass capacity $k$ closes cognitive lag. That is Menger, not $c(d)$.
6. **Split roles, one corridor** — $c(d)$ governs tax and threat response; $k$ governs lag closure. They are complementary. The corridor is small $d$, high $k$, sustained $\alpha$.

Version 3 adds three further structural results (7–9):

7. **Dynamic coupling and substrate extinction** (§3.7) — lag-driven coupling decay produces smooth drift, and reopening bypass paths restores diversity as long as the substrate remains intact. Permanent niche extinction makes collapse irreversible, so reform must occur before niches are lost.
8. **Bypass coordination overhead** (§3.8) — costs applied only to net throughput are dampened by the geometric mean of $J$, whereas system-wide coordination overhead produces an interior optimum for bypass capacity $k$.
9. **Multi-vector threats** (§3.9) — combining filtering and contagion threats reinforces the minimal local degree $d=2$, which remains optimal once contagion risk exceeds a small threshold.

The drilled stone, the apkallu bucket, the planetary water cycle, and the silicon attention mechanism are successive instances of the same operation. This model shows numerically why the symbiotic corridor is the stable attractor.

## References

- Balisimo, T. (2026). *The Drilled Stone, the Transformer, and the Return of the Supernatural.* [pwt.life/blog/the-drilled-stone/](https://www.pwt.life/blog/the-drilled-stone/)
- Balisimo, T. (2026). *The Decentralisation Paradox.* [pwt.life/blog/the-decentralisation-paradox/](https://www.pwt.life/blog/the-decentralisation-paradox/)
- Balisimo, T. (2026). *The Gate-Keeping Tax.* [pwt.life/blog/the-gate-keeping-tax/](https://www.pwt.life/blog/the-gate-keeping-tax/)
- Balisimo, T. (2026). *Rain Is Attention.* [pwt.life/blog/rain-is-attention/](https://www.pwt.life/blog/rain-is-attention/)
- Balisimo, T. (2026). *Connectivity Scaling Law and Spectral Efficiency c(d).* Zenodo. [doi.org/10.5281/zenodo.24042496](https://doi.org/10.5281/zenodo.24042496)
- Balisimo, T. (2026). *Oracle Gap and Membrane Tax v1.* Zenodo. [doi.org/10.5281/zenodo.25654195](https://doi.org/10.5281/zenodo.25654195)
- Balisimo, T. (2026). *Oracle Gap and Membrane Tax.* pwt.life wiki. [pwt.life/wiki/oracle-gap-membrane-tax/](https://www.pwt.life/wiki/oracle-gap-membrane-tax/)
- Fuller, R.B. (1969). *Operating Manual for Spaceship Earth.* Southern Illinois University Press.
- Menger, K. (1927). Zur allgemeinen Kurventheorie. *Fundamenta Mathematicae* 10, 96–115. (Menger's theorem: minimum cut = maximum disjoint paths = bypass capacity $k$.)

## Code & Reproducibility

- **Repository:** [github.com/nagapi2357-ui/symbiotic-membrane](https://github.com/nagapi2357-ui/symbiotic-membrane)
- **Baseline simulation and v2 robustness suite:** `simulate.py` and `robustness_v2.py`.
- **v3 companion script `v3/v3_extensions.py`:** implements dynamic coupling decay (§3.7), bypass coordination overhead (§3.8), and multi-vector threats (§3.9); archived outputs are in `v3/` (`v3/v3_extensions.json` and the three-panel summary figure).
- **v3 companion script `v3/v3_extinction_test.py`:** compares reversible coupling decay with irreversible substrate extinction (§3.7); archived outputs are in `v3/` (`v3/v3_extinction_test.json` and the two-panel extinction vs. reversibility figure).

The v3 companion scripts import the baseline model from `simulate.py` read-only and leave the v2 files unchanged.

---

*All code and data: [github.com/nagapi2357-ui/symbiotic-membrane](https://github.com/nagapi2357-ui/symbiotic-membrane)*  
*Simulation code: Grok Bot (xAI), Dec 2026. Robustness suite: Grok Bot + DeepSeek review (Dec 26, 2026). Verification and analysis: Nagaπ (Anthropic Claude). Theory and essays: Tusk Balisimo.*
