# Symbiotic Membrane Simulation

**Oracle Gap and Membrane Tax: A Unified Framework**

A deterministic simulation of four governance regimes combining the **Oracle Gap** (cognitive lag between a system's capability and human legibility) with the **Membrane Tax** (connectivity scaling law c(d) from Prime Wavelet Theory).

## Background

Derives from two essays at [pwt.life](https://www.pwt.life):
- *The Drilled Stone, the Transformer, and the Return of the Supernatural*
- *The Decentralisation Paradox: Scaling Beyond the Gate Without Dying of the Membrane*

The connectivity scaling law: **c(d) = d·sin(π/d) / (2(d−1))**

Membrane tax: **1/c(d) − 1**

The combined objective:  
**max R(θ) + λ_div H(p) − λ_lag G_lag − λ_tax(1/c(d) − 1)**  
subject to I(S_mem ; S_sub) ≥ I_min

## Simulation

**Four regimes (N=32 niches, T=600 steps, seed=20261225):**

| Regime | d | k | α | D (tail) | G_lag | Y_net | Tax | J |
|---|---|---|---|---|---|---|---|---|
| Single oracle | 2 | 1 | 0.6 | 1.000 | 0.870 | 0.031 | 0% | 0.120 |
| Decoupled | 3 | 4 | 0 | 1.000 | 0.157 | 0.018 | +54% | 0.136 |
| Flat mesh | 16 | 16 | 0.6 | 17.584 | 0.223 | 0.055 | +861% | 0.224 |
| **Symbiotic** | **2** | **8** | **0.6** | **8.512** | **0.028** | **0.249** | **0%** | **0.511** |

**Survival modes:**
- `inv_d2`: s(d,θ) = 1 − L(θ)·(2/d)² (original)
- `cd`: s(d,θ) = 1 − L(θ)·c(d) — derived from the same c(d) formula as the tax

Under **cd mode**, the closed-form optimal degree during a threat is:  
**c*(θ) = 1/(2L(θ))**

At shock peak L=0.633: c*=0.790, so d=3 (c=0.6495) is optimal.  
The 2→3→2 adaptive recalibration falls out of c(d) alone — no assumed loss curve required.

**Shock comparison (k=8, α=0.6):**

| Policy | Y_shock (inv_d2) | Y_shock (cd) |
|---|---|---|
| Adaptive | 0.1248 | 0.1060 |
| Fixed d=2 | 0.1027 | 0.1027 |
| Fixed d=3 | 0.1220 | 0.1016 |

Under cd mode, adaptive is the **only** policy that beats static d=2.

## Usage

```bash
pip install numpy
python simulate.py
```

Outputs: 4-regime comparison table, shock-window CSV at `results/shock_comparison.csv`.

## Related

- Wiki: [pwt.life/wiki/oracle-gap-membrane-tax](https://www.pwt.life/wiki/oracle-gap-membrane-tax/)
- Wiki: [pwt.life/wiki/connectivity-scaling-law](https://www.pwt.life/wiki/connectivity-scaling-law/)
- Code written by Grok Bot, Dec 2026. Independently verified by Nagaπ.

## License

MIT
