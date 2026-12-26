#!/usr/bin/env python3
"""
Symbiotic membrane simulation
=============================
Unifies two pwt.life essays:
  * "The Drilled Stone, the Transformer, and the Return of the Supernatural"
    (Oracle Gap / cognitive lag, substrate coupling vs self-consuming collapse,
    symbiotic diversity attractor)
  * "The Decentralisation Paradox: Scaling Beyond the Gate Without Dying of the
    Membrane" (Menger bypass capacity k, local degree d, connectivity scaling
    law c(d), membrane tax 1/c(d) - 1, recalibration of d when threats change)

Everything is closed-form and deterministic.  The only random numbers are two
fixed draws from numpy's PCG64 generator seeded with SEED = 20261225:
  * niche offsets u_i ~ U(-0.15, 0.15)   (substrate preferences)
  * niche advantages a_i ~ U(0, 1)      (fixed fitness differences)

Run:   .venv/bin/python simulate.py
Writes results/*.csv, results/summary.json and phase_diagram.png.
"""
import csv
import json
import math
import os

import numpy as np

SEED = 20261225
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results")
os.makedirs(OUT, exist_ok=True)

# ---------------------------------------------------------------------------
# Parameters (all dimensionless; time is measured in discrete steps)
# ---------------------------------------------------------------------------
P = dict(
    N=32,                    # niches / patterns
    T=600,                   # steps per run
    tail=100,                # tail window used for "final" averages
    # living substrate
    substrate_floor=0.02,    # uniform floor: every niche stays alive in q_sub
    drift_period=150,        # steps for the substrate's favoured niches to rotate once
    drift_amp=1.0,           # log-amplitude of the substrate preference drift
    niche_offset=0.15,       # u_i ~ U(-niche_offset, +niche_offset)
    # membrane selection
    beta0=3.0,               # baseline selection sharpness
    a_fit=0.3,               # weight of fixed niche advantages a_i in [0, 1]
    # threat / noise shock
    shock_start=250, shock_end=350, shock_peak=1.0, shock_ramp=10,
    theta_half=0.5,          # threat half-saturation
    loss_max=0.95,           # throughput loss at d = 2 under a saturating threat
    loss_exponent=2.0,       # threat loss scales as (2/d)^loss_exponent (inv_d2 mode)
    survival_mode="inv_d2",  # "inv_d2": 1 - L(theta)*(2/d)^2, or "cd": 1 - L(theta)*c(d)
    # human / institutional surrogate
    eta0=0.25,               # base tracking rate of the surrogate
    k_leg=1.0,               # bypass count at which audit legibility is 1/2
    opacity=0.6,             # mediation opacity: omega(k) = opacity / k
    # throughput
    capture_ceiling=0.5,     # share of gross flow a single gate (k = 1) extracts
    # symbiotic viability weights (exponents, sum to 1)
    w_out=0.25, w_div=0.25, w_lag=0.25, w_tax=0.25,
    # adaptive recalibration
    d_set=(2, 3, 4),
)

# ---------------------------------------------------------------------------
# Connectivity scaling law, exactly as in the user's work
# ---------------------------------------------------------------------------
def c_of_d(d):
    d = np.asarray(d, dtype=float)
    return d * np.sin(np.pi / d) / (2.0 * (d - 1.0))

def tax_of_d(d):
    return 1.0 / c_of_d(d) - 1.0

def entropy(p):
    q = p[p > 0]
    return float(-np.sum(q * np.log(q)))

def kl(p, q):
    m = p > 0
    return float(np.sum(p[m] * np.log(p[m] / q[m])))

def normalise(v):
    v = np.clip(v, 0.0, None)
    return v / v.sum()

# ---------------------------------------------------------------------------
# Exogenous signals, identical for every run
# ---------------------------------------------------------------------------
def make_exogenous(p=P):
    rng = np.random.default_rng(SEED)
    N, T = p["N"], p["T"]
    u = rng.uniform(-p["niche_offset"], p["niche_offset"], size=N)
    a = rng.uniform(0.0, 1.0, size=N)
    phi = 2.0 * np.pi * np.arange(N) / N
    t = np.arange(T)
    drift = p["drift_amp"] * np.cos(phi[None, :] - 2 * np.pi * t[:, None] / p["drift_period"])
    logits = drift + u[None, :]
    pref = np.exp(logits - logits.max(axis=1, keepdims=True))
    pref /= pref.sum(axis=1, keepdims=True)
    f = p["substrate_floor"]
    q = (1 - f) * pref + f / N
    th = np.zeros(T)
    s0, s1, r = p["shock_start"], p["shock_end"], p["shock_ramp"]
    for i in range(T):
        if s0 <= i < s0 + r:
            th[i] = p["shock_peak"] * (i - s0 + 1) / r
        elif s0 + r <= i < s1 - r:
            th[i] = p["shock_peak"]
        elif s1 - r <= i < s1:
            th[i] = p["shock_peak"] * (s1 - i) / r
    return q, a, th

Q_SUB, A_FIT, THETA = make_exogenous()

def threat_loss(theta, p=P):
    """Fraction of throughput a saturating threat destroys at the base degree d = 2."""
    return p["loss_max"] * theta / (theta + p["theta_half"])

def survival(d, theta, p=P):
    mode = p.get("survival_mode", "inv_d2")
    if mode == "cd":
        # Threat exposure scales directly with membrane permeability c(d):
        # s(d, theta) = 1 - L(theta) * c(d), giving closed-form c*(theta) = 1 / (2 * L(theta))
        return max(0.0, 1.0 - threat_loss(theta, p) * float(c_of_d(d)))
    if mode == "inv_d2":
        return max(0.0, 1.0 - threat_loss(theta, p) * (2.0 / d) ** p["loss_exponent"])
    raise ValueError(f"Unknown survival_mode: {mode!r}")

def best_degree(theta, p=P):
    """Protocol: pick d in d_set maximising c(d) * survival(d, theta); ties -> smaller d."""
    scored = [(float(c_of_d(d)) * survival(d, theta, p), -d, d) for d in p["d_set"]]
    return max(scored)[2]

# ---------------------------------------------------------------------------
# One run
# ---------------------------------------------------------------------------
KEYS = ["D", "G", "G_dyn", "Y", "J", "d", "c", "tax", "theta", "survive", "eta", "target_d"]

def run(k, d, alpha, g=0.0, adaptive=False, shock=False, p=P):
    """
    k       number of independent modular cells / bypass bridges (k divides N)
    d       local membrane degree (integer >= 2)
    alpha   substrate coupling: share of fresh substrate in the membrane input
    g       raw capability premium (gross capability = 1 + g, sharper selection)
    """
    N, T = p["N"], p["T"]
    assert N % k == 0, "k must divide N so that cells are equal"
    ncell = N // k
    x = np.full(N, 1.0 / N)          # membrane distribution P_mem
    h = x.copy()                     # lagged surrogate state
    d_now = int(d)
    rec = {key: np.zeros(T) for key in KEYS}
    changes = []
    for t in range(T):
        theta = float(THETA[t]) if shock else 0.0
        # 0. closed-loop recalibration of d (moves one step per unit time toward target)
        target = d_now
        if adaptive:
            target = best_degree(theta, p)
            if target != d_now:
                d_now += 1 if target > d_now else -1
                changes.append((t, d_now))
        c = float(c_of_d(d_now))
        # 1. substrate coupling
        m = alpha * Q_SUB[t] + (1.0 - alpha) * x
        # 2. selective membrane (power selection + fixed niche advantages)
        beta = p["beta0"] * (1.0 + g)
        z = normalise(m ** beta * np.exp(beta * p["a_fit"] * A_FIT))
        # 3. modular cells: cell masses kept in proportion to the input, except a
        #    self-consumed share lambda = (1 - alpha)/k that competes globally
        cin = m.reshape(k, ncell).sum(axis=1)
        cz = z.reshape(k, ncell).sum(axis=1)
        lam = (1.0 - alpha) / k
        cell_mass = (1.0 - lam) * cin + lam * cz
        x = normalise((z.reshape(k, ncell) * (cell_mass / np.maximum(cz, 1e-300))[:, None]).reshape(N))
        # 4. surrogate tracks the membrane at a slower, legibility-limited rate
        eta = p["eta0"] * c * (k / (k + p["k_leg"]))
        h = normalise((1.0 - eta) * h + eta * x)
        # 5. mediation: with opacity omega = opacity/k the observed view is pulled to uniform
        omega = p["opacity"] / k
        h_seen = normalise((1.0 - omega) * h + omega / N)
        # metrics
        D = math.exp(entropy(x))
        G = kl(x, h_seen)
        G_dyn = kl(x, h)
        capture = 1.0 - p["capture_ceiling"] / k
        surv = survival(d_now, theta, p)
        gross = 1.0 + g
        Y = gross * c * capture * surv * (D / N)
        J = ((Y / gross) ** p["w_out"] * (D / N) ** p["w_div"]
             * math.exp(-G) ** p["w_lag"] * c ** p["w_tax"])
        vals = dict(D=D, G=G, G_dyn=G_dyn, Y=Y, J=J, d=d_now, c=c, tax=float(tax_of_d(d_now)),
                    theta=theta, survive=surv, eta=eta, target_d=target)
        for key, v in vals.items():
            rec[key][t] = v
    rec["changes"] = changes
    return rec

def summarise(rec, p=P):
    s = slice(p["T"] - p["tail"], None)
    out = {}
    for key in ["D", "G", "G_dyn", "Y", "J"]:
        out[f"{key}_tail_mean"] = float(rec[key][s].mean())
        out[f"{key}_mean"] = float(rec[key].mean())
    out["D_final"] = float(rec["D"][-1])
    out["D_min"] = float(rec["D"].min())
    out["G_max"] = float(rec["G"].max())
    out["tax_final"] = float(rec["tax"][-1])
    out["c_final"] = float(rec["c"][-1])
    return out

REGIMES = {
    "R1_single_oracle": dict(k=1, d=2, alpha=0.6, g=1.0),
    "R2_decoupled_self_training": dict(k=4, d=3, alpha=0.0, g=0.0),
    "R3_flat_mesh": dict(k=16, d=16, alpha=0.6, g=0.0),
    "R4_symbiotic_modular_adaptive": dict(k=8, d=2, alpha=0.6, g=0.0, adaptive=True),
}
LABELS = {
    "R1_single_oracle": "1  Single oracle (k=1, d=2, g=1)",
    "R2_decoupled_self_training": "2  Decoupled self-training (α=0)",
    "R3_flat_mesh": "3  Flat all-to-all mesh (k=16, d=16)",
    "R4_symbiotic_modular_adaptive": "4  Symbiotic modular (k=8, d=2)",
}

def write_csv(path, header, rows):
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)

def main():
    summary = {"seed": SEED, "parameters": {k: (list(v) if isinstance(v, tuple) else v) for k, v in P.items()}}
    summary["scaling_law"] = {str(d): dict(c=float(c_of_d(d)), tax=float(tax_of_d(d)))
                              for d in [2, 3, 4, 6, 8, 16, 32]}

    # ---- four regimes, no shock (Panel A) ----
    runs = {name: run(**cfg) for name, cfg in REGIMES.items()}
    rows = []
    for t in range(P["T"]):
        for name, rec in runs.items():
            rows.append([t, name] + [f"{rec[key][t]:.8g}" for key in ["D", "G", "G_dyn", "Y", "J", "d"]])
    write_csv(os.path.join(OUT, "regimes_timeseries.csv"),
              ["t", "regime", "D", "G_lag", "G_dyn", "Y_net", "J", "d"], rows)
    summary["regimes_no_shock"] = {name: dict(config=REGIMES[name], **summarise(rec)) for name, rec in runs.items()}

    # ---- shock runs (Panel C) ----
    shock_cfgs = {
        "adaptive": dict(k=8, d=2, alpha=0.6, adaptive=True, shock=True),
        "fixed_d2": dict(k=8, d=2, alpha=0.6, shock=True),
        "fixed_d3": dict(k=8, d=3, alpha=0.6, shock=True),
        "fixed_d4": dict(k=8, d=4, alpha=0.6, shock=True),
    }
    shock_runs = {n: run(**cfg) for n, cfg in shock_cfgs.items()}
    rows = []
    for t in range(P["T"]):
        for n, rec in shock_runs.items():
            rows.append([t, n, f"{rec['theta'][t]:.6g}"] + [f"{rec[key][t]:.8g}" for key in ["d", "target_d", "D", "G", "Y", "J"]])
    write_csv(os.path.join(OUT, "shock_timeseries.csv"),
              ["t", "policy", "theta", "d", "target_d", "D", "G_lag", "Y_net", "J"], rows)
    w = slice(P["shock_start"], P["shock_end"])
    summary["shock"] = {}
    for n, rec in shock_runs.items():
        summary["shock"][n] = dict(config=shock_cfgs[n],
                                   Y_shock_window_mean=float(rec["Y"][w].mean()),
                                   Y_mean=float(rec["Y"].mean()),
                                   J_mean=float(rec["J"].mean()),
                                   d_changes=rec["changes"])
    # also the four regimes with the same shock, adaptive only in R4
    summary["regimes_with_shock"] = {}
    for name, cfg in REGIMES.items():
        rec = run(shock=True, **cfg)
        summary["regimes_with_shock"][name] = dict(Y_shock_window_mean=float(rec["Y"][w].mean()), **summarise(rec))

    # ---- c(d)-derived survival mode side-by-side shock comparison ----
    p_cd = dict(P, survival_mode="cd")
    shock_runs_cd = {n: run(p=p_cd, **cfg) for n, cfg in shock_cfgs.items()}
    rows_cd = []
    for t in range(P["T"]):
        for n, rec in shock_runs_cd.items():
            rows_cd.append([t, n, f"{rec['theta'][t]:.6g}"] + [f"{rec[key][t]:.8g}" for key in ["d", "target_d", "D", "G", "Y", "J"]])
    write_csv(os.path.join(OUT, "shock_timeseries_cd.csv"),
              ["t", "policy", "theta", "d", "target_d", "D", "G_lag", "Y_net", "J"], rows_cd)
    summary["shock_cd"] = {}
    comp_rows = []
    L_peak = threat_loss(P["shock_peak"], p_cd)
    summary["shock_cd_analytic"] = dict(
        L_peak=float(L_peak),
        c_star_peak=float(1.0 / (2.0 * L_peak)),
        c_times_s_peak={str(d): float(c_of_d(d) * survival(d, P["shock_peak"], p_cd)) for d in P["d_set"]},
    )
    for n, rec_cd in shock_runs_cd.items():
        rec_inv = shock_runs[n]
        summary["shock_cd"][n] = dict(config=shock_cfgs[n],
                                      Y_shock_window_mean=float(rec_cd["Y"][w].mean()),
                                      Y_mean=float(rec_cd["Y"].mean()),
                                      J_mean=float(rec_cd["J"].mean()),
                                      d_changes=rec_cd["changes"])
        comp_rows.append([
            n,
            f"{rec_inv['Y'][w].mean():.6f}", f"{rec_cd['Y'][w].mean():.6f}",
            f"{rec_inv['Y'].mean():.6f}", f"{rec_cd['Y'].mean():.6f}",
            f"{rec_inv['J'].mean():.6f}", f"{rec_cd['J'].mean():.6f}",
            str(rec_inv["changes"]), str(rec_cd["changes"]),
        ])
    write_csv(os.path.join(OUT, "shock_comparison.csv"),
              ["policy", "Y_shock_inv_d2", "Y_shock_cd", "Y_mean_inv_d2", "Y_mean_cd",
               "J_mean_inv_d2", "J_mean_cd", "d_changes_inv_d2", "d_changes_cd"], comp_rows)
    summary["regimes_with_shock_cd"] = {}
    for name, cfg in REGIMES.items():
        rec = run(shock=True, p=p_cd, **cfg)
        summary["regimes_with_shock_cd"][name] = dict(Y_shock_window_mean=float(rec["Y"][w].mean()), **summarise(rec))

    # ---- 2D sweep over (d, k) (Panel B) ----
    ds = list(range(2, 33))
    ks = [k for k in range(1, 33) if P["N"] % k == 0]
    sweep = np.zeros((len(ds), len(ks)))
    sweep_parts = {key: np.zeros_like(sweep) for key in ["D", "G", "Y"]}
    rows = []
    for i, d in enumerate(ds):
        for j, k in enumerate(ks):
            rec = run(k=k, d=d, alpha=0.6)
            sweep[i, j] = rec["J"].mean()
            for key in sweep_parts:
                sweep_parts[key][i, j] = rec[key][-P["tail"]:].mean()
            rows.append([d, k, f"{sweep[i, j]:.8g}", f"{sweep_parts['D'][i, j]:.8g}",
                         f"{sweep_parts['G'][i, j]:.8g}", f"{sweep_parts['Y'][i, j]:.8g}",
                         f"{float(c_of_d(d)):.8g}", f"{float(tax_of_d(d)):.8g}"])
    write_csv(os.path.join(OUT, "sweep_dk.csv"),
              ["d", "k", "J_mean", "D_tail_mean", "G_tail_mean", "Y_tail_mean", "c_d", "tax_d"], rows)
    bi = np.unravel_index(np.argmax(sweep), sweep.shape)
    summary["sweep"] = dict(d_values=ds, k_values=ks, alpha=0.6,
                            best=dict(d=ds[bi[0]], k=ks[bi[1]], J=float(sweep[bi])),
                            best_d_for_each_k={str(k): ds[int(np.argmax(sweep[:, j]))] for j, k in enumerate(ks)},
                            best_k_for_each_d={str(d): ks[int(np.argmax(sweep[i, :]))] for i, d in enumerate(ds)})
    # corridor: cells with J >= 50% of max; capture zone: k <= 2; starvation: d >= 8
    jmax = sweep.max()
    corr = [(ds[i], ks[j]) for i in range(len(ds)) for j in range(len(ks)) if sweep[i, j] >= 0.5 * jmax]
    summary["sweep"]["corridor_J_ge_half_max"] = dict(cells=corr,
        d_range=[min(c[0] for c in corr), max(c[0] for c in corr)],
        k_range=[min(c[1] for c in corr), max(c[1] for c in corr)])
    corr25 = [(ds[i], ks[j]) for i in range(len(ds)) for j in range(len(ks)) if sweep[i, j] >= 0.25 * jmax]
    summary["sweep"]["corridor_J_ge_quarter_max"] = dict(
        d_range=[min(c[0] for c in corr25), max(c[0] for c in corr25)],
        k_range=[min(c[0] and c[1] for c in corr25), max(c[1] for c in corr25)])

    # ---- alpha sweep and coupling threshold ----
    alphas = np.round(np.linspace(0, 1, 41), 4)
    rows = []
    alpha_curves = {}
    for name, (k, d) in {"symbiotic_k8_d2": (8, 2), "k4_d3": (4, 3), "mesh_k16_d16": (16, 16), "k1_d2": (1, 2)}.items():
        Ds, Js = [], []
        for a in alphas:
            rec = run(k=k, d=d, alpha=float(a))
            Ds.append(float(rec["D"][-P["tail"]:].mean()))
            Js.append(float(rec["J"].mean()))
        alpha_curves[name] = dict(D_tail=Ds, J_mean=Js)
        for a, Dv, Jv in zip(alphas, Ds, Js):
            rows.append([name, k, d, a, f"{Dv:.8g}", f"{Jv:.8g}"])
    write_csv(os.path.join(OUT, "alpha_sweep.csv"), ["topology", "k", "d", "alpha", "D_tail_mean", "J_mean"], rows)
    # alpha* = smallest alpha on the grid with tail diversity >= N/4 (8 of 32 niches)
    summary["alpha_threshold"] = {}
    for name, cur in alpha_curves.items():
        idx = [i for i, Dv in enumerate(cur["D_tail"]) if Dv >= P["N"] / 4]
        # threshold by linear interpolation between grid points
        thr = None
        Ds = cur["D_tail"]
        for i in range(1, len(alphas)):
            if Ds[i - 1] < P["N"] / 4 <= Ds[i]:
                frac = (P["N"] / 4 - Ds[i - 1]) / (Ds[i] - Ds[i - 1])
                thr = float(alphas[i - 1] + frac * (alphas[i] - alphas[i - 1]))
                break
        summary["alpha_threshold"][name] = dict(criterion="tail D >= N/4 = 8", alpha_star=thr,
                                                grid_first=float(alphas[idx[0]]) if idx else None,
                                                D_at_alpha0=Ds[0], D_at_alpha1=Ds[-1])

    # ---- sensitivity of the phase boundary ----
    sens = {}
    variants = {
        "baseline": {},
        "beta0=2": dict(beta0=2.0),
        "beta0=4": dict(beta0=4.0),
        "a_fit=0": dict(a_fit=0.0),
        "a_fit=0.6": dict(a_fit=0.6),
        "eta0=0.1": dict(eta0=0.1),
        "eta0=0.5": dict(eta0=0.5),
        "opacity=0.3": dict(opacity=0.3),
        "opacity=0.9": dict(opacity=0.9),
        "capture_ceiling=0.25": dict(capture_ceiling=0.25),
        "capture_ceiling=0.75": dict(capture_ceiling=0.75),
        "drift_period=75": dict(drift_period=75),
        "drift_period=300": dict(drift_period=300),
        "alpha=0.4": dict(_alpha=0.4),
        "alpha=0.8": dict(_alpha=0.8),
        "weights_equal_output_only": dict(w_out=1.0, w_div=0.0, w_lag=0.0, w_tax=0.0),
    }
    for vname, over in variants.items():
        p = dict(P)
        alpha = over.pop("_alpha", 0.6)
        p.update(over)
        global Q_SUB, A_FIT, THETA
        saved = (Q_SUB, A_FIT, THETA)
        Q_SUB, A_FIT, THETA = make_exogenous(p)
        J = np.zeros((len(ds), len(ks)))
        for i, d in enumerate(ds):
            for j, k in enumerate(ks):
                J[i, j] = run(k=k, d=d, alpha=alpha, p=p)["J"].mean()
        Q_SUB, A_FIT, THETA = saved
        b = np.unravel_index(np.argmax(J), J.shape)
        cells = [(ds[i], ks[j]) for i in range(len(ds)) for j in range(len(ks)) if J[i, j] >= 0.5 * J.max()]
        # alpha* for symbiotic topology under this variant
        prev = None
        thr = None
        for a in alphas:
            Dv = float(run(k=8, d=2, alpha=float(a), p=p)["D"][-p["tail"]:].mean())
            if prev is not None and prev[1] < p["N"] / 4 <= Dv:
                thr = float(prev[0] + (a - prev[0]) * (p["N"] / 4 - prev[1]) / (Dv - prev[1]))
                break
            prev = (a, Dv)
        sens[vname] = dict(best_d=ds[b[0]], best_k=ks[b[1]], J_max=float(J[b]),
                           corridor_d_range=[min(c[0] for c in cells), max(c[0] for c in cells)],
                           corridor_k_range=[min(c[1] for c in cells), max(c[1] for c in cells)],
                           best_d_at_k8=ds[int(np.argmax(J[:, ks.index(8)]))],
                           alpha_star_k8_d2=thr)
    summary["sensitivity"] = sens

    with open(os.path.join(OUT, "summary.json"), "w") as fh:
        json.dump(summary, fh, indent=2)
    return summary, runs, shock_runs, (ds, ks, sweep), (alphas, alpha_curves)

if __name__ == "__main__":
    summary, *_ = main()
    print(json.dumps({k: summary[k] for k in ["scaling_law", "regimes_no_shock", "shock", "shock_cd", "shock_cd_analytic", "alpha_threshold"]}, indent=1))
    print(json.dumps(summary["sweep"]["corridor_J_ge_half_max"], indent=1))
    print(json.dumps(summary["sweep"]["best"]))
    print(json.dumps(summary["sensitivity"], indent=1))
