#!/usr/bin/env python3
"""
v2 Robustness & Validation Bundle for Oracle Gap and Membrane Tax.
Re-analyses deterministic output (SEED=20261225) and tests alternative
survival functions without modifying simulate.py's baseline outputs.
"""
import csv
import json
import math
import os
import numpy as np
import simulate as sim

OUT = os.path.join(sim.HERE, "results")

def run_custom_survival(k, d, alpha, surv_fn, adaptive=False, shock=False, p=sim.P):
    """Identical dynamics to simulate.run(), parameterized by an arbitrary survival(d, theta) function."""
    N, T = p["N"], p["T"]
    ncell = N // k
    x = np.full(N, 1.0 / N)
    h = x.copy()
    d_now = int(d)
    rec = {key: np.zeros(T) for key in ["D", "G", "Y", "J", "d", "survive"]}
    changes = []
    for t in range(T):
        theta = float(sim.THETA[t]) if shock else 0.0
        if adaptive:
            scored = [(float(sim.c_of_d(dd)) * surv_fn(dd, theta), -dd, dd) for dd in p["d_set"]]
            target = max(scored)[2]
            if target != d_now:
                d_now += 1 if target > d_now else -1
                changes.append((t, d_now))
        c = float(sim.c_of_d(d_now))
        m = alpha * sim.Q_SUB[t] + (1.0 - alpha) * x
        beta = p["beta0"]
        z = sim.normalise(m ** beta * np.exp(beta * p["a_fit"] * sim.A_FIT))
        cin = m.reshape(k, ncell).sum(axis=1)
        cz = z.reshape(k, ncell).sum(axis=1)
        lam = (1.0 - alpha) / k
        cell_mass = (1.0 - lam) * cin + lam * cz
        x = sim.normalise((z.reshape(k, ncell) * (cell_mass / np.maximum(cz, 1e-300))[:, None]).reshape(N))
        eta = p["eta0"] * c * (k / (k + p["k_leg"]))
        h = sim.normalise((1.0 - eta) * h + eta * x)
        omega = p["opacity"] / k
        h_seen = sim.normalise((1.0 - omega) * h + omega / N)
        D = math.exp(sim.entropy(x))
        G = sim.kl(x, h_seen)
        capture = 1.0 - p["capture_ceiling"] / k
        surv = surv_fn(d_now, theta)
        Y = c * capture * surv * (D / N)
        J = (Y ** p["w_out"] * (D / N) ** p["w_div"] * math.exp(-G) ** p["w_lag"] * c ** p["w_tax"])
        rec["D"][t], rec["G"][t], rec["Y"][t], rec["J"][t], rec["d"][t], rec["survive"][t] = D, G, Y, J, d_now, surv
    rec["changes"] = changes
    return rec

def main():
    p = sim.P
    w = slice(p["shock_start"], p["shock_end"])
    out = {}

    # ------------------------------------------------------------------
    # 1. Exact discrete switch-step derivation (cd and inv_d2)
    # ------------------------------------------------------------------
    c2, c3 = float(sim.c_of_d(2)), float(sim.c_of_d(3))
    L_peak = sim.threat_loss(p["shock_peak"], p)

    # cd: c2*(1 - L*c2) = c3*(1 - L*c3) => L = 1 / (c2 + c3)
    L_sw_cd = 1.0 / (c2 + c3)
    th_sw_cd = p["theta_half"] * L_sw_cd / (p["loss_max"] - L_sw_cd)
    t_up_cd = next(t for t in range(p["shock_start"], p["shock_end"]) if sim.THETA[t] >= th_sw_cd)
    t_dn_cd = next(t for t in range(t_up_cd + 1, p["shock_end"] + 1) if sim.THETA[t] < th_sw_cd)

    # inv_d2: c2*(1 - L) = c3*(1 - L*(2/3)^2) => L = (c2 - c3) / (c2 - c3*(4/9))
    L_sw_inv = (c2 - c3) / (c2 - c3 * (4.0 / 9.0))
    th_sw_inv = p["theta_half"] * L_sw_inv / (p["loss_max"] - L_sw_inv)
    t_up_inv = next(t for t in range(p["shock_start"], p["shock_end"]) if sim.THETA[t] >= th_sw_inv)
    t_dn_inv = next(t for t in range(t_up_inv + 1, p["shock_end"] + 1) if sim.THETA[t] < th_sw_inv)

    out["switch_derivation"] = dict(
        c2=c2, c3=c3, L_peak=L_peak,
        cd=dict(L_switch=L_sw_cd, theta_switch=th_sw_cd, predicted_up=t_up_cd, predicted_down=t_dn_cd,
                min_survival_in_run=float(1.0 - L_peak * c2), clip_active=False),
        inv_d2=dict(L_switch=L_sw_inv, theta_switch=th_sw_inv, predicted_up=t_up_inv, predicted_down=t_dn_inv),
    )

    # ------------------------------------------------------------------
    # 2. Survival-function sensitivity table
    # ------------------------------------------------------------------
    surv_models = {
        "inv_d2": lambda d, th: max(0.0, 1.0 - sim.threat_loss(th, p) * (2.0 / d) ** 2),
        "cd_linear": lambda d, th: max(0.0, 1.0 - sim.threat_loss(th, p) * float(sim.c_of_d(d))),
        # Matched-optimum smooth exponential: f(c)=c*exp(-2*L*c) peaks at c*=1/(2L) (same c* as linear, no clip)
        "cd_exp_k2": lambda d, th: math.exp(-2.0 * sim.threat_loss(th, p) * float(sim.c_of_d(d))),
        # Discontinuous bang-bang threshold at c_thresh = 0.70 (between c(3)=0.6495 and c(2)=1.0)
        "cd_threshold": lambda d, th: 1.0 if float(sim.c_of_d(d)) <= 0.70 else max(0.0, 1.0 - sim.threat_loss(th, p)),
    }
    policies = {
        "adaptive": dict(k=8, d=2, alpha=0.6, adaptive=True, shock=True),
        "fixed_d2": dict(k=8, d=2, alpha=0.6, adaptive=False, shock=True),
        "fixed_d3": dict(k=8, d=3, alpha=0.6, adaptive=False, shock=True),
        "fixed_d4": dict(k=8, d=4, alpha=0.6, adaptive=False, shock=True),
    }
    surv_sens = {}
    for mname, fn in surv_models.items():
        surv_sens[mname] = {}
        for pname, cfg in policies.items():
            rec = run_custom_survival(surv_fn=fn, **cfg)
            surv_sens[mname][pname] = dict(
                Y_shock=float(rec["Y"][w].mean()),
                Y_mean=float(rec["Y"].mean()),
                J_mean=float(rec["J"].mean()),
                d_changes=rec["changes"],
                min_surv=float(rec["survive"].min()),
            )
    out["survival_sensitivity"] = surv_sens

    # ------------------------------------------------------------------
    # 3. G_lag(k) monotone decline at d=2, alpha=0.6 (from sweep_dk.csv)
    # ------------------------------------------------------------------
    glag_k = []
    with open(os.path.join(OUT, "sweep_dk.csv")) as fh:
        for row in csv.DictReader(fh):
            if int(row["d"]) == 2:
                glag_k.append(dict(
                    k=int(row["k"]),
                    G_lag_tail=float(row["G_tail_mean"]),
                    D_tail=float(row["D_tail_mean"]),
                    Y_tail=float(row["Y_tail_mean"]),
                    J_mean=float(row["J_mean"]),
                ))
    out["G_lag_vs_k_at_d2"] = glag_k

    # ------------------------------------------------------------------
    # 4. 4-factor J decomposition per regime (no shock)
    # ------------------------------------------------------------------
    decomp = {}
    regime_recs = {}
    for rname, cfg in sim.REGIMES.items():
        rec = sim.run(**cfg)
        regime_recs[rname] = rec
        gross = 1.0 + cfg.get("g", 0.0)
        # Tail means & full-run means of the four raw factors
        s_tail = slice(p["T"] - p["tail"], None)
        f_out = rec["Y"] / gross
        f_div = rec["D"] / p["N"]
        f_lag = np.exp(-rec["G"])
        f_tax = rec["c"]
        decomp[rname] = dict(
            g=cfg.get("g", 0.0),
            # raw factor means (full run)
            Y_over_gross_mean=float(f_out.mean()),
            D_over_N_mean=float(f_div.mean()),
            exp_neg_G_mean=float(f_lag.mean()),
            c_d_mean=float(f_tax.mean()),
            # raw factor tail means
            Y_over_gross_tail=float(f_out[s_tail].mean()),
            D_over_N_tail=float(f_div[s_tail].mean()),
            exp_neg_G_tail=float(f_lag[s_tail].mean()),
            c_d_tail=float(f_tax[s_tail].mean()),
            J_mean=float(rec["J"].mean()),
        )
    out["J_decomposition"] = decomp

    # ------------------------------------------------------------------
    # 5. J rank-invariance across exponent vectors (+ normalized G_lag)
    # ------------------------------------------------------------------
    weight_sets = {
        "baseline_equal (0.25,0.25,0.25,0.25)": (0.25, 0.25, 0.25, 0.25),
        "no_tax_double_count (1/3,1/3,1/3,0)": (1/3, 1/3, 1/3, 0.0),
        "out_div_only (0.5,0.5,0,0)": (0.5, 0.5, 0.0, 0.0),
        "tax_heavy (0.2,0.2,0.2,0.4)": (0.2, 0.2, 0.2, 0.4),
        "lag_heavy (0.2,0.2,0.4,0.2)": (0.2, 0.2, 0.4, 0.2),
        "output_only (1,0,0,0)": (1.0, 0.0, 0.0, 0.0),
    }
    rank_inv = {}
    G_max_all = max(float(rec["G"].max()) for rec in regime_recs.values())
    for wname, (wo, wd, wl, wt) in weight_sets.items():
        scores = {}
        for rname, rec in regime_recs.items():
            gross = 1.0 + sim.REGIMES[rname].get("g", 0.0)
            J_alt = ((rec["Y"] / gross) ** wo * (rec["D"] / p["N"]) ** wd
                     * np.exp(-rec["G"]) ** wl * rec["c"] ** wt)
            scores[rname] = float(J_alt.mean())
        order = sorted(scores, key=lambda r: scores[r], reverse=True)
        rank_inv[wname] = dict(scores=scores, order=order, symbiotic_wins=(order[0] == "R4_symbiotic_modular_adaptive"))

    # Normalized G_lag check: exp(-G / G_max)
    scores_norm = {}
    for rname, rec in regime_recs.items():
        gross = 1.0 + sim.REGIMES[rname].get("g", 0.0)
        J_n = ((rec["Y"] / gross) ** 0.25 * (rec["D"] / p["N"]) ** 0.25
               * np.exp(-rec["G"] / G_max_all) ** 0.25 * rec["c"] ** 0.25)
        scores_norm[rname] = float(J_n.mean())
    order_norm = sorted(scores_norm, key=lambda r: scores_norm[r], reverse=True)
    rank_inv["normalized_G_lag (exp(-G/G_max))"] = dict(
        G_max=G_max_all, scores=scores_norm, order=order_norm,
        symbiotic_wins=(order_norm[0] == "R4_symbiotic_modular_adaptive"),
    )
    out["J_rank_invariance"] = rank_inv

    # ------------------------------------------------------------------
    # 6. Monotonicity check for c(d): c'(d) < 0 for d >= 2
    # ------------------------------------------------------------------
    ds_check = np.linspace(2.0, 100.0, 9801)
    # c(d) = (d / (2(d-1))) * sin(pi/d); both factors d/(2(d-1)) and sin(pi/d) are strictly positive and strictly decreasing for d >= 2!
    c_vals = sim.c_of_d(ds_check)
    dc = np.diff(c_vals)
    out["c_monotonicity"] = dict(
        strictly_decreasing_2_to_100=bool(np.all(dc < 0)),
        proof="c(d) = [d / (2(d-1))] * sin(pi/d). For d >= 2, both factors are positive and strictly decreasing: d/(2(d-1)) has derivative -1/(2(d-1)^2) < 0, and sin(pi/d) has derivative -(pi/d^2)*cos(pi/d) <= 0 (strictly < 0 for d > 2). Hence c'(d) < 0 for all d >= 2.",
    )

    with open(os.path.join(OUT, "robustness_v2.json"), "w") as fh:
        json.dump(out, fh, indent=2)

    # Print compact readable report
    print("=== 1. SWITCH DERIVATION ===")
    print(json.dumps(out["switch_derivation"], indent=2))
    print("\n=== 2. SURVIVAL SENSITIVITY (Y_shock | Y_mean | switches) ===")
    for mname, pols in surv_sens.items():
        print(f"Model: {mname}")
        for pname in ["adaptive", "fixed_d2", "fixed_d3", "fixed_d4"]:
            v = pols[pname]
            print(f"  {pname:10s}: Y_shock={v['Y_shock']:.4f}  Y_mean={v['Y_mean']:.4f}  J={v['J_mean']:.4f}  chg={v['d_changes']}")
        ad, d2 = pols["adaptive"]["Y_shock"], pols["fixed_d2"]["Y_shock"]
        print(f"  -> adaptive vs fixed_d2: {(ad/d2 - 1)*100:+.2f}%")
    print("\n=== 3. G_lag(k) at d=2, alpha=0.6 ===")
    for row in glag_k:
        print(f"  k={row['k']:2d}: G_lag={row['G_lag_tail']:.4f} nats  D={row['D_tail']:.3f}  Y={row['Y_tail']:.4f}  J={row['J_mean']:.4f}")
    print("\n=== 4. 4-FACTOR J DECOMPOSITION (tail means | full-run J) ===")
    for rname, v in decomp.items():
        print(f"  {rname:30s}: Y/(1+g)={v['Y_over_gross_tail']:.4f}  D/N={v['D_over_N_tail']:.4f}  exp(-G)={v['exp_neg_G_tail']:.4f}  c(d)={v['c_d_tail']:.4f}  | J_mean={v['J_mean']:.4f}")
    print("\n=== 5. J RANK INVARIANCE ===")
    short = {"R4_symbiotic_modular_adaptive": "Symb", "R3_flat_mesh": "Mesh", "R2_decoupled_self_training": "Decoup", "R1_single_oracle": "Oracle"}
    for wname, v in rank_inv.items():
        ord_s = " > ".join(f"{short[r]}({v['scores'][r]:.3f})" for r in v["order"])
        print(f"  {wname:40s}: {ord_s}")
    print("\n=== 6. MONOTONICITY ===")
    print(out["c_monotonicity"]["strictly_decreasing_2_to_100"], "|", out["c_monotonicity"]["proof"])

if __name__ == "__main__":
    main()

def run_misspecified_controller(bias_theta=0.0, bias_theta_half=0.0, noise_std=0.0, rng=None, p=sim.P):
    """True environment uses cd_linear with true THETA and true theta_half;
    controller estimates threat with multiplicative bias and/or Gaussian noise."""
    N, T = p["N"], p["T"]
    k, alpha = 8, 0.6
    ncell = N // k
    x = np.full(N, 1.0 / N)
    h = x.copy()
    d_now = 2
    p_hat = dict(p, theta_half=p["theta_half"] * (1.0 + bias_theta_half))
    rec_Y = np.zeros(T)
    rec_J = np.zeros(T)
    changes = []
    for t in range(T):
        theta_true = float(sim.THETA[t])
        # Controller's noisy/biased estimate
        if theta_true > 0.0:
            eps = float(rng.normal(0.0, noise_std)) if (rng is not None and noise_std > 0.0) else 0.0
            theta_hat = max(0.0, theta_true * (1.0 + bias_theta) * (1.0 + eps))
        else:
            theta_hat = 0.0
        # Controller picks d using cd_linear with (theta_hat, p_hat)
        L_hat = sim.threat_loss(theta_hat, p_hat)
        scored = [(float(sim.c_of_d(dd)) * max(0.0, 1.0 - L_hat * float(sim.c_of_d(dd))), -dd, dd) for dd in p["d_set"]]
        target = max(scored)[2]
        if target != d_now:
            d_now += 1 if target > d_now else -1
            changes.append((t, d_now))
        # Environment applies true threat
        c = float(sim.c_of_d(d_now))
        m = alpha * sim.Q_SUB[t] + (1.0 - alpha) * x
        beta = p["beta0"]
        z = sim.normalise(m ** beta * np.exp(beta * p["a_fit"] * sim.A_FIT))
        cin = m.reshape(k, ncell).sum(axis=1)
        cz = z.reshape(k, ncell).sum(axis=1)
        lam = (1.0 - alpha) / k
        cell_mass = (1.0 - lam) * cin + lam * cz
        x = sim.normalise((z.reshape(k, ncell) * (cell_mass / np.maximum(cz, 1e-300))[:, None]).reshape(N))
        eta = p["eta0"] * c * (k / (k + p["k_leg"]))
        h = sim.normalise((1.0 - eta) * h + eta * x)
        omega = p["opacity"] / k
        h_seen = sim.normalise((1.0 - omega) * h + omega / N)
        D = math.exp(sim.entropy(x))
        G = sim.kl(x, h_seen)
        capture = 1.0 - p["capture_ceiling"] / k
        surv_true = max(0.0, 1.0 - sim.threat_loss(theta_true, p) * c)
        Y = c * capture * surv_true * (D / N)
        J = (Y ** p["w_out"] * (D / N) ** p["w_div"] * math.exp(-G) ** p["w_lag"] * c ** p["w_tax"])
        rec_Y[t], rec_J[t] = Y, J
    w = slice(p["shock_start"], p["shock_end"])
    return dict(Y_shock=float(rec_Y[w].mean()), Y_mean=float(rec_Y.mean()), J_mean=float(rec_J.mean()), d_changes=changes)

def run_misspec_suite():
    with open(os.path.join(OUT, "robustness_v2.json")) as fh:
        data = json.load(fh)
    base_d2 = data["survival_sensitivity"]["cd_linear"]["fixed_d2"]["Y_shock"]
    base_d3 = data["survival_sensitivity"]["cd_linear"]["fixed_d3"]["Y_shock"]

    theta_bias_res = []
    for b in [-0.20, -0.15, -0.10, -0.05, 0.0, 0.05, 0.10, 0.15, 0.20, 0.30, 0.50]:
        r = run_misspecified_controller(bias_theta=b)
        theta_bias_res.append(dict(
            bias_theta=b, Y_shock=r["Y_shock"], Y_mean=r["Y_mean"],
            vs_d2_pct=(r["Y_shock"] / base_d2 - 1.0) * 100.0,
            beats_d2=(r["Y_shock"] > base_d2 + 1e-12),
            beats_d3=(r["Y_shock"] > base_d3 + 1e-12),
            d_changes=r["d_changes"],
        ))

    th_half_bias_res = []
    for b in [-0.20, -0.10, 0.0, 0.10, 0.20]:
        r = run_misspecified_controller(bias_theta_half=b)
        th_half_bias_res.append(dict(
            bias_theta_half=b, Y_shock=r["Y_shock"], Y_mean=r["Y_mean"],
            vs_d2_pct=(r["Y_shock"] / base_d2 - 1.0) * 100.0,
            beats_d2=(r["Y_shock"] > base_d2 + 1e-12),
            d_changes=r["d_changes"],
        ))

    noise_res = []
    for sig in [0.05, 0.10, 0.15, 0.20]:
        rng = np.random.default_rng(sim.SEED + int(sig * 1000))
        ys = []
        win_d2 = 0
        for _ in range(100):
            r = run_misspecified_controller(noise_std=sig, rng=rng)
            ys.append(r["Y_shock"])
            if r["Y_shock"] > base_d2 + 1e-12:
                win_d2 += 1
        noise_res.append(dict(
            noise_std=sig, trials=100,
            Y_shock_mean=float(np.mean(ys)), Y_shock_min=float(np.min(ys)), Y_shock_max=float(np.max(ys)),
            vs_d2_mean_pct=(float(np.mean(ys)) / base_d2 - 1.0) * 100.0,
            win_rate_vs_d2=win_d2 / 100.0,
        ))

    # Analytic underestimation floor: theta_hat(1.0) < theta_switch (0.8818) => bias < -11.82%
    th_sw = data["switch_derivation"]["cd"]["theta_switch"]
    data["controller_misspecification"] = dict(
        baseline_fixed_d2_Y_shock=base_d2,
        baseline_fixed_d3_Y_shock=base_d3,
        analytic_underestimation_fallback_bias=float(th_sw - 1.0),
        theta_bias=theta_bias_res,
        theta_half_bias=th_half_bias_res,
        sensor_noise=noise_res,
    )
    with open(os.path.join(OUT, "robustness_v2.json"), "w") as fh:
        json.dump(data, fh, indent=2)

    print("=== CONTROLLER MIS-SPECIFICATION (cd_linear, true fixed_d2 Y_shock = %.4f) ===" % base_d2)
    print(f"Analytic underestimation fallback: bias_theta < {(th_sw - 1)*100:.2f}% -> never switches (equals fixed_d2, zero downside)")
    print("\n1) Multiplicative bias on theta_hat:")
    for row in theta_bias_res:
        print(f"  bias={row['bias_theta']:+5.0%}: Y_shock={row['Y_shock']:.4f} ({row['vs_d2_pct']:+.2f}% vs d2)  chg={row['d_changes']}")
    print("\n2) Multiplicative bias on theta_half_hat:")
    for row in th_half_bias_res:
        print(f"  bias={row['bias_theta_half']:+5.0%}: Y_shock={row['Y_shock']:.4f} ({row['vs_d2_pct']:+.2f}% vs d2)  chg={row['d_changes']}")
    print("\n3) Gaussian sensor noise on theta_hat (100 trials each):")
    for row in noise_res:
        print(f"  sigma={row['noise_std']:4.0%}: mean Y_shock={row['Y_shock_mean']:.4f} ({row['vs_d2_mean_pct']:+.2f}% vs d2)  range=[{row['Y_shock_min']:.4f}, {row['Y_shock_max']:.4f}]  wins={row['win_rate_vs_d2']:.0%}")

run_misspec_suite()
