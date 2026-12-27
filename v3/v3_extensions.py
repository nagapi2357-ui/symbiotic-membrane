#!/usr/bin/env python3
"""
v3 extensions prototype for "Oracle Gap and Membrane Tax" (v2).
=============================================================
Standalone.  Imports the v2 model (simulate.py) read-only and never writes to
any v2 file.  Three extensions:

  E1  Dynamic coupling decay  alpha(t) = alpha0 * exp(-gamma * G_lag(t-1))
      (causal: the lag measured at the end of step t-1 sets the coupling used
      at step t; G_lag(-1) := 0 so alpha(0) = alpha0).
  E2  Endogenous routing / coordination cost on Menger bypass capacity k:
      Y_net -> Y_net * r(k), with r_lin = 1/(1+eps(k-1)) and
      r_log = 1/(1+eps*k*ln k).
  E3  Multi-vector threat: filtering shock L_f (higher d shields) and
      contagion shock L_c (higher d = larger attack surface).

Run:  PYTHONDONTWRITEBYTECODE=1 .venv/bin/python v3_extensions.py
Writes results/v3_extensions.json and v3_extensions.png only.
"""
import json
import math
import os
import sys

sys.dont_write_bytecode = True
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import simulate as sim  # noqa: E402  (read-only use of the v2 model)

P = sim.P
N, T, TAIL = P["N"], P["T"], P["tail"]
OUT_JSON = os.path.join(HERE, "results", "v3_extensions.json")
OUT_PNG = os.path.join(HERE, "v3_extensions.png")
ALPHA0 = 0.6


# ---------------------------------------------------------------------------
# Generalised runner: v2 dynamics + optional dynamic alpha, routing cost,
# multi-vector survival, state continuation and parameter schedules.
# With all options at defaults it reproduces simulate.run() exactly.
# ---------------------------------------------------------------------------
def cell_bounds(k, N=N):
    """k contiguous cells.  Equal cells (as v2 reshape) when k divides N;
    otherwise cells of size floor(N/k) or ceil(N/k)."""
    edges = [(i * N) // k for i in range(k + 1)]
    return [(edges[i], edges[i + 1]) for i in range(k)]


def run_ext(k, d, alpha=ALPHA0, g=0.0, adaptive=False, shock=False, p=P,
            gamma=0.0, dynamic_alpha=False, alpha_fn=None, route=1.0,
            surv_fn=None, state=None, k_schedule=None, gamma_schedule=None,
            d_candidates=None, record_alpha=True):
    T = p["T"]
    x = np.full(N, 1.0 / N)
    h = x.copy()
    d_now = int(d)
    G_prev = 0.0
    t0 = 0
    if state is not None:
        x = state["x"].copy()
        h = state["h"].copy()
        G_prev = state["G_prev"]
        d_now = state.get("d_now", d_now)
    keys = ["D", "G", "Y", "J", "d", "c", "alpha", "survive", "theta", "k"]
    rec = {key: np.zeros(T) for key in keys}
    changes = []
    cands = tuple(d_candidates) if d_candidates is not None else tuple(p["d_set"])
    for t in range(T):
        k_t = int(k_schedule(t)) if k_schedule is not None else int(k)
        gam_t = float(gamma_schedule(t)) if gamma_schedule is not None else float(gamma)
        theta = float(sim.THETA[t]) if shock else 0.0
        target = d_now
        if adaptive:
            if surv_fn is None:
                target = sim.best_degree(theta, p)
            else:
                scored = [(float(sim.c_of_d(dd)) * surv_fn(dd, t), -dd, dd) for dd in cands]
                target = max(scored)[2]
            if target != d_now:
                d_now += 1 if target > d_now else -1
                changes.append((t, d_now))
        c = float(sim.c_of_d(d_now))
        # coupling used at this step (causal lag feedback)
        if alpha_fn is not None:
            a_t = float(alpha_fn(t, G_prev))
        elif dynamic_alpha:
            a_t = alpha * math.exp(-gam_t * G_prev)
        else:
            a_t = alpha
        a_t = min(max(a_t, 0.0), 1.0)
        m = a_t * sim.Q_SUB[t] + (1.0 - a_t) * x
        beta = p["beta0"] * (1.0 + g)
        z = sim.normalise(m ** beta * np.exp(beta * p["a_fit"] * sim.A_FIT))
        bounds = cell_bounds(k_t)
        cin = np.array([m[i:j].sum() for i, j in bounds])
        cz = np.array([z[i:j].sum() for i, j in bounds])
        lam = (1.0 - a_t) / k_t
        cell_mass = (1.0 - lam) * cin + lam * cz
        xn = np.empty(N)
        for ci, (i, j) in enumerate(bounds):
            xn[i:j] = z[i:j] * cell_mass[ci] / max(cz[ci], 1e-300)
        x = sim.normalise(xn)
        eta = p["eta0"] * c * (k_t / (k_t + p["k_leg"]))
        h = sim.normalise((1.0 - eta) * h + eta * x)
        omega = p["opacity"] / k_t
        h_seen = sim.normalise((1.0 - omega) * h + omega / N)
        D = math.exp(sim.entropy(x))
        G = sim.kl(x, h_seen)
        capture = 1.0 - p["capture_ceiling"] / k_t
        if surv_fn is None:
            surv = sim.survival(d_now, theta, p)
        else:
            surv = surv_fn(d_now, t)
        gross = 1.0 + g
        Y = gross * c * capture * surv * (D / N) * route
        J = ((Y / gross) ** p["w_out"] * (D / N) ** p["w_div"]
             * math.exp(-G) ** p["w_lag"] * c ** p["w_tax"])
        for key, v in dict(D=D, G=G, Y=Y, J=J, d=d_now, c=c, alpha=a_t,
                           survive=surv, theta=theta, k=k_t).items():
            rec[key][t] = v
        G_prev = G
    rec["changes"] = changes
    rec["state"] = dict(x=x, h=h, G_prev=G_prev, d_now=d_now)
    return rec


def tail(v):
    return float(np.mean(v[T - TAIL:]))


def verify_baseline():
    """run_ext must reproduce simulate.run() bit-for-bit at defaults."""
    worst = 0.0
    cases = [dict(k=1, d=2, alpha=0.6, g=1.0), dict(k=4, d=3, alpha=0.0),
             dict(k=16, d=16, alpha=0.6), dict(k=8, d=2, alpha=0.6, adaptive=True),
             dict(k=8, d=2, alpha=0.6, shock=True), dict(k=8, d=3, alpha=0.6, shock=True),
             dict(k=32, d=2, alpha=0.6), dict(k=2, d=2, alpha=0.6)]
    for cfg in cases:
        a = sim.run(**cfg)
        b = run_ext(**cfg)
        for key in ["D", "G", "Y", "J", "d"]:
            worst = max(worst, float(np.max(np.abs(a[key] - b[key]))))
        assert a["changes"] == b["changes"]
    p_cd = dict(P, survival_mode="cd")
    a = sim.run(k=8, d=2, alpha=0.6, adaptive=True, shock=True, p=p_cd)
    b = run_ext(k=8, d=2, alpha=0.6, adaptive=True, shock=True, p=p_cd)
    worst = max(worst, float(np.max(np.abs(a["Y"] - b["Y"]))))
    return worst


# ===========================================================================
# Extension 1: dynamic coupling decay
# ===========================================================================
E1_CONFIGS = {
    "R1_single_oracle": dict(k=1, d=2, g=1.0),
    "R2_decoupled_self_training": dict(k=4, d=3, g=0.0, alpha0=0.0),
    "R3_flat_mesh": dict(k=16, d=16, g=0.0),
    "R4_symbiotic_modular": dict(k=8, d=2, g=0.0),
    "k2_d2": dict(k=2, d=2, g=0.0),
    "k4_d2": dict(k=4, d=2, g=0.0),
    "k16_d2": dict(k=16, d=2, g=0.0),
    "k32_d2": dict(k=32, d=2, g=0.0),
    "k1_d2_g0": dict(k=1, d=2, g=0.0),
}
GAMMAS = [0.0, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 5.0]


def e1_summary(rec):
    return dict(D_tail=tail(rec["D"]), D_final=float(rec["D"][-1]),
                alpha_tail=tail(rec["alpha"]), alpha_min=float(rec["alpha"].min()),
                G_tail=tail(rec["G"]), J_mean=float(rec["J"].mean()),
                J_tail=tail(rec["J"]), Y_mean=float(rec["Y"].mean()))


def fixed_point_alpha(k, d, g, alpha0, gamma):
    """Self-consistent constant-alpha prediction: a = alpha0 exp(-gamma G_tail(a))."""
    def f(a):
        r = sim.run(k=k, d=d, alpha=float(a), g=g)
        return alpha0 * math.exp(-gamma * tail(r["G"])) - a
    lo, hi = 0.0, alpha0
    if f(lo) <= 0:
        return lo
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        if f(mid) > 0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def extension1():
    out = {"definition": "alpha(t) = alpha0 * exp(-gamma * G_lag(t-1)); G_lag(-1) = 0; alpha0 = 0.6 "
                         "(R2 keeps alpha0 = 0). G_lag(t) is measured at the end of step t from the "
                         "updated membrane x and observed surrogate h_seen, so using G_lag(t-1) is causal.",
           "gammas": GAMMAS, "sweep": {}}
    for name, cfg in E1_CONFIGS.items():
        a0 = cfg.get("alpha0", ALPHA0)
        rows = []
        for gam in GAMMAS:
            rec = run_ext(k=cfg["k"], d=cfg["d"], g=cfg["g"], alpha=a0, gamma=gam, dynamic_alpha=True)
            rows.append(dict(gamma=gam, **e1_summary(rec)))
        out["sweep"][name] = dict(config=dict(cfg, alpha0=a0), rows=rows)

    # fine sweep gamma for k=1 (g=1 and g=0) and k=8
    fine = np.round(np.arange(0.0, 5.0001, 0.05), 4)
    fine_out = {}
    for name in ["R1_single_oracle", "k1_d2_g0", "k2_d2", "k4_d2", "R4_symbiotic_modular", "k16_d2", "k32_d2", "R3_flat_mesh"]:
        cfg = E1_CONFIGS[name]
        Ds, Js, As, Gs = [], [], [], []
        for gam in fine:
            rec = run_ext(k=cfg["k"], d=cfg["d"], g=cfg["g"], alpha=ALPHA0, gamma=float(gam), dynamic_alpha=True)
            Ds.append(tail(rec["D"])); Js.append(float(rec["J"].mean()))
            As.append(tail(rec["alpha"])); Gs.append(tail(rec["G"]))
        fine_out[name] = dict(gamma=fine.tolist(), D_tail=Ds, J_mean=Js, alpha_tail=As, G_tail=Gs)
        # collapse threshold: first gamma where tail D < N/4 = 8 (only meaningful if D(0) >= 8)
        thr = None
        if Ds[0] >= N / 4:
            for i in range(1, len(fine)):
                if Ds[i] < N / 4 <= Ds[i - 1]:
                    thr = float(fine[i - 1] + (fine[i] - fine[i - 1]) * (Ds[i - 1] - N / 4) / (Ds[i - 1] - Ds[i]))
                    break
        fine_out[name]["gamma_collapse_D_below_8"] = thr
    out["fine_sweep"] = fine_out

    # self-consistent fixed-alpha prediction for k=8 collapse
    preds = {}
    for name in ["R4_symbiotic_modular", "k16_d2", "k32_d2"]:
        cfg = E1_CONFIGS[name]
        preds[name] = []
        for gam in GAMMAS:
            a_fp = fixed_point_alpha(cfg["k"], cfg["d"], cfg["g"], ALPHA0, gam)
            rr = sim.run(k=cfg["k"], d=cfg["d"], alpha=float(a_fp), g=cfg["g"])
            preds[name].append(dict(gamma=gam, alpha_fixed_point=a_fp, D_tail_at_fixed_point=tail(rr["D"])))
    out["fixed_point_prediction"] = preds

    # alpha0 sweep at fixed gamma values (does raising alpha0 rescue k=1?)
    a0_sweep = {}
    for name in ["R1_single_oracle", "k1_d2_g0", "R4_symbiotic_modular"]:
        cfg = E1_CONFIGS[name]
        a0_sweep[name] = {}
        for gam in [0.5, 1.0, 2.0]:
            rows = []
            for a0 in np.round(np.linspace(0, 1, 21), 3):
                rec = run_ext(k=cfg["k"], d=cfg["d"], g=cfg["g"], alpha=float(a0), gamma=gam, dynamic_alpha=True)
                rows.append(dict(alpha0=float(a0), D_tail=tail(rec["D"]), alpha_tail=tail(rec["alpha"]),
                                 J_mean=float(rec["J"].mean())))
            a0_sweep[name][str(gam)] = rows
    out["alpha0_sweep"] = a0_sweep
    return out, fine_out


def extension1_lookahead():
    """Compare causal alpha(t) with a lookahead rule alpha(t) = alpha0 exp(-gamma G_lag(t)).
    The lookahead rule is implicit; iterate alpha series until convergence."""
    res = {}
    for name in ["R1_single_oracle", "k1_d2_g0", "R4_symbiotic_modular"]:
        cfg = E1_CONFIGS[name]
        res[name] = []
        for gam in GAMMAS:
            holder = {"G": np.zeros(T)}
            a_series = np.full(T, ALPHA0)
            for _ in range(200):
                rec = run_ext(k=cfg["k"], d=cfg["d"], g=cfg["g"],
                              alpha_fn=lambda t, Gp, h=holder, gm=gam: ALPHA0 * math.exp(-gm * h["G"][t]))
                new = ALPHA0 * np.exp(-gam * rec["G"])
                holder["G"] = rec["G"]
                if np.max(np.abs(new - a_series)) < 1e-12:
                    a_series = new
                    break
                a_series = new
            causal = run_ext(k=cfg["k"], d=cfg["d"], g=cfg["g"], gamma=gam, dynamic_alpha=True)
            res[name].append(dict(gamma=gam, lookahead_D_tail=tail(rec["D"]), lookahead_alpha_tail=tail(rec["alpha"]),
                                  causal_D_tail=tail(causal["D"]), causal_alpha_tail=tail(causal["alpha"])))
    return res


def hysteresis():
    """Collapse under dynamic alpha, then change k or gamma and continue from the
    final state for another T steps.  Also the reverse: start coupled, collapse, restore."""
    res = {}
    T2 = T

    def cont(state, k, gamma, steps=T, g=0.0, d=2, k_schedule=None, gamma_schedule=None):
        # run 'steps' continuation; implemented by running T steps and slicing if steps == T
        rec = run_ext(k=k, d=d, g=g, alpha=ALPHA0, gamma=gamma, dynamic_alpha=True, state=state,
                      k_schedule=k_schedule, gamma_schedule=gamma_schedule)
        return rec

    scenarios = {}
    for gam in [0.0, 1.0, 2.0, 3.0]:
        base = run_ext(k=1, d=2, g=0.0, alpha=ALPHA0, gamma=gam, dynamic_alpha=True)
        st = base["state"]
        row = dict(gamma=gam, k1_phase1=dict(D_tail=tail(base["D"]), alpha_tail=tail(base["alpha"]),
                                             G_tail=tail(base["G"])))
        # raise k to 8, same gamma
        r_k8 = cont(st, 8, gam)
        fresh_k8 = run_ext(k=8, d=2, g=0.0, alpha=ALPHA0, gamma=gam, dynamic_alpha=True)
        row["then_k8_same_gamma"] = dict(D_tail=tail(r_k8["D"]), alpha_tail=tail(r_k8["alpha"]),
                                         D_series_every_50=[float(r_k8["D"][i]) for i in range(0, T, 50)] + [float(r_k8["D"][-1])],
                                         fresh_k8_D_tail=tail(fresh_k8["D"]),
                                         fresh_k8_alpha_tail=tail(fresh_k8["alpha"]))
        # reduce gamma to 0, keep k=1
        r_g0 = cont(st, 1, 0.0)
        fresh_k1 = run_ext(k=1, d=2, g=0.0, alpha=ALPHA0, gamma=0.0, dynamic_alpha=True)
        row["then_gamma0_same_k1"] = dict(D_tail=tail(r_g0["D"]), alpha_tail=tail(r_g0["alpha"]),
                                          fresh_k1_D_tail=tail(fresh_k1["D"]))
        # raise k to 8 and gamma to 0
        r_both = cont(st, 8, 0.0)
        row["then_k8_and_gamma0"] = dict(D_tail=tail(r_both["D"]), alpha_tail=tail(r_both["alpha"]))
        # raise k to 32
        r_k32 = cont(st, 32, gam)
        fresh_k32 = run_ext(k=32, d=2, g=0.0, alpha=ALPHA0, gamma=gam, dynamic_alpha=True)
        row["then_k32_same_gamma"] = dict(D_tail=tail(r_k32["D"]), alpha_tail=tail(r_k32["alpha"]),
                                          fresh_k32_D_tail=tail(fresh_k32["D"]))
        scenarios[str(gam)] = row
    res["from_k1_g0"] = scenarios

    # k=8: collapse it with strong gamma, then relax gamma back to 0 (same k)
    k8_rows = {}
    for gam_hi in [2.0, 3.0, 5.0]:
        base = run_ext(k=8, d=2, g=0.0, alpha=ALPHA0, gamma=gam_hi, dynamic_alpha=True)
        st = base["state"]
        row = dict(gamma_high=gam_hi, phase1_D_tail=tail(base["D"]), phase1_alpha_tail=tail(base["alpha"]))
        for gam_back in [0.0, 0.5, 1.0]:
            r = cont(st, 8, gam_back)
            fresh = run_ext(k=8, d=2, g=0.0, alpha=ALPHA0, gamma=gam_back, dynamic_alpha=True)
            row[f"then_gamma_{gam_back}"] = dict(D_tail=tail(r["D"]), alpha_tail=tail(r["alpha"]),
                                                 fresh_D_tail=tail(fresh["D"]),
                                                 D_series_every_50=[float(r["D"][i]) for i in range(0, T, 50)] + [float(r["D"][-1])])
        k8_rows[str(gam_hi)] = row
    res["k8_collapse_then_relax_gamma"] = k8_rows

    # slow ramp: gamma 0 -> 5 -> 0 over a long horizon for k=8 and k=1, look for loop
    ramp = {}
    for name, kk, gg in [("k8", 8, 0.0), ("k1_g0", 1, 0.0), ("k1_oracle_g1", 1, 1.0)]:
        up = run_ext(k=kk, d=2, g=gg, alpha=ALPHA0, dynamic_alpha=True,
                     gamma_schedule=lambda t: 5.0 * t / (T - 1))
        down = run_ext(k=kk, d=2, g=gg, alpha=ALPHA0, dynamic_alpha=True, state=up["state"],
                       gamma_schedule=lambda t: 5.0 * (1 - t / (T - 1)))
        ramp[name] = dict(up_gamma=[5.0 * t / (T - 1) for t in range(0, T, 25)],
                          up_D=[float(up["D"][t]) for t in range(0, T, 25)],
                          down_gamma=[5.0 * (1 - t / (T - 1)) for t in range(0, T, 25)],
                          down_D=[float(down["D"][t]) for t in range(0, T, 25)],
                          down_final_D=float(down["D"][-1]))
    res["ramp_gamma_up_down"] = ramp
    return res


# ===========================================================================
# Extension 2: routing cost on k
# ===========================================================================
K_GRID_E2 = [1, 2, 3, 4, 6, 8, 12, 16, 20, 24, 28, 32]
EPS_LIN = [0.0, 0.005, 0.01, 0.02, 0.05, 0.10]
EPS_LOG = [0.0, 0.002, 0.005, 0.01, 0.02, 0.05]


def r_lin(k, eps):
    return 1.0 / (1.0 + eps * (k - 1))


def r_log(k, eps):
    return 1.0 / (1.0 + eps * k * math.log(k))


def extension2():
    base = {k: run_ext(k=k, d=2, alpha=ALPHA0) for k in range(1, 33)}

    def J_via_Y(k, r):
        b = base[k]
        return float(np.mean((b["Y"] * r) ** P["w_out"] * (b["D"] / N) ** P["w_div"]
                             * np.exp(-b["G"]) ** P["w_lag"] * b["c"] ** P["w_tax"]))

    def J_direct(k, r):
        return float(base[k]["J"].mean()) * r

    out = {
        "definition": "Routing overhead multiplies net throughput: Y_net(k) -> Y_net(k) * r(k). "
                      "Because J contains Y_net^0.25, J is multiplied by r(k)^0.25. "
                      "k not dividing N=32 uses contiguous cells of size floor(N/k) or ceil(N/k); "
                      "identical to v2 when k divides N.",
        "k_grid": K_GRID_E2,
        "k_divides_N": {str(k): (N % k == 0) for k in K_GRID_E2},
        "baseline_no_cost": {str(k): dict(J_mean=float(base[k]["J"].mean()), D_tail=tail(base[k]["D"]),
                                         G_tail=tail(base[k]["G"]), Y_mean=float(base[k]["Y"].mean()))
                             for k in K_GRID_E2},
        "forms": {},
    }
    for fname, rf, epss in [("linear", r_lin, EPS_LIN), ("log_linear", r_log, EPS_LOG)]:
        rows = []
        for eps in epss:
            Js = [J_via_Y(k, rf(k, eps)) for k in K_GRID_E2]
            i = int(np.argmax(Js))
            Jd = [J_direct(k, rf(k, eps)) for k in K_GRID_E2]
            idr = int(np.argmax(Jd))
            rows.append(dict(eps=eps, k_star=K_GRID_E2[i], J_peak=Js[i],
                             J_by_k={str(k): Js[j] for j, k in enumerate(K_GRID_E2)},
                             r_by_k={str(k): rf(k, eps) for k in K_GRID_E2},
                             k_star_inside_corridor_8_32=bool(8 <= K_GRID_E2[i] <= 32 and K_GRID_E2[i] != 32),
                             interior=bool(K_GRID_E2[i] not in (K_GRID_E2[0], K_GRID_E2[-1])),
                             sensitivity_cost_on_J_directly=dict(k_star=K_GRID_E2[idr], J_peak=Jd[idr])))
        out["forms"][fname] = rows

    # where does k* leave the boundary? scan eps on all integer k and on v2 divisors
    scans = {}
    for fname, rf in [("linear", r_lin), ("log_linear", r_log)]:
        for gridname, grid in [("all_integer_k", list(range(1, 33))), ("v2_divisors", [1, 2, 4, 8, 16, 32])]:
            for mode, jf in [("cost_on_Y_net", J_via_Y), ("sensitivity_cost_on_J", J_direct)]:
                transitions = []
                prev = None
                for eps in np.geomspace(1e-4, 1e3, 1400):
                    Js = [jf(k, rf(k, float(eps))) for k in grid]
                    kstar = grid[int(np.argmax(Js))]
                    if kstar != prev:
                        transitions.append(dict(eps=float(eps), k_star=int(kstar), J_peak=float(max(Js))))
                        prev = kstar
                scans[f"{fname}|{gridname}|{mode}"] = transitions
    out["k_star_transitions_vs_eps"] = scans
    # first eps (refined) at which k* < 32 on the requested grid, cost on Y
    onset = {}
    for fname, rf in [("linear", r_lin), ("log_linear", r_log)]:
        found = None
        for eps in np.linspace(0, 200, 200001):
            Js = [J_via_Y(k, rf(k, float(eps))) for k in K_GRID_E2]
            if K_GRID_E2[int(np.argmax(Js))] != 32:
                found = float(eps)
                break
        onset[fname] = found
    out["eps_where_k_star_leaves_32_requested_grid"] = onset
    return out, base


# ===========================================================================
# Extension 3: multi-vector threats
# ===========================================================================
D_CANDS = (2, 3, 4, 6)
LF_PEAK = None  # set below


def s_filter(d, Lf):
    return max(0.0, 1.0 - Lf * float(sim.c_of_d(d)))


def s_cont_exp(d, Lc):
    return math.exp(-Lc * (d - 2))


def s_cont_lin(d, Lc):
    return max(0.0, 1.0 - Lc * (1.0 - float(sim.c_of_d(d))))


CONT_FORMS = {"exp_degree": s_cont_exp, "linear_1_minus_c": s_cont_lin}


def score(d, Lf, Lc, cont):
    return float(sim.c_of_d(d)) * s_filter(d, Lf) * cont(d, Lc)


def winner(Lf, Lc, cont, cands=D_CANDS):
    return max([(score(d, Lf, Lc, cont), -d, d) for d in cands])[2]


def lc_crit_2v3(Lf, form):
    """Smallest L_c at which d=2 ties/beats d=3, given L_f.  0 if d=2 already wins at L_c=0."""
    c2, c3 = float(sim.c_of_d(2)), float(sim.c_of_d(3))
    A2 = c2 * s_filter(2, Lf)
    A3 = c3 * s_filter(3, Lf)
    if A3 <= 0 or A2 >= A3:
        return 0.0
    ratio = A2 / A3
    if ratio <= 0.0:
        return math.inf  # d=2 fully filtered out; no contagion level restores it
    if form == "exp_degree":
        return -math.log(ratio)
    return (1.0 - ratio) / (1.0 - c3)


def extension3():
    global LF_PEAK
    LF_PEAK = float(sim.threat_loss(P["shock_peak"]))
    theta = sim.THETA
    w = slice(P["shock_start"], P["shock_end"])
    scenarios = {
        "a_pure_filtering": (LF_PEAK, 0.0),
        "b_pure_contagion": (0.0, 0.30),
        "c_balanced_mixed": (LF_PEAK, 0.15),
        "d_heavy_contagion_mixed": (LF_PEAK, 0.30),
    }
    out = {
        "definition": "L_f(t) = L_f_peak * L(theta(t))/L(1), L_c(t) = L_c_peak * L(theta(t))/L(1), with the v2 saturating loss L(theta)=loss_max*theta/(theta+theta_half) and theta the v2 trapezoid "
                      "(t=250..350). s = max(0,1-L_f c(d)) * s_contagion(d, L_c). Effective throughput factor c(d)*s. "
                      "Adaptive controller: v2 protocol, d moves at most one step per unit time toward "
                      "argmax_{d in (2,3,4,6)} c(d) s(d). Baseline k=8, alpha=0.6, g=0.",
        "L_f_peak_equals_v2_L_peak": LF_PEAK,
        "c_of_d": {str(d): float(sim.c_of_d(d)) for d in D_CANDS},
        "L_f_switch_2_to_3_pure_filtering": 1.0 / (float(sim.c_of_d(2)) + float(sim.c_of_d(3))),
        "forms": {},
    }
    curves = {}
    for form, cont in CONT_FORMS.items():
        fout = {"scenarios": {}}
        for sname, (lfp, lcp) in scenarios.items():
            # Same saturating profile as v2: L(theta) = loss_max*theta/(theta+theta_half),
            # rescaled so the plateau equals the scenario peak.
            prof = np.array([sim.threat_loss(float(th)) for th in theta]) / LF_PEAK
            Lf_t = lfp * prof
            Lc_t = lcp * prof

            def sf(d, t, Lf_t=Lf_t, Lc_t=Lc_t, cont=cont):
                return s_filter(d, Lf_t[t]) * cont(d, Lc_t[t])

            sres = {}
            rec_ad = run_ext(k=8, d=2, alpha=ALPHA0, adaptive=True, shock=True, surv_fn=sf, d_candidates=D_CANDS)
            sres["adaptive"] = dict(Y_shock=float(rec_ad["Y"][w].mean()), Y_mean=float(rec_ad["Y"].mean()),
                                    J_mean=float(rec_ad["J"].mean()), d_changes=rec_ad["changes"],
                                    d_values_used=sorted(set(int(v) for v in rec_ad["d"])),
                                    min_survival=float(rec_ad["survive"].min()))
            inst = [winner(Lf_t[t], Lc_t[t], cont) for t in range(T)]
            sres["instantaneous_argmax_sequence"] = sorted(set(inst))
            sres["instantaneous_argmax_at_peak"] = winner(lfp, lcp, cont)
            for d in D_CANDS:
                rec = run_ext(k=8, d=d, alpha=ALPHA0, shock=True, surv_fn=sf)
                sres[f"fixed_d{d}"] = dict(Y_shock=float(rec["Y"][w].mean()), Y_mean=float(rec["Y"].mean()),
                                           J_mean=float(rec["J"].mean()),
                                           min_survival=float(rec["survive"].min()))
            best_fixed = max(D_CANDS, key=lambda d: sres[f"fixed_d{d}"]["Y_shock"])
            sres["best_fixed_by_Y_shock"] = best_fixed
            sres["adaptive_vs_fixed_d2_pct"] = 100.0 * (sres["adaptive"]["Y_shock"] / sres["fixed_d2"]["Y_shock"] - 1.0)
            sres["adaptive_vs_best_fixed_pct"] = 100.0 * (
                sres["adaptive"]["Y_shock"] / sres[f"fixed_d{best_fixed}"]["Y_shock"] - 1.0)
            sres["peak_scores_c_times_s"] = {str(d): score(d, lfp, lcp, cont) for d in D_CANDS}
            sres["L_c_crit_at_peak_Lf"] = lc_crit_2v3(lfp, form)
            fout["scenarios"][sname] = dict(L_f_peak=lfp, L_c_peak=lcp, **sres)
        fout["L_c_crit_2v3_at_peak_filtering"] = lc_crit_2v3(LF_PEAK, form)
        # critical curve vs L_f
        Lfs = np.linspace(0, 1.0, 201)
        fout["critical_curve_Lc_vs_Lf"] = dict(Lf=Lfs.tolist(), Lc_crit=[lc_crit_2v3(float(x), form) for x in Lfs])
        out["forms"][form] = fout

        # phase map
        Lf_grid = np.linspace(0, 1.0, 251)
        Lc_grid = np.linspace(0, 0.6, 241)
        W = np.zeros((len(Lc_grid), len(Lf_grid)), dtype=int)
        for i, lc in enumerate(Lc_grid):
            for j, lf in enumerate(Lf_grid):
                W[i, j] = winner(float(lf), float(lc), cont)
        curves[form] = dict(Lf=Lf_grid, Lc=Lc_grid, W=W, scenarios=scenarios)
        fout["phase_map_winner_counts"] = {str(d): int(np.sum(W == d)) for d in D_CANDS}
    return out, curves


# ===========================================================================
# Figure
# ===========================================================================
def make_figure(e1, fine, e2, e3, curves):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap, BoundaryNorm
    from matplotlib.patches import Patch

    plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
                         "legend.fontsize": 7.5, "figure.dpi": 150})
    fig = plt.figure(figsize=(15.5, 5.2))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.05, 1.0, 1.25], wspace=0.32)

    # Panel A
    axA = fig.add_subplot(gs[0, 0])
    g = np.array(fine["R4_symbiotic_modular"]["gamma"])
    axA.plot(g, fine["R4_symbiotic_modular"]["D_tail"], color="#1b6ca8", lw=2, label="k=8 symbiotic, D")
    axA.plot(g, fine["R1_single_oracle"]["D_tail"], color="#b23a48", lw=2, label="k=1 oracle (g=1), D")
    axA.plot(g, fine["k1_d2_g0"]["D_tail"], color="#b23a48", lw=1.2, ls="--", label="k=1 (g=0), D")
    axA.axhline(N / 4, color="grey", lw=0.8, ls=":")
    axA.text(0.05, N / 4 + 0.15, "D = N/4 = 8", color="grey", fontsize=7)
    gc = fine["R4_symbiotic_modular"]["gamma_collapse_D_below_8"]
    if gc is not None:
        axA.axvline(gc, color="#1b6ca8", lw=0.8, ls=":")
        axA.text(gc + 0.08, 2.6, f"k=8 crosses D=8\nat γ≈{gc:.2f}", color="#1b6ca8", fontsize=7)
    axA.set_xlabel("decay strength γ")
    axA.set_ylabel("tail diversity D")
    axA.set_ylim(0, 10)
    axJ = axA.twinx()
    axJ.plot(g, fine["R4_symbiotic_modular"]["J_mean"], color="#1b6ca8", lw=1.2, ls="-.", label="k=8, J")
    axJ.plot(g, fine["R1_single_oracle"]["J_mean"], color="#b23a48", lw=1.2, ls="-.", label="k=1 oracle, J")
    axJ.set_ylabel("mean viability J")
    axJ.set_ylim(0, 0.6)
    h1, l1 = axA.get_legend_handles_labels()
    h2, l2 = axJ.get_legend_handles_labels()
    axA.legend(h1 + h2, l1 + l2, loc="center right", frameon=False)
    axA.set_title("A  Dynamic coupling α(t)=α₀e^(−γG_lag(t−1))\nk=1 already collapsed at γ=0; no hysteresis")

    # Panel B
    axB = fig.add_subplot(gs[0, 1])
    ks = K_GRID_E2
    cmap = plt.cm.viridis
    rows = e2["forms"]["log_linear"]
    for i, row in enumerate(rows):
        Js = [row["J_by_k"][str(k)] for k in ks]
        axB.plot(ks, Js, marker="o", ms=3, color=cmap(i / max(1, len(rows) - 1)),
                 label=f"log-linear ε={row['eps']:g}, k*={row['k_star']}")
    # one stronger log-linear cost for illustration, if interior
    extra = e2.get("extra_curves", {})
    for lab, (kk, Js, kstar) in extra.items():
        axB.plot(kk, Js, marker="s", ms=3, color="#d95f02", lw=1.5, ls="--", label=f"{lab}, k*={kstar}")
    axB.axvspan(8, 32, color="#1b6ca8", alpha=0.06)
    axB.set_xlabel("Menger bypass capacity k")
    axB.set_ylabel("mean viability J (cost applied to Y_net)")
    axB.set_title("B  Routing cost on k\nrequested ε leaves k* at the boundary k=32")
    axB.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2, frameon=False)
    axB.set_xticks(ks)

    # Panel C: exponential contagion phase map, with linear boundary overlaid
    axC = fig.add_subplot(gs[0, 2])
    cm = curves["exp_degree"]
    colors = {2: "#4c9f70", 3: "#f2c14e", 4: "#e07a5f", 6: "#9b5de5"}
    cmapC = ListedColormap([colors[d] for d in D_CANDS])
    norm = BoundaryNorm([1.5, 2.5, 3.5, 5, 7], cmapC.N)
    axC.pcolormesh(cm["Lf"], cm["Lc"], cm["W"], cmap=cmapC, norm=norm, shading="nearest", alpha=0.85)
    for form, style, lab in [("exp_degree", "-", "exp contagion: d=2|d=3 boundary"),
                             ("linear_1_minus_c", "--", "linear contagion: d=2|d=3 boundary")]:
        cc = e3["forms"][form]["critical_curve_Lc_vs_Lf"]
        axC.plot(cc["Lf"], cc["Lc_crit"], color="black", lw=1.4, ls=style, label=lab)
    marks = {"a_pure_filtering": "a", "b_pure_contagion": "b", "c_balanced_mixed": "c", "d_heavy_contagion_mixed": "d"}
    for sname, (lfp, lcp) in cm["scenarios"].items():
        axC.plot(lfp, lcp, marker="*", ms=12, color="black", mec="white")
        off = {"a": (6, 6), "b": (7, -3), "c": (-12, 5), "d": (7, 2)}[marks[sname]]
        axC.annotate(marks[sname], (lfp, lcp), textcoords="offset points", xytext=off, fontsize=9, weight="bold")
    axC.set_xlim(0, 1.0)
    axC.set_ylim(0, 0.6)
    axC.set_xlabel("filtering shock L_f")
    axC.set_ylabel("contagion shock L_c")
    handles = [Patch(facecolor=colors[d], label=f"d*={d}" if d < 6 else "d*=6") for d in D_CANDS]
    h, l = axC.get_legend_handles_labels()
    axC.legend(handles=handles + h, loc="upper right", frameon=True, framealpha=0.9)
    axC.set_title("C  Multi-vector threat: argmax_d c(d)·s(d, L_f, L_c)\nshading = exponential contagion")
    fig.savefig(OUT_PNG, bbox_inches="tight")
    plt.close(fig)


def to_py(o):
    if isinstance(o, float) and not math.isfinite(o):
        return None
    if isinstance(o, dict):
        return {str(k): to_py(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [to_py(v) for v in o]
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.ndarray):
        return to_py(o.tolist())
    return o


def main():
    diff = verify_baseline()
    assert diff < 1e-12, diff
    e1, fine = extension1()
    e1["lookahead_check"] = extension1_lookahead()
    e1["hysteresis"] = hysteresis()
    e2, base2 = extension2()
    # illustrative stronger log-linear cost
    extra = {}
    for eps in [0.10]:
        Js = []
        for k in K_GRID_E2:
            b = base2[k]
            r = r_log(k, eps)
            Js.append(float(np.mean((b["Y"] * r) ** P["w_out"] * (b["D"] / N) ** P["w_div"]
                                    * np.exp(-b["G"]) ** P["w_lag"] * b["c"] ** P["w_tax"])))
        extra[f"log-linear ε={eps:g} (beyond requested range)"] = (K_GRID_E2, Js, K_GRID_E2[int(np.argmax(Js))])
    e2["extra_curves"] = extra
    e3, curves = extension3()
    make_figure(e1, fine, e2, e3, curves)
    e2_json = dict(e2)
    e2_json["extra_curves"] = {k: dict(k=v[0], J=v[1], k_star=v[2]) for k, v in extra.items()}
    result = dict(
        seed=sim.SEED,
        baseline_reproduction_max_abs_diff=diff,
        note="v2 files untouched; this script only imports simulate.py.",
        extension1_dynamic_alpha=e1,
        extension2_routing_cost=e2_json,
        extension3_multivector_threat=e3,
    )
    with open(OUT_JSON, "w") as fh:
        json.dump(to_py(result), fh, indent=2)
    print("baseline max diff", diff)
    print("wrote", OUT_JSON)
    print("wrote", OUT_PNG)


if __name__ == "__main__":
    main()
