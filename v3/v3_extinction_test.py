#!/usr/bin/env python3
"""
v3 extinction test: reversibility vs irreversible substrate extinction.
=====================================================================
Companion to v3_extensions.py.  Imports simulate.py read-only and mirrors the
v3 dynamic-coupling dynamics exactly:
    alpha(t) = alpha0 * exp(-gamma * G_lag(t-1)),  G_lag(-1) = 0.

Irreversible niche extinction rule (minimal and transparent):
  * alive[i] = True for all i at t = 0 (x starts uniform, 1/32 = 0.03125).
  * After the membrane update at step t, any alive niche with x_i(t) < delta_ext
    is marked extinct for good.
  * If that would kill every niche, the argmax niche is kept alive.
  * Extinct niches are pinned to 0 in the membrane x and the surrogate h, and
    the survivors are renormalised.  Because the substrate enters only through
    m = alpha*Q_SUB + (1-alpha)*x, a pinned niche can still be re-seeded by the
    substrate within a step; pinning happens after the update, so an extinct
    niche is removed again at the end of every step and never carries mass
    forward.  delta_ext = 0 disables the rule (x_i >= 0 always).

Run:  PYTHONDONTWRITEBYTECODE=1 .venv/bin/python v3_extinction_test.py
Writes results/v3_extinction_test.json and v3_extinction.png only.
"""
import json
import math
import os
import sys
import time

sys.dont_write_bytecode = True
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import simulate as sim  # noqa: E402

P = sim.P
N = P["N"]
TAIL = P["tail"]
ALPHA0 = 0.6
PERIOD = P["drift_period"]

# substrate is periodic with period 150; tile it so runs can go past T=600
_Q = sim.Q_SUB
Q_LONG = np.concatenate([_Q, _Q[:PERIOD] ] * 1, axis=0)
Q_LONG = np.concatenate([_Q[t % _Q.shape[0]][None, :] for t in range(2400)], axis=0)

DELTAS = [0.0, 1e-4, 5e-4, 1e-3, 2e-3, 5e-3, 1e-2, 2e-2]
REFORMS = [10, 25, 50, 75, 100, 150, 200, 300]
GAMMAS = [0.0, 2.0]
T_RUN = 900
FINE_MAX = 150



def _norm(v):
    v = np.clip(v, 0.0, None)
    return v / v.sum()


def _entropy(p):
    q = p[p > 0]
    return float(-np.sum(q * np.log(q)))


def _kl(p, q):
    m = p > 0
    return float(np.sum(p[m] * np.log(p[m] / q[m])))

def run(delta_ext, gamma, k_before=1, k_after=8, t_reform=None, g_before=0.0, g_after=0.0,
        T=T_RUN, d=2, alpha0=ALPHA0, check_mode="post"):
    """k_before until t_reform (None = never reform), then k_after.
    check_mode 'post': extinction judged on x after the update (default)."""
    x = np.full(N, 1.0 / N)
    h = x.copy()
    alive = np.ones(N, dtype=bool)
    G_prev = 0.0
    c = float(sim.c_of_d(d))
    rec = {key: np.zeros(T) for key in ["D", "G", "J", "Y", "alpha", "N_alive", "k"]}
    ext_time = np.full(N, -1)
    for t in range(T):
        reformed = t_reform is not None and t >= t_reform
        k_t = k_after if reformed else k_before
        g_t = g_after if reformed else g_before
        a_t = alpha0 * math.exp(-gamma * G_prev)
        m = a_t * Q_LONG[t] + (1.0 - a_t) * x
        beta = P["beta0"] * (1.0 + g_t)
        z = _norm(m ** beta * np.exp(beta * P["a_fit"] * sim.A_FIT))
        ncell = N // k_t
        cin = m.reshape(k_t, ncell).sum(axis=1)
        cz = z.reshape(k_t, ncell).sum(axis=1)
        lam = (1.0 - a_t) / k_t
        cell_mass = (1.0 - lam) * cin + lam * cz
        x = _norm((z.reshape(k_t, ncell) * (cell_mass / np.maximum(cz, 1e-300))[:, None]).reshape(N))
        if delta_ext > 0.0:
            newly = alive & (x < delta_ext)
            if newly.any():
                cand = alive & ~newly
                if not cand.any():
                    keep = int(np.argmax(np.where(alive, x, -1.0)))
                    newly[keep] = False
                alive &= ~newly
                ext_time[newly] = t
            if not alive.all():
                x = np.where(alive, x, 0.0)
                x = x / x.sum()
        eta = P["eta0"] * c * (k_t / (k_t + P["k_leg"]))
        h = _norm((1.0 - eta) * h + eta * x)
        if not alive.all():
            h = np.where(alive, h, 0.0)
            h = h / h.sum()
        omega = P["opacity"] / k_t
        h_seen = _norm((1.0 - omega) * h + omega * alive / alive.sum())
        D = math.exp(_entropy(x))
        G = _kl(x, h_seen)
        capture = 1.0 - P["capture_ceiling"] / k_t
        gross = 1.0 + g_t
        Y = gross * c * capture * (D / N)
        J = ((Y / gross) ** P["w_out"] * (D / N) ** P["w_div"]
             * math.exp(-G) ** P["w_lag"] * c ** P["w_tax"])
        rec["D"][t], rec["G"][t], rec["J"][t], rec["Y"][t] = D, G, J, Y
        rec["alpha"][t], rec["N_alive"][t], rec["k"][t] = a_t, int(alive.sum()), k_t
        G_prev = G
    rec["ext_time"] = ext_time
    rec["alive"] = alive
    return rec



def _job(args):
    label, g_before, gam, delta, tr = args
    rec = run(delta, gam, k_before=1, k_after=8, t_reform=tr, g_before=g_before, g_after=0.0)
    return (tail(rec["D"]), int(rec["alive"].sum()), tail(rec["J"]), tail(rec["G"]))


def pmap(jobs):
    import multiprocessing as mp
    try:
        with mp.get_context("fork").Pool(min(8, os.cpu_count() or 1)) as pool:
            return pool.map(_job, jobs, chunksize=4)
    except Exception:
        return [_job(j) for j in jobs]


def _job_summary(job):
    kind, g_before, gam, delta, tr, label = job
    if kind == "reform":
        rec = run(delta, gam, k_before=1, k_after=8, t_reform=tr, g_before=g_before, g_after=0.0)
    elif kind == "control":
        rec = run(delta, gam, k_before=8, k_after=8)
    else:
        rec = run(delta, gam, k_before=1, k_after=1, g_before=0.0)
    return summ(rec)


def pmap_summary(jobs):
    import multiprocessing as mp
    try:
        with mp.get_context("fork").Pool(min(8, os.cpu_count() or 1)) as pool:
            return pool.map(_job_summary, jobs, chunksize=2)
    except Exception:
        return [_job_summary(j) for j in jobs]

def tail(v):
    return float(np.mean(v[-TAIL:]))


def summ(rec):
    return dict(N_alive=int(rec["alive"].sum()), D_tail=tail(rec["D"]), J_tail=tail(rec["J"]),
                G_lag_tail=tail(rec["G"]), alpha_tail=tail(rec["alpha"]),
                first_extinction_t=(int(rec["ext_time"][rec["ext_time"] >= 0].min())
                                    if (rec["ext_time"] >= 0).any() else None),
                last_extinction_t=(int(rec["ext_time"].max()) if (rec["ext_time"] >= 0).any() else None))


def verify_reversible():
    """delta_ext = 0 must reproduce the v3 continuation baseline:
    600 steps at k=1, then 600 steps at k=8 continued from the final state."""
    out = {}
    for gam in GAMMAS:
        # continuation protocol used in v3_extensions.hysteresis
        first = run(0.0, gam, k_before=1, k_after=1, t_reform=None, T=600)
        # rerun with state continuation: simplest is a single 1200-step run with reform at 600,
        # valid because Q is periodic with 150 and 600 = 4 periods.
        cont = run(0.0, gam, k_before=1, k_after=8, t_reform=600, T=1200)
        out[str(gam)] = dict(D_tail=tail(cont["D"]), k1_phase_D_tail=tail(first["D"]))
    return out


def main():
    t0 = time.time()
    res = {"rule": __doc__.strip().splitlines()[0], "T_run": T_RUN, "tail": TAIL,
           "deltas": DELTAS, "reform_times": REFORMS, "gammas": GAMMAS}

    ver = verify_reversible()
    res["verification_delta0_continuation"] = ver
    res["verification_targets"] = {"0.0": 8.511706003602105, "2.0": 7.870059122370833}

    # Reform experiments
    reform = {}
    rjobs = []
    for g_before, label in [(0.0, "g0_throughout"), (1.0, "g1_then_g0_on_reform")]:
        for gam in GAMMAS:
            for delta in DELTAS:
                for tr in REFORMS:
                    rjobs.append(("reform", g_before, gam, delta, tr, label))
    for gam in GAMMAS:
        for delta in DELTAS:
            rjobs.append(("control", 0.0, gam, delta, None, "always_modular_k8"))
            rjobs.append(("oracle", 0.0, gam, delta, None, "always_oracle_k1_g0"))
    rres = pmap_summary(rjobs)
    control, oracle = {}, {}
    for job, sm in zip(rjobs, rres):
        kind, g_before, gam, delta, tr, label = job
        if kind == "reform":
            reform.setdefault(label, {}).setdefault(str(gam), {}).setdefault(f"{delta:g}", []).append(dict(T_reform=tr, **sm))
        elif kind == "control":
            control.setdefault(str(gam), {})[f"{delta:g}"] = sm
        else:
            oracle.setdefault(str(gam), {})[f"{delta:g}"] = sm
    res["reform_k1_to_k8"] = reform
    res["always_modular_k8"] = control
    res["always_oracle_k1_g0"] = oracle

    # Point of no return: fine reform-time scan (every step) for each delta.
    # T_reform = 0 means k = 8 from the first step (always-modular).
    jobs = []
    for g_before, label in [(0.0, "g0_throughout"), (1.0, "g1_then_g0_on_reform")]:
        for gam in GAMMAS:
            for delta in DELTAS:
                for tr in range(0, FINE_MAX + 1):
                    jobs.append((label, g_before, gam, delta, tr))
    results = pmap(jobs)
    fine = {}
    for (label, g_before, gam, delta, tr), (D, na, J, G) in zip(jobs, results):
        fine.setdefault(label, {}).setdefault(str(gam), {}).setdefault(f"{delta:g}", []).append((tr, D, na))
    for label in fine:
        for gam in fine[label]:
            for dk, scan in fine[label][gam].items():
                scan.sort()
                # first reform time where D_tail < 4.25, and where N_alive == 1
                half = next((tr for tr, D, na in scan if D < 4.25), None)
                one = next((tr for tr, D, na in scan if na == 1), None)
                # last reform time that still recovers at least half modular diversity
                ok = [tr for tr, D, na in scan if D >= 4.25]
                fine[label][gam][dk] = dict(
                    first_T_reform_D_below_4_25=half,
                    last_T_reform_D_at_least_4_25=(max(ok) if ok else None),
                    first_T_reform_N_alive_1=one,
                    scan=[dict(T_reform=tr, D_tail=D, N_alive=na) for tr, D, na in scan])
    res["point_of_no_return_scan"] = fine

    make_figure(res)
    res["runtime_seconds"] = time.time() - t0
    with open(os.path.join(HERE, "results", "v3_extinction_test.json"), "w") as fh:
        json.dump(res, fh, indent=2)
    print("runtime %.1fs" % res["runtime_seconds"])
    print(json.dumps(ver))


def make_figure(res):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "legend.fontsize": 7.5})
    fig, (axA, axB) = plt.subplots(1, 2, figsize=(13.5, 5.4))
    gam = "0.0"
    label = "g0_throughout"
    show_deltas = [0.0, 1e-3, 5e-3, 1e-2, 2e-2]
    colors = plt.cm.plasma(np.linspace(0.0, 0.85, len(show_deltas)))
    for col, delta in zip(colors, show_deltas):
        scan = res["point_of_no_return_scan"][label][gam][f"{delta:g}"]["scan"]
        tr = [s["T_reform"] for s in scan]
        D = [s["D_tail"] for s in scan]
        ls = "-" if delta == 0.0 else "-"
        lw = 2.4 if delta == 0.0 else 1.6
        axA.plot(tr, D, color=col, lw=lw, ls=ls, label=f"δ_ext = {delta:g}" + (" (reversible)" if delta == 0 else ""))
    axA.axhline(4.25, color="grey", ls=":", lw=1)
    axA.text(5, 4.35, "half modular diversity (D = 4.25)", color="grey", fontsize=7.5)
    axA.axhline(8.5117, color="#1b6ca8", ls="--", lw=0.8)
    axA.set_xlabel("reform time T_reform  (k: 1 → 8)")
    axA.set_ylabel("recovered D_tail (last 100 of 900 steps)")
    axA.set_title("A  Reform k: 1 → 8, γ = 0, g = 0\nrecovered diversity vs reform delay")
    axA.legend(frameon=False, loc="center right")
    axA.set_ylim(0, 10)

    # Panel B: vs delta, reform at T=300 and always modular
    xs = np.arange(len(DELTAS))
    for gam, style in [("0.0", "-"), ("2.0", "--")]:
        Dr = [res["reform_k1_to_k8"]["g0_throughout"][gam][f"{d:g}"][-1]["D_tail"] for d in DELTAS]
        Nr = [res["reform_k1_to_k8"]["g0_throughout"][gam][f"{d:g}"][-1]["N_alive"] for d in DELTAS]
        Dc = [res["always_modular_k8"][gam][f"{d:g}"]["D_tail"] for d in DELTAS]
        Nc = [res["always_modular_k8"][gam][f"{d:g}"]["N_alive"] for d in DELTAS]
        axB.plot(xs, Dr, style, marker="o", color="#b23a48", label=f"k: 1 → 8 at T=300, D_tail, γ={gam}")
        axB.plot(xs, Dc, style, marker="s", color="#1b6ca8", label=f"always k=8, D_tail, γ={gam}")
    axB.set_xticks(xs)
    axB.set_xticklabels([f"{d:g}" for d in DELTAS])
    axB.set_xlabel("extinction threshold δ_ext")
    axB.set_ylabel("D_tail")
    axB.set_ylim(0, 36)
    axN = axB.twinx()
    for gam, style in [("0.0", "-"), ("2.0", "--")]:
        Nr = [res["reform_k1_to_k8"]["g0_throughout"][gam][f"{d:g}"][-1]["N_alive"] for d in DELTAS]
        Nc = [res["always_modular_k8"][gam][f"{d:g}"]["N_alive"] for d in DELTAS]
        axN.plot(xs, Nr, style, marker="o", ms=3, color="#b23a48", alpha=0.45, lw=1, label=f"k: 1 → 8, N_alive, γ={gam}")
        axN.plot(xs, Nc, style, marker="s", ms=3, color="#1b6ca8", alpha=0.45, lw=1, label=f"always k=8, N_alive, γ={gam}")
    axN.set_ylabel("surviving niches N_alive (faint lines)")
    axN.set_ylim(0, 38)
    # safe modular window: deltas where always-k8 keeps all 32 and reformed k1 loses some
    safe = [i for i, d in enumerate(DELTAS)
            if res["always_modular_k8"]["0.0"][f"{d:g}"]["N_alive"] == N
            and res["reform_k1_to_k8"]["g0_throughout"]["0.0"][f"{d:g}"][-1]["N_alive"] < N]
    if safe:
        axB.axvspan(min(safe) - 0.4, max(safe) + 0.4, color="#4c9f70", alpha=0.15)
        axB.text((min(safe) + max(safe)) / 2, 35.2, "safe modular window\n(k=8 keeps all 32, k=1 loses niches)",
                 ha="center", va="top", fontsize=7.5, color="#2d6a4f")
    h1, l1 = axB.get_legend_handles_labels()
    h2, l2 = axN.get_legend_handles_labels()
    axB.legend(h1 + h2, l1 + l2, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2, fontsize=7)
    axB.set_title("B  Reform at T=300 vs always-modular k=8\nacross extinction thresholds")
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "v3_extinction.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
