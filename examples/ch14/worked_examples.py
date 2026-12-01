"""Chapter 14 worked examples: reproduces every number printed in Examples 14.1 to 14.6
and in the case study of Section 14.7.

Run:  python3 worked_examples.py
Requires numpy and scipy, and ctm.py in the same folder. Writes CSV data for the data
figures of Chapter 14. All parameters are ILLUSTRATIVE and stated; no field data are used.
"""
import csv
import math

import numpy as np
from numpy import trapezoid as trapz
from scipy.signal import lfilter
from scipy.stats import norm, t as t_dist, truncnorm

import ctm


def write_csv(name, header, rows):
    with open(name, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def demand_noise(R, seed, sd5=0.06, sd_day=0.0, seg=30):
    """Multiplicative demand noise: independent 5 minute fluctuations (seg steps of 10 s)
    on mainline and ramp, times an optional day factor. Returns (mult_m, mult_r, day)."""
    rng = np.random.default_rng(seed)
    n = ctm.STEPS // seg
    day = np.exp(rng.normal(0.0, sd_day, R)) if sd_day > 0 else np.ones(R)
    fm = np.repeat(1 + rng.normal(0, sd5, (R, n)), seg, 1) * day[:, None]
    fr = np.repeat(1 + rng.normal(0, sd5, (R, n)), seg, 1) * day[:, None]
    return fm, fr, day


# Shared corridor (Chapter 9 conventions): merge capacity 6,000 veh/h, drop 10%,
# ramp storage 450 veh, ALINEA gain 70 (veh/h per veh/km), target 0.97 of critical density.
BASE_DM, BASE_DR = 4850.0, 750.0        # base year peak demand (veh/h)
DES_DM, DES_DR = 5250.0, 850.0          # design year peak demand (veh/h)
CAP_TRUE, CAP_B = 6000.0, 6600.0        # true merge capacity; simulator B default
TGT = lambda cap: 0.97 * cap / ctm.VF   # ALINEA target from a simulator's capacity


# ===========================================================================
# Example 14.1  Calibration on volumes does not identify capacity
# ===========================================================================
def example_14_1():
    print("=" * 72)
    print("Example 14.1  Two simulators pass a volume calibration test")
    rng = np.random.default_rng(141)
    n_days = 5
    day = rng.normal(1.0, 0.02, n_days)
    obs = ctm.simulate(BASE_DM * day, BASE_DR * day, cap_b=CAP_TRUE, record=True)
    dets = ("up", "ramp", "down")
    # observed 15 minute counts with Poisson counting noise, as hourly flows
    obs_q = {d: rng.poisson(ctm.interval_flows(obs[d]) / 4.0) * 4.0 for d in dets}
    print("  day factors:", np.round(day, 3), "| peak merge demand on busiest day",
          round((BASE_DM + BASE_DR) * day.max()))
    out = {}
    for name, cap in (("A", CAP_TRUE), ("B", CAP_B)):
        sim = ctm.simulate(BASE_DM, BASE_DR, cap_b=cap, record=True)
        sq = {d: ctm.interval_flows(sim[d])[0] for d in dets}
        g = np.concatenate([ctm.geh(sq[d][None, :], obs_q[d]).ravel() for d in dets])
        mean = np.concatenate([obs_q[d].mean(0) for d in dets])
        sd = np.concatenate([obs_q[d].std(0, ddof=1) for d in dets])
        simv = np.concatenate([sq[d] for d in dets])
        in2 = np.mean(np.abs(simv - mean) <= 2 * sd)
        in1 = np.mean(np.abs(simv - mean) <= sd)
        out[name] = sim
        print(f"  simulator {name} (merge capacity {cap:.0f}): GEH<5 in {100*np.mean(g<5):.1f}% of "
              f"{g.size} comparisons, max GEH {g.max():.2f}; within 2 sigma band {100*in2:.0f}%, "
              f"within 1 sigma {100*in1:.0f}%")
    # design year
    print("  Design year (peak mainline 5,250 and ramp 850 veh/h):")
    rows = []
    res = {}
    for sim_name, cap_sim in (("A", CAP_TRUE), ("B", CAP_B)):
        tg = TGT(cap_sim)
        pred_none = ctm.simulate(DES_DM, DES_DR, cap_b=cap_sim)["tts"][0]
        pred_al = ctm.simulate(DES_DM, DES_DR, cap_b=cap_sim, policy="alinea", target=tg)["tts"][0]
        true_al = ctm.simulate(DES_DM, DES_DR, cap_b=CAP_TRUE, policy="alinea", target=tg, record=True)
        res[sim_name] = (pred_none, pred_al, true_al["tts"][0], true_al["queue"].max(), true_al["speed_up"].min())
        print(f"    simulator {sim_name}: target {tg:.1f} veh/km; predicted TTS no control {pred_none:.0f}, "
              f"ALINEA {pred_al:.0f} veh h; ALINEA tuned on {sim_name} in true system {true_al['tts'][0]:.0f} "
              f"veh h (max ramp queue {true_al['queue'].max():.0f}, min speed {true_al['speed_up'].min():.0f} km/h)")
    true_none = ctm.simulate(DES_DM, DES_DR, cap_b=CAP_TRUE, record=True)
    print(f"    true system, no control: {true_none['tts'][0]:.0f} veh h, min speed "
          f"{true_none['speed_up'].min():.0f} km/h")
    pa, pb = res["A"], res["B"]
    print(f"    B predicts saving of plan B vs none: {100*(1-pb[1]/pb[0]):.1f}%; B underpredicts true TTS of its "
          f"plan by {100*(1-pb[1]/pb[2]):.1f}%; plan A saves {100*(1-pa[2]/true_none['tts'][0]):.1f}% in truth; "
          f"plan B saves {100*(1-pb[2]/true_none['tts'][0]):.1f}%")
    # one congested calibration day
    f_c = 1.09
    cong = ctm.simulate(BASE_DM * f_c, BASE_DR * f_c, cap_b=CAP_TRUE, record=True)
    for name, cap in (("A", CAP_TRUE), ("B", CAP_B)):
        s = ctm.simulate(BASE_DM * f_c, BASE_DR * f_c, cap_b=cap, record=True)
        g = ctm.geh(ctm.interval_flows(s["down"]), ctm.interval_flows(cong["down"])).ravel()
        sp = np.abs(ctm.interval_flows(s["speed_up"], 5) - ctm.interval_flows(cong["speed_up"], 5)).ravel()
        print(f"  congested day (+9%), simulator {name}: downstream GEH<5 in {100*np.mean(g<5):.0f}% of intervals, "
              f"max GEH {g.max():.1f}; min speed upstream {s['speed_up'].min():.0f} vs observed "
              f"{cong['speed_up'].min():.0f} km/h; 5 min speeds within 10 km/h: {100*np.mean(sp<=10):.0f}%")
    # figure data: downstream flows (observed band, A, B) and design year bars
    t15 = np.arange(len(obs_q["down"][0])) * 15 + 7.5
    m, s = obs_q["down"].mean(0), obs_q["down"].std(0, ddof=1)
    a15 = ctm.interval_flows(out["A"]["down"])[0]; b15 = ctm.interval_flows(out["B"]["down"])[0]
    write_csv("fig14_02_data.csv", ["panel", "x", "obs_mean", "obs_lo2", "obs_hi2", "sim_A", "sim_B",
                                    "true", "pred_A", "pred_B"],
              [["a", t15[i], m[i], m[i] - 2 * s[i], m[i] + 2 * s[i], a15[i], b15[i], "", "", ""]
               for i in range(len(t15))] +
              [["b", "no control", "", "", "", "", "", true_none["tts"][0], pa[0], pb[0]],
               ["b", "ALINEA tuned on simulator", "", "", "", "", "", "", pa[2], pb[2]],
               ["b", "simulator prediction of its plan", "", "", "", "", "", "", pa[1], pb[1]]])
    return res, true_none["tts"][0]


# ===========================================================================
# Example 14.2  Seeds, common random numbers and the number of runs
# ===========================================================================
POLICIES = {"baseline": (58.2, 70.0), "P1": (57.0, 70.0), "P2": (59.0, 70.0),
            "P3": (58.2, 110.0), "P4": (57.5, 90.0)}


def run_pool(n_seed=1000, seed=142):
    fm, fr, _ = demand_noise(n_seed, seed)
    return {k: ctm.simulate(DES_DM, DES_DR, policy="alinea", target=v[0], gain=v[1],
                            noise=(fm, fr))["tts"] for k, v in POLICIES.items()}


def example_14_2(pool=None, write=True):
    print("=" * 72)
    print("Example 14.2  A learned policy evaluated on 5 seeds and on 50 common seeds")
    pool = run_pool() if pool is None else pool
    base = pool["baseline"]
    names = ["P1", "P2", "P3", "P4"]
    true_imp = {k: 100 * (1 - pool[k].mean() / base.mean()) for k in names}
    print("  pool of 1,000 seeds: baseline mean TTS %.0f, sd %.0f (CV %.1f%%)" %
          (base.mean(), base.std(ddof=1), 100 * base.std(ddof=1) / base.mean()))
    for k in names:
        d = base - pool[k]
        print(f"    {k} {POLICIES[k]}: true improvement {true_imp[k]:+.2f}% "
              f"(sd of paired difference {d.std(ddof=1):.0f}, correlation {np.corrcoef(base, pool[k])[0,1]:.2f})")
    rng = np.random.default_rng(2142)
    # (b) repeated 5 seed studies
    reps, wins, rep_win, true_win = 4000, [], [], []
    for _ in range(reps):
        idx = rng.permutation(1000)
        b5 = base[idx[:5]].mean()
        r = {k: 100 * (1 - pool[k][idx[5 * (j + 1):5 * (j + 2)]].mean() / b5) for j, k in enumerate(names)}
        w = max(r, key=r.get)
        wins.append(w); rep_win.append(r[w]); true_win.append(true_imp[w])
    rep_win = np.array(rep_win); true_win = np.array(true_win)
    print(f"  over {reps} repeated 5 seed studies: mean reported improvement of the winner "
          f"{rep_win.mean():.1f}%, its true improvement {true_win.mean():.1f}%; "
          f"P(reported >= 5%) {np.mean(rep_win>=5):.2f}; P(winner is P2, a worse policy) "
          f"{np.mean(np.array(wins)=='P2'):.2f}; sd of reported winner {rep_win.std():.1f}")
    # (c) 50 common seeds, paired t intervals, Bonferroni for 4 comparisons
    sel = rng.choice(1000, 50, replace=False)
    tq = t_dist.ppf(0.975, 49); tqb = t_dist.ppf(1 - 0.025 / 4, 49)
    rows_c = []
    for k in names:
        d = 100 * (base[sel] - pool[k][sel]) / base[sel].mean()
        se = d.std(ddof=1) / math.sqrt(50)
        rows_c.append([k, d.mean(), d.mean() - tq * se, d.mean() + tq * se,
                       d.mean() - tqb * se, d.mean() + tqb * se, true_imp[k]])
        print(f"    50 common seeds {k}: {d.mean():+.2f}% (95% CI {d.mean()-tq*se:+.2f} to {d.mean()+tq*se:+.2f}; "
              f"Bonferroni {d.mean()-tqb*se:+.2f} to {d.mean()+tqb*se:+.2f})")
    # (d) runs needed to detect 3% with power 0.8 at alpha 0.05 (two sided)
    zz = (norm.ppf(0.975) + norm.ppf(0.8)) ** 2
    cv = base.std(ddof=1) / base.mean()
    n_ind = 2 * zz * cv ** 2 / 0.03 ** 2
    dP3 = (base - pool["P3"]) / base.mean()
    n_crn = zz * dP3.std(ddof=1) ** 2 / 0.03 ** 2
    print(f"  runs to detect 3%: independent streams {math.ceil(n_ind)} per policy "
          f"({2*math.ceil(n_ind)} runs); common seeds {math.ceil(n_crn)} pairs ({2*math.ceil(n_crn)} runs), "
          f"using CV {100*cv:.1f}% and paired sd {100*dP3.std(ddof=1):.1f}%")
    print(f"  familywise error with 4 tests at 5%: {100*(1-0.95**4):.1f}%")
    if write:
        hist, edges = np.histogram(rep_win, bins=np.arange(-10, 26, 1.0))
        write_csv("fig14_03_data.csv", ["panel", "x", "value", "lo", "hi", "lo_bonf", "hi_bonf", "true"],
                  [["a", (edges[i] + edges[i + 1]) / 2, hist[i] / reps, "", "", "", "", ""] for i in range(len(hist))] +
                  [["b"] + r for r in rows_c])
    return pool


# ===========================================================================
# Example 14.3  Rare events: naive Monte Carlo against importance sampling
# ===========================================================================
TAU, BMAX = 0.6, 6.0                       # AV reaction time (s), braking (m/s2)
P_CUTIN = 0.5                              # share of encounters that are cut ins
CUT = dict(g0=25.0, sg=0.30, mdv=1.0)      # gap median (m), log sd; mean closing speed (m/s)
BRK = dict(h0=1.8, sh=0.30, ma=3.0, sa=1.0, v0=25.0, sv=3.0)   # headway (s), lead decel (m/s2), speed (m/s)
Q_GOOD = dict(pc=0.5, g0=12.0, sg=0.40, mdv=5.0, h0=0.9, sh=0.35, ma=6.5, sa=1.5)
Q_BAD = dict(pc=1.0, g0=12.0, sg=0.40, mdv=5.0, h0=0.9, sh=0.35, ma=6.5, sa=1.5)


def crash_cut(g, dv):
    return g < dv * TAU + dv ** 2 / (2 * BMAX)


def crash_brake(v, h, a):
    g = v * h
    fin = g + v ** 2 / (2 * a) - (v * TAU + v ** 2 / (2 * BMAX))
    ts = BMAX * TAU / np.maximum(BMAX - a, 1e-9)
    rel = a * ts ** 2 / 2 - BMAX * (ts - TAU) ** 2 / 2
    mid = np.where((a < BMAX) & (ts <= v / a), g - rel, fin)
    return np.where(a >= BMAX, fin, mid) < 0


def tn_pdf(x, m, s):
    return truncnorm.pdf(x, (0.5 - m) / s, (9.8 - m) / s, m, s)


def tn_rvs(m, s, n, rng):
    return truncnorm.rvs((0.5 - m) / s, (9.8 - m) / s, m, s, size=n, random_state=rng)


def lnpdf(x, med, s):
    return norm.pdf((np.log(x) - math.log(med)) / s) / (x * s)


def exact_crash_prob():
    dv = np.linspace(0, 60, 200001)
    F = norm.cdf((np.log(np.maximum(dv * TAU + dv ** 2 / (2 * BMAX), 1e-12)) - math.log(CUT["g0"])) / CUT["sg"])
    F[0] = 0.0
    pc = trapz(F * np.exp(-dv / CUT["mdv"]) / CUT["mdv"], dv)
    v = np.linspace(10, 40, 301); a = np.linspace(0.5, 9.8, 931)
    V, A = np.meshgrid(v, a, indexing="ij")
    lo, hi = np.zeros_like(V), np.full_like(V, 5.0)
    for _ in range(60):
        mid = (lo + hi) / 2; c = crash_brake(V, mid, A)
        lo, hi = np.where(c, mid, lo), np.where(c, hi, mid)
    Fh = norm.cdf((np.log(np.maximum(lo, 1e-12)) - math.log(BRK["h0"])) / BRK["sh"]) * (lo > 0)
    pb = trapz(trapz(Fh * tn_pdf(a, BRK["ma"], BRK["sa"])[None, :], a, axis=1) * norm.pdf(v, BRK["v0"], BRK["sv"]), v)
    return pc, pb


def sample_events(n, rng, q=None):
    """Draw n encounters from the naturalistic law (q None) or a proposal q; return crash
    indicator and likelihood ratio p/q."""
    pc = P_CUTIN if q is None else q["pc"]
    cut = rng.random(n) < pc
    nc, nb = cut.sum(), (~cut).sum()
    src = CUT if q is None else q
    g = np.exp(math.log(src["g0"]) + src["sg"] * rng.normal(size=nc))
    dv = rng.exponential(src["mdv"], nc)
    v = rng.normal(BRK["v0"], BRK["sv"], nb)
    srcb = BRK if q is None else q
    h = np.exp(math.log(srcb["h0"]) + srcb["sh"] * rng.normal(size=nb))
    a = tn_rvs(srcb["ma"], srcb["sa"], nb, rng)
    y = np.zeros(n); w = np.ones(n)
    y[cut] = crash_cut(g, dv); y[~cut] = crash_brake(v, h, a)
    if q is not None:
        wc = (P_CUTIN / q["pc"]) * (lnpdf(g, CUT["g0"], CUT["sg"]) * np.exp(-dv / CUT["mdv"]) / CUT["mdv"]) / \
             (lnpdf(g, q["g0"], q["sg"]) * np.exp(-dv / q["mdv"]) / q["mdv"])
        w[cut] = wc
        if nb:
            wb = ((1 - P_CUTIN) / (1 - q["pc"])) * (lnpdf(h, BRK["h0"], BRK["sh"]) * tn_pdf(a, BRK["ma"], BRK["sa"])) / \
                 (lnpdf(h, q["h0"], q["sh"]) * tn_pdf(a, q["ma"], q["sa"]))
            w[~cut] = wb
    return y, w


def example_14_3(write=True):
    print("=" * 72)
    print("Example 14.3  Estimating a rare crash probability")
    pc, pb = exact_crash_prob()
    P = P_CUTIN * pc + (1 - P_CUTIN) * pb
    print(f"  exact: cut in {pc:.3e}, lead braking {pb:.3e}; per encounter P = {P:.3e} "
          f"(braking share {100*(1-P_CUTIN)*pb/P:.0f}%); 1 crash per {1/P:,.0f} encounters")
    rng = np.random.default_rng(143)
    # naive Monte Carlo, 10^6 encounters, repeated 200 times (binomial is exact for a sum of indicators)
    nN = 10 ** 6
    k = rng.binomial(nN, P, 200)
    print(f"  naive MC with 1e6 encounters: mean crashes {k.mean():.2f}; P(no crash seen) {np.mean(k==0):.3f}; "
          f"relative sd of estimate {k.std()/k.mean():.2f}; 90% range {np.percentile(k/nN,5):.2e} to "
          f"{np.percentile(k/nN,95):.2e}")
    nI = 10 ** 4
    est = {}
    for name, q in (("good", Q_GOOD), ("bad", Q_BAD)):
        e, rse = [], []
        for _ in range(200):
            y, w = sample_events(nI, rng, q)
            z = y * w
            e.append(z.mean()); rse.append(z.std(ddof=1) / math.sqrt(nI) / max(z.mean(), 1e-300))
        e = np.array(e); est[name] = e
        print(f"  IS ({name} proposal) with 1e4 tests: mean estimate {e.mean():.3e} ({100*(e.mean()/P-1):+.1f}% vs exact); "
              f"relative sd across repeats {e.std()/e.mean():.3f}; mean reported relative SE {np.mean(rse):.3f}")
    y, w = sample_events(200000, rng, Q_GOOD)
    z = y * w
    var1 = z.var(ddof=1)
    n_is = var1 / (0.1 * P) ** 2
    n_mc = (1 - P) / (P * 0.01)
    ess = z.sum() ** 2 / (z ** 2).sum()
    print(f"  tests for 10% relative error: naive {n_mc:,.0f}; IS {n_is:,.0f}; acceleration factor {n_mc/n_is:,.0f}")
    print(f"  crashes among 2e5 IS tests: {int(y.sum())}; share of crash weight from largest weight "
          f"{(z.max()/z.sum()):.3f}; effective sample size of crash weights {ess:.0f}")
    if write:
        # running estimates for one stream of each method
        rows = []
        r2 = np.random.default_rng(1430)
        yN = r2.random(10 ** 7) < P
        cumN = np.cumsum(yN) / np.arange(1, 10 ** 7 + 1)
        yg, wg = sample_events(10 ** 5, r2, Q_GOOD); cg = np.cumsum(yg * wg) / np.arange(1, 10 ** 5 + 1)
        yb, wb = sample_events(10 ** 5, r2, Q_BAD); cb = np.cumsum(yb * wb) / np.arange(1, 10 ** 5 + 1)
        for n in np.unique(np.round(np.logspace(2, 7, 51)).astype(int)):
            rows.append([n, cumN[n - 1], cg[n - 1] if n <= 10 ** 5 else "", cb[n - 1] if n <= 10 ** 5 else "", P])
        write_csv("fig14_04_data.csv", ["n_tests", "naive", "is_good", "is_bad", "exact"], rows)
    return P, pc, pb


# ===========================================================================
# Example 14.4  Training on one simulator against a randomized family
# ===========================================================================
THETAS = np.round(np.arange(50.0, 62.01, 0.5), 1)


def example_14_4(write=True):
    print("=" * 72)
    print("Example 14.4  Domain randomization of the merge capacity")
    n = 60
    fm, fr, _ = demand_noise(n, 144)
    rng = np.random.default_rng(1441)
    fam_cap = rng.uniform(5400, 6600, n); fam_drop = rng.uniform(0.05, 0.15, n)
    narrow_cap = rng.uniform(5900, 6600, n)
    tts = lambda cap, drop: np.array([ctm.simulate(DES_DM, DES_DR, cap_b=cap, drop=drop, policy="alinea",
                                                   target=th, noise=(fm, fr))["tts"] for th in THETAS])
    C_fam = tts(fam_cap, fam_drop)                  # (theta, member)
    C_nar = tts(narrow_cap, fam_drop)
    curves = {"nominal": tts(CAP_TRUE, 0.10).mean(1), "family_mean": C_fam.mean(1),
              "family_maxregret": (C_fam - C_fam.min(0)).max(1), "narrow_maxregret": (C_nar - C_nar.min(0)).max(1),
              "true": tts(5800.0, 0.10).mean(1)}
    pick = {k: THETAS[np.argmin(v)] for k, v in curves.items()}
    labels = {"nominal": "nominal simulator", "family_mean": "family, mean TTS",
              "family_maxregret": "family, maximum regret", "narrow_maxregret": "narrow family (5,900 to 6,600), maximum regret"}
    ix = lambda th: list(THETAS).index(th)
    for k, lab in labels.items():
        i = ix(pick[k])
        print(f"  trained on {lab}: target {pick[k]} veh/km; TTS nominal {curves['nominal'][i]:.0f}, "
              f"true (5,800) {curves['true'][i]:.0f} ({100*(curves['true'][i]/curves['true'].min()-1):.1f}% above best), "
              f"cost on nominal {100*(curves['nominal'][i]/curves['nominal'].min()-1):.1f}%")
    print(f"  best possible on true: target {pick['true']} TTS {curves['true'].min():.0f}; best on nominal "
          f"{pick['nominal']} TTS {curves['nominal'].min():.0f}")
    if write:
        write_csv("fig14_05_data.csv", ["target", "nominal", "family_mean", "family_maxregret",
                                        "narrow_maxregret", "true_5800"],
                  [[THETAS[i]] + [curves[k][i] for k in ("nominal", "family_mean", "family_maxregret",
                                                         "narrow_maxregret", "true")] for i in range(len(THETAS))])
    return curves, pick


# ===========================================================================
# Example 14.5  Switchback experiment with carryover
# ===========================================================================
SW_DAYS, SW_STEP = 14, 10                  # days; minutes per step
SW_TC = 30.0                               # carryover time constant (min)
SW_TAU = -0.30                             # true effect on mean pickup wait (min)
SW_PERIODS = [10, 20, 30, 60, 120, 240, 480]
SW_BURN = 60                               # minutes discarded after each switch


def switchback_bias_factor(L, m, a):
    """Proposition 14.4: expected estimate equals tau * (1 - c)."""
    return a ** (m + 1) * (1 - a ** (L - m)) / ((L - m) * (1 - a))


def example_14_5(write=True, reps=6000):
    print("=" * 72)
    print("Example 14.5  Switchback test of a dispatch policy")
    T = SW_DAYS * 24 * 60 // SW_STEP
    a = math.exp(-SW_STEP / SW_TC)
    tt = np.arange(T) * SW_STEP / 60.0
    mu0 = 5.0 + 1.2 * np.sin(2 * np.pi * (tt - 8) / 24) + 0.6 * np.sin(4 * np.pi * (tt - 7) / 24)
    rng = np.random.default_rng(145)
    rows = []
    for Lmin in SW_PERIODS:
        L = Lmin // SW_STEP; m = SW_BURN // SW_STEP
        nper = T // L
        W = np.repeat(rng.random((reps, nper)) < 0.5, L, 1).astype(float)
        s, _ = lfilter([1 - a], [1, -a], W, axis=1, zi=np.full((reps, 1), 0.5 * a))
        ar = lfilter([1.0], [1, -0.9], rng.normal(0, 0.4 * math.sqrt(1 - 0.9 ** 2), (reps, T)), axis=1)
        Y = mu0[None, :] + ar + SW_TAU * s + rng.normal(0, 0.3, (reps, T))
        Wb = W.astype(bool)

        def diff(mask_t, mask_c):
            nt, nc = mask_t.sum(1), mask_c.sum(1)
            ok = (nt > 0) & (nc > 0)
            e = (Y * mask_t).sum(1) / np.maximum(nt, 1) - (Y * mask_c).sum(1) / np.maximum(nc, 1)
            return e[ok]

        e_all = diff(Wb, ~Wb)
        c0 = switchback_bias_factor(L, 0, a)
        r = [Lmin, e_all.mean(), SW_TAU * (1 - c0), e_all.std(), math.sqrt(np.mean((e_all - SW_TAU) ** 2))]
        if L > m:
            keep = np.tile(np.arange(L) >= m, nper)[None, :]
            e_b = diff(Wb & keep, ~Wb & keep)
            cb = switchback_bias_factor(L, m, a)
            r += [e_b.mean(), SW_TAU * (1 - cb), e_b.std(), math.sqrt(np.mean((e_b - SW_TAU) ** 2))]
        else:
            r += ["", "", "", ""]
        rows.append(r)
        burn_txt = (f" | burn in: mean {r[5]:.3f} (theory {r[6]:.3f}), sd {r[7]:.3f}, RMSE {r[8]:.3f}"
                    if r[5] != "" else "")
        print(f"  period {Lmin:3d} min: mean {r[1]:.3f} (theory {r[2]:.3f}), sd {r[3]:.3f}, RMSE {r[4]:.3f}{burn_txt}")
    print(f"  true effect {SW_TAU} min; carryover factor a = {a:.4f} per {SW_STEP} min step; "
          f"relative bias at 10 min {100*switchback_bias_factor(1,0,a):.1f}%, at 60 min {100*switchback_bias_factor(6,0,a):.1f}%")
    if write:
        write_csv("fig14_06_data.csv", ["period_min", "mean_all", "theory_all", "sd_all", "rmse_all",
                                        "mean_burn", "theory_burn", "sd_burn", "rmse_burn"], rows)
    return rows


# ===========================================================================
# Example 14.6  A biased model judge corrected by a human calibration sample
# ===========================================================================
JUDGE = {"A": dict(p=0.78, sens=0.95, spec=0.70), "B": dict(p=0.80, sens=0.92, spec=0.88)}
N_Q, N_POS, N_NEG = 1000, 100, 50


def judge_once(rng):
    out = {}
    for k, j in JUDGE.items():
        y = rng.random(N_Q) < j["p"]
        jl = np.where(y, rng.random(N_Q) < j["sens"], rng.random(N_Q) > j["spec"])
        q = jl.mean()
        pos, neg = np.flatnonzero(jl), np.flatnonzero(~jl)
        sp = rng.choice(pos, N_POS, replace=False); sn = rng.choice(neg, N_NEG, replace=False)
        ppv = (y[sp].sum() + 0.5) / (N_POS + 1); fo = (y[sn].sum() + 0.5) / (N_NEG + 1)
        est = q * ppv + (1 - q) * fo
        var = q ** 2 * ppv * (1 - ppv) / N_POS + (1 - q) ** 2 * fo * (1 - fo) / N_NEG
        out[k] = dict(true=y.mean(), judge=q, corr=est, se=math.sqrt(var))
    return out


def example_14_6(write=True, reps=4000):
    print("=" * 72)
    print("Example 14.6  Model judge with self preference, corrected by human labels")
    for k, j in JUDGE.items():
        exp_q = j["p"] * j["sens"] + (1 - j["p"]) * (1 - j["spec"])
        print(f"  agent {k}: true pass {j['p']:.2f}; expected judge pass {exp_q:.3f}")
    one = judge_once(np.random.default_rng(150))
    rng = np.random.default_rng(1460)
    dA = one["A"]["corr"] - one["B"]["corr"]
    seD = math.sqrt(one["A"]["se"] ** 2 + one["B"]["se"] ** 2)
    for k in ("A", "B"):
        o = one[k]
        print(f"  one study, agent {k}: sample true {o['true']:.3f}; judge {o['judge']:.3f}; corrected "
              f"{o['corr']:.3f} (95% CI {o['corr']-1.96*o['se']:.3f} to {o['corr']+1.96*o['se']:.3f})")
    print(f"  difference A minus B: judge {one['A']['judge']-one['B']['judge']:+.3f}; corrected {dA:+.3f} "
          f"(95% CI {dA-1.96*seD:+.3f} to {dA+1.96*seD:+.3f})")
    cov, bias_j, bias_c, cov_d, jd, td, cd = [], [], [], [], [], [], []
    for _ in range(reps):
        o = judge_once(rng)
        for k in ("A", "B"):
            cov.append(abs(o[k]["corr"] - o[k]["true"]) <= 1.96 * o[k]["se"])
        d = o["A"]["corr"] - o["B"]["corr"]; s = math.sqrt(o["A"]["se"] ** 2 + o["B"]["se"] ** 2)
        dt = o["A"]["true"] - o["B"]["true"]
        cov_d.append(abs(d - dt) <= 1.96 * s)
        bias_j.append((o["A"]["judge"] - o["B"]["judge"]) - dt); bias_c.append(d - dt)
        jd.append(o["A"]["judge"] > o["B"]["judge"]); td.append(dt < 0); cd.append(d - 1.96 * s > 0)
    print(f"  over {reps} repeats: coverage of 95% CI per agent {np.mean(cov):.3f}, of difference {np.mean(cov_d):.3f}; "
          f"mean error of difference: judge {np.mean(bias_j):+.3f}, corrected {np.mean(bias_c):+.4f}; "
          f"P(judge ranks A above B) {np.mean(jd):.3f}; P(A truly worse on the sample) {np.mean(td):.2f}; "
          f"P(corrected CI says A better) {np.mean(cd):.3f}")
    if write:
        write_csv("fig14_07_data.csv", ["agent", "true", "judge", "corrected", "lo", "hi"],
                  [[k, one[k]["true"], one[k]["judge"], one[k]["corr"], one[k]["corr"] - 1.96 * one[k]["se"],
                    one[k]["corr"] + 1.96 * one[k]["se"]] for k in ("A", "B")])
    return one


# ===========================================================================
# Section 14.7  Case study: the ramp metering agent through the protocol
# ===========================================================================
def case_study(pool):
    print("=" * 72)
    print("Case study  Field test of ALINEA against no control, one treatment per day")
    n = 2000
    fm, fr, day = demand_noise(n, 147, sd_day=0.04)
    none = ctm.simulate(DES_DM, DES_DR, noise=(fm, fr))["tts"]
    al = ctm.simulate(DES_DM, DES_DR, policy="alinea", target=TGT(CAP_TRUE), noise=(fm, fr))["tts"]
    eff = 1 - al.mean() / none.mean()
    zz = (norm.ppf(0.975) + norm.ppf(0.8)) ** 2
    sd_pool = math.sqrt((none.var(ddof=1) + al.var(ddof=1)) / 2)
    n_raw = 2 * zz * sd_pool ** 2 / (none.mean() - al.mean()) ** 2
    X = np.column_stack([np.ones(n), day - 1, (day - 1) ** 2])
    res = []
    for y in (none, al):
        b, *_ = np.linalg.lstsq(X, y, rcond=None); res.append(y - X @ b)
    sd_adj = math.sqrt((res[0].var(ddof=3) + res[1].var(ddof=3)) / 2)
    n_adj = 2 * zz * sd_adj ** 2 / (none.mean() - al.mean()) ** 2
    print(f"  day factor sd 4%: TTS no control {none.mean():.0f} (sd {none.std(ddof=1):.0f}), ALINEA {al.mean():.0f} "
          f"(sd {al.std(ddof=1):.0f}); effect {100*eff:.1f}%")
    print(f"  days per arm to detect the effect (power 0.8): unadjusted {math.ceil(n_raw)}; adjusted for measured "
          f"demand {math.ceil(n_adj)} (residual sd {sd_adj:.0f})")
    n3 = 2 * zz * sd_adj ** 2 / (0.03 * al.mean()) ** 2
    print(f"  days per arm to detect a further 3% gain over ALINEA with adjustment: {math.ceil(n3)}")


if __name__ == "__main__":
    example_14_1()
    pool = example_14_2()
    example_14_3()
    example_14_4()
    example_14_5()
    example_14_6()
    case_study(pool)
