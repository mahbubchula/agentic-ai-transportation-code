"""Chapter 13 worked examples: reproduces every number printed in Examples 13.1 to 13.6.

Run:  python3 worked_examples.py
Requires numpy and scipy. Writes CSV data for the data figures of Chapter 13.
All parameters are ILLUSTRATIVE and stated; no real survey or crash data are used.
"""
import csv
import math

import numpy as np
from scipy.optimize import brentq
from scipy.stats import beta as beta_dist
from scipy.stats import binom


def write_csv(name, header, rows):
    with open(name, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


# ===========================================================================
# Shared travel population for Examples 13.1 and 13.2
# ===========================================================================
N_POP = 10000
FARE = 2.40          # $ per trip, transit
CAR_COST_PER_KM = 0.30
PARK = 4.0           # $ parking in the centre


def make_population(seed=1):
    rng = np.random.default_rng(seed)
    dist = rng.lognormal(math.log(8.0), 0.5, N_POP)                # km
    low_income = rng.random(N_POP) < 0.35
    t_car = 6 + dist / 30 * 60 * rng.uniform(0.9, 1.3, N_POP)       # min
    t_pt = 12 + dist / 18 * 60 * rng.uniform(0.9, 1.3, N_POP)
    t_act = dist / 12 * 60                                          # cycling
    c_car = CAR_COST_PER_KM * dist + PARK
    return dict(dist=dist, low=low_income, t=np.stack([t_car, t_pt, t_act], 1),
                c=np.stack([c_car, np.full(N_POP, FARE), np.zeros(N_POP)], 1))


def mnl_probs(pop, asc, b_time, b_cost, fare=FARE):
    c = pop["c"].copy()
    c[:, 1] = fare
    bc = b_cost if np.ndim(b_cost) == 0 else b_cost[:, None]
    V = np.asarray(asc)[None, :] + b_time * pop["t"] + bc * c
    V -= V.max(1, keepdims=True)
    e = np.exp(V)
    return e / e.sum(1, keepdims=True)


def calibrate_asc(pop, target, b_time, b_cost, iters=200):
    """Iterative share matching: ASC_j += ln(target_j / predicted_j), car ASC fixed at 0."""
    asc = np.zeros(3)
    for _ in range(iters):
        s = mnl_probs(pop, asc, b_time, b_cost).mean(0)
        asc += np.log(np.asarray(target) / s)
        asc -= asc[0]
    return asc


# ===========================================================================
# Example 13.1  A scenario agent and parameter uncertainty
# ===========================================================================
EST = dict(b_time=-0.050, b_cost=-0.30, asc_pt=-0.40, asc_act=-1.10)   # estimated model (ILLUSTRATIVE)
SE = dict(b_time=0.006, b_cost=0.045, asc_pt=0.12, asc_act=0.15)      # standard errors
CORR_TC = 0.3                                                          # correlation of b_time and b_cost


def example_13_1(draws=2000, seed=2):
    print("=" * 72)
    print("Example 13.1  Fare cut scenario with parameter uncertainty")
    pop = make_population()
    asc = np.array([0.0, EST["asc_pt"], EST["asc_act"]])
    base = mnl_probs(pop, asc, EST["b_time"], EST["b_cost"]).mean(0)
    cut = mnl_probs(pop, asc, EST["b_time"], EST["b_cost"], fare=FARE * 0.75).mean(0)
    pt_change = (cut[1] / base[1] - 1)
    print(f"  base shares car {base[0]:.3f}, transit {base[1]:.3f}, active {base[2]:.3f}")
    print(f"  25% fare cut ({FARE:.2f} to {FARE*0.75:.2f}): transit share {cut[1]:.3f}, change {pt_change:+.1%} "
          f"(arc elasticity {pt_change/(1 + pt_change/2)/(-0.25/0.875):.2f})")
    rng = np.random.default_rng(seed)
    cov = np.diag([SE["b_time"] ** 2, SE["b_cost"] ** 2, SE["asc_pt"] ** 2, SE["asc_act"] ** 2])
    cov[0, 1] = cov[1, 0] = CORR_TC * SE["b_time"] * SE["b_cost"]
    mean = np.array([EST["b_time"], EST["b_cost"], EST["asc_pt"], EST["asc_act"]])
    th = rng.multivariate_normal(mean, cov, draws)
    sub = pop.copy()
    idx = rng.choice(N_POP, 2000, replace=False)
    sub = {k: (v[idx] if isinstance(v, np.ndarray) else v) for k, v in pop.items()}
    changes = []
    for bt, bc, ap, aa in th:
        a = np.array([0.0, ap, aa])
        b0 = mnl_probs(sub, a, bt, bc).mean(0)[1]
        b1 = mnl_probs(sub, a, bt, bc, fare=FARE * 0.75).mean(0)[1]
        changes.append(b1 / b0 - 1)
    changes = np.array(changes)
    lo, hi = np.percentile(changes, [2.5, 97.5])
    print(f"  parametric bootstrap ({draws} draws): change in transit share {np.median(changes):+.1%}, "
          f"95% interval {lo:+.1%} to {hi:+.1%}")
    daily_pt = 120000
    print(f"  on {daily_pt:,} daily transit trips: point {daily_pt*pt_change:,.0f} extra trips, "
          f"interval {daily_pt*lo:,.0f} to {daily_pt*hi:,.0f}")
    write_csv("fig13_02_data.csv", ["draw", "transit_change"], [[i, round(float(x), 5)] for i, x in enumerate(changes)])
    return pop


# ===========================================================================
# Example 13.2  Synthetic travellers: base year fit is not a policy test
# ===========================================================================
TRUE_BC = {"low": -0.55, "high": -0.20}     # cost sensitivity by income group (ILLUSTRATIVE truth)
SYN_BC = -0.15                               # synthetic travellers: one, weaker sensitivity
B_TIME = -0.05


def example_13_2(pop):
    print("=" * 72)
    print("Example 13.2  Synthetic travellers calibrated to base year shares")
    bc_true = np.where(pop["low"], TRUE_BC["low"], TRUE_BC["high"])
    asc_true = np.array([0.0, -0.40, -1.10])
    base_true = mnl_probs(pop, asc_true, B_TIME, bc_true).mean(0)
    asc_syn = calibrate_asc(pop, base_true, B_TIME, SYN_BC)
    base_syn = mnl_probs(pop, asc_syn, B_TIME, SYN_BC).mean(0)
    print("  base shares   truth: " + ", ".join(f"{x:.3f}" for x in base_true) +
          " | synthetic after calibration: " + ", ".join(f"{x:.3f}" for x in base_syn))
    print(f"  calibrated synthetic constants: transit {asc_syn[1]:.2f}, active {asc_syn[2]:.2f}")
    rows = []
    for f in np.round(np.arange(0.0, 4.81, 0.2), 2):
        t = mnl_probs(pop, asc_true, B_TIME, bc_true, fare=f)
        s = mnl_probs(pop, asc_syn, B_TIME, SYN_BC, fare=f)
        rows.append([f, round(t[:, 1].mean(), 4), round(s[:, 1].mean(), 4),
                     round(t[pop["low"], 1].mean(), 4), round(s[pop["low"], 1].mean(), 4),
                     round(t[~pop["low"], 1].mean(), 4), round(s[~pop["low"], 1].mean(), 4)])
    write_csv("fig13_03_data.csv", ["fare", "truth", "synthetic", "truth_low", "synthetic_low", "truth_high",
                                    "synthetic_high"], rows)
    for label, f in (("25% cut", FARE * 0.75), ("free fares", 0.0), ("50% rise", FARE * 1.5)):
        t0, t1 = base_true[1], mnl_probs(pop, asc_true, B_TIME, bc_true, fare=f).mean(0)[1]
        s0, s1 = base_syn[1], mnl_probs(pop, asc_syn, B_TIME, SYN_BC, fare=f).mean(0)[1]
        print(f"  {label:10s}: transit share truth {t0:.3f} -> {t1:.3f} ({t1/t0-1:+.1%}); "
              f"synthetic {s0:.3f} -> {s1:.3f} ({s1/s0-1:+.1%})")
    grp_rows = []
    for gname, mask in (("Low income", pop["low"]), ("Higher income", ~pop["low"])):
        tb = mnl_probs(pop, asc_true, B_TIME, bc_true)[mask, 1].mean()
        sb = mnl_probs(pop, asc_syn, B_TIME, SYN_BC)[mask, 1].mean()
        tc = mnl_probs(pop, asc_true, B_TIME, bc_true, fare=FARE * 0.75)[mask, 1].mean()
        sc = mnl_probs(pop, asc_syn, B_TIME, SYN_BC, fare=FARE * 0.75)[mask, 1].mean()
        grp_rows.append([gname, round(tb, 4), round(sb, 4), round(tc / tb - 1, 4), round(sc / sb - 1, 4)])
        print(f"  {gname:13s}: base transit share truth {tb:.3f}, synthetic {sb:.3f}; "
              f"response to 25% cut truth {tc/tb-1:+.1%}, synthetic {sc/sb-1:+.1%}")
    write_csv("fig13_04_data.csv", ["group", "base_truth", "base_synthetic", "response_truth", "response_synthetic"],
              grp_rows)
    # spread of individual probabilities (compression)
    pt_t = mnl_probs(pop, asc_true, B_TIME, bc_true)[:, 1]
    pt_s = mnl_probs(pop, asc_syn, B_TIME, SYN_BC)[:, 1]
    print(f"  standard deviation of individual transit probabilities: truth {pt_t.std():.3f}, synthetic {pt_s.std():.3f}")


# ===========================================================================
# Examples 13.3 and 13.4  Network screening and before and after evaluation
# ===========================================================================
N_SITES = 600
SPF_A, SPF_B = math.exp(-7.3), 0.75      # crashes per year = exp(a) AADT^b (ILLUSTRATIVE)
K_OD = 0.35                               # overdispersion: Var = mu + k mu^2 per year
YEARS = 3
TOP = 30


def sites(seed=5):
    rng = np.random.default_rng(seed)
    aadt = rng.lognormal(math.log(15000), 0.5, N_SITES)
    m = SPF_A * aadt ** SPF_B                                       # SPF prediction per year
    mu = m * rng.gamma(1 / K_OD, K_OD, N_SITES)                    # true expected crashes per year
    return aadt, m, mu, rng


def eb_estimate(n_obs, m, years, k=K_OD):
    """Empirical Bayes estimate of expected crashes over `years` (Proposition 13.2)."""
    pred = m * years
    w = 1.0 / (1.0 + k * pred)
    return w * pred + (1 - w) * n_obs, w


def example_13_3():
    print("=" * 72)
    print("Example 13.3  Network screening: raw counts against empirical Bayes")
    aadt, m, mu, rng = sites()
    print(f"  {N_SITES} sites; mean SPF prediction {m.mean():.2f} crashes/year; mean true {mu.mean():.2f}; k = {K_OD}")
    true_top = set(np.argsort(-mu)[:TOP])
    reps = 200
    prec = {"Raw count": [], "Empirical Bayes": []}
    nxt = {"Raw count": [], "Empirical Bayes": []}
    before = {"Raw count": [], "Empirical Bayes": []}
    ebsel = {"Raw count": [], "Empirical Bayes": []}
    for _ in range(reps):
        n1 = rng.poisson(mu * YEARS)
        n2 = rng.poisson(mu * YEARS)
        eb, _ = eb_estimate(n1, m, YEARS)
        for label, score in (("Raw count", n1 + 1e-6 * rng.random(N_SITES)), ("Empirical Bayes", eb)):
            sel = np.argsort(-score)[:TOP]
            prec[label].append(len(true_top & set(sel)) / TOP)
            before[label].append(n1[sel].mean())
            nxt[label].append(n2[sel].mean())
            ebsel[label].append(eb[sel].mean())
    for label in prec:
        print(f"  {label:16s}: share of flagged sites truly among the top {TOP}: {np.mean(prec[label]):.1%}; "
              f"flagged sites' crashes {np.mean(before[label]):.1f} in the screening period, "
              f"{np.mean(nxt[label]):.1f} in the next (fall {1-np.mean(nxt[label])/np.mean(before[label]):.0%}); "
              f"EB estimate for them {np.mean(ebsel[label]):.1f}")
    n1 = rng.poisson(mu * YEARS)
    eb, w = eb_estimate(n1, m, YEARS)
    print(f"  weight on the SPF prediction ranges from {w.min():.2f} to {w.max():.2f} (median {np.median(w):.2f})")
    write_csv("fig13_05_data.csv", ["site", "aadt", "observed_3y", "eb_3y", "true_3y", "flag_raw", "flag_eb"],
              [[i, round(aadt[i]), int(n1[i]), round(eb[i], 2), round(mu[i] * YEARS, 2),
                int(i in set(np.argsort(-n1)[:TOP])), int(i in set(np.argsort(-eb)[:TOP]))] for i in range(N_SITES)])


TRUE_CMF = 0.85


def mean_eb_new_networks(reps=2000, seed=11):
    """Mean empirical Bayes estimate when every study draws a new network from the same distributions."""
    rng = np.random.default_rng(seed)
    adj = 1.03 ** SPF_B
    out = []
    for _ in range(reps):
        m = SPF_A * rng.lognormal(math.log(15000), 0.5, N_SITES) ** SPF_B
        mu = m * rng.gamma(1 / K_OD, K_OD, N_SITES)
        n1 = rng.poisson(mu * YEARS)
        sel = np.argsort(-n1)[:TOP]
        after = rng.poisson(mu[sel] * adj * YEARS * TRUE_CMF).sum()
        eb, w = eb_estimate(n1[sel], m[sel], YEARS)
        pi, var = adj * eb.sum(), adj ** 2 * ((1 - w) * eb).sum()
        out.append(after / pi / (1 + var / pi ** 2))
    return np.mean(out)


def example_13_4(reps=500):
    print("=" * 72)
    print("Example 13.4  Evaluating a treatment at sites chosen for their crash record")
    aadt, m, mu, rng = sites()
    growth = 1.03                                                   # AADT growth between periods
    naive, ebest, cover = [], [], []
    for _ in range(reps):
        n1 = rng.poisson(mu * YEARS)
        sel = np.argsort(-n1)[:TOP]                                 # treated: worst by raw counts
        m_after = SPF_A * (aadt * growth) ** SPF_B
        mu_after = mu * (m_after / m)
        n2 = rng.poisson(mu_after[sel] * YEARS * TRUE_CMF)
        B, A = n1[sel].sum(), n2.sum()
        naive.append(A / B)
        eb, w = eb_estimate(n1[sel], m[sel], YEARS)
        pi = (eb * (m_after[sel] / m[sel])).sum()                  # expected after without treatment
        var_pi = ((m_after[sel] / m[sel]) ** 2 * (1 - w) * eb).sum()
        theta = (A / pi) / (1 + var_pi / pi ** 2)                   # Hauer's index of effectiveness
        ebest.append(theta)
        var_theta = theta ** 2 * (1 / A + var_pi / pi ** 2) / (1 + var_pi / pi ** 2) ** 2 if A > 0 else 0
        se = math.sqrt(var_theta)
        cover.append(theta - 1.96 * se <= TRUE_CMF <= theta + 1.96 * se)
    print(f"  true crash modification factor {TRUE_CMF} (a {1-TRUE_CMF:.0%} reduction); {TOP} worst sites treated")
    print(f"  naive before and after: mean estimate {np.mean(naive):.3f} (apparent reduction {1-np.mean(naive):.0%})")
    print(f"  empirical Bayes: mean estimate {np.mean(ebest):.3f} (reduction {1-np.mean(ebest):.0%}); "
          f"95% interval covers the truth in {np.mean(cover):.0%} of studies")
    print(f"  empirical Bayes, new network in each of 2000 studies: mean estimate {mean_eb_new_networks():.3f}")
    write_csv("fig13_06_data.csv", ["study", "naive", "empirical_bayes"],
              [[i, round(a, 4), round(b, 4)] for i, (a, b) in enumerate(zip(naive, ebest))])


# ===========================================================================
# Example 13.5  Coding crash narratives: misclassification and its correction
# ===========================================================================
N_NARR = 10000
PREV = 0.08          # true share of crashes with distraction (ILLUSTRATIVE)
SENS, SPEC = 0.85, 0.96
AUDIT = 300
AUDIT_POS = 100     # stratified audit: coded positive narratives checked; the rest are coded negative


def example_13_5(reps=2000, seed=8):
    print("=" * 72)
    print("Example 13.5  Coding a rare factor in crash narratives")
    rng = np.random.default_rng(seed)
    expected_obs = PREV * SENS + (1 - PREV) * (1 - SPEC)
    print(f"  expected coded share {expected_obs:.4f} against true {PREV:.3f} (bias {expected_obs/PREV-1:+.0%})")
    res = {"Raw coded share": [], "Random audit (Rogan Gladen)": [], "Stratified audit": []}
    cover = {k: [] for k in res}
    for _ in range(reps):
        truth = rng.random(N_NARR) < PREV
        coded = np.where(truth, rng.random(N_NARR) < SENS, rng.random(N_NARR) > SPEC)
        q = coded.mean()
        res["Raw coded share"].append(q)
        cover["Raw coded share"].append(None)
        # random audit of 300 narratives: estimate sensitivity and specificity
        idx = rng.choice(N_NARR, AUDIT, replace=False)
        t, c = truth[idx], coded[idx]
        se_hat = (c & t).sum() / max(t.sum(), 1)
        sp_hat = (~c & ~t).sum() / max((~t).sum(), 1)
        rg = (q + sp_hat - 1) / (se_hat + sp_hat - 1) if se_hat + sp_hat > 1 else np.nan
        res["Random audit (Rogan Gladen)"].append(np.clip(rg, 0, 1))
        # stratified audit: AUDIT_POS coded positive and the rest coded negative narratives
        pos, neg = np.where(coded)[0], np.where(~coded)[0]
        npos, nneg = AUDIT_POS, AUDIT - AUDIT_POS
        ip = rng.choice(pos, npos, replace=False)
        ineg = rng.choice(neg, nneg, replace=False)
        ppv = truth[ip].mean()
        fom = (truth[ineg].sum() + 0.5) / (nneg + 1)               # false omission rate, with a continuity correction
        est = q * ppv + (1 - q) * fom
        var = q ** 2 * ppv * (1 - ppv) / npos + (1 - q) ** 2 * fom * (1 - fom) / nneg
        res["Stratified audit"].append(est)
        cover["Stratified audit"].append(abs(est - truth.mean()) <= 1.96 * math.sqrt(var))
    lo, hi = binom.ppf([0.025, 0.975], AUDIT, PREV) / AUDIT
    print(f"  the random audit alone, without the coded data: middle 95% of estimates {lo:.4f} to {hi:.4f}")
    rows = []
    for k, v in res.items():
        v = np.array(v, float)
        lo, hi = np.nanpercentile(v, [2.5, 97.5])
        extra = ""
        if k == "Stratified audit":
            extra = f"; nominal 95% interval covers the truth in {np.mean(cover[k]):.0%}"
        print(f"  {k:28s} mean {np.nanmean(v):.4f}, middle 95% of estimates {lo:.4f} to {hi:.4f}{extra}")
        rows.append([k, round(float(np.nanmean(v)), 5), round(float(lo), 5), round(float(hi), 5)])
    write_csv("fig13_07_data.csv", ["estimator", "mean", "p2_5", "p97_5"], rows)


# ===========================================================================
# Example 13.6  How many outputs must be audited?
# ===========================================================================
def zero_failure_n(rate, conf=0.95):
    return math.ceil(math.log(1 - conf) / math.log(1 - rate))


def audit_n(rate, c, conf=0.95):
    """Smallest n such that observing at most c errors bounds the error rate below `rate` (exact binomial)."""
    n = c + 1
    while binom.cdf(c, n, rate) > 1 - conf:
        n += 1
    return n


def cp_upper(k, n, conf=0.95):
    return 1.0 if k == n else beta_dist.ppf(conf, k + 1, n - k)


def example_13_6():
    print("=" * 72)
    print("Example 13.6  Audit sample sizes")
    rows = []
    for rate in (0.01, 0.02, 0.05, 0.10):
        ns = [audit_n(rate, c) for c in (0, 1, 2, 5)]
        print(f"  to show error rate below {rate:.0%} with 95% confidence: n = {ns[0]} (0 errors), "
              f"{ns[1]} (1), {ns[2]} (2), {ns[3]} (5)")
    for r in np.round(np.arange(0.005, 0.1001, 0.005), 3):
        rows.append([r] + [audit_n(r, c) for c in (0, 1, 2, 5)])
    write_csv("fig13_08_data.csv", ["error_rate", "n_c0", "n_c1", "n_c2", "n_c5"], rows)
    for k in (0, 3, 9):
        print(f"  audit of 300 with {k} errors: 95% upper bound on the error rate {cp_upper(k, 300):.2%}")
    print(f"  rule of three check: 3/300 = {3/300:.2%}")


if __name__ == "__main__":
    pop = example_13_1()
    example_13_2(pop)
    example_13_3()
    example_13_4()
    example_13_5()
    example_13_6()
