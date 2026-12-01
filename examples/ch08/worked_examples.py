"""Chapter 8 worked examples: reproduces every number printed in Examples 8.1 to 8.6.

Run:  python3 worked_examples.py
Requires numpy only (and the Python standard library). Writes CSV data for the
data figures of Chapter 8.

Behavioural parameters. Every parameter that describes human behaviour is
declared in the block below, with its source. Values marked PUBLISHED are taken
from the cited study. Values marked ILLUSTRATIVE are stated assumptions chosen
to be plausible for teaching; they are varied in the exercises and must be
measured before any design decision is based on them.
"""
import csv
import math
from statistics import NormalDist

import numpy as np

N01 = NormalDist()
Phi = N01.cdf
Phi_inv = N01.inv_cdf


def write_csv(name, header, rows):
    with open(name, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


# ===========================================================================
# Behavioural and system parameters
# ===========================================================================
# Example 8.1 (incident detection alarms)
AID_STATIONS = 20          # detector stations on the corridor (system)
AID_INTERVAL_MIN = 2.0     # evaluation interval, minutes (system)
AID_P = 0.001              # probability that an evaluation contains an incident (ILLUSTRATIVE)
AID_DPRIME = 3.5           # detector sensitivity d' (ILLUSTRATIVE; gives about 82% detection at 0.5% false alarms)
AID_C_MISS = 40.0          # veh h of extra delay when an incident is missed by the alarm (ILLUSTRATIVE)
AID_C_FA = 0.4             # veh h equivalent of the operator time spent checking a false alarm (ILLUSTRATIVE)
# Operator response: probability matching, response probability = alarm precision
# (behaviour reported by Bliss, Gilson and Deaton, 1995; functional form ILLUSTRATIVE)

# Example 8.2 (reliance and complementarity)
AI_ACC = 0.85              # accuracy of the plan generating agent (ILLUSTRATIVE)
HUMAN_ACC = 0.75           # accuracy of the operator alone (ILLUSTRATIVE)
H_W_CORR = 0.45            # P(operator right | agent wrong) when errors are correlated (ILLUSTRATIVE)

# Example 8.3 (confidence displays)
BETA_A, BETA_B = 8.5, 1.5  # distribution of the agent's case level correctness (mean 0.85; ILLUSTRATIVE)
REVIEW_BUDGET = 0.25       # fraction of cases the operator can review (ILLUSTRATIVE)
REVIEW_DPRIME = 2.0        # operator's discrimination of agent errors in review (ILLUSTRATIVE)
REVIEW_K = 1.5             # operator's rejection criterion in review (ILLUSTRATIVE)
DISPLAY_RULE = 0.80        # operator reviews when the displayed confidence is below this value
OVERCONF_SHRINK = 4.0      # overconfident display shows 1 - (1 - p)/4

# Example 8.4 (traffic management centre during a major incident)
R_BASE = 40.0              # proposals per hour, normal operation (as in Example 2.5)
R_INC = 120.0              # proposals per hour during the incident (ILLUSTRATIVE)
INC_START, INC_END, HORIZON = 60.0, 180.0, 300.0   # minutes
E_MAX = 0.20               # agent error probabilities uniform on [0, 0.20], calibrated (as in Example 2.5)
MU = 40.0                  # reviews per hour per operator, mean review 1.5 min (as in Example 2.5)
C_W, C_R, C_D = 50.0, 1.0, 0.2   # veh h per wrong action, per review, per minute of waiting (as in Example 2.5)
C_F = 4.0                  # veh h cost of the conservative fallback plan (ILLUSTRATIVE)
THETA_STAR = 0.046         # workload aware threshold of Example 2.5
RHO_MAX = 0.80             # target utilization of the adaptive rule
THETA_CAP = 0.10           # largest error probability the agent may execute without review
BACKUP_DELAY = 20.0        # minutes for a second operator to arrive
MISS_LOW, MISS_HIGH = 0.05, 0.30  # operator miss probability at utilization <= 0.7 and at 1.0 (ILLUSTRATIVE)

# Example 8.5 (takeover readiness)
TOT_MEAN_NOHAND = 2.54     # s, mean take over time without a handheld device (PUBLISHED: Zhang et al., 2019, between study means)
TOT_MEAN_HAND = 3.61       # s, mean take over time with a handheld device (PUBLISHED: Zhang et al., 2019)
TOT_CV = 0.40              # within condition coefficient of variation (ILLUSTRATIVE)
DISENGAGED_SHARE = 0.03    # share of requests that meet a deeply disengaged driver (ILLUSTRATIVE)
DISENGAGED_MEAN = 8.0      # s, mean take over time of a disengaged driver (ILLUSTRATIVE)
DISENGAGED_CV = 0.50       # (ILLUSTRATIVE)
MRM_TIME = 10.0            # s, earliest minimal risk manoeuvre after the request (UN Regulation No. 157)
EARLY_WARNING = 5.0        # s of extra lead given when driver monitoring detects disengagement (ILLUSTRATIVE)

# Example 8.6 (skill decay and drills)
S0 = 0.95                  # proficiency after training: P(correct handling of a failure) (ILLUSTRATIVE)
S_FLOOR = 0.40             # proficiency after long disuse (ILLUSTRATIVE)
TAU_MONTHS = 8.0           # decay time constant under full automation (ILLUSTRATIVE)
TAU_MANUAL = 24.0          # decay time constant with one manual shift per week (ILLUSTRATIVE)
DRILL_RESTORE = 0.80       # fraction of the proficiency gap a drill restores (ILLUSTRATIVE)
FAIL_RATE_YEAR = 2.0       # automation failures needing manual handling, per operator per year (ILLUSTRATIVE)
DRILL_HOURS = 4.0          # hours per drill (ILLUSTRATIVE)


def lognorm_params(mean, cv):
    s2 = math.log(1.0 + cv * cv)
    return math.log(mean) - s2 / 2.0, math.sqrt(s2)


def lognorm_cdf(t, mean, cv):
    mu, s = lognorm_params(mean, cv)
    return Phi((math.log(t) - mu) / s) if t > 0 else 0.0


# ===========================================================================
# Example 8.1  Incident detection alarms and the operator's response
# ===========================================================================
def sdt_rates(c, d=AID_DPRIME):
    return 1.0 - Phi(c - d), 1.0 - Phi(c)          # hit rate, false alarm rate


def ppv(c, p=AID_P, d=AID_DPRIME):
    H, F = sdt_rates(c, d)
    return p * H / (p * H + (1 - p) * F)


def cost_full_response(c):
    H, F = sdt_rates(c)
    return AID_P * AID_C_MISS * (1 - H) + (1 - AID_P) * F * AID_C_FA


def cost_matching(c):
    H, F = sdt_rates(c)
    r = ppv(c)
    return AID_P * AID_C_MISS * (1 - H * r) + (1 - AID_P) * F * r * AID_C_FA


def example_8_1():
    print("Example 8.1  incident detection alarms")
    evals_h = AID_STATIONS * 60.0 / AID_INTERVAL_MIN
    beta = (1 - AID_P) / AID_P * AID_C_FA / AID_C_MISS
    c_star = math.log(beta) / AID_DPRIME + AID_DPRIME / 2.0
    H, F = sdt_rates(c_star)
    print(f"  evaluations per hour {evals_h:.0f}, incident evaluations per hour {evals_h*AID_P:.2f}")
    print(f"  likelihood ratio criterion beta = {beta:.2f}, c* = {c_star:.3f}")
    print(f"  at c*: hit rate {H:.3f}, false alarm rate {F:.4f}, precision {ppv(c_star):.3f}")
    print(f"  alarms per hour {evals_h*(AID_P*H+(1-AID_P)*F):.2f}, true alarms per hour {evals_h*AID_P*H:.2f}")
    print(f"  cost per hour, full response {evals_h*cost_full_response(c_star):.2f} veh h")
    r = ppv(c_star)
    print(f"  probability matching: response {r:.3f}, effective detection {H*r:.3f}, "
          f"cost per hour {evals_h*cost_matching(c_star):.2f}")
    grid = np.linspace(1.5, 5.0, 3501)
    costs = [cost_matching(c) for c in grid]
    c_m = grid[int(np.argmin(costs))]
    Hm, Fm = sdt_rates(c_m)
    print(f"  criterion optimal under matching: c = {c_m:.3f}, hit {Hm:.3f}, false alarm {Fm:.5f}, "
          f"precision {ppv(c_m):.3f}, effective detection {Hm*ppv(c_m):.3f}, "
          f"alarms per hour {evals_h*(AID_P*Hm+(1-AID_P)*Fm):.3f}, cost per hour {evals_h*min(costs):.2f}")
    # two tier (likelihood) display: high tier at c_m, low tier between c* and c_m
    Hl, Fl = H, F
    band_h, band_f = Hl - Hm, Fl - Fm
    ppv_band = AID_P * band_h / (AID_P * band_h + (1 - AID_P) * band_f)
    eff_two = Hm * ppv(c_m) + band_h * ppv_band
    cost_two = (AID_P * AID_C_MISS * (1 - eff_two)
                + (1 - AID_P) * (Fm * ppv(c_m) + band_f * ppv_band) * AID_C_FA)
    print(f"  two tier display: low tier precision {ppv_band:.3f}, effective detection {eff_two:.3f}, "
          f"cost per hour {evals_h*cost_two:.2f}")
    # procedure that verifies every alarm by camera (response 1) is the full response case
    print(f"  enforced verification at c*: effective detection {H:.3f}, operator checks per hour "
          f"{evals_h*(AID_P*H+(1-AID_P)*F):.2f}")
    rows = []
    for c in np.linspace(1.5, 5.0, 71):
        Hc, Fc = sdt_rates(c)
        rows.append([round(c, 3), round(Hc, 5), round(Fc, 6), round(ppv(c), 5),
                     round(evals_h * (AID_P * Hc + (1 - AID_P) * Fc), 4),
                     round(Hc * ppv(c), 5), round(evals_h * cost_full_response(c), 4),
                     round(evals_h * cost_matching(c), 4)])
    write_csv("fig08_02_data.csv", ["criterion", "hit_rate", "false_alarm_rate", "precision",
                                    "alarms_per_hour", "effective_detection_matching",
                                    "cost_full_response", "cost_matching"], rows)
    return c_star, c_m


# ===========================================================================
# Example 8.2  Reliance and complementarity in approving incident plans
# ===========================================================================
def h_right(a, h_w, h=HUMAN_ACC):
    """P(operator right | agent right) implied by the operator's overall accuracy h."""
    return (h - (1 - a) * h_w) / a


def team_accuracy(a, d, k, h_w):
    """On rejection the operator's own plan is used; it is right with h_w if the agent was wrong
    and with h_r if the agent was right."""
    h_r = h_right(a, h_w)
    tpr = 1.0 - Phi(k - d)      # P(reject | agent wrong)
    fpr = 1.0 - Phi(k)          # P(reject | agent right)
    return a * (1 - fpr) + a * fpr * h_r + (1 - a) * tpr * h_w, tpr, fpr


def optimal_k(a, d, h_w):
    if d <= 0:
        return math.inf
    h_r = h_right(a, h_w)
    return math.log(a * (1 - h_r) / ((1 - a) * h_w)) / d + d / 2.0


def k_for_reject_rate(a, d, rate):
    lo, hi = -10.0, 10.0
    for _ in range(200):
        k = (lo + hi) / 2
        r = a * (1 - Phi(k)) + (1 - a) * (1 - Phi(k - d))
        if r > rate:
            lo = k
        else:
            hi = k
    return (lo + hi) / 2


def example_8_2():
    print("Example 8.2  reliance and complementarity")
    a, h_ind = AI_ACC, HUMAN_ACC
    print(f"  (a) always accept: {a:.4f}")
    print(f"  (b) operator alone: {HUMAN_ACC:.4f}")
    uni = a * (0.8 + 0.2 * h_ind) + (1 - a) * 0.2 * h_ind
    print(f"  (c) uniform reliance, reject 20% at random: {uni:.4f}")
    out = {}
    for label, d, h_w in [("(d) discerning d=1", 1.0, h_ind), ("(e) discerning d=2", 2.0, h_ind),
                          ("(f) discerning d=2, correlated errors", 2.0, H_W_CORR)]:
        k = optimal_k(a, d, h_w)
        acc, tpr, fpr = team_accuracy(a, d, k, h_w)
        rej = a * fpr + (1 - a) * tpr
        out[label] = acc
        print(f"  {label}: k={k:.3f}, TPR={tpr:.3f}, FPR={fpr:.4f}, reject rate {rej:.3f}, accuracy {acc:.4f}")
    for lab, d, rate in [("(g) discerning d=1, over reliance, rejects 5%", 1.0, 0.05),
                         ("(h) discerning d=1, under reliance, rejects 40%", 1.0, 0.40)]:
        kk = k_for_reject_rate(a, d, rate)
        acc_r, tpr_r, fpr_r = team_accuracy(a, d, kk, h_ind)
        print(f"  {lab}: k={kk:.3f}, TPR={tpr_r:.3f}, FPR={fpr_r:.4f}, accuracy {acc_r:.4f}")
        print(f"      check: (1-a) TPR h_w = {(1-a)*tpr_r*h_ind:.4f} versus a FPR (1-h_r) = "
              f"{a*fpr_r*(1-h_right(a,h_ind)):.4f}")
    print(f"  h_r under correlated errors = {h_right(a, H_W_CORR):.4f}")
    # weaker agent
    a2 = 0.70
    k2 = optimal_k(a2, 1.0, h_ind)
    acc2, tpr2, fpr2 = team_accuracy(a2, 1.0, k2, h_ind)
    print(f"  weaker agent a=0.70, d=1: k={k2:.3f}, TPR={tpr2:.3f}, FPR={fpr2:.3f}, accuracy {acc2:.4f}")
    # break even discrimination for each case
    for lab, aa, hw in [("a=0.85 independent", 0.85, h_ind), ("a=0.85 correlated", 0.85, H_W_CORR),
                        ("a=0.70 independent", 0.70, h_ind)]:
        need = None
        for d in np.linspace(0.01, 4, 4000):
            acc, _, _ = team_accuracy(aa, d, optimal_k(aa, d, hw), hw)
            if acc >= max(aa, HUMAN_ACC) + 0.01:
                need = d
                break
        print(f"  discrimination needed for one point above the better member ({lab}): d = {need:.2f}")
    rows = []
    for d in np.linspace(0.0, 4.0, 81):
        row = [round(d, 3)]
        for aa, hw in [(0.85, h_ind), (0.85, H_W_CORR), (0.70, h_ind)]:
            if d == 0:
                row.append(aa)
            else:
                row.append(round(team_accuracy(aa, d, optimal_k(aa, d, hw), hw)[0], 5))
        rows.append(row)
    write_csv("fig08_03_data.csv", ["discrimination_d", "team_a085_independent",
                                    "team_a085_correlated", "team_a070_independent"], rows)


# ===========================================================================
# Example 8.3  Confidence displays
# ===========================================================================
def example_8_3(n=200000, seed=8):
    print("Example 8.3  confidence displays")
    rng = np.random.default_rng(seed)
    p = rng.beta(BETA_A, BETA_B, n)
    correct = rng.random(n) < p
    signal = rng.normal(0, 1, n) + REVIEW_DPRIME * (~correct)    # operator's error signal
    alt_right = rng.random(n) < HUMAN_ACC                       # operator's own plan, independent errors
    reject_if_reviewed = signal > REVIEW_K

    def outcome(review):
        rej = review & reject_if_reviewed
        ok = np.where(rej, alt_right, correct)
        caught = np.sum(rej & ~correct & alt_right)
        harmed = np.sum(rej & correct & ~alt_right)
        return ok.mean(), review.mean(), caught / n, harmed / n

    print(f"  agent accuracy {correct.mean():.4f}")
    res = {}
    # (1) no confidence: random 25%
    rnd = rng.random(n) < REVIEW_BUDGET
    res["none"] = outcome(rnd)
    # (2) calibrated, review lowest 25%
    thr = np.quantile(p, REVIEW_BUDGET)
    res["calibrated_budget"] = outcome(p < thr)
    # (3) calibrated, operator rule review if shown < 0.80
    res["calibrated_rule"] = outcome(p < DISPLAY_RULE)
    # (4) overconfident display, operator rule
    shown = 1 - (1 - p) / OVERCONF_SHRINK
    res["overconf_rule"] = outcome(shown < DISPLAY_RULE)
    # (5) overconfident display, recalibrated (or reviewed by rank): lowest 25% shown
    thr2 = np.quantile(shown, REVIEW_BUDGET)
    res["overconf_rank"] = outcome(shown < thr2)
    # (6) review everything
    res["all"] = outcome(np.ones(n, bool))
    for k, (acc, rev, caught, harmed) in res.items():
        print(f"  {k:18s} accuracy {acc:.4f}  reviewed {rev:.3f}  errors corrected {caught:.4f}  "
              f"correct plans overturned {harmed:.4f}")
    base = res["none"][0] - (res["none"][0] - correct.mean())
    full = res["all"][0] - correct.mean()
    print(f"  share of the full review gain: calibrated 25% {(res['calibrated_budget'][0]-correct.mean())/full:.3f}, "
          f"random 25% {(res['none'][0]-correct.mean())/full:.3f}")
    print(f"  calibrated threshold for 25% budget: {thr:.3f}; P(p < 0.80) = {np.mean(p < 0.8):.3f}")
    print(f"  mean shown confidence (overconfident) {shown.mean():.3f}; share shown below 0.80 {np.mean(shown < 0.8):.4f}")
    # reliability diagram data
    bins = np.linspace(0.5, 1.0, 11)
    rows = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        m1 = (p >= lo) & (p < hi)
        m2 = (shown >= lo) & (shown < hi)
        rows.append([round((lo + hi) / 2, 3),
                     round(correct[m1].mean(), 4) if m1.sum() > 50 else "",
                     int(m1.sum()),
                     round(correct[m2].mean(), 4) if m2.sum() > 50 else "",
                     int(m2.sum())])
    write_csv("fig08_04a_data.csv", ["bin_centre", "observed_acc_calibrated", "n_calibrated",
                                     "observed_acc_overconfident", "n_overconfident"], rows)
    rows = []
    for b in np.linspace(0.0, 1.0, 21):
        r_rand = outcome(rng.random(n) < b)[0]
        r_cal = outcome(p < np.quantile(p, b))[0] if b > 0 else correct.mean()
        rows.append([round(b, 3), round(r_rand, 5), round(r_cal, 5)])
    write_csv("fig08_04b_data.csv", ["review_fraction", "accuracy_random_review",
                                     "accuracy_lowest_confidence_review"], rows)
    return res


# ===========================================================================
# Example 8.4  Traffic management centre during a major incident
# ===========================================================================
def arrival_rate(t):
    return R_INC if INC_START <= t < INC_END else R_BASE


def simulate_tmc(policy, seed):
    """Discrete event simulation. policy: 'fixed', 'adaptive', 'adaptive_backup'."""
    rng = np.random.default_rng(seed)
    lam_max = R_INC / 60.0
    t, arrivals = 0.0, []
    while True:
        t += rng.exponential(1.0 / lam_max)
        if t >= HORIZON:
            break
        if rng.random() < arrival_rate(t) / R_INC:
            arrivals.append(t)
    n_ops = 1
    backup_at = None
    servers = [0.0]              # time each operator becomes free
    busy_log = []                # (start, end) of review intervals
    queue_times = []
    theta = THETA_STAR
    last_update = -1e9
    cost = {"wrong": 0.0, "review": 0.0, "wait": 0.0, "fallback": 0.0}
    n_wrong = 0
    n_fallback = 0
    n_auto_risky = 0
    waits_inc = []
    theta_path = []
    backlog_path = []
    pending = []                 # decision times of escalated proposals in queue

    def utilization(now, window=15.0):
        lo = now - window
        busy = 0.0
        for s, e in busy_log[-200:]:
            busy += max(0.0, min(e, now) - max(s, lo))
        return min(1.0, busy / (window * max(1, n_ops)))

    for ta in arrivals:
        # update rule every 5 minutes
        if policy != "fixed" and ta - last_update >= 5.0:
            recent = [x for x in arrivals if ta - 15.0 <= x < ta]
            r_hat = len(recent) * 4.0 if ta >= 15.0 else R_BASE
            cap = RHO_MAX * n_ops * MU
            theta_need = E_MAX * (1.0 - cap / r_hat) if r_hat > cap else 0.0
            theta = max(THETA_STAR, theta_need)
            if policy == "adaptive_backup" and theta > THETA_CAP and backup_at is None:
                backup_at = ta + BACKUP_DELAY
            last_update = ta
        if backup_at is not None and n_ops == 1 and ta >= backup_at:
            n_ops = 2
            servers.append(backup_at)
        e = rng.uniform(0.0, E_MAX)
        wrong = rng.random() < e
        if e <= theta:
            if policy != "fixed" and e > THETA_CAP:
                cost["fallback"] += C_F
                n_fallback += 1
            else:
                if wrong:
                    cost["wrong"] += C_W
                    n_wrong += 1
                if e > THETA_STAR:
                    n_auto_risky += 1
        else:
            j = int(np.argmin(servers))
            start = max(ta, servers[j])
            dur = rng.exponential(60.0 / MU)
            end = start + dur
            servers[j] = end
            busy_log.append((start, end))
            wait = end - ta
            cost["review"] += C_R
            cost["wait"] += C_D * wait
            if INC_START <= ta < INC_END:
                waits_inc.append(wait)
            rho = utilization(start)
            miss = MISS_LOW if rho <= 0.7 else MISS_LOW + (MISS_HIGH - MISS_LOW) * (rho - 0.7) / 0.3
            if wrong and rng.random() < miss:
                cost["wrong"] += C_W
                n_wrong += 1
            pending.append(end)
        theta_path.append((ta, theta))
        backlog_path.append((ta, sum(1 for x in pending if x > ta)))
    total = sum(cost.values())
    peak = max(b for _, b in backlog_path)
    return dict(total=total, cost=cost, wrong=n_wrong, fallback=n_fallback, auto_risky=n_auto_risky,
                peak=peak, wait_inc=float(np.mean(waits_inc)) if waits_inc else 0.0,
                theta_path=theta_path, backlog_path=backlog_path, n=len(arrivals))


def example_8_4(reps=200):
    print("Example 8.4  traffic management centre during a major incident")
    # analytic check of the fixed threshold during the incident
    esc_rate = R_INC * (1 - THETA_STAR / E_MAX)
    print(f"  fixed threshold {THETA_STAR}: escalations during incident {esc_rate:.1f} per hour "
          f"against capacity {MU:.0f} per hour")
    theta_inc = E_MAX * (1 - RHO_MAX * MU / R_INC)
    print(f"  adaptive threshold during incident (one operator) {theta_inc:.4f}; "
          f"(two operators) {max(THETA_STAR, E_MAX*(1-RHO_MAX*2*MU/R_INC)):.4f}")
    summary = {}
    grid = np.arange(0, HORIZON + 1, 5.0)
    series = {}
    for pol in ["fixed", "adaptive", "adaptive_backup"]:
        runs = [simulate_tmc(pol, 1000 + s) for s in range(reps)]
        tot = np.array([r["total"] for r in runs])
        summary[pol] = runs
        comp = {k: np.mean([r["cost"][k] for r in runs]) for k in runs[0]["cost"]}
        print(f"  {pol:16s} total cost {tot.mean():7.1f} (sd {tot.std():5.1f}) veh h | "
              + " ".join(f"{k} {v:.1f}" for k, v in comp.items())
              + f" | wrong actions {np.mean([r['wrong'] for r in runs]):.2f}"
              + f" | fallbacks {np.mean([r['fallback'] for r in runs]):.1f}"
              + f" | peak backlog {np.mean([r['peak'] for r in runs]):.1f}"
              + f" | mean wait in incident {np.mean([r['wait_inc'] for r in runs]):.1f} min")
        # time series averaged on a 5 minute grid
        bl = np.zeros(len(grid))
        th = np.zeros(len(grid))
        for r in runs:
            ts = np.array([x for x, _ in r["backlog_path"]])
            bs = np.array([b for _, b in r["backlog_path"]])
            hs = np.array([h for _, h in r["theta_path"]])
            idx = np.searchsorted(ts, grid, side="right") - 1
            idx = np.clip(idx, 0, len(ts) - 1)
            bl += bs[idx]
            th += hs[idx]
        series[pol] = (bl / reps, th / reps)
    rows = []
    for i, g in enumerate(grid):
        rows.append([g, arrival_rate(g)] + [round(series[p][0][i], 3) for p in series]
                    + [round(series[p][1][i], 4) for p in series])
    write_csv("fig08_05_data.csv", ["minute", "arrival_rate_per_h", "backlog_fixed", "backlog_adaptive",
                                    "backlog_adaptive_backup", "theta_fixed", "theta_adaptive",
                                    "theta_adaptive_backup"], rows)
    return summary


# ===========================================================================
# Example 8.5  Takeover readiness in a Level 3 vehicle
# ===========================================================================
def ready_prob(T, mean, cv, mix=0.0, early=0.0):
    base = lognorm_cdf(T, mean, cv)
    if mix == 0.0:
        return base
    return (1 - mix) * base + mix * lognorm_cdf(T + early, DISENGAGED_MEAN, DISENGAGED_CV)


def budget_for(q, mean, cv, mix=0.0, early=0.0):
    lo, hi = 0.01, 200.0
    for _ in range(200):
        m = (lo + hi) / 2
        if ready_prob(m, mean, cv, mix, early) < q:
            lo = m
        else:
            hi = m
    return (lo + hi) / 2


def example_8_5():
    print("Example 8.5  takeover readiness")
    for name, mean in [("no handheld", TOT_MEAN_NOHAND), ("handheld", TOT_MEAN_HAND)]:
        mu, s = lognorm_params(mean, TOT_CV)
        print(f"  {name}: lognormal median {math.exp(mu):.2f} s, sigma {s:.3f}")
    conds = [("no handheld", TOT_MEAN_NOHAND, 0.0, 0.0),
             ("handheld", TOT_MEAN_HAND, 0.0, 0.0),
             ("handheld + 3% disengaged", TOT_MEAN_HAND, DISENGAGED_SHARE, 0.0),
             ("handheld + 3% disengaged, early warning", TOT_MEAN_HAND, DISENGAGED_SHARE, EARLY_WARNING)]
    for name, mean, mix, early in conds:
        line = ", ".join(f"P(not ready by {T:g} s) = {1-ready_prob(T, mean, TOT_CV, mix, early):.4f}"
                         for T in (4.0, 7.0, 10.0))
        print(f"  {name}: {line}")
        print(f"      budget for 95% {budget_for(0.95, mean, TOT_CV, mix, early):.2f} s, "
              f"99% {budget_for(0.99, mean, TOT_CV, mix, early):.2f} s, "
              f"99.9% {budget_for(0.999, mean, TOT_CV, mix, early):.2f} s")
    # MRM triggered per 1000 requests
    for name, mean, mix, early in conds:
        print(f"  MRM per 1000 requests ({name}): {1000*(1-ready_prob(MRM_TIME, mean, TOT_CV, mix, early)):.2f}")
    # lower bound of Proposition 8.5 for 99.9% readiness
    q = 0.999
    target = 1 - (1 - q) / DISENGAGED_SHARE
    mu_d, s_d = lognorm_params(DISENGAGED_MEAN, DISENGAGED_CV)
    bound = math.exp(mu_d + s_d * Phi_inv(target))
    print(f"  Proposition 8.5 lower bound for 99.9% readiness with 3% disengaged: {bound:.2f} s")
    # time budget from sensing: range 150 m at 30 m/s, 1.5 s needed after takeover to act
    budget = 150.0 / 30.0 - 1.5
    print(f"  sensing limited budget {budget:.2f} s: P(not ready) handheld+disengaged "
          f"{1-ready_prob(budget, TOT_MEAN_HAND, TOT_CV, DISENGAGED_SHARE):.4f}")
    rows = []
    for T in np.linspace(0.25, 20.0, 80):
        rows.append([round(T, 3)] + [round(ready_prob(T, m, TOT_CV, x, e), 5) for _, m, x, e in conds])
    write_csv("fig08_06_data.csv", ["time_s", "ready_no_handheld", "ready_handheld",
                                    "ready_handheld_disengaged", "ready_handheld_disengaged_early"], rows)


# ===========================================================================
# Example 8.6  Skill decay and drills
# ===========================================================================
def skill_path(months, drill_every, tau, dt=0.01):
    t = np.arange(0.0, months + dt / 2, dt)
    s = np.empty_like(t)
    gap_max = S0 - S_FLOOR
    g = 0.0
    next_drill = drill_every if drill_every else math.inf
    for i, ti in enumerate(t):
        if ti >= next_drill - 1e-9:
            g *= (1 - DRILL_RESTORE)
            next_drill += drill_every
        s[i] = S0 - g
        g = gap_max - (gap_max - g) * math.exp(-dt / tau)
    return t, s


def steady_gap_after_drill(delta, tau):
    q = math.exp(-delta / tau)
    gm = S0 - S_FLOOR
    return (1 - DRILL_RESTORE) * gm * (1 - q) / (1 - (1 - DRILL_RESTORE) * q)


def example_8_6(months=24):
    print("Example 8.6  skill decay and drills")
    policies = [("no drills", None, TAU_MONTHS), ("annual drill", 12.0, TAU_MONTHS),
                ("quarterly drills", 3.0, TAU_MONTHS), ("monthly drills", 1.0, TAU_MONTHS),
                ("weekly manual shift, no drills", None, TAU_MANUAL),
                ("weekly manual shift, annual drill", 12.0, TAU_MANUAL)]
    series = {}
    for name, every, tau in policies:
        t, s = skill_path(months, every, tau)
        avg = s.mean()
        fails = FAIL_RATE_YEAR * months / 12.0
        mishandled_100 = 100 * fails * (1 - avg)
        drills = int(months // every) if every else 0
        extra = ""
        if every:
            ga = steady_gap_after_drill(every, tau)
            q = math.exp(-every / tau)
            gb = (S0 - S_FLOOR) - ((S0 - S_FLOOR) - ga) * q
            avg_ss = S0 - ((S0 - S_FLOOR) - ((S0 - S_FLOOR) - ga) * tau * (1 - q) / every)
            extra = f", steady state range {S0-gb:.3f} to {S0-ga:.3f}, steady state average {avg_ss:.3f}"
        print(f"  {name:34s} proficiency at 24 months {s[-1]:.3f}, average {avg:.3f}, "
              f"mishandled failures per 100 operators {mishandled_100:.1f}, drill hours {drills*DRILL_HOURS:.0f}{extra}")
        series[name] = (t, s)
    # marginal drill hours per mishandled failure avoided (per 100 operators over the horizon)
    def mis(name):
        t, s = series[name]
        return 100 * FAIL_RATE_YEAR * months / 12.0 * (1 - s.mean())
    print(f"  drill hours per mishandled failure avoided: none to quarterly "
          f"{100*32/(mis('no drills')-mis('quarterly drills')):.0f} h, quarterly to monthly "
          f"{100*64/(mis('quarterly drills')-mis('monthly drills')):.0f} h")
    rows = []
    idx = np.arange(0, len(series["no drills"][0]), 10)
    for i in idx:
        rows.append([round(series["no drills"][0][i], 2)] + [round(series[n][1][i], 4) for n, _, _ in policies])
    write_csv("fig08_08_data.csv", ["month"] + [n.replace(" ", "_").replace(",", "") for n, _, _ in policies], rows)


if __name__ == "__main__":
    example_8_1()
    print()
    example_8_2()
    print()
    example_8_3()
    print()
    example_8_4()
    print()
    example_8_5()
    print()
    example_8_6()
