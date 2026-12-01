"""Chapter 15 worked examples: reproduces every number printed in Examples 15.1 to 15.6
and in the case study of Section 15.7.

Run:  python3 worked_examples.py
Requires numpy and scipy, and ../ch14/ctm.py (the corridor model of Chapter 14).
Writes CSV data for the data figures of Chapter 15.
All parameters are ILLUSTRATIVE and stated; no field or personal data are used.
"""
import csv
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "ch14"))
import ctm  # noqa: E402


def write_csv(name, header, rows):
    with open(name, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


# ===========================================================================
# Example 15.1  Doubt in a safety claim
# ===========================================================================
EVID = {  # item: (doubt, depends on)
    "calibration": (0.05, {"corridor", "detectors"}),
    "rare_event": (0.10, {"model", "corridor"}),
    "detector_validity": (0.05, {"detectors"}),
    "gate_verified": (0.01, {"software"}),
    "monitor": (0.05, {"software", "detectors"}),
}


def example_15_1():
    print("=" * 72)
    print("Example 15.1  Doubt in the claim that spillback stays below its target")
    d = {k: v[0] for k, v in EVID.items()}
    # argument A: simulation and importance sampling, needs calibration, rare event, detectors
    A = 1 - (1 - d["calibration"]) * (1 - d["rare_event"]) * (1 - d["detector_validity"])
    A_union = d["calibration"] + d["rare_event"] + d["detector_validity"]
    # argument B: verified queue override gate plus runtime monitor, both rely on detectors
    B = 1 - (1 - d["gate_verified"]) * (1 - d["monitor"]) * (1 - d["detector_validity"])
    both_indep = A * B
    A_wo = 1 - (1 - d["calibration"]) * (1 - d["rare_event"])
    B_wo = 1 - (1 - d["gate_verified"]) * (1 - d["monitor"])
    both_common = d["detector_validity"] + (1 - d["detector_validity"]) * A_wo * B_wo
    print(f"  argument A alone: doubt {A:.3f} (union bound {A_union:.2f})")
    print(f"  argument B alone: doubt {B:.4f}")
    print(f"  A and B if fully independent: {both_indep:.4f}")
    print(f"  A and B sharing detector validity: {both_common:.4f} (common cause share "
          f"{100*d['detector_validity']/both_common:.0f}%)")
    d2 = dict(d); d2["detector_validity"] = 0.01
    A2 = 1 - (1 - d2["calibration"]) * (1 - d2["rare_event"]) * 0.99
    common2 = 0.01 + 0.99 * A_wo * B_wo
    print(f"  with a second, diverse detector check (detector doubt 0.01): {common2:.4f}")
    for change, comps in (("new policy model", {"model"}), ("detector replacement", {"detectors"}),
                          ("software release", {"software"}), ("corridor widening", {"corridor"})):
        redo = [k for k, v in EVID.items() if v[1] & comps]
        print(f"  change: {change:22s} -> evidence to redo: {', '.join(redo)}")
    return both_common


# ===========================================================================
# Example 15.2  CUSUM monitor of an operating assumption
# ===========================================================================
LAM0, LAM1 = 2.0, 4.0   # queue overrides per day in control and after drift


def cusum_run(lam, h, rng, n_max=4000, start_shift=None):
    k1 = math.log(LAM1 / LAM0); k0 = LAM1 - LAM0
    s = 0.0
    for t in range(1, n_max + 1):
        lam_t = lam if (start_shift is None or t > start_shift) else LAM0
        x = rng.poisson(lam_t)
        s = max(0.0, s + x * k1 - k0)
        if s > h:
            return t
    return n_max


def shewhart_run(lam, c, rng, n_max=4000):
    for t in range(1, n_max + 1):
        if rng.poisson(lam) >= c:
            return t
    return n_max


def example_15_2(write=True):
    print("=" * 72)
    print("Example 15.2  CUSUM monitor of daily queue overrides")
    rng = np.random.default_rng(152)
    rows = []
    for h in (2.0, 3.0, 4.0, 5.0, 6.0):
        arl0 = np.mean([cusum_run(LAM0, h, rng) for _ in range(1500)])
        arl1 = np.mean([cusum_run(LAM1, h, rng) for _ in range(3000)])
        rows.append(["cusum", h, arl0, arl1])
        print(f"  CUSUM h={h}: mean days to false alarm {arl0:.0f}; mean days to detect doubling {arl1:.1f}")
    for c in (6, 7, 8, 9):
        arl0 = np.mean([shewhart_run(LAM0, c, rng) for _ in range(1500)])
        arl1 = np.mean([shewhart_run(LAM1, c, rng) for _ in range(3000)])
        rows.append(["shewhart", c, arl0, arl1])
        print(f"  daily limit (alarm if >= {c}): mean days to false alarm {arl0:.0f}; to detect {arl1:.1f}")
    # one illustrative path: shift after day 60
    r2 = np.random.default_rng(1520)
    k1 = math.log(LAM1 / LAM0); k0 = LAM1 - LAM0
    s, path = 0.0, []
    for t in range(1, 121):
        x = r2.poisson(LAM0 if t <= 60 else LAM1)
        s = max(0.0, s + x * k1 - k0)
        path.append([t, x, s])
    alarm = next((p[0] for p in path if p[2] > 4.0 and p[0] > 0), None)
    print(f"  illustrative path (shift after day 60, h=4): first alarm on day {alarm}")
    if write:
        write_csv("fig15_03_data.csv", ["panel", "x", "count", "cusum", "arl0", "arl1"],
                  [["a", p[0], p[1], p[2], "", ""] for p in path] +
                  [["b_" + r[0], r[1], "", "", r[2], r[3]] for r in rows])
    return rows


# ===========================================================================
# Example 15.3  Spoofed probe reports and robust aggregation
# ===========================================================================
V_TRUE, V_SD, N_PROBE, V_FAKE, V_ALARM = 60.0, 8.0, 20, 5.0, 40.0


def estimators(x):
    xs = np.sort(x)
    k = int(0.2 * len(xs))
    return {"mean": x.mean(), "median": np.median(x),
            "trimmed": xs[k:len(xs) - k].mean() if len(xs) > 2 * k else np.median(x)}


def example_15_3(write=True, reps=4000):
    print("=" * 72)
    print("Example 15.3  Speed estimation from probe reports under a Sybil attack")
    rng = np.random.default_rng(153)
    rows = []
    for k in (0, 1, 5, 10, 20, 40):
        for auth in (False, True):
            if auth and k == 0:
                continue
            res = {"mean": [], "median": [], "trimmed": []}
            for _ in range(reps):
                n = rng.poisson(N_PROBE)
                honest = rng.normal(V_TRUE, V_SD, n)
                # one attacking device; without authentication it sends k fake identities,
                # with authentication it can send only one report
                fakes = np.full(1 if auth else k, V_FAKE) if k > 0 else np.zeros(0)
                x = np.concatenate([honest, fakes])
                e = estimators(x)
                for m in res:
                    res[m].append(e[m])
            out = {m: (np.mean(v), np.mean(np.array(v) < V_ALARM)) for m, v in res.items()}
            lab = f"{k} identities" + (", authenticated" if auth else "")
            rows.append([k, int(auth)] + [out[m][0] for m in ("mean", "median", "trimmed")] +
                        [out[m][1] for m in ("mean", "median", "trimmed")])
            print(f"  {lab:28s}: est. speed mean {out['mean'][0]:.1f} / median {out['median'][0]:.1f} / "
                  f"trimmed {out['trimmed'][0]:.1f} km/h; false alarm rate {out['mean'][1]:.3f} / "
                  f"{out['median'][1]:.3f} / {out['trimmed'][1]:.3f}")
    # breakdown: fraction of fakes needed to push the median below the alarm
    print(f"  median alarm needs fakes to exceed honest reports: about {N_PROBE} identities")
    if write:
        write_csv("fig15_04_data.csv", ["identities", "authenticated", "mean_est", "median_est", "trimmed_est",
                                        "alarm_mean", "alarm_median", "alarm_trimmed"], rows)
    return rows


# ===========================================================================
# Example 15.4  Differentially private origin destination matrix
# ===========================================================================
N_ZONE, N_DIST = 40, 8


def example_15_4(write=True):
    print("=" * 72)
    print("Example 15.4  Releasing an origin destination matrix with differential privacy")
    rng = np.random.default_rng(154)
    size = rng.lognormal(0, 0.8, N_ZONE)
    xy = rng.random((N_ZONE, 2)) * 20
    d = np.sqrt(((xy[:, None, :] - xy[None, :, :]) ** 2).sum(2)) + 1.0
    lam = 150.0 * np.outer(size, size) * np.exp(-0.25 * d)
    T = rng.poisson(lam)
    print(f"  {N_ZONE} zones, {T.sum():,} trips; cells: {np.mean(T==0)*100:.0f}% empty, "
          f"{np.mean((T>0)&(T<10))*100:.0f}% below 10, {np.mean(T>=100)*100:.0f}% at least 100")
    classes = [("1 to 9", 1, 9), ("10 to 99", 10, 99), ("100 or more", 100, 10 ** 9)]
    dist = np.arange(N_ZONE) % N_DIST
    Td = np.zeros((N_DIST, N_DIST))
    for i in range(N_DIST):
        for j in range(N_DIST):
            Td[i, j] = T[np.ix_(dist == i, dist == j)].sum()
    rows = []
    for eps in (0.1, 0.5, 1.0, 2.0):
        noisy = T + rng.laplace(0, 1 / eps, T.shape)
        rel = np.abs(np.maximum(noisy, 0) - T) / np.maximum(T, 1)
        txt = []
        for lab, lo, hi in classes:
            m = (T >= lo) & (T <= hi)
            med = np.median(rel[m]); bad = np.mean(rel[m] > 0.5)
            rows.append([eps, lab, med, bad])
            txt.append(f"{lab}: median rel. error {100*med:.1f}%, share >50% {100*bad:.0f}%")
        nd = Td + rng.laplace(0, 1 / eps, Td.shape)
        reld = np.abs(nd - Td) / Td
        rows.append([eps, "district", np.median(reld), np.mean(reld > 0.5)])
        # small group: 2% of trips (e.g. wheelchair users), released by zone pair or by district pair
        G = rng.binomial(T, 0.02)
        Gd = np.array([[G[np.ix_(dist == i, dist == j)].sum() for j in range(N_DIST)] for i in range(N_DIST)])
        ng = G + rng.laplace(0, 1 / eps, G.shape); ngd = Gd + rng.laplace(0, 1 / eps, Gd.shape)
        relg = np.abs(np.maximum(ng, 0) - G)[G > 0] / G[G > 0]
        relgd = np.abs(np.maximum(ngd, 0) - Gd)[Gd > 0] / Gd[Gd > 0]
        print(f"  eps={eps}: " + "; ".join(txt) + f"; district pairs median {100*np.median(reld):.2f}%; "
              f"small group zone pairs median {100*np.median(relg):.0f}%, district pairs {100*np.median(relgd):.1f}%")
    print(f"  expected absolute error per cell = 1/eps: {', '.join(f'{1/e:g}' for e in (0.1, 0.5, 1, 2))}")
    if write:
        write_csv("fig15_05_data.csv", ["epsilon", "cell_class", "median_rel_error", "share_over_50pct"], rows)
    return rows


# ===========================================================================
# Example 15.5  Who waits: total time against ramp delay (Chapter 14 corridor)
# ===========================================================================
DES_DM, DES_DR = 5250.0, 850.0


def ramp_waits(rec, dr):
    t = np.arange(ctm.STEPS) * 10.0 / 60.0
    arr = np.cumsum(dr * ctm.profile(t) * ctm.DT)
    dep = np.cumsum(rec["ramp"][0] * ctm.DT)
    n = np.arange(1, int(arr[-1]))
    ta = np.interp(n, arr, t); td = np.interp(n, dep, t, right=np.nan)
    w = td - ta
    return np.nanmean(w), np.nanmax(w)


def example_15_5(write=True):
    print("=" * 72)
    print("Example 15.5  Total time spent against the delay of ramp users")
    rows = []
    t = np.arange(ctm.STEPS) * 10.0 / 60.0
    trips_r = (DES_DR * ctm.profile(t) * ctm.DT).sum(); trips_m = (DES_DM * ctm.profile(t) * ctm.DT).sum()
    free = trips_m * 7.0 / ctm.VF + trips_r * 3.0 / ctm.VF        # free flow veh h (7 km and 3 km)
    for name, kw in [("no control", dict())] + [(f"ALINEA, storage {s}", dict(policy="alinea", target=58.2, storage=s))
                                                 for s in (60, 100, 150, 200, 300, 450)]:
        r = ctm.simulate(DES_DM, DES_DR, record=True, **kw)
        mw, xw = ramp_waits(r, DES_DR)
        q_vh = r["queue"][0].sum() * ctm.DT
        tts = r["tts"][0]
        road = max(0.0, (tts - q_vh - free) / (trips_m + trips_r) * 60)   # motorway delay per traveller (min), approximate
        rows.append([name, tts, q_vh, mw, xw, road])
        print(f"  {name:22s}: TTS {tts:.0f} veh h; waiting at the meter {q_vh:.0f} veh h; "
              f"mean ramp wait {mw:.1f} min, maximum {xw:.1f} min; motorway delay per traveller {road:.1f} min")
    print(f"  {trips_m+trips_r:,.0f} travellers, of whom ramp users {100*trips_r/(trips_r+trips_m):.1f}%; free flow time {free:.0f} veh h")
    nc, best = rows[0], rows[-1]
    dn, db = nc[1] - free, best[1] - free
    print(f"  ALINEA 450 vs none: total delay {dn:.0f} -> {db:.0f} veh h; waiting at the meter is {100*best[2]/db:.0f}% "
          f"of remaining delay; ramp user delay {best[5]+best[3]:.1f} min vs mainline {best[5]:.1f} min "
          f"(no control: both {nc[5]:.1f} min)")
    if write:
        write_csv("fig15_06_data.csv", ["policy", "tts", "meter_wait_vh", "mean_ramp_wait_min", "max_ramp_wait_min", "motorway_delay_min"], rows)
    return rows


# ===========================================================================
# Example 15.6  Calibrated inspection scores in two districts
# ===========================================================================
BASE = {"A": 0.05, "B": 0.12}
KAPPA = 6.0
N_RIDERS = 400000


def example_15_6(write=True):
    print("=" * 72)
    print("Example 15.6  A calibrated fare evasion score in two districts")
    rng = np.random.default_rng(156)
    data = {}
    for g, p in BASE.items():
        r = rng.beta(p * KAPPA, (1 - p) * KAPPA, N_RIDERS)
        y = rng.random(N_RIDERS) < r
        data[g] = (r, y)

    def stats(g, thr):
        r, y = data[g]
        ins = r >= thr
        return dict(insp=ins.mean(), ppv=y[ins].mean(), fpr=ins[~y].mean(), fnr=(~ins)[y].mean(),
                    caught=(ins & y).sum() / y.sum(), base=y.mean())

    rows = []
    t0 = 0.15
    pol = {"single threshold 0.15": {"A": t0, "B": t0}}
    # equal false positive rates at the level of the single threshold policy overall
    allr = np.concatenate([data["A"][0], data["B"][0]]); ally = np.concatenate([data["A"][1], data["B"][1]])
    fpr_all = (allr[~ally] >= t0).mean()
    pol["equal false positive rates"] = {g: np.quantile(data[g][0][~data[g][1]], 1 - fpr_all) for g in data}
    # equal inspection rates with the same total inspections
    q_all = (allr >= t0).mean()
    pol["equal inspection rates"] = {g: np.quantile(data[g][0], 1 - q_all) for g in data}
    for name, th in pol.items():
        tot_ins = 0; tot_caught = 0
        for g in ("A", "B"):
            s = stats(g, th[g])
            tot_ins += s["insp"] * N_RIDERS; tot_caught += s["caught"] * data[g][1].sum()
            rows.append([name, g, th[g], s["insp"], s["ppv"], s["fpr"], s["fnr"]])
            print(f"  {name:28s} district {g} (base {s['base']:.3f}): threshold {th[g]:.3f}; inspected {100*s['insp']:.1f}%; "
                  f"PPV {s['ppv']:.3f}; FPR {100*s['fpr']:.1f}%; FNR {100*s['fnr']:.1f}%")
        print(f"     total inspections {tot_ins:,.0f}; evaders caught {tot_caught:,.0f}")
    # identity check (Proposition 15.5) for district B, single threshold
    s = stats("B", t0); p = s["base"]
    print(f"  identity check B: p/(1-p)*(1-PPV)/PPV*(1-FNR) = {p/(1-p)*(1-s['ppv'])/s['ppv']*(1-s['fnr']):.4f}; "
          f"FPR = {s['fpr']:.4f}")
    if write:
        write_csv("fig15_07_data.csv", ["policy", "district", "threshold", "inspected", "ppv", "fpr", "fnr"], rows)
    return rows


# ===========================================================================
# Section 15.7  Case study numbers (trip planner of Chapter 11)
# ===========================================================================
def case_study():
    print("=" * 72)
    print("Case study  Trip planning agent")
    wrong_all, access_resid, stepfree_share = 0.033, 0.002, 0.30
    print(f"  access omissions per step free request: {100*access_resid/stepfree_share:.2f}%")
    for r in (0.02, 0.01, 0.005):
        n = math.ceil(math.log(0.05) / math.log(1 - r))
        print(f"  audit with no errors to show a rate below {100*r:g}% at 95%: {n} requests")
    # injected alert text: authority layer bounds harm
    print("  injected instruction can at most change a proposal; booking and payment need confirmation")


if __name__ == "__main__":
    example_15_1()
    example_15_2()
    example_15_3()
    example_15_4()
    example_15_5()
    example_15_6()
    case_study()
