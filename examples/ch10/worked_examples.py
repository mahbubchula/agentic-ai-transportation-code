"""Chapter 10 worked examples: reproduces every number printed in Examples 10.1 to 10.6.

Run:  python3 worked_examples.py
Requires numpy and scipy. Writes CSV data for the data figures of Chapter 10.

Parameters marked PUBLISHED are taken from the cited source; parameters marked
ILLUSTRATIVE are stated assumptions varied in the exercises.
"""
import csv
import math

import numpy as np
from scipy.special import gammaincinv


def write_csv(name, header, rows):
    with open(name, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


# ===========================================================================
# Example 10.1  String stability of ACC and CACC platoons
# ===========================================================================
TAU = 0.3           # actuator lag (s) (ILLUSTRATIVE)
KP, KD = 0.2, 0.7   # spacing and spacing rate gains (as in Ploeg et al., 2011)
THETA = 0.2         # communication delay of the CACC feedforward (s) (ILLUSTRATIVE)


def gamma_acc(w, h, tau=TAU, kp=KP, kd=KD):
    s = 1j * w
    K = kp + kd * s
    return K / (s * s * (tau * s + 1) + K * (h * s + 1))


def gamma_cacc(w, h, theta=THETA, tau=TAU, kp=KP, kd=KD):
    s = 1j * w
    K = kp + kd * s
    P = s * s * (tau * s + 1)
    return (K + np.exp(-theta * s) * P) / ((h * s + 1) * (P + K))


W_GRID = np.logspace(-3, 1.5, 4000)


def peak_gain(fun, h, **kw):
    return float(np.max(np.abs(fun(W_GRID, h, **kw))))


def min_stable_h(fun, **kw):
    lo, hi = 0.01, 20.0
    if peak_gain(fun, hi, **kw) > 1 + 1e-9:
        return math.inf
    for _ in range(60):
        m = (lo + hi) / 2
        if peak_gain(fun, m, **kw) <= 1 + 1e-9:
            hi = m
        else:
            lo = m
    return hi


def simulate_platoon(mode, h, n=8, T=60.0, dt=0.01, theta=THETA):
    """Leader at 25 m/s brakes to 23 m/s and returns; followers use ACC or CACC (Ploeg form)."""
    steps = int(T / dt)
    v = np.full(n + 1, 25.0)
    a = np.zeros(n + 1)
    u = np.zeros(n + 1)
    gap0 = 5.0 + h * 25.0
    x = np.array([-(i) * (gap0 + 4.0) for i in range(n + 1)], float)
    lag = int(round(theta / dt))
    uhist = [np.zeros(n + 1) for _ in range(lag + 1)]
    vmin = np.full(n + 1, 25.0)
    rows = []
    for k in range(steps):
        t = k * dt
        # leader acceleration profile
        if 5.0 <= t < 7.0:
            u[0] = -1.0
        elif 12.0 <= t < 14.0:
            u[0] = 1.0
        else:
            u[0] = 0.0
        u_old = uhist[0]
        newu = u.copy()
        for i in range(1, n + 1):
            d = x[i - 1] - x[i] - 4.0
            e = d - 5.0 - h * v[i]
            de = v[i - 1] - v[i] - h * a[i]
            if mode == "acc":
                newu[i] = KP * e + KD * de
            else:
                # h du/dt = -u + kp e + kd de + u_{i-1}(t - theta)
                newu[i] = u[i] + dt / h * (-u[i] + KP * e + KD * de + u_old[i - 1])
        u = newu
        uhist.append(u.copy())
        uhist.pop(0)
        a += dt * (u - a) / TAU
        a[0] = u[0]
        v += dt * a
        x += dt * v
        vmin = np.minimum(vmin, v)
        if k % 50 == 0:
            rows.append([round(t, 2)] + [round(float(q), 3) for q in v])
    return vmin, rows


def capacity(h, speed=25.0, length=4.0, standstill=5.0):
    return 3600.0 * speed / (speed * h + length + standstill)


def example_10_1():
    print("Example 10.1  string stability")
    print(f"  ACC low frequency bound sqrt(2/kp) = {math.sqrt(2/KP):.2f} s")
    h_acc = min_stable_h(gamma_acc)
    print(f"  ACC smallest string stable time gap {h_acc:.2f} s")
    for th in (0.0, 0.1, 0.2, 0.5):
        print(f"  CACC delay {th:.1f} s: smallest string stable time gap {min_stable_h(gamma_cacc, theta=th):.2f} s")
    h_c = min_stable_h(gamma_cacc)
    for h in (0.6, 1.0, 1.5):
        print(f"  h = {h}: peak |Gamma| ACC {peak_gain(gamma_acc, h):.3f}, CACC {peak_gain(gamma_cacc, h):.3f}")
    rows_f = []
    for w in np.logspace(-2, 1, 200):
        rows_f.append([round(w, 5), round(abs(gamma_acc(w, 1.0)), 4), round(abs(gamma_acc(w, h_acc)), 4),
                       round(abs(gamma_cacc(w, 1.0)), 4), round(abs(gamma_cacc(w, 0.6)), 4)])
    write_csv("fig10_02a_data.csv", ["omega_rad_s", "acc_h1.0", "acc_h_stable", "cacc_h1.0", "cacc_h0.6"], rows_f)
    va, ra = simulate_platoon("acc", 1.0)
    vc, rc = simulate_platoon("cacc", 1.0)
    vs, _ = simulate_platoon("acc", h_acc)
    print("  speed dip of the leader 2.0 m/s; dip of each follower:")
    print("   ACC  h=1.0: " + " ".join(f"{25-x:.2f}" for x in va[1:]))
    print(f"   ACC  h={h_acc:.2f}: " + " ".join(f"{25-x:.2f}" for x in vs[1:]))
    print("   CACC h=1.0: " + " ".join(f"{25-x:.2f}" for x in vc[1:]))
    for h, lab in ((1.5, "human like 1.5 s"), (h_acc, "ACC at its stable gap"), (1.0, "ACC or CACC 1.0 s"),
                   (h_c, "CACC at its stable gap")):
        print(f"  lane capacity at 25 m/s, {lab}: {capacity(h):.0f} veh/h")
    write_csv("fig10_02b_data.csv", ["time_s"] + [f"v{i}" for i in range(9)], ra)
    write_csv("fig10_02c_data.csv", ["time_s"] + [f"v{i}" for i in range(9)], rc)


# ===========================================================================
# Example 10.2  A ring road with human drivers and automated vehicles
# ===========================================================================
RING = 260.0        # m (Sugiyama et al., 2008 used 230 m with 22 vehicles)
NVEH = 22
LVEH = 5.0
IDM = dict(v0=30.0, T=1.0, a=1.3, b=2.0, s0=2.0, delta=4)   # (ILLUSTRATIVE human parameters)
NOISE = 0.2         # acceleration noise of human drivers, m/s^2 (ILLUSTRATIVE)


def idm_acc(v, dv, s, p=IDM):
    sstar = p["s0"] + max(0.0, v * p["T"] + v * dv / (2 * math.sqrt(p["a"] * p["b"])))
    return p["a"] * (1 - (v / p["v0"]) ** p["delta"] - (sstar / max(s, 0.1)) ** 2)


def follower_stopper(v, vlead, gap, U):
    """FollowerStopper (Stern et al., 2018): commanded speed from the gap and the speed difference."""
    dv = min(vlead - v, 0.0)
    x1 = 4.5 + dv * dv / (2 * 1.5)
    x2 = 5.25 + dv * dv / (2 * 1.0)
    x3 = 6.0 + dv * dv / (2 * 0.5)
    vv = min(max(vlead, 0.0), U)
    if gap <= x1:
        return 0.0
    if gap <= x2:
        return vv * (gap - x1) / (x2 - x1)
    if gap <= x3:
        return vv + (U - vv) * (gap - x2) / (x3 - x2)
    return U


def ring(n_av, T=600.0, dt=0.1, seed=10, U=None):
    rng = np.random.default_rng(seed)
    pos = np.linspace(0, RING, NVEH, endpoint=False)
    v = np.zeros(NVEH)
    av = set(np.linspace(0, NVEH, n_av, endpoint=False).astype(int)) if n_av > 0 else set()
    steps = int(T / dt)
    speeds = []
    acc_abs = []
    log = []
    for k in range(steps):
        t = k * dt
        acc = np.zeros(NVEH)
        lead = (np.arange(NVEH) + 1) % NVEH
        gaps = (pos[lead] - pos) % RING - LVEH
        for i in range(NVEH):
            if i in av and t > 120.0:
                u_target = U if U is not None else 4.6
                vcmd = follower_stopper(v[i], v[lead[i]], gaps[i], u_target)
                acc[i] = np.clip(1.0 * (vcmd - v[i]), -3.0, 1.5)
                # never closer than a hard limit
                if gaps[i] < 2.0:
                    acc[i] = -3.0
            else:
                acc[i] = idm_acc(v[i], v[i] - v[lead[i]], gaps[i]) + NOISE * rng.normal()
        v = np.maximum(v + dt * acc, 0.0)
        pos = (pos + dt * v) % RING
        if t > 300.0:
            speeds.append(v.copy())
            acc_abs.append(np.abs(acc))
        if k % 10 == 0:
            log.append([round(t, 1), round(float(v.mean()), 3), round(float(v.std()), 3), round(float(v[0]), 3)])
    S = np.array(speeds)
    return dict(mean_speed=float(S.mean()), std=float(S.std(axis=1).mean()), min_speed=float(S.min()),
                mean_abs_acc=float(np.array(acc_abs).mean()), log=log)


def example_10_2():
    print("Example 10.2  ring road")
    base = ring(0)
    print(f"  humans only: mean speed {base['mean_speed']:.2f} m/s, speed std across vehicles {base['std']:.2f} m/s, "
          f"min speed {base['min_speed']:.2f}, mean |acc| {base['mean_abs_acc']:.3f}")
    res = {0: base}
    for n in (1, 2, 4):
        r = ring(n)
        res[n] = r
        print(f"  {n} automated: mean speed {r['mean_speed']:.2f} m/s, speed std {r['std']:.2f} m/s, "
              f"min speed {r['min_speed']:.2f}, mean |acc| {r['mean_abs_acc']:.3f}")
    rows = [[a[0], a[1], a[2], b[1], b[2]] for a, b in zip(res[0]["log"], res[1]["log"])]
    write_csv("fig10_03_data.csv", ["time_s", "mean_speed_humans", "speed_std_humans",
                                    "mean_speed_one_av", "speed_std_one_av"], rows)
    return res


# ===========================================================================
# Example 10.3  RSS safe following distance and its capacity cost
# ===========================================================================
def rss_dmin(vr, vf, rho, amax, bmin, bmax):
    d = vr * rho + 0.5 * amax * rho ** 2 + (vr + rho * amax) ** 2 / (2 * bmin) - vf ** 2 / (2 * bmax)
    return max(d, 0.0)


RSS_SETS = {
    "conservative": dict(rho=0.5, amax=2.0, bmin=4.0, bmax=8.0),
    "matched braking": dict(rho=0.5, amax=2.0, bmin=6.0, bmax=6.0),
    "human reaction": dict(rho=1.5, amax=2.0, bmin=6.0, bmax=6.0),
}


def example_10_3():
    print("Example 10.3  RSS distance")
    rows = []
    for kmh in range(10, 131, 10):
        v = kmh / 3.6
        row = [kmh]
        for name, p in RSS_SETS.items():
            d = rss_dmin(v, v, **p)
            row += [round(d, 1), round(capacity_from_d(d, v), 0)]
        row += [round(2.0 * v, 1), round(capacity_from_d(2.0 * v, v), 0)]
        rows.append(row)
    write_csv("fig10_04_data.csv", ["speed_kmh", "d_conservative", "cap_conservative", "d_matched", "cap_matched",
                                    "d_human_reaction", "cap_human_reaction", "d_two_second", "cap_two_second"], rows)
    for kmh in (50, 100):
        v = kmh / 3.6
        for name, p in RSS_SETS.items():
            d = rss_dmin(v, v, **p)
            print(f"  {kmh} km/h, {name}: d_min {d:.1f} m, time gap {d/v:.2f} s, lane capacity {capacity_from_d(d, v):.0f} veh/h")
        print(f"  {kmh} km/h, two second rule: {2*v:.1f} m, capacity {capacity_from_d(2*v, v):.0f} veh/h")
        d = {n: rss_dmin(v, v, **p) for n, p in RSS_SETS.items()}
        print(f"  {kmh} km/h, distance added to matched braking by the braking difference "
              f"{d['conservative']-d['matched braking']:.1f} m, by one more second of response "
              f"{d['human reaction']-d['matched braking']:.1f} m")
    lo, hi = 5.0, 40.0
    for _ in range(60):
        m = (lo + hi) / 2
        lo, hi = (m, hi) if rss_dmin(m, m, **RSS_SETS["conservative"]) < 2 * m else (lo, m)
    print(f"  the conservative distance exceeds the two second rule above {hi*3.6:.0f} km/h")


def capacity_from_d(d, v, length=4.5):
    return 3600.0 * v / (d + length)


# ===========================================================================
# Example 10.4  Speed past an occlusion
# ===========================================================================
B_STOP = 6.0     # m/s^2 assured braking (ILLUSTRATIVE)


def vmax_occlusion(D, rho, b=B_STOP):
    return b * (-rho + math.sqrt(rho * rho + 2 * D / b))


def example_10_4():
    print("Example 10.4  speed past a parked bus")
    for rho, lab in ((0.3, "automated, 0.3 s"), (1.5, "human, 1.5 s")):
        for D in (8.0, 12.0, 20.0, 30.0):
            print(f"  {lab}: visible distance {D:.0f} m -> max safe speed {vmax_occlusion(D, rho)*3.6:.1f} km/h")
    # travel time cost over a 40 m zone along the bus at 50 km/h nominal
    zone = 40.0
    for D in (12.0, 30.0):
        v = min(vmax_occlusion(D, 0.3), 50 / 3.6)
        print(f"  zone of {zone:.0f} m: time at 50 km/h {zone/(50/3.6):.2f} s, at safe speed (D={D:.0f} m) {zone/v:.2f} s")
    rows = [[D] + [round(vmax_occlusion(D, r) * 3.6, 2) for r in (0.1, 0.3, 1.0, 1.5)] for D in np.arange(2, 41, 1.0)]
    write_csv("fig10_05_data.csv", ["visible_distance_m", "vmax_kmh_rho0.1", "vmax_kmh_rho0.3",
                                    "vmax_kmh_rho1.0", "vmax_kmh_rho1.5"], rows)


# ===========================================================================
# Example 10.5  A learned planner behind a safety filter
# ===========================================================================
SHIELD = dict(rho=0.2, amax=1.5, bmin=5.0, bmax=8.0)   # assumptions of the filter (ILLUSTRATIVE)


def run_shield(p_bad, shield, gap_bias=0.0, hours=100.0, seed=5, dt=0.1, assumed=None):
    """Car following behind a lead vehicle that brakes hard at random (about every two minutes,
    4 to 8 m/s^2 for 3 s). The learned planner normally keeps a gap of 5 m + 1.2 s, but enters episodes
    of 4 s, at rate p_bad per hour, in which it ignores the lead vehicle and holds a mild acceleration.
    The filter checks the RSS distance on the perceived gap and brakes if the proposal would violate it.
    gap_bias: relative overestimate of the gap by perception, seen by the filter and the planner."""
    rng = np.random.default_rng(seed)
    steps = int(hours * 3600 / dt)
    collisions = interventions = 0
    vl = v = 25.0
    gap = 40.0
    lead_brake = bad = 0.0
    b_lead = 0.0
    p_step_bad = p_bad * dt / 3600.0
    r1 = rng.random(steps)
    r2 = rng.random(steps)
    r3 = rng.random(steps)
    for j in range(steps):
        if lead_brake <= 0 and r1[j] < dt / 120.0:
            lead_brake = 3.0
            b_lead = 4.0 + 4.0 * r2[j]
        if lead_brake > 0:
            al = -b_lead
            lead_brake -= dt
        else:
            al = 0.5 * (25.0 - vl)
        if bad <= 0 and r3[j] < p_step_bad:
            bad = 4.0
        perceived = gap * (1 + gap_bias)
        if bad > 0:
            prop = 0.5
            bad -= dt
        else:
            desired = 5.0 + 1.2 * v
            prop = 0.6 * (perceived - desired) / 5.0 + 0.8 * (vl - v)
        prop = float(np.clip(prop, -8.0, 2.0))
        a = prop
        if shield:
            par = assumed if assumed is not None else SHIELD
            v_next = v + dt * max(prop, 0.0)
            if perceived < rss_dmin(v_next, vl, **par) and prop > -par["bmin"]:
                a = -SHIELD["bmin"]
                interventions += 1
        vl = max(vl + dt * al, 0.0)
        v = max(v + dt * a, 0.0)
        gap += dt * (vl - v)
        if gap <= 0.0:
            collisions += 1
            gap, v, vl = 40.0, 25.0, 25.0
            lead_brake = bad = 0.0
    return collisions, interventions * dt / hours     # seconds of filter braking per hour


def run_shield_many(assumed, p_bad=6.0, vehicles=4000, hours=5.0, seed=55, dt=0.1):
    """The model of run_shield with an accurate gap, for many vehicles in parallel; returns collisions."""
    rng = np.random.default_rng(seed)
    n = vehicles
    v, vl, gap = np.full(n, 25.0), np.full(n, 25.0), np.full(n, 40.0)
    lead, bad, b_lead = np.zeros(n), np.zeros(n), np.zeros(n)
    p = assumed
    collisions = 0
    for _ in range(int(hours * 3600 / dt)):
        u = rng.random((2, n))
        start = (lead <= 0) & (u[0] < dt / 120.0)
        if start.any():
            lead[start] = 3.0
            b_lead[start] = 4.0 + 4.0 * rng.random(int(start.sum()))
        braking = lead > 0
        al = np.where(braking, -b_lead, 0.5 * (25.0 - vl))
        lead[braking] -= dt
        bad[(bad <= 0) & (u[1] < p_bad * dt / 3600.0)] = 4.0
        failing = bad > 0
        a = np.where(failing, 0.5, 0.6 * (gap - 5.0 - 1.2 * v) / 5.0 + 0.8 * (vl - v))
        bad[failing] -= dt
        a = np.minimum(np.maximum(a, -8.0), 2.0)
        vn = v + dt * np.maximum(a, 0.0)
        dmin = (vn * p["rho"] + 0.5 * p["amax"] * p["rho"] ** 2
                + (vn + p["rho"] * p["amax"]) ** 2 / (2 * p["bmin"]) - vl ** 2 / (2 * p["bmax"]))
        a = np.where((gap < dmin) & (a > -p["bmin"]), -p["bmin"], a)
        vl = np.maximum(vl + dt * al, 0.0)
        v = np.maximum(v + dt * a, 0.0)
        gap = gap + dt * (vl - v)
        hit = gap <= 0.0
        if hit.any():
            collisions += int(hit.sum())
            gap[hit], v[hit], vl[hit], lead[hit], bad[hit] = 40.0, 25.0, 25.0, 0.0, 0.0
    return collisions


def example_10_5(hours=50.0):
    print(f"Example 10.5  learned planner behind a safety filter ({hours:.0f} simulated hours each)")
    for p_bad in (0.0, 6.0):
        c0, _ = run_shield(p_bad, False, hours=hours)
        c1, i1 = run_shield(p_bad, True, hours=hours)
        print(f"  unsafe episodes {p_bad:.0f} per hour: collisions without filter {c0}, with filter {c1}, "
              f"filter active {i1:.1f} s per hour")
    rows = []
    for bias in (0.0, 0.2, 0.4, 0.6):
        c, i = run_shield(6.0, True, gap_bias=bias, hours=hours)
        rows.append([bias, c, round(i, 1)])
        print(f"  gap overestimated by {bias*100:.0f}%: collisions {c}, filter active {i:.1f} s per hour")
    wrong = dict(SHIELD)
    wrong["bmax"] = 5.0
    c, i = run_shield(6.0, True, hours=hours, assumed=wrong)
    print(f"  filter assumes the lead brakes at most 5 m/s^2 (true up to 8): collisions {c}, filter active {i:.1f} s per hour")
    for lab, par in (("correct", SHIELD), ("wrong", wrong)):
        print(f"  20000 simulated hours, filter with the {lab} assumption: collisions {run_shield_many(par)}")
    write_csv("fig10_06_data.csv", ["gap_overestimate", "collisions_per_50h", "filter_seconds_per_h"], rows)


# ===========================================================================
# Example 10.6  Miles needed to demonstrate safety
# ===========================================================================
BENCH = {   # human benchmark rates per million miles
    "fatal": 1.09e-2,          # PUBLISHED: 1.09 per 100 million miles (Kalra & Paddock, 2016)
    "serious injury": 0.22,    # PUBLISHED: Waymo safety hub benchmark, all locations
    "any injury": 3.90,        # PUBLISHED: Waymo safety hub benchmark, all locations
}


def poisson_upper(k, alpha=0.05):
    """One sided upper confidence bound for a Poisson mean with k observed events: half the chi square
    quantile with 2k + 2 degrees of freedom. The formula extends to an expected number k that is not whole."""
    return float(gammaincinv(k + 1.0, 1.0 - alpha))


def miles_needed(rate_h, reduction, alpha=0.05):
    """Exposure (million miles) at which the upper bound equals rate_h, when the fleet's true rate is
    (1 - reduction) rate_h and the expected number of events is observed."""
    r = (1 - reduction) * rate_h
    lo, hi = 1e-6, 1e5
    for _ in range(200):
        m = (lo + hi) / 2
        lo, hi = (lo, m) if poisson_upper(r * m, alpha) / m < rate_h else (m, hi)
    return hi


def example_10_6():
    print("Example 10.6  miles to demonstrate safety")
    print(f"  zero fatalities, 95% confidence below 1.09 per 100M miles: {-math.log(0.05)/1.09e-8/1e6:.0f} million miles")
    rows = []
    for red in (0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9):
        row = [red]
        for name, rate in BENCH.items():
            mm = miles_needed(rate, red)
            row.append(round(mm, 2))
        rows.append(row)
        print(f"  reduction {round(red*100)}% ({(1-red)*BENCH['fatal']*row[1]:.1f} events expected): " + ", ".join(f"{n} {v:.1f} million miles" for n, v in zip(BENCH, row[1:])))
    write_csv("fig10_07_data.csv", ["true_reduction"] + [f"million_miles_{k.replace(' ', '_')}" for k in BENCH], rows)


if __name__ == "__main__":
    example_10_1()
    print()
    example_10_2()
    print()
    example_10_3()
    print()
    example_10_4()
    print()
    example_10_5()
    print()
    example_10_6()
