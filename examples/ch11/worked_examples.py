"""Chapter 11 worked examples: reproduces every number printed in Examples 11.1 to 11.6.

Run:  python3 worked_examples.py
Requires numpy and scipy. Writes CSV data for the data figures of Chapter 11.

Parameters marked PUBLISHED are taken from the cited source; parameters marked
ILLUSTRATIVE are stated assumptions varied in the exercises.
"""
import csv
import math

import numpy as np
from scipy.optimize import linear_sum_assignment, brentq


def write_csv(name, header, rows):
    with open(name, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


# ===========================================================================
# Example 11.1  Bus bunching and holding control
# ===========================================================================
H = 360.0          # scheduled headway (s) (ILLUSTRATIVE)
NS = 30            # stops on the line (ILLUSTRATIVE)
NB = 40            # buses dispatched in the period (ILLUSTRATIVE)
LAM = 1.5 / 60     # passenger arrivals per stop (pax/s) (ILLUSTRATIVE)
BT = 3.0           # boarding time per passenger (s) (ILLUSTRATIVE)
C0 = 5.0           # fixed dwell time per stop (s) (ILLUSTRATIVE)
TT = 60.0          # scheduled running time between stops (s) (ILLUSTRATIVE)
CVT = 0.15         # coefficient of variation of running time (ILLUSTRATIVE)
DISP_SD = 30.0     # standard deviation of dispatch error at the terminal (s)
K_CP = 3           # a control point every K_CP stops
F_GAIN = 0.5       # headway holding gain: hold half the shortfall
WARM = 5           # buses discarded as warm up
BETA = LAM * BT    # dwell seconds per second of headway

SCENARIOS = {
    "A": dict(drift=0.0, pdis=0.0),    # calibrated schedule, no disruptions
    "B": dict(drift=0.10, pdis=0.01),  # running times 10% above schedule, disruptions
}
STRATEGIES = [
    ("No control", "none", 0.0),
    ("Schedule, 20 s slack", "schedule", 20.0),
    ("Schedule, 40 s slack", "schedule", 40.0),
    ("Headway, 20 s slack", "headway", 20.0),
]


def bus_line(mode, D, drift, pdis, seed, keep=False):
    rng = np.random.default_rng(seed)
    cps = list(range(K_CP, NS, K_CP))
    a = np.zeros((NB, NS))
    d = np.zeros((NB, NS))
    disp = np.arange(NB) * H + rng.normal(0, DISP_SD, NB)
    disp[0] = 0.0
    mean_dwell = C0 + BETA * H
    sig = math.sqrt(math.log(1 + CVT ** 2))
    mu = math.log(TT * (1 + drift)) - sig ** 2 / 2
    for n in range(NB):
        for s in range(NS):
            if s == 0:
                arr = disp[n]
            else:
                arr = d[n, s - 1] + rng.lognormal(mu, sig)
                if rng.random() < pdis:
                    arr += rng.uniform(120, 240)      # a disruption of 2 to 4 min
            if n > 0:
                arr = max(arr, a[n - 1, s] + 1.0)     # no overtaking
            a[n, s] = arr
            prev_dep = d[n - 1, s] if n > 0 else arr - H
            dep = arr + C0 + BT * LAM * max(arr - prev_dep, 0.0)
            if s in cps and mode != "none":
                if mode == "schedule":
                    sched = n * H + s * (TT + mean_dwell) + D * (cps.index(s) + 1)
                    dep = max(dep, sched)
                else:
                    h = arr - a[n - 1, s] if n > 0 else H
                    dep += max(0.0, D + F_GAIN * (H - h))
            if n > 0:
                dep = max(dep, d[n - 1, s])
            d[n, s] = dep
    hw = np.diff(a[WARM:], axis=0)
    cv = hw.std(axis=0) / hw.mean(axis=0)
    bunched = float((hw[:, -1] < 0.25 * H).mean())
    wait = float(np.mean([(hw[:, s] ** 2).sum() / (2 * hw[:, s].sum()) for s in range(NS)]) / 60)
    trip = float((a[WARM:, -1] - a[WARM:, 0]).mean() / 60)
    if keep:
        return a, cv
    return cv, bunched, wait, trip


def headway_gain(k, f, beta=BETA, n=4000):
    w = np.linspace(1e-4, math.pi, n)
    u = 1 - np.exp(-1j * w)
    return float((np.abs(1 + beta * u) ** k * np.abs(1 - f * u)).max())


def example_11_1():
    print("=" * 72)
    print("Example 11.1  Bus bunching and holding control")
    print(f"beta = lambda b = {BETA:.3f}; growth of alternating deviations per stop 1+2beta = {1+2*BETA:.3f}")
    print(f"growth over {NS-1} stops without control (alternating mode): {(1+2*BETA)**(NS-1):.1f}")
    kmax = 1 / (4 * BETA * (1 + BETA))
    print(f"Proposition 11.1(b): f=1/2 stable iff 4 k beta (1+beta) <= 1, i.e. k <= {kmax:.2f}")
    for k in (1, 3, 4, 5):
        print(f"  k={k}: max gain per control segment with f=1/2: {headway_gain(k, 0.5):.3f}")
    reps = 40
    results = {}
    for sc, par in SCENARIOS.items():
        print(f"Scenario {sc}: drift {par['drift']:.0%}, disruption probability per link {par['pdis']:.0%}")
        for name, mode, D in STRATEGIES:
            r = [bus_line(mode, D, par["drift"], par["pdis"], seed) for seed in range(reps)]
            cv_end = np.mean([x[0][-1] for x in r])
            bunched = np.mean([x[1] for x in r])
            wait = np.mean([x[2] for x in r])
            trip = np.mean([x[3] for x in r])
            cv_prof = np.mean([x[0] for x in r], axis=0)
            results[(sc, name)] = (cv_end, bunched, wait, trip, cv_prof)
            print(f"  {name:22s} CV at last stop {cv_end:5.2f} | bunched {bunched:5.1%} | "
                  f"mean wait {wait:4.2f} min | trip time {trip:5.1f} min")
    ideal = H / 2 / 60
    print(f"  wait with perfectly regular headways: {ideal:.2f} min")
    # figure data: headway CV along the line, scenario B
    rows = []
    for s in range(NS):
        rows.append([s + 1] + [round(float(results[("B", nm)][4][s]), 4) for nm, _, _ in STRATEGIES])
    write_csv("fig11_03_data.csv", ["stop"] + [nm for nm, _, _ in STRATEGIES], rows)
    # figure data: trajectories, scenario B, one replication
    rows = []
    for name, mode, D in (STRATEGIES[0], STRATEGIES[3]):
        a, _ = bus_line(mode, D, 0.10, 0.01, seed=3, keep=True)
        for n in range(10, 22):
            for s in range(NS):
                rows.append([name, n, s + 1, round(a[n, s] / 60, 3)])
    write_csv("fig11_02_data.csv", ["strategy", "bus", "stop", "arrival_min"], rows)
    return results


# ===========================================================================
# Examples 11.2 to 11.4  Ride hailing: matching, rebalancing, fleet size
# ===========================================================================
L = 8.0             # side of the square city (km) (ILLUSTRATIVE)
AREA = L * L
SPEED = 20 / 60     # km per min (ILLUSTRATIVE)
DT = 1 / 6          # simulation step (min) = 10 s
PATIENCE = 5.0      # min a request waits for a match before cancelling (ILLUSTRATIVE)
CAP = 15.0          # maximum pickup time accepted (min) (ILLUSTRATIVE)
FLEET = 200         # vehicles (ILLUSTRATIVE)
T_SIM, T_WARM = 240.0, 60.0
CENTRE = (2.0, 6.0)  # the centre zone is [2,6] x [2,6]
P_ORIG_CENTRE, P_DEST_CENTRE = 0.3, 0.7   # morning peak (ILLUSTRATIVE)


def in_centre(p):
    return CENTRE[0] <= p[0] <= CENTRE[1] and CENTRE[0] <= p[1] <= CENTRE[1]


def sample_points(rng, m, p_centre):
    out = np.empty((m, 2))
    for i in range(m):
        if rng.random() < p_centre:
            out[i] = rng.uniform(CENTRE[0], CENTRE[1], 2)
        else:
            while True:
                p = rng.uniform(0, L, 2)
                if not in_centre(p):
                    break
            out[i] = p
    return out


def cell_of(P):
    return np.clip((P[:, 0] // 2).astype(int), 0, 3) * 4 + np.clip((P[:, 1] // 2).astype(int), 0, 3)


CELL_SHARE = np.array([(P_ORIG_CENTRE / 4 if (1 <= i // 4 <= 2 and 1 <= i % 4 <= 2)
                        else (1 - P_ORIG_CENTRE) / 12) for i in range(16)])


def ride_sim(lam, policy="greedy", batch=0.5, asym=False, alpha=0.0, seed=1,
             fleet=FLEET, reb_every=2.0):
    """Simulate a ride hailing fleet. Returns a dictionary of measures.

    policy: 'greedy' (first come first served, nearest idle vehicle) or 'batch'
    (optimal assignment every `batch` minutes). alpha: rebalancing intensity,
    the share of the gap between current and target idle supply closed each round.
    """
    rng = np.random.default_rng(seed)
    vpos = rng.uniform(0, L, (fleet, 2))
    vdest = vpos.copy()
    vfree = np.zeros(fleet)
    queue, rec = [], []
    pickup_km = reb_km = 0.0
    idle_log = []
    t, next_batch, next_reb = 0.0, 0.0, 0.0

    def dispatch(v, q, pick):
        nonlocal pickup_km
        trip = np.abs(q[2] - q[1]).sum() / SPEED
        vfree[v] = t + pick + trip
        vdest[v] = q[2]
        if q[0] >= T_WARM:
            rec.append((q[0], t + pick, q[1], pick))
            pickup_km += pick * SPEED

    while t < T_SIM:
        n = rng.poisson(lam * DT)
        if n:
            if asym:
                o = sample_points(rng, n, P_ORIG_CENTRE)
                dd = sample_points(rng, n, P_DEST_CENTRE)
            else:
                o, dd = rng.uniform(0, L, (n, 2)), rng.uniform(0, L, (n, 2))
            for i in range(n):
                queue.append([t, o[i], dd[i]])
        idle = np.where(vfree <= t)[0]
        vpos[idle] = vdest[idle]
        if t >= T_WARM:
            idle_log.append(len(idle))
        kept = []
        for q in queue:
            if t - q[0] > PATIENCE:
                if q[0] >= T_WARM:
                    rec.append((q[0], None, q[1], None))
            else:
                kept.append(q)
        queue = kept
        if queue and len(idle):
            if policy == "greedy":
                avail = list(idle)
                rest = []
                for q in queue:
                    if not avail:
                        rest.append(q)
                        continue
                    dist = np.abs(vpos[avail] - q[1]).sum(1)
                    j = int(np.argmin(dist))
                    if dist[j] / SPEED > CAP:
                        rest.append(q)
                        continue
                    v = avail.pop(j)
                    dispatch(v, q, dist[j] / SPEED)
                queue = rest
            elif t >= next_batch - 1e-9:
                O = np.array([q[1] for q in queue])
                C = np.abs(O[:, None, :] - vpos[idle][None, :, :]).sum(2) / SPEED
                Cc = np.where(C > CAP, 1e6, C)
                r, c = linear_sum_assignment(Cc)
                done = set()
                for i, j in zip(r, c):
                    if Cc[i, j] < 1e6:
                        dispatch(idle[j], queue[i], C[i, j])
                        done.add(i)
                queue = [q for i, q in enumerate(queue) if i not in done]
        if policy == "batch" and t >= next_batch - 1e-9:
            next_batch += batch
        if alpha > 0 and t >= next_reb - 1e-9:
            next_reb += reb_every
            idle = np.where(vfree <= t)[0]
            if len(idle):
                ci = cell_of(vpos[idle])
                cnt = np.bincount(ci, minlength=16)
                target = cnt + alpha * (CELL_SHARE * len(idle) - cnt)
                target = np.floor(target + 0.5).astype(int)
                surplus, slots = [], []
                for c in range(16):
                    if cnt[c] > target[c]:
                        surplus += list(idle[ci == c][: cnt[c] - target[c]])
                    elif cnt[c] < target[c]:
                        slots += [((c // 4) * 2 + 1, (c % 4) * 2 + 1)] * (target[c] - cnt[c])
                if surplus and slots:
                    S = np.array(slots, float)
                    C = np.abs(vpos[surplus][:, None, :] - S[None, :, :]).sum(2)
                    r, c = linear_sum_assignment(C)
                    for i, j in zip(r, c):
                        v = surplus[i]
                        vfree[v] = t + C[i, j] / SPEED
                        vdest[v] = S[j]
                        if t >= T_WARM:
                            reb_km += C[i, j]
        t += DT
    served = [x for x in rec if x[1] is not None]
    out = dict(
        served=len(served) / len(rec),
        wait=float(np.mean([x[1] - x[0] for x in served])),
        pickup=float(np.mean([x[3] for x in served])),
        idle=float(np.mean(idle_log)),
        pickup_km_trip=pickup_km / len(served),
        reb_km_trip=reb_km / len(served),
    )
    if asym:
        for label, flag in (("centre", True), ("periphery", False)):
            rr = [x for x in rec if in_centre(x[2]) == flag]
            ss = [x for x in rr if x[1] is not None]
            out[f"served_{label}"] = len(ss) / len(rr)
            out[f"wait_{label}"] = float(np.mean([x[1] - x[0] for x in ss]))
    return out


def mean_runs(reps=4, **kw):
    runs = [ride_sim(seed=s, **kw) for s in range(reps)]
    return {k: float(np.mean([r[k] for r in runs])) for k in runs[0]}


def example_11_2():
    print("=" * 72)
    print("Example 11.2  Greedy against batch matching")
    trip_min = 2 * L / 3 / SPEED
    print(f"mean trip length {2*L/3:.2f} km, {trip_min:.1f} min; rough capacity {FLEET/(trip_min+2):.1f} requests/min")
    rows = []
    out = {}
    for lam in (6, 7, 8, 8.5, 9, 9.5, 10):
        g = mean_runs(lam=lam, policy="greedy")
        b = mean_runs(lam=lam, policy="batch", batch=0.5)
        out[lam] = (g, b)
        rows.append([lam, round(g["pickup"], 3), round(b["pickup"], 3), round(g["wait"], 3),
                     round(b["wait"], 3), round(g["served"], 4), round(b["served"], 4)])
        if lam in (6, 9, 10):
            print(f"  demand {lam:4.1f}/min | greedy: pickup {g['pickup']:4.2f} min, wait {g['wait']:5.2f} min, "
                  f"served {g['served']:5.1%} | batch: pickup {b['pickup']:4.2f} min, wait {b['wait']:5.2f} min, "
                  f"served {b['served']:5.1%}")
    b60 = mean_runs(lam=9, policy="batch", batch=1.0)
    print(f"  demand 9/min, batch every 60 s: pickup {b60['pickup']:.2f} min, wait {b60['wait']:.2f} min, served {b60['served']:.1%}")
    write_csv("fig11_04_data.csv", ["demand_per_min", "pickup_greedy", "pickup_batch", "wait_greedy",
                                    "wait_batch", "served_greedy", "served_batch"], rows)
    return out


def example_11_3():
    print("=" * 72)
    print("Example 11.3  Rebalancing idle vehicles under directional demand")
    lam = 7.0
    rows = []
    for alpha in (0.0, 0.25, 0.5, 1.0):
        r = mean_runs(lam=lam, policy="batch", asym=True, alpha=alpha)
        empty = r["pickup_km_trip"] + r["reb_km_trip"]
        rows.append([alpha, round(r["wait_centre"], 3), round(r["wait_periphery"], 3),
                     round(r["pickup_km_trip"], 3), round(r["reb_km_trip"], 3), round(empty, 3)])
        print(f"  alpha {alpha:4.2f}: wait centre {r['wait_centre']:4.2f} min, periphery {r['wait_periphery']:4.2f} min; "
              f"empty km per trip: pickup {r['pickup_km_trip']:4.2f} + rebalancing {r['reb_km_trip']:4.2f} = {empty:4.2f}")
    write_csv("fig11_05_data.csv", ["alpha", "wait_centre", "wait_periphery", "pickup_km_trip",
                                    "rebalancing_km_trip", "empty_km_trip"], rows)


C_L1 = math.sqrt(math.pi / 8)   # mean L1 distance to nearest point of a unit density Poisson field


def fleet_needed(lam, ts, W, c=C_L1, area=AREA, v=SPEED, r=1.0):
    """Proposition 11.2: vehicles needed to serve lam requests/min with mean pickup W."""
    idle = area * c ** 2 / (v ** 2 * W ** 2)
    return lam * (r * ts + W) + idle, idle


def example_11_4():
    print("=" * 72)
    print("Example 11.4  Fleet size, waiting time and pooling")
    ts = 2 * L / 3 / SPEED
    lam = 8.0
    # check the formula against the simulator of Example 11.2
    sim = mean_runs(lam=lam, policy="batch")
    c_eff = sim["pickup"] * SPEED * math.sqrt(sim["idle"] / AREA)
    print(f"theoretical constant c = {C_L1:.3f}; simulation (demand {lam}/min): mean idle {sim['idle']:.1f}, "
          f"pickup {sim['pickup']:.2f} min, effective c = {c_eff:.3f}")
    Wth = brentq(lambda W: fleet_needed(lam, ts, W)[0] - FLEET, 0.3, 3.8)
    print(f"formula with theoretical c predicts pickup {Wth:.2f} min for {FLEET} vehicles")
    rows = []
    for W in np.round(np.arange(1.0, 12.01, 0.25), 2):
        n_solo, _ = fleet_needed(lam, ts, W, c=c_eff)
        n_pool, _ = fleet_needed(lam, ts, W, c=c_eff, r=0.7)
        rows.append([W, round(n_solo, 1), round(n_pool, 1)])
    write_csv("fig11_06_data.csv", ["pickup_min", "fleet_solo", "fleet_pooled"], rows)
    for W in (2.0, 3.0, 5.0):
        n_solo, idle = fleet_needed(lam, ts, W, c=c_eff)
        n_pool, _ = fleet_needed(lam, ts, W, c=c_eff, r=0.7)
        print(f"  target pickup {W:.0f} min: solo fleet {n_solo:5.0f} (idle {idle:4.0f}, busy {lam*(ts+W):4.0f}); "
              f"pooled (r=0.7) {n_pool:5.0f}")
    Wstar = (2 * AREA * c_eff ** 2 / (lam * SPEED ** 2)) ** (1 / 3)
    nmin = fleet_needed(lam, ts, Wstar, c=c_eff)[0]
    print(f"  fleet is smallest at W* = {Wstar:.2f} min, N_min = {nmin:.0f}; fewer vehicles cannot serve {lam}/min")
    # two steady states for a fleet of 190
    f = lambda W: fleet_needed(lam, ts, W, c=c_eff)[0] - 190
    w1, w2 = brentq(f, 0.5, Wstar), brentq(f, Wstar, 30)
    print(f"  a fleet of 190 has two steady states: pickup {w1:.2f} min and {w2:.2f} min")
    for lam2 in (9.0, 10.0):
        Ws2 = (2 * AREA * c_eff ** 2 / (lam2 * SPEED ** 2)) ** (1 / 3)
        print(f"  demand {lam2:.0f}/min: W* = {Ws2:.2f} min, N_min = {fleet_needed(lam2, ts, Ws2, c=c_eff)[0]:.0f}")
    pool_detour = 0.25
    print(f"  pooled riders: in-vehicle time {ts:.1f} min becomes {ts*(1+pool_detour):.1f} min with a 25% detour")


# ===========================================================================
# Example 11.5  Fixed route against demand responsive feeder service
# ===========================================================================
ZONE_A = 8.0          # km2: a 4 km by 2 km zone with the station at one end (ILLUSTRATIVE)
V_BUS = 20 / 60       # km per min
C_BUS = 70.0          # $ per vehicle hour, fixed route bus (ILLUSTRATIVE)
C_DRT = 50.0          # $ per vehicle hour, demand responsive van (ILLUSTRATIVE)
VOT = 12.0            # $ per hour of in-vehicle time (ILLUSTRATIVE)
W_WALK, W_WAIT = 2.0, 1.5   # weights on walking and waiting time (ILLUSTRATIVE, cf. Wardman 2004)
FR_CYCLE = 8 / V_BUS + 4.0  # round trip 8 km plus 4 min layover (min)
FR_WALK = 0.6 / (4.5 / 60)  # 0.6 km at 4.5 km/h (min)
FR_RIDE = 2.0 / V_BUS + 1.0  # mean 2 km on board plus stops (min)
H_MIN, H_MAX = 5.0, 60.0
DRT_D0 = 2.0          # km added to each tour for the approach to the station (ILLUSTRATIVE)
W_HOME = 1.0          # weight on waiting at home for a booked pickup (ILLUSTRATIVE)
TSP_K = 0.9           # tour constant on a street grid, about 0.7124 x 4/pi (BHH)
DRT_STOP = 0.5        # min per pickup
DRT_CAPACITY = 8


def fr_cost(dens):
    lam = dens * ZONE_A / 60          # pax per min
    if lam <= 0:
        return math.inf, None
    best = None
    for buses in range(1, 12):
        Hh = FR_CYCLE / buses
        if Hh < H_MIN - 1e-9 or Hh > H_MAX + 1e-9:
            continue
        op = C_BUS * buses                       # $ per hour
        user_min = W_WALK * FR_WALK + W_WAIT * Hh / 2 + FR_RIDE
        tot = op + lam * 60 * user_min / 60 * VOT
        if best is None or tot < best[0]:
            best = (tot, buses, Hh, user_min)
    tot, buses, Hh, user_min = best
    return tot / (lam * 60), dict(buses=buses, headway=Hh, user_min=user_min)


def drt_tour(m):
    return (DRT_D0 + TSP_K * math.sqrt(max(m, 1e-9) * ZONE_A)) / V_BUS + DRT_STOP * m


def drt_cost(dens):
    lam = dens * ZONE_A / 60
    best = None
    for N in range(1, 40):
        # passengers per tour m solves m N = lam T(m)
        g = lambda m: m * N - lam * drt_tour(m)
        if g(DRT_CAPACITY) < 0:
            continue          # this fleet cannot carry the demand
        m = brentq(g, 1e-9, DRT_CAPACITY)
        T = drt_tour(m)
        ht = T / N                     # time between tour departures
        user_min = W_HOME * (ht / 2 + T / 2) + T / 2
        tot = C_DRT * N + lam * 60 * user_min / 60 * VOT
        if best is None or tot < best[0]:
            best = (tot, N, m, T, user_min)
    tot, N, m, T, user_min = best
    return tot / (lam * 60), dict(vans=N, per_tour=m, tour=T, user_min=user_min)


HOURLY = [(5, 2), (6, 8), (7, 25), (8, 25), (9, 8), (10, 4), (11, 4), (12, 5), (13, 4), (14, 4),
          (15, 8), (16, 20), (17, 25), (18, 12), (19, 5), (20, 3), (21, 2), (22, 1)]  # pax/h/km2 (ILLUSTRATIVE)


def example_11_5():
    print("=" * 72)
    print("Example 11.5  Fixed route against demand responsive service")
    rows = []
    for dens in np.round(np.arange(0.5, 60.01, 0.5), 2):
        rows.append([dens, round(fr_cost(dens)[0], 3), round(drt_cost(dens)[0], 3)])
    write_csv("fig11_07_data.csv", ["density_pax_h_km2", "cost_fixed_route", "cost_demand_responsive"], rows)
    for dens in (2, 4, 8, 15, 40):
        cf, df = fr_cost(dens)
        cd, dd = drt_cost(dens)
        print(f"  density {dens:3d} pax/h/km2: fixed route ${cf:5.2f}/pax ({df['buses']} buses, headway {df['headway']:.0f} min) | "
              f"demand responsive ${cd:5.2f}/pax ({dd['vans']} vans, {dd['per_tour']:.1f} pax per tour, tour {dd['tour']:.0f} min)")
        print(f"        weighted user minutes: fixed {df['user_min']:.1f}, responsive {dd['user_min']:.1f}")
    # exact crossover
    fn = lambda x: fr_cost(x)[0] - drt_cost(x)[0]
    xs = np.arange(1, 60, 0.25)
    vals = [fn(x) for x in xs]
    xc = None
    for i in range(len(xs) - 1):
        if vals[i] > 0 >= vals[i + 1]:
            xc = xs[i + 1]
            break
    print(f"  crossover: fixed route cheaper from about {xc:.2f} pax/h/km2")
    ms = np.linspace(0.05, DRT_CAPACITY, 4000)
    gm = [drt_tour(m) * (C_DRT / 60 / m + VOT / 60 * (1 + W_HOME) / 2) for m in ms]
    i = int(np.argmin(gm))
    fr_limit = VOT / 60 * (W_WALK * FR_WALK + FR_RIDE)
    print(f"  Proposition 11.3: demand responsive floor F_D = ${gm[i]:.2f} at m = {ms[i]:.1f}; "
          f"fixed route limit ${fr_limit:.2f}")
    # daily plan by period: switch only at published period boundaries
    periods = [(5, 6), (6, 9), (9, 15), (15, 19), (19, 23)]
    tot = {"Fixed route all day": 0.0, "Demand responsive all day": 0.0, "Switching by period": 0.0}
    plan = []
    for a, b in periods:
        hrs = [d for h, d in HOURLY if a <= h < b]
        cfr = sum(fr_cost(d)[0] * d * ZONE_A for d in hrs)
        cdr = sum(drt_cost(d)[0] * d * ZONE_A for d in hrs)
        tot["Fixed route all day"] += cfr
        tot["Demand responsive all day"] += cdr
        tot["Switching by period"] += min(cfr, cdr)
        plan.append((a, b, "fixed" if cfr < cdr else "responsive"))
        print(f"  period {a:2d}-{b:2d} h: fixed route ${cfr:6.0f}, demand responsive ${cdr:6.0f} "
              f"({cdr/cfr - 1:+.1%})")
    pax = sum(d * ZONE_A for _, d in HOURLY)
    print(f"  daily passengers {pax:.0f}; plan: " + ", ".join(f"{a}-{b} {m}" for a, b, m in plan))
    for k, v in tot.items():
        print(f"  {k:26s} total social cost ${v:7.0f}  (${v/pax:4.2f} per passenger)")
    base = tot["Fixed route all day"]
    print(f"  switching saves {1 - tot['Switching by period']/base:.1%} against fixed route all day")


# ===========================================================================
# Example 11.6  A language model trip planner with a routing tool and checks
# ===========================================================================
P_NOTOOL_WRONG = 0.30   # itinerary infeasible when composed without a tool (ILLUSTRATIVE)
ERR = {                  # per attempt, with the routing tool (ILLUSTRATIVE)
    "wrong stop resolved": 0.04,
    "wrong date or time": 0.05,
    "step free omitted": 0.06 * 0.30,   # 6% of the 30% of requests that need step free access
    "disrupted leg": 0.08 * 0.50,       # 8% of trips meet an alert; half the plans become infeasible
    "misreported output": 0.02,
}
DETECT = {               # detection probability of each check for each error (ILLUSTRATIVE)
    "replay": {"misreported output": 0.98},
    "constraints": {"wrong date or time": 0.80, "step free omitted": 0.90},
    "alerts": {"disrupted leg": 0.90},
    "confirm": {"wrong stop resolved": 0.70},
}
LEVELS = [
    ("No tool", None),
    ("Tool only", []),
    ("+ replay check", ["replay"]),
    ("+ constraint check", ["replay", "constraints"]),
    ("+ alert check", ["replay", "constraints", "alerts"]),
    ("+ stop confirmation", ["replay", "constraints", "alerts", "confirm"]),
]
RETRIES = 2


def planner_attempt(rng, checks):
    """Return (error or None, detected)."""
    u = rng.random()
    acc = 0.0
    err = None
    for k, p in ERR.items():
        acc += p
        if u < acc:
            err = k
            break
    if err is None:
        return None, False
    for c in checks:
        if rng.random() < DETECT[c].get(err, 0.0):
            return err, True
    return err, False


def example_11_6(n=200_000, seed=11):
    print("=" * 72)
    print("Example 11.6  Trip planner with a routing tool and layered checks")
    rng = np.random.default_rng(seed)
    p_err = sum(ERR.values())
    print(f"per attempt error rate with the tool: {p_err:.1%} (" +
          ", ".join(f"{k} {v:.1%}" for k, v in ERR.items()) + ")")
    rows = []
    for name, checks in LEVELS:
        if checks is None:
            wrong = rng.random(n) < P_NOTOOL_WRONG
            print(f"  {name:22s} wrong itinerary delivered {wrong.mean():5.1%}")
            rows.append([name, round(wrong.mean(), 4), 0.0] + [0.0] * len(ERR))
            continue
        delivered = {k: 0 for k in ERR}
        escalated = attempts = 0
        for _ in range(n):
            for att in range(RETRIES + 1):
                attempts += 1
                err, det = planner_attempt(rng, checks)
                if not det:
                    if err is not None:
                        delivered[err] += 1
                    break
                if att == RETRIES:
                    escalated += 1
        wrong = sum(delivered.values()) / n
        rows.append([name, round(wrong, 4), round(escalated / n, 4)] + [round(delivered[k] / n, 4) for k in ERR])
        detail = ", ".join(f"{k} {delivered[k]/n:.1%}" for k in ERR if delivered[k])
        print(f"  {name:22s} wrong itinerary delivered {wrong:5.1%} | escalated {escalated/n:5.2%} | "
              f"attempts per task {attempts/n:4.2f} | residual: {detail}")
    write_csv("fig11_08_data.csv", ["level", "wrong_delivered", "escalated"] + list(ERR), rows)


if __name__ == "__main__":
    example_11_1()
    example_11_2()
    example_11_3()
    example_11_4()
    example_11_5()
    example_11_6()
