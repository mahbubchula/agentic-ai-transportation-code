"""Chapter 12 worked examples: reproduces every number printed in Examples 12.1 to 12.6.

Run:  python3 worked_examples.py
Requires numpy and scipy. Writes CSV data for the data figures of Chapter 12.
All parameters are ILLUSTRATIVE unless marked PUBLISHED.
"""
import csv
import itertools
import math

import numpy as np
from scipy.stats import norm


def write_csv(name, header, rows):
    with open(name, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


# ===========================================================================
# Example 12.1  Just in time arrival
# ===========================================================================
DIST = 1200.0       # nautical miles to the pilot station
V0 = 18.0           # design speed (knots)
F0 = 2.5            # main engine fuel at design speed (t/h), 60 t/day
AUX = 0.125         # auxiliary fuel at anchor (t/h), 3 t/day
VMIN, VMAX = 12.0, 18.0
PRICE = 600.0       # $ per tonne of fuel
LATE = 4000.0       # $ per hour of arrival after the berth time
MU_B = 76.0         # expected berth time (h from now)


def voyage_fuel(T):
    v = DIST / T
    return F0 * DIST * v ** 2 / V0 ** 3


def jit_cost(T, mu, sigma):
    fuel = voyage_fuel(T)
    if sigma == 0:
        wait, late = max(mu - T, 0.0), max(T - mu, 0.0)
    else:
        z = (mu - T) / sigma
        wait = sigma * (norm.pdf(z) + z * norm.cdf(z))          # E[(B - T)+]
        late = wait - (mu - T)                                  # E[(T - B)+]
    return PRICE * (fuel + AUX * wait) + LATE * late, fuel, wait, late


def best_T(mu, sigma):
    grid = np.arange(DIST / VMAX, DIST / VMIN + 1e-9, 0.01)
    costs = [jit_cost(T, mu, sigma)[0] for T in grid]
    return float(grid[int(np.argmin(costs))])


def example_12_1():
    print("=" * 72)
    print("Example 12.1  Just in time arrival")
    for v in (18, 16, 15, 14, 12):
        T = DIST / v
        print(f"  speed {v:2d} kn: voyage {T:5.1f} h, fuel {voyage_fuel(T):6.1f} t "
              f"({voyage_fuel(T)/voyage_fuel(DIST/V0):.0%} of full speed)")
    rows_curve = []
    Tfast = DIST / VMAX
    for label, sigma, T in [("Sail fast then wait", 6.0, Tfast)] + \
            [(f"JIT, sigma {s:g} h", s, best_T(MU_B, s)) for s in (0.0, 2.0, 6.0, 12.0)] + \
            [("JIT aiming at the mean, sigma 6 h", 6.0, MU_B)]:
        c, fuel, wait, late = jit_cost(T, MU_B, sigma)
        fast = jit_cost(Tfast, MU_B, sigma)[0]
        print(f"  {label:34s} target {T:5.1f} h ({DIST/T:4.1f} kn): fuel {fuel:6.1f} t, wait {wait:5.2f} h, "
              f"late {late:5.2f} h, cost ${c:8.0f} (saving {1 - c/fast:5.1%} vs sail fast)")
    for s in (0.0, 2.0, 6.0, 12.0):
        T = best_T(MU_B, s)
        if s > 0:
            m = 2 * F0 * DIST ** 3 / (V0 ** 3 * T ** 3)
            crit = (PRICE * AUX + PRICE * m) / (PRICE * AUX + LATE)
            print(f"  sigma {s:4.1f}: P(B <= T*) = {norm.cdf((T - MU_B)/s):.3f}; "
                  f"Proposition 12.1 fractile = {crit:.3f}")
    for T in np.arange(DIST / VMAX, DIST / VMIN + 1e-9, 0.5):
        rows_curve.append([round(T, 2)] + [round(jit_cost(T, MU_B, s)[0], 1) for s in (0.0, 2.0, 6.0, 12.0)])
    write_csv("fig12_03_data.csv", ["target_h", "cost_sigma0", "cost_sigma2", "cost_sigma6", "cost_sigma12"], rows_curve)
    write_csv("fig12_02_data.csv", ["speed_kn", "fuel_per_hour_t", "fuel_voyage_t"],
              [[v, round(F0 * (v / V0) ** 3, 3), round(voyage_fuel(DIST / v), 2)] for v in np.arange(10, 20.01, 0.5)])


# ===========================================================================
# Example 12.2  Berth plan repair
# ===========================================================================
VESSELS = [("V1", 0, 12, 4), ("V2", 1, 16, 4), ("V3", 2, 10, 1), ("V4", 4, 14, 4),
           ("V5", 6, 8, 1), ("V6", 8, 12, 2), ("V7", 9, 6, 1)]   # name, arrival h, handling h, weight
NBERTH = 3
STAB = 4.0          # weighted hours charged per vessel whose berth or start moves by more than 2 h


def schedule(order, arr, hand, closure=None):
    """List scheduling: each vessel in `order` goes to the berth where it can start earliest."""
    free = [0.0] * NBERTH
    res = {}
    for i in order:
        best = None
        for b in range(NBERTH):
            s = max(free[b], arr[i])
            if closure and closure[0] == b and s < closure[2] and s + hand[i] > closure[1]:
                s = max(s, closure[2])
            if best is None or s < best[0]:
                best = (s, b)
        s, b = best
        free[b] = s + hand[i]
        res[i] = (b, s)
    return res


def wcost(res, arr, w):
    return sum(w[i] * (res[i][1] - arr[i]) for i in res)


def changes(res, plan):
    return sum(1 for i in res if res[i][0] != plan[i][0] or abs(res[i][1] - plan[i][1]) > 2.0)


def keep_plan(plan, arr, hand):
    res = {}
    for b in range(NBERTH):
        t = 0.0
        for i in sorted([i for i in plan if plan[i][0] == b], key=lambda i: plan[i][1]):
            s = max(t, arr[i])
            res[i] = (b, s)
            t = s + hand[i]
    return res


def solve_berth(arr, hand, w, closure=None, plan=None, stab=0.0):
    best = None
    for p in itertools.permutations(range(len(arr))):
        r = schedule(p, arr, hand, closure)
        c = wcost(r, arr, w) + (stab * changes(r, plan) if plan is not None and stab else 0.0)
        if best is None or c < best[0] - 1e-9:
            best = (c, r)
    return best[1]


def example_12_2():
    print("=" * 72)
    print("Example 12.2  Berth plan repair after a late vessel")
    arr = [v[1] for v in VESSELS]
    hand = [v[2] for v in VESSELS]
    w = [v[3] for v in VESSELS]
    n = len(VESSELS)
    plan = schedule(sorted(range(n), key=lambda i: arr[i]), arr, hand)
    opt0 = solve_berth(arr, hand, w)
    print(f"  approved plan (first come first served): weighted wait {wcost(plan, arr, w):.0f} vessel hours; "
          f"optimum of the original problem {wcost(opt0, arr, w):.0f}")
    arr2 = arr.copy()
    arr2[1] += 10.0
    rows = []
    out = {}
    for label, res in [("Keep the plan", keep_plan(plan, arr2, hand)),
                       ("First come first served", schedule(sorted(range(n), key=lambda i: arr2[i]), arr2, hand)),
                       ("Optimal repair", solve_berth(arr2, hand, w)),
                       ("Optimal repair with stability", solve_berth(arr2, hand, w, plan=plan, stab=STAB))]:
        c, ch = wcost(res, arr2, w), changes(res, plan)
        out[label] = (c, ch)
        print(f"  {label:30s} weighted wait {c:5.0f} | vessels changed {ch}")
        for i in range(n):
            rows.append([label, VESSELS[i][0], res[i][0] + 1, res[i][1], res[i][1] + hand[i], arr2[i]])
    write_csv("fig12_04_data.csv", ["policy", "vessel", "berth", "start_h", "end_h", "arrival_h"], rows)
    return plan


# ===========================================================================
# Example 12.3  Truck appointments at a terminal gate
# ===========================================================================
GATE = 100.0                    # trucks per hour the gate and yard can process
HOURS = list(range(6, 22))      # 16 operating hours
PREF = {6: 40, 7: 90, 8: 150, 9: 160, 10: 120, 11: 90, 12: 70, 13: 70, 14: 90, 15: 140, 16: 160, 17: 120,
        18: 70, 19: 40, 20: 30, 21: 20}   # trucks per hour wanting each hour (ILLUSTRATIVE)
NOSHOW = 0.10


def gate_sim(arrivals_per_min, cap_per_min):
    q, qs, served = 0.0, [], 0.0
    for a in arrivals_per_min:
        q += a
        s = min(q, cap_per_min)
        q -= s
        served += s
        qs.append(q)
    return np.array(qs), served


def appointments(quota):
    """Assign trucks to the nearest hour with free quota; returns booked trucks per hour and displacement."""
    booked = {h: 0 for h in HOURS}
    disp = []
    for h in HOURS:
        for _ in range(PREF[h]):
            for d in sorted(range(-len(HOURS), len(HOURS)), key=lambda x: (abs(x), x)):
                g = h + d
                if g in booked and booked[g] < quota:
                    booked[g] += 1
                    disp.append(abs(d))
                    break
    return booked, disp


def example_12_3(seed=3, reps=50):
    print("=" * 72)
    print("Example 12.3  Truck appointments")
    total = sum(PREF.values())
    print(f"  trucks per day {total}; gate capacity {GATE:.0f} per hour ({GATE*len(HOURS):.0f} per day)")
    q, peak = 0.0, (0.0, 0)
    for h in HOURS:
        q = max(0.0, q + PREF[h] - GATE)
        peak = max(peak, (q, h + 1))
    print(f"  hourly counts alone: peak queue {peak[0]:.0f} trucks at {peak[1]} h")
    rng = np.random.default_rng(seed)
    rows = []
    cases = [("No appointments", None), ("Quota 100 per hour", 100), ("Quota 110 per hour (overbooked)", 110),
             ("Quota 90 per hour", 90), ("No appointments, 10% fewer trucks", None)]
    for label, quota in cases:
        waits, peaks, idle, served_all, qprofile = [], [], [], [], np.zeros(len(HOURS) * 60)
        if quota is None:
            rate = {h: PREF[h] for h in HOURS}
            disp = [0] * total
            show = 1 - NOSHOW if "fewer" in label else 1.0
        else:
            rate, disp = appointments(quota)
            show = 1 - NOSHOW
        for _ in range(reps):
            arr = np.concatenate([rng.poisson(rate[h] * show / 60.0, 60) for h in HOURS]).astype(float)
            qs, served = gate_sim(arr, GATE / 60.0)
            qprofile += qs / reps
            waits.append(qs.sum() / max(arr.sum(), 1))           # minutes per truck by Little's law
            peaks.append(qs.max())
            served_all.append(served)
            idle.append(1 - served / (GATE * len(HOURS)))
        not_booked = total - sum(rate.values()) if quota is not None else 0
        print(f"  {label:34s} not booked {not_booked:3d} | mean wait {np.mean(waits):5.1f} min | peak queue {np.mean(peaks):5.0f} trucks | "
              f"moved from preferred hour {np.mean([d > 0 for d in disp]):5.1%} (mean {np.mean(disp):4.2f} h) | "
              f"gate idle {np.mean(idle):5.1%}")
        if "fewer" not in label:
            rows.append((label, qprofile))
    write_csv("fig12_05_data.csv", ["minute_from_6h"] + [r[0] for r in rows],
              [[m] + [round(float(r[1][m]), 2) for r in rows] for m in range(0, len(HOURS) * 60, 5)])


# ===========================================================================
# Example 12.4  Trains through a bottleneck after a disruption
# ===========================================================================
TRAINS = [  # name, scheduled entry (min), occupation of the section (min), passengers (or equivalent weight), buffer to next service (min)
    ("F1 freight", 2, 8, 40, 30), ("IC1 intercity", 5, 3, 450, 5), ("R1 regional", 8, 4, 150, 10),
    ("F2 freight", 10, 8, 40, 30), ("IC2 intercity", 14, 3, 500, 5), ("R2 regional", 16, 4, 180, 10),
    ("R3 regional", 22, 4, 120, 10), ("IC3 intercity", 25, 3, 400, 5), ("F3 freight", 28, 8, 40, 30)]
BLOCK_END = 20.0    # the section is blocked from 0 to 20 min


def run_order(order, r, p):
    t = BLOCK_END
    start = {}
    for i in order:
        s = max(t, r[i])
        start[i] = s
        t = s + p[i]
    return start


def dispatch_rule(r, p, key):
    """Greedy dispatcher: when the section frees, send the waiting train with the smallest key."""
    n = len(r)
    t, done, order = BLOCK_END, set(), []
    while len(done) < n:
        waiting = [i for i in range(n) if i not in done and r[i] <= t + 1e-9]
        if not waiting:
            t = min(r[i] for i in range(n) if i not in done)
            continue
        i = min(waiting, key=key)
        order.append(i)
        done.add(i)
        t = max(t, r[i]) + p[i]
    return order


def train_metrics(start, r, w, b):
    delay = {i: start[i] - r[i] for i in start}
    pax = sum(w[i] * delay[i] for i in start)
    knock = sum(w[i] * max(0.0, delay[i] - b[i]) for i in start)
    return pax, knock, delay


def example_12_4():
    print("=" * 72)
    print("Example 12.4  Ordering trains through a bottleneck")
    r = [t[1] for t in TRAINS]
    p = [t[2] for t in TRAINS]
    w = [t[3] for t in TRAINS]
    b = [t[4] for t in TRAINS]
    n = len(TRAINS)
    print("  Smith ratio p/w: " + ", ".join(f"{TRAINS[i][0].split()[0]} {p[i]/w[i]:.4f}" for i in range(n)))
    fcfs = dispatch_rule(r, p, key=lambda i: r[i])
    smith = dispatch_rule(r, p, key=lambda i: p[i] / w[i])
    best = None
    for perm in itertools.permutations(range(n)):
        val = train_metrics(run_order(perm, r, p), r, w, b)[0]
        if best is None or val < best[0]:
            best = (val, perm)
    rows = []
    for label, order in [("First come first served", fcfs), ("Smith ratio rule", smith), ("Optimal order", list(best[1]))]:
        start = run_order(order, r, p)
        pax, knock, delay = train_metrics(start, r, w, b)
        print(f"  {label:24s} order {' '.join(TRAINS[i][0].split()[0] for i in order)} | "
              f"passenger delay {pax/60:7.1f} h | knock on {knock/60:6.1f} h | "
              f"max delay {max(delay.values()):4.1f} min (train {TRAINS[max(delay, key=delay.get)][0].split()[0]})")
        for i in range(n):
            rows.append([label, TRAINS[i][0], r[i], start[i], start[i] + p[i], round(delay[i], 1)])
    # all trains present at reopening: Smith's rule is optimal (Proposition 12.3)
    r0 = [min(x, BLOCK_END) for x in r]
    sm0 = dispatch_rule(r0, p, key=lambda i: p[i] / w[i])
    best0 = min(train_metrics(run_order(perm, r0, p), r0, w, b)[0] for perm in itertools.permutations(range(n)))
    print(f"  if every train were waiting at reopening: Smith {train_metrics(run_order(sm0, r0, p), r0, w, b)[0]/60:.1f} h, "
          f"optimum {best0/60:.1f} h")
    write_csv("fig12_06_data.csv", ["policy", "train", "scheduled_min", "start_min", "end_min", "delay_min"], rows)


# ===========================================================================
# Example 12.5  A delivery route: distance, driver preferences and insertions
# ===========================================================================
DETOUR = 1.3        # street distance over straight line distance


def make_stops(seed=7):
    rng = np.random.default_rng(seed)
    centres = np.array([[1.2, 4.6], [3.0, 5.0], [4.8, 4.2], [4.6, 1.8], [2.2, 1.6]])
    pts, zone = [], []
    for z, c in enumerate(centres):
        for _ in range(8):
            pts.append(c + rng.normal(0, 0.45, 2))
            zone.append(z)
    return np.clip(np.array(pts), 0.1, 5.9), np.array(zone)


def dmat(P):
    return DETOUR * np.sqrt(((P[:, None, :] - P[None, :, :]) ** 2).sum(2))


def route_len(route, D):
    return float(sum(D[route[k], route[k + 1]] for k in range(len(route) - 1)))


def local_search(route, D):
    """2-opt and or-opt (moving up to three stops) on a closed route that starts and ends at the depot."""
    r, n = route[:], len(route)
    improved = True
    while improved:
        improved = False
        for i in range(1, n - 2):
            for j in range(i + 1, n - 1):
                if D[r[i - 1], r[j]] + D[r[i], r[j + 1]] < D[r[i - 1], r[i]] + D[r[j], r[j + 1]] - 1e-9:
                    r[i:j + 1] = r[i:j + 1][::-1]
                    improved = True
        for length in (1, 2, 3):
            for i in range(1, n - length):
                seg = r[i:i + length]
                rest = r[:i] + r[i + length:]
                gain = D[r[i - 1], seg[0]] + D[seg[-1], r[i + length]] - D[r[i - 1], r[i + length]]
                best = (1e-9, None)
                for k in range(len(rest) - 1):
                    for sg in (seg, seg[::-1]):
                        g = gain - (D[rest[k], sg[0]] + D[sg[-1], rest[k + 1]] - D[rest[k], rest[k + 1]])
                        if g > best[0]:
                            best = (g, rest[:k + 1] + sg + rest[k + 1:])
                if best[1] is not None:
                    r, improved = best[1], True
    return r


def shortest_route(nodes, D, kicks=400, seed=5):
    """Iterated local search from a nearest neighbour route, with double bridge kicks."""
    rng = np.random.default_rng(seed)
    best = local_search(nearest_neighbour(nodes, D), D)
    for _ in range(kicks):
        a, b, c = sorted(rng.choice(np.arange(1, len(best) - 1), 3, replace=False))
        cand = local_search(best[:a] + best[b:c] + best[a:b] + best[c:], D)
        if route_len(cand, D) < route_len(best, D) - 1e-9:
            best = cand
    return best


def zone_order_route(order, zone_of, D):
    """Shortest route that finishes each zone before the next, exact by dynamic programming."""
    states = {0: (0.0, [0])}
    for z in order:
        mem = [i for i in range(1, len(zone_of)) if zone_of[i] == z]
        layer = {}
        for j in mem:
            layer[(1 << mem.index(j), j)] = min(((c + D[e, j], path + [j]) for e, (c, path) in states.items()),
                                                key=lambda x: x[0])
        for _ in range(len(mem) - 1):
            nxt = {}
            for (mask, e), (c, path) in layer.items():
                for q, j in enumerate(mem):
                    if not mask >> q & 1:
                        key, val = (mask | 1 << q, j), c + D[e, j]
                        if key not in nxt or val < nxt[key][0]:
                            nxt[key] = (val, path + [j])
            layer = nxt
        states = {e: v for (_, e), v in layer.items()}
    return min(((c + D[e, 0], path + [0]) for e, (c, path) in states.items()), key=lambda x: x[0])[1]


def nearest_neighbour(nodes, D, start=0):
    route, left = [start], set(nodes)
    while left:
        nxt = min(left, key=lambda j: D[route[-1], j])
        route.append(nxt)
        left.remove(nxt)
    return route + [start]


def stops_moved(before, after, places=4):
    """Stops of the old route that move by more than a number of places, in the better driving direction."""
    pos = {s: i for i, s in enumerate(before[1:-1])}
    counts = []
    for r in (after, after[::-1]):
        seq = [s for s in r[1:-1]]
        counts.append(sum(1 for i, s in enumerate(seq) if s in pos and abs(i - pos[s]) > places))
    return min(counts)


def zone_switches(route, zone_of):
    zs = [zone_of[i] for i in route[1:-1]]
    return sum(1 for a, b in zip(zs, zs[1:]) if a != b)


def example_12_5():
    print("=" * 72)
    print("Example 12.5  Delivery route: distance, driver preferences and insertions")
    P, zone = make_stops()
    depot = np.array([[0.3, 0.3]])
    allP = np.vstack([depot, P])
    zone_of = np.concatenate([[-1], zone])
    D = dmat(allP)
    n = len(P)
    stops = list(range(1, n + 1))
    dist_route = shortest_route(stops, D)
    # driver preference: visit zones in the learned order, finishing each zone before the next
    pref = zone_order_route([4, 0, 1, 2, 3], zone_of, D)
    L1, L2 = route_len(dist_route, D), route_len(pref, D)
    print(f"  shortest route found: {L1:5.1f} km, zone switches {zone_switches(dist_route, zone_of)}")
    print(f"  zone order route (driver preference): {L2:5.1f} km ({L2/L1-1:+.1%}), zone switches {zone_switches(pref, zone_of)}")
    # same day insertions into the preference route
    rng = np.random.default_rng(21)
    new = np.clip(rng.uniform(0.5, 5.5, (4, 2)), 0.1, 5.9)
    P2 = np.vstack([allP, new])
    D2 = dmat(P2)
    ins = pref[:]
    for k in range(len(allP), len(P2)):
        best = min(range(1, len(ins)), key=lambda pos: D2[ins[pos - 1], k] + D2[k, ins[pos]] - D2[ins[pos - 1], ins[pos]])
        ins = ins[:best] + [k] + ins[best:]
    reopt = shortest_route(list(range(1, len(P2))), D2)
    moved_ins, moved_re = stops_moved(pref, ins), stops_moved(pref, reopt)
    print(f"  four same day requests: cheapest insertion {route_len(ins, D2):5.1f} km "
          f"(+{route_len(ins, D2)-L2:.1f} km), stops moved more than 4 places {moved_ins}")
    print(f"  full re optimization: {route_len(reopt, D2):5.1f} km ({route_len(reopt, D2)-L2:+.1f} km), "
          f"stops moved more than 4 places {moved_re}")
    own = lambda rt: [i for i in rt if i < len(allP)]
    print(f"  zone switches among the original stops: insertion {zone_switches(own(ins), zone_of)}, "
          f"full re optimization {zone_switches(own(reopt), zone_of)}")
    rows = []
    for label, rt, PP in (("Distance", dist_route, allP), ("Zone order", pref, allP)):
        for k, s in enumerate(rt):
            rows.append([label, k, s, round(PP[s, 0], 3), round(PP[s, 1], 3), int(zone_of[s]) if s < len(zone_of) else -2])
    write_csv("fig12_07_data.csv", ["route", "position", "stop", "x_km", "y_km", "zone"], rows)


# ===========================================================================
# Example 12.6  A what if agent over the berth model
# ===========================================================================
ERRORS = {   # per attempt, given the question type (ILLUSTRATIVE)
    "wrong vessel": 0.03,
    "hours read as minutes": 0.03,
    "wrong berth closed": 0.05,     # closure questions only
    "result misreported": 0.02,
}
DETECT = {
    "units": {"hours read as minutes": 0.90},
    "diff": {"wrong vessel": 0.80, "wrong berth closed": 0.80},
    "replay": {"result misreported": 0.98},
}
LEVELS = [("Solver only", []), ("+ unit check", ["units"]), ("+ diff confirmation", ["units", "diff"]),
          ("+ result replay", ["units", "diff", "replay"])]


def apply_edit(q, arr, hand, err, rng):
    arr2, closure, w2 = arr.copy(), None, None
    kind, target, val = q
    if err == "wrong vessel" and kind != "closure":
        target = int(rng.choice([i for i in range(len(arr)) if i != target]))
    if kind == "delay":
        d = val / 60.0 if err == "hours read as minutes" else val
        arr2[target] += d
    elif kind == "closure":
        b = target
        if err == "wrong berth closed":
            b = int(rng.choice([x for x in range(NBERTH) if x != target]))
        start, length = val
        if err == "hours read as minutes":
            length = length / 60.0
        closure = (b, start, start + length)
    else:
        w2 = target
    return arr2, closure, w2


def example_12_6(nq=2000, seed=12, write=True):
    print("=" * 72)
    print("Example 12.6  A what if agent over the berth model")
    rng = np.random.default_rng(seed)
    arr = [float(v[1]) for v in VESSELS]
    hand = [v[2] for v in VESSELS]
    w = [v[3] for v in VESSELS]
    n = len(VESSELS)
    qs = []
    for _ in range(nq):
        kind = rng.choice(["delay", "closure", "priority"], p=[0.5, 0.3, 0.2])
        if kind == "delay":
            qs.append(("delay", int(rng.integers(n)), float(rng.choice([4, 6, 8, 12]))))
        elif kind == "closure":
            qs.append(("closure", int(rng.integers(NBERTH)), (float(rng.choice([4, 8, 12])), float(rng.choice([6, 10])))))
        else:
            qs.append(("priority", int(rng.integers(n)), 4))
    cache = {}

    def solve_q(arr2, closure, wtarget):
        w2 = w.copy()
        if wtarget is not None:
            w2[wtarget] = 6
        key = (tuple(arr2), closure, wtarget)
        if key not in cache:
            res = solve_berth(arr2, hand, w2, closure)
            cache[key] = (res, wcost(res, arr2, w2))
        return cache[key], w2

    truth = []
    for q in qs:
        a2, cl, wt = apply_edit(q, arr, hand, None, rng)
        (res, c), w2 = solve_q(a2, cl, wt)
        truth.append((a2, cl, w2, res, c))

    def evaluate(plan_res, a2, cl, w2):
        # cost of following a plan's berth assignment and order in the true situation
        order = sorted(plan_res, key=lambda i: plan_res[i][1])
        free = [0.0] * NBERTH
        tot = 0.0
        for i in order:
            b = plan_res[i][0]
            s = max(free[b], a2[i])
            if cl and cl[0] == b and s < cl[2] and s + hand[i] > cl[1]:
                s = max(s, cl[2])
            free[b] = s + hand[i]
            tot += w2[i] * (s - a2[i])
        return tot

    rows = []
    for label, checks in LEVELS:
        wrong = harmful = esc = silent = 0
        by = {k: 0 for k in ERRORS}
        for qi, q in enumerate(qs):
            rng2 = np.random.default_rng(seed * 1000 + qi)      # common random numbers across levels
            a_t, cl_t, w_t, res_t, c_t = truth[qi]
            for att in range(3):
                u = rng2.random()
                draws = {c: rng2.random() for c in DETECT}
                edit_seed = int(rng2.integers(1 << 30))
                err, acc = None, 0.0
                for k, pk in ERRORS.items():
                    if k == "wrong berth closed" and q[0] != "closure":
                        continue
                    if k == "hours read as minutes" and q[0] == "priority":
                        continue
                    acc += pk
                    if u < acc:
                        err = k
                        break
                detected = err is not None and any(draws[c] < DETECT[c].get(err, 0.0) for c in checks)
                if detected:
                    if att == 2:
                        esc += 1
                    continue
                if err is not None:
                    erng = np.random.default_rng(edit_seed)
                    a2, cl, wt = apply_edit(q, arr, hand, None if err == "result misreported" else err, erng)
                    (res_e, c_e), _ = solve_q(a2, cl, wt)
                    reported = c_e * (1.3 if err == "result misreported" else 1.0)
                    bad_number = abs(reported - c_t) > 0.05 * max(c_t, 1.0)
                    bad_plan = evaluate(res_e, a_t, cl_t, w_t) > c_t + 0.05 * max(c_t, 1.0) + 1e-9
                    if bad_number:
                        wrong += 1
                        by[err] += 1
                    if bad_plan:
                        harmful += 1
                    if bad_plan and not bad_number:
                        silent += 1
                break
        rows.append([label, wrong / nq, harmful / nq, silent / nq, esc / nq] + [by[k] / nq for k in ERRORS])
        print(f"  {label:22s} wrong answers {wrong/nq:5.1%} | wrong plan recommended {harmful/nq:5.1%} "
              f"(with a correct looking number {silent/nq:4.1%}) | "
              f"escalated {esc/nq:4.1%} | " + ", ".join(f"{k} {by[k]/nq:.1%}" for k in ERRORS if by[k]))
    if write:
        write_csv("fig12_08_data.csv", ["level", "wrong_answer", "wrong_plan", "wrong_plan_silent", "escalated"] + list(ERRORS), rows)


if __name__ == "__main__":
    example_12_1()
    example_12_2()
    example_12_3()
    example_12_4()
    example_12_5()
    example_12_6()
