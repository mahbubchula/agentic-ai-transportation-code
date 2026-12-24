"""Chapter 7 worked examples: reproduces every number printed in Examples 7.1 to 7.7.

Run:  python3 worked_examples.py
Requires numpy only. Writes CSV data for the data figures of Chapter 7.
"""
import csv
import itertools
import math

import numpy as np


def write_csv(name, header, rows):
    with open(name, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


# ===========================================================================
# Example 7.1  Two automated vehicles at a merge
# ===========================================================================
# costs (seconds of delay equivalent): rows = own action, columns = other's action
# actions: 0 = Go, 1 = Yield
MERGE_COST = np.array([[10.0, 0.0],     # Go against Go: conflict and emergency braking; Go against Yield: 0
                       [2.0, 3.0]])     # Yield against Go: 2; Yield against Yield: hesitation 3


def example_7_1():
    print("Example 7.1  merge game")
    C = MERGE_COST
    pure = []
    for a, b in itertools.product(range(2), repeat=2):
        best_a = C[a, b] <= C[1 - a, b]
        best_b = C[b, a] <= C[1 - b, a]
        if best_a and best_b:
            pure.append((a, b))
    print("  pure equilibria (0 Go, 1 Yield):", pure)
    # mixed: other plays Go with prob p making me indifferent
    # cost(Go) = 10 p ; cost(Yield) = 2 p + 3 (1 - p)
    p = 3.0 / (10.0 - 2.0 + 3.0)
    cost = C[0, 0] * p + C[0, 1] * (1 - p)
    print(f"  mixed equilibrium: P(Go) = {p:.4f}, expected cost per vehicle {cost:.3f}, "
          f"conflict probability {p*p:.4f}, both yield probability {(1-p)**2:.4f}")
    # a convention (correlated equilibrium): a fair signal tells one vehicle to go
    print(f"  convention (signal chooses who goes): expected cost per vehicle {(0 + 2)/2:.3f}, conflict probability 0")
    print(f"  social optimum per pair: {min(C[0,1]+C[1,0], 2*C[1,1], 2*C[0,0]):.1f}")


# ===========================================================================
# Example 7.2  Braess network and the price of anarchy
# ===========================================================================
DEMAND = 4000.0


def braess_costs(f_sa, f_bt, shortcut=True, toll=0.0):
    # paths: P1 s-a-t, P2 s-b-t, P3 s-a-b-t
    c1 = f_sa / 100 + 45
    c2 = 45 + f_bt / 100
    c3 = f_sa / 100 + toll + f_bt / 100 if shortcut else np.inf
    return np.array([c1, c2, c3])


def braess_flows(h):
    f_sa = h[0] + h[2]
    f_bt = h[1] + h[2]
    return f_sa, f_bt


def path_time(h, shortcut=True):
    f_sa, f_bt = braess_flows(h)
    return braess_costs(f_sa, f_bt, shortcut, 0.0)


def wardrop_braess(shortcut=True, toll=0.0, link_tolls=(0.0, 0.0), iters=20000):
    """method of successive averages on path flows for user equilibrium with tolls"""
    n = 3 if shortcut else 2
    h = np.full(n, DEMAND / n)
    for k in range(1, iters + 1):
        hh = np.zeros(3); hh[:n] = h
        f_sa, f_bt = braess_flows(hh)
        c = braess_costs(f_sa, f_bt, shortcut, toll)[:n]
        c = c + np.array([link_tolls[0], link_tolls[1], link_tolls[0] + link_tolls[1]])[:n]
        y = np.zeros(n); y[np.argmin(c)] = DEMAND
        h = h + (y - h) / (k + 1)
    hh = np.zeros(3); hh[:n] = h
    return hh


def total_time(h, shortcut=True):
    t = path_time(h, shortcut)
    used = h > 1e-6
    return float(np.sum(h[used] * t[used]))


def example_7_2():
    global DEMAND
    print("\nExample 7.2  Braess network")
    for sc in (False, True):
        h = wardrop_braess(shortcut=sc)
        t = path_time(h, sc)
        avg = total_time(h, sc) / DEMAND
        print(f"  shortcut {sc}: equilibrium path flows {np.round(h, 0)}, path times {np.round(t, 2)}, "
              f"average {avg:.2f} min")
    # system optimum with the shortcut: minimize total time over path flows (grid search on h3, symmetric)
    best = None
    for h3 in np.linspace(0, DEMAND, 4001):
        h1 = h2 = (DEMAND - h3) / 2
        tt = total_time(np.array([h1, h2, h3]))
        if best is None or tt < best[0]:
            best = (tt, h3)
    print(f"  system optimum with shortcut: flow on shortcut path {best[1]:.0f}, average {best[0]/DEMAND:.2f} min")
    print(f"  price of anarchy {80.0/best[0]*DEMAND:.4f}; bound for affine costs 4/3 = {4/3:.4f}")
    # Pigou example for comparison
    print("  Pigou network: equilibrium average 1.000, optimum 0.750, ratio 1.3333")
    # curve: average equilibrium time as demand varies, with and without shortcut
    rows = []
    saved = DEMAND
    for D in range(500, 6001, 250):
        DEMAND = float(D)
        a = total_time(wardrop_braess(False, iters=4000), False) / D
        b = total_time(wardrop_braess(True, iters=4000), True) / D
        rows.append([D, round(a, 3), round(b, 3)])
    DEMAND = saved
    write_csv("fig07_02_data.csv", ["demand_veh", "avg_time_without_shortcut", "avg_time_with_shortcut"], rows)
    lo = [r for r in rows if r[2] > r[1] + 0.01]
    print(f"  shortcut raises equilibrium time for demand from {lo[0][0]} to {lo[-1][0]} vehicles (grid of 250)")
    # closed form: with the shortcut the time is D/50 up to D = 4500, then 90 min until D/200 + 45 = 90
    print(f"  closed form: times are equal at D = {45/(1/50-1/200):.0f}, the loss peaks at D = 4500 with "
          f"{4500/50-(4500/200+45):.1f} min, and the shortcut is unused from D = {(90-45)*200}")


# ===========================================================================
# Example 7.3  Navigation app with stale information
# ===========================================================================
A1, B1, A2, B2 = 20.0, 0.20, 25.0, 0.15    # route costs c = a + b q (min), q in veh/min
DEM = 100.0                                  # veh/min
Q1_EQ = (A2 - A1 + B2 * DEM) / (B1 + B2)    # equilibrium flow on route 1
C_EQ = A1 + B1 * Q1_EQ


def simulate_app(theta, eta, tau, T=480, seed=0, noise=0.0):
    """theta: app share of drivers; eta: adjustment gain; tau: information delay (min).
    App users' route 1 share s moves by eta*(c2 - c1)/10 using information tau minutes old.
    Other drivers keep the long run equilibrium share."""
    rng = np.random.default_rng(seed)
    s0 = Q1_EQ / DEM
    s = np.full(T, s0)
    s[0] = min(1.0, s0 + 0.10)                    # initial disturbance
    c1 = np.zeros(T); c2 = np.zeros(T)
    for t in range(T):
        q1 = DEM * ((1 - theta) * s0 + theta * s[t])
        c1[t] = A1 + B1 * q1 + noise * rng.normal()
        c2[t] = A2 + B2 * (DEM - q1)
        if t + 1 < T:
            k = max(0, t - tau)
            s[t + 1] = np.clip(s[t] + eta * (c2[k] - c1[k]) / 10.0, 0.0, 1.0)
    q1 = DEM * ((1 - theta) * s0 + theta * s)
    avg = (q1 * c1 + (DEM - q1) * c2) / DEM
    return s, avg


def stability_limit(tau):
    return 2 * math.cos(tau * math.pi / (2 * tau + 1))


def example_7_3():
    print("\nExample 7.3  navigation app with stale information")
    write_csv("fig07_03_data.csv", ["delay_steps", "max_stable_gain_k"],
              [[tau, round(stability_limit(tau), 4)] for tau in range(0, 11)])
    print(f"  equilibrium: route 1 flow {Q1_EQ:.2f} veh/min, travel time {C_EQ:.2f} min")
    kscale = DEM * (B1 + B2) / 10.0
    print(f"  loop gain k = eta * theta * {kscale:.2f}")
    rows = []
    for tau in (0, 1, 2, 5):
        lim = stability_limit(tau)
        print(f"  delay {tau} min: stable iff k < {lim:.4f}, i.e. eta*theta < {lim/kscale:.4f}")
    for eta, label in ((1.0, "aggressive"), (0.1, "damped")):
        for tau in (0, 2, 5):
            for theta in (0.1, 0.3, 0.6, 1.0):
                s, avg = simulate_app(theta, eta, tau)
                tail = avg[240:]
                amp = s[240:].max() - s[240:].min()
                rows.append([label, eta, tau, theta, round(tail.mean(), 3), round(amp, 3)])
                print(f"  {label:10s} eta {eta:.1f} delay {tau} app share {theta:.1f}: mean travel time "
                      f"{tail.mean():6.2f} min (excess {tail.mean()-C_EQ:5.2f}), app share swing {amp:.2f}, "
                      f"k={eta*theta*kscale:.3f} {'stable' if eta*theta*kscale < stability_limit(tau) else 'UNSTABLE'}")
    write_csv("fig07_04b_data.csv", ["policy", "eta", "delay_min", "app_share", "mean_travel_time", "swing"], rows)
    # traces for the figure: theta 0.6, delay 5, aggressive vs damped
    s_a, avg_a = simulate_app(0.6, 1.0, 5, T=180)
    s_d, avg_d = simulate_app(0.6, 0.1, 5, T=180)
    write_csv("fig07_04a_data.csv", ["minute", "route1_share_aggressive", "travel_time_aggressive",
                                     "route1_share_damped", "travel_time_damped"],
              [[t, round(s_a[t], 4), round(avg_a[t], 3), round(s_d[t], 4), round(avg_d[t], 3)] for t in range(180)])


# ===========================================================================
# Example 7.4  Max pressure control of a 3 x 3 grid
# ===========================================================================
G = 3
SAT = 0.5          # veh/s per movement
EPOCH = 15.0       # s
LOST = 4.0         # s lost when the phase switches
STORE = 30.0       # internal link storage (veh)
HYST = 6.0         # switching threshold (veh) for the hysteresis variants


def demand_profile(t_s, load):
    """eastbound and southbound arrival rates (veh/s per entry) varying over three hours"""
    h = t_s / 3600.0
    if h < 1.0:
        e, s = 0.30, 0.12
    elif h < 2.0:
        e, s = 0.12, 0.30
    else:
        e, s = 0.21, 0.21
    return e * load, s * load


def simulate_grid(policy, load, seed=0, hours=3.0, avg_split=0.5):
    rng = np.random.default_rng(seed)
    # qE[r, c]: vehicles queued eastbound at the approach of intersection (r, c); qS[r, c]: southbound
    qE = np.zeros((G, G)); qS = np.zeros((G, G))
    phase = np.zeros((G, G), int)            # 0 = EW green, 1 = NS green
    steps = int(hours * 3600 / EPOCH)
    total_in = total_out = 0.0
    veh_time = 0.0
    n_switch = 0
    hist = []
    for k in range(steps):
        t = k * EPOCH
        le, ls = demand_profile(t, load)
        arrE = rng.poisson(le * EPOCH, G)    # into west entries of each row
        arrS = rng.poisson(ls * EPOCH, G)    # into north entries of each column
        # spillback at entry: vehicles that do not fit wait outside (counted in network)
        qE[:, 0] += arrE; qS[0, :] += arrS
        total_in += arrE.sum() + arrS.sum()
        # choose phases
        new = phase.copy()
        for r in range(G):
            for c in range(G):
                dE = qE[r, c + 1] if c + 1 < G else 0.0
                dS = qS[r + 1, c] if r + 1 < G else 0.0
                if policy == "fixed":
                    # cycle of 4 epochs: split proportional to the 3 hour average (equal here)
                    new[r, c] = 0 if (k % 4) < round(4 * avg_split) else 1
                elif policy.startswith("greedy"):
                    gain = (qS[r, c] - qE[r, c]) if phase[r, c] == 0 else (qE[r, c] - qS[r, c])
                    thr = HYST if policy.endswith("_h") else 0.0
                    new[r, c] = (1 - phase[r, c]) if gain > thr else phase[r, c]
                elif policy.startswith("maxpressure"):
                    pE = qE[r, c] - dE
                    pS = qS[r, c] - dS
                    gain = (pS - pE) if phase[r, c] == 0 else (pE - pS)
                    thr = HYST if policy.endswith("_h") else 0.0
                    new[r, c] = (1 - phase[r, c]) if gain > thr else phase[r, c]
        switched = new != phase
        n_switch += int(switched.sum())
        phase = new
        # serve, processing intersections from downstream to upstream so space is known
        moveE = np.zeros((G, G)); moveS = np.zeros((G, G))
        for r in range(G):
            for c in range(G):
                green = EPOCH - (LOST if switched[r, c] else 0.0)
                capm = SAT * green
                if phase[r, c] == 0:
                    space = STORE - qE[r, c + 1] if c + 1 < G else np.inf
                    moveE[r, c] = max(0.0, min(qE[r, c], capm, space))
                else:
                    space = STORE - qS[r + 1, c] if r + 1 < G else np.inf
                    moveS[r, c] = max(0.0, min(qS[r, c], capm, space))
        for r in range(G):
            for c in range(G):
                qE[r, c] -= moveE[r, c]
                if c + 1 < G:
                    qE[r, c + 1] += moveE[r, c]
                else:
                    total_out += moveE[r, c]
                qS[r, c] -= moveS[r, c]
                if r + 1 < G:
                    qS[r + 1, c] += moveS[r, c]
                else:
                    total_out += moveS[r, c]
        n = qE.sum() + qS.sum()
        veh_time += n * EPOCH
        hist.append(n)
    # delay per vehicle served approximated by Little's law: average number / throughput rate
    avg_n = veh_time / (steps * EPOCH)
    simulate_grid.switch_rate = n_switch / (G * G * hours)
    return avg_n, total_out / total_in, hist


POLICIES = ("fixed", "greedy", "maxpressure", "greedy_h", "maxpressure_h")


def example_7_4():
    global STORE
    print("\nExample 7.4  max pressure in a 3 x 3 grid")
    for store in (30.0, 12.0):
        STORE = store
        print(f"  internal link storage {store:.0f} vehicles")
        rows = []
        for load in (0.6, 0.8, 0.9, 1.0):
            line = [load]
            for pol in POLICIES:
                res, sw = [], []
                for sd in range(10):
                    res.append(simulate_grid(pol, load, seed=sd)); sw.append(simulate_grid.switch_rate)
                n = np.mean([r[0] for r in res]); thr = np.mean([r[1] for r in res])
                end = np.mean([r[2][-1] for r in res])
                line += [round(n, 1), round(thr, 4)]
                print(f"   load {load:.1f} {pol:14s} mean vehicles {n:7.1f}  served {thr:.3f}  at end {end:7.1f}  "
                      f"switches per intersection hour {np.mean(sw):6.1f}")
            rows.append(line)
        hdr = ["load"] + [f"{p}_{m}" for p in POLICIES for m in ("mean_veh", "served")]
        write_csv(f"fig07_05_store{int(store)}_data.csv", hdr, rows)
    STORE = 30.0


# ===========================================================================
# Example 7.5  Learning agents: independent learners at a merge, no regret routing
# ===========================================================================
def example_7_5():
    print("\nExample 7.5  learning in games")
    rng = np.random.default_rng(75)
    C = MERGE_COST
    runs, episodes = 1000, 2000
    conv, conflicts, late_conf = 0, [], []
    for _ in range(runs):
        Q = np.zeros((2, 2))          # each vehicle type (from main road = 0, from ramp = 1) learns cost of Go, Yield
        conf = 0
        lc = 0
        for ep in range(episodes):
            eps = max(0.02, 1.0 - ep / 500)
            acts = []
            for i in range(2):
                acts.append(rng.integers(2) if rng.random() < eps else int(np.argmin(Q[i])))
            for i in range(2):
                cost = C[acts[i], acts[1 - i]] + rng.normal(0, 0.5)
                Q[i, acts[i]] += 0.1 * (cost - Q[i, acts[i]])
            if acts[0] == 0 and acts[1] == 0:
                conf += 1
                if ep >= episodes - 500:
                    lc += 1
        g = (int(np.argmin(Q[0])), int(np.argmin(Q[1])))
        if g in ((0, 1), (1, 0)):
            conv += 1
        conflicts.append(conf); late_conf.append(lc)
    print(f"  independent learners: {conv} of {runs} runs end in a convention; mean conflicts in learning "
          f"{np.mean(conflicts):.1f} of {episodes} encounters; in the last 500 encounters {np.mean(late_conf):.1f}")
    # no regret routing in the Braess network: fleets of 40 vehicles each, 100 fleets, Hedge
    nf, size, eta, T = 100, 40.0, 0.05, 400
    W = np.ones((nf, 3)) / 3
    trace = []
    for t in range(T):
        h = (W * size).sum(0)
        c = path_time(h)
        W = W * np.exp(-eta * c / 10.0)
        W = W / W.sum(1, keepdims=True)
        trace.append([t, round(h[0]), round(h[1]), round(h[2]), round(float(h @ c) / DEMAND, 3)])
    print(f"  Hedge fleets in Braess network: final path flows {trace[-1][1:4]}, average time {trace[-1][4]:.2f} min")
    # a single cooperative planner minimizing total time with the same updates on marginal costs
    Wc = np.ones(3) / 3
    for t in range(T):
        h = Wc * DEMAND
        f_sa, f_bt = braess_flows(h)
        mc = np.array([2 * f_sa / 100 + 45, 45 + 2 * f_bt / 100, 2 * f_sa / 100 + 2 * f_bt / 100])
        Wc = Wc * np.exp(-eta * mc / 10.0); Wc /= Wc.sum()
    h = Wc * DEMAND
    print(f"  cooperative fleet using marginal costs: path flows {np.round(h)}, average time "
          f"{float(h @ path_time(h))/DEMAND:.2f} min")
    write_csv("fig07_06_data.csv", ["iteration", "flow_P1", "flow_P2", "flow_P3", "average_time"], trace)
    # a cooperative fleet controlling a share beta of demand (Stackelberg routing); others at equilibrium
    for beta in (0.1, 0.25, 0.5, 0.75, 1.0):
        L = beta * DEMAND
        best = None
        for share_short in np.linspace(0, 1, 201):
            lead = np.array([(1 - share_short) / 2, (1 - share_short) / 2, share_short]) * L
            f = np.full(3, (DEMAND - L) / 3)
            for k in range(1, 3000):
                tot = lead + f
                c = path_time(tot)
                y = np.zeros(3); y[np.argmin(c)] = DEMAND - L
                f = f + (y - f) / (k + 1)
            tot = lead + f
            avg = float(tot @ path_time(tot)) / DEMAND
            if best is None or avg < best[0]:
                best = (avg, share_short, tot.copy())
        print(f"  cooperative fleet share {beta:.2f}: best leader shortcut share {best[1]:.3f}, "
              f"total path flows {np.round(best[2])}, average time {best[0]:.2f} min")


# ===========================================================================
# Examples 7.6 and 7.7  Tolls and an auction for curb slots
# ===========================================================================
def vcg_unit(values, k):
    """k identical slots, unit demand; returns winners and VCG payments"""
    order = np.argsort(-values, kind="stable")
    winners = order[:k]
    price = values[order[k]] if len(values) > k else 0.0
    return winners, {int(i): float(price) for i in winners}


def example_7_6():
    print("\nExamples 7.6 and 7.7  tolls and VCG")
    # marginal cost tolls: toll on each variable link equal to f/100 at the optimum (2000 -> 20 min)
    h = wardrop_braess(True, link_tolls=(22.5, 22.5))
    f_sa, f_bt = braess_flows(h)
    paid = (h[0] * 22.5 + h[1] * 22.5 + h[2] * 45.0) / DEMAND
    print(f"  marginal cost tolls of 22.5 min on s-a and b-t (f/100 at the optimum flow 2250): path flows "
          f"{np.round(h)}, travel time {total_time(h)/DEMAND:.2f} min, average toll {paid:.2f} min, "
          f"generalized cost {total_time(h)/DEMAND + paid:.2f} min")
    for T in (10.0, 20.0, 22.5, 25.0, 30.0):
        h = wardrop_braess(True, toll=T)
        print(f"  toll {T:.0f} min on the shortcut: path flows {np.round(h)}, average time "
              f"{total_time(h)/DEMAND:.2f} min, revenue per user {h[2]*T/DEMAND:.2f}")
    rows = []
    for T in range(0, 41, 2):
        h = wardrop_braess(True, toll=float(T), iters=6000)
        rows.append([T, round(total_time(h) / DEMAND, 3), round(h[2] * T / DEMAND, 3), round(h[2])])
    write_csv("fig07_07_data.csv", ["shortcut_toll_min", "average_time_min", "revenue_per_user_min",
                                    "shortcut_path_flow"], rows)
    # VCG for 3 curb slots among 5 carriers
    vals = np.array([50.0, 40.0, 35.0, 20.0, 10.0])
    win, pay = vcg_unit(vals, 3)
    print(f"  VCG: winners {sorted(int(i)+1 for i in win)}, payments {[pay[i] for i in sorted(pay)]}, "
          f"welfare {vals[win].sum():.0f}")
    # incentive check for carrier 3 (value 35): utility for every report
    best = []
    for rep in range(0, 61, 5):
        v2 = vals.copy(); v2[2] = rep
        w2, p2 = vcg_unit(v2, 3)
        u = (35.0 - p2[2]) if 2 in w2 else 0.0
        best.append((rep, u))
    print("  carrier 3 (value 35) utility by report:", best)
    v2 = vals.copy(); v2[3] = 45.0
    w2, p2 = vcg_unit(v2, 3)
    print(f"  carrier 4 (value 20) overbidding 45: wins {3 in w2}, pays {p2.get(3, 0):.0f}, utility "
          f"{(20 - p2.get(3, 0)) if 3 in w2 else 0:.0f}")
    # random allocation (first come, first served) versus VCG over random values
    rng = np.random.default_rng(76)
    eff_fcfs, eff_vcg = [], []
    for _ in range(100_000):
        v = rng.uniform(0, 100, 5)
        opt = np.sort(v)[-3:].sum()
        eff_vcg.append(1.0)
        eff_fcfs.append(v[rng.permutation(5)[:3]].sum() / opt)
    print(f"  first come first served attains {np.mean(eff_fcfs):.3f} of optimal welfare on average; VCG attains 1.000")


if __name__ == "__main__":
    example_7_1()
    example_7_2()
    example_7_3()
    example_7_4()
    example_7_5()
    example_7_6()
