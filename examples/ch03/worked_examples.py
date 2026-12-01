"""Chapter 3 worked examples: reproduces every number printed in Examples 3.1 to 3.6.

Run:  python3 worked_examples.py
Requires numpy and scipy (linprog). Writes CSV data for Figs. 3.2, 3.5 and 3.7.
"""
import heapq
import math
import itertools
import numpy as np
from scipy.optimize import linprog

# ---------------------------------------------------------------------------
# Example 3.1  Static Dijkstra versus time dependent A* on a 3 x 3 corridor grid
#   nodes      1 2 3
#              4 5 6
#              7 8 9
#   freeway 1-2-3-6-9 (3 min per link); all other links 14 min; links two way.
#   incident on 3->6: tau(t) = max(3, 28 - t), so vehicles entering before
#   minute 25 leave the link at minute 28 (FIFO holds).
# ---------------------------------------------------------------------------
POS = {1: (0, 0), 2: (1, 0), 3: (2, 0), 4: (0, 1), 5: (1, 1), 6: (2, 1), 7: (0, 2), 8: (1, 2), 9: (2, 2)}
FREEWAY = {(1, 2), (2, 3), (3, 6), (6, 9)}
EDGES = {}
for a in POS:
    for b in POS:
        (xa, ya), (xb, yb) = POS[a], POS[b]
        if abs(xa - xb) + abs(ya - yb) == 1:
            fw = (a, b) in FREEWAY or (b, a) in FREEWAY
            EDGES[(a, b)] = 3.0 if fw else 14.0


def tau(a, b, t):
    if (a, b) == (3, 6):
        return max(3.0, 28.0 - t)
    return EDGES[(a, b)]


def h(n, goal=9):
    """Admissible heuristic: Manhattan grid distance times the fastest link time (3 min)."""
    (x, y), (gx, gy) = POS[n], POS[goal]
    return 3.0 * (abs(x - gx) + abs(y - gy))


def search(start, goal, t0, time_dependent, use_h, frozen_t=None):
    """Label setting search; returns (arrival time by the model, path, nodes expanded)."""
    best = {start: t0}
    parent = {}
    pq = [((h(start) if use_h else 0.0) + t0, t0, start)]
    expanded = 0
    closed = set()
    while pq:
        _, t, n = heapq.heappop(pq)
        if n in closed:
            continue
        closed.add(n)
        expanded += 1
        if n == goal:
            path = [n]
            while path[-1] != start:
                path.append(parent[path[-1]])
            return t, path[::-1], expanded
        for (a, b) in EDGES:
            if a != n:
                continue
            tt = tau(a, b, t if time_dependent else frozen_t)
            nt = t + tt
            if nt < best.get(b, float("inf")):
                best[b] = nt
                parent[b] = n
                heapq.heappush(pq, (nt + (h(b) if use_h else 0.0), nt, b))
    return None, None, expanded


def true_arrival(path, t0=0.0):
    t = t0
    for a, b in zip(path, path[1:]):
        t += tau(a, b, t)
    return t


def example_3_1():
    print("Example 3.1")
    est, p_static, exp_d = search(1, 9, 0.0, time_dependent=False, use_h=False, frozen_t=0.0)
    print(f"  static Dijkstra (incident time frozen at t=0): path {p_static}, estimate {est:.0f} min, "
          f"true arrival {true_arrival(p_static):.0f} min, nodes expanded {exp_d}")
    t_td, p_td, exp_a = search(1, 9, 0.0, time_dependent=True, use_h=True)
    _, _, exp_td_dij = search(1, 9, 0.0, time_dependent=True, use_h=False)
    print(f"  time dependent A*: path {p_td}, arrival {t_td:.0f} min, nodes expanded {exp_a} "
          f"(time dependent Dijkstra expands {exp_td_dij})")
    print(f"  freeway estimate if incident frozen: {3+3+28+3:.0f} min")
    with open("fig03_02_data.csv", "w") as fh:
        fh.write("entry_time_min,link_3_6_travel_time_min,exit_time_min\n")
        for t in range(0, 41):
            fh.write(f"{t},{tau(3,6,t):.1f},{t+tau(3,6,t):.1f}\n")


# ---------------------------------------------------------------------------
# Example 3.2  Signal timing LP: maximize reserve capacity mu
#   max mu  s.t.  g_i >= mu * y_i * C,  g1+g2+g3 = C - L,  g3 >= 22,  mu >= 1/x_max
# ---------------------------------------------------------------------------
def signal_lp(y, C=100.0, L=12.0, g3_min=22.0, x_max=None):
    # variables [g1, g2, g3, mu]; minimize -mu
    c = [0, 0, 0, -1]
    A_ub, b_ub = [], []
    for i in range(3):
        row = [0, 0, 0, y[i] * C]
        row[i] = -1
        A_ub.append(row)              # mu * y_i * C - g_i <= 0
        b_ub.append(0.0)
    A_ub.append([0, 0, -1, 0])        # -g3 <= -g3_min
    b_ub.append(-g3_min)
    if x_max is not None:
        A_ub.append([0, 0, 0, -1])    # -mu <= -1 / x_max
        b_ub.append(-1.0 / x_max)
    A_eq, b_eq = [[1, 1, 1, 0]], [C - L]
    res = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq,
                  bounds=[(0, None)] * 4, method="highs")
    return res


def example_3_2():
    print("Example 3.2")
    y = (0.35, 0.25, 0.10)
    r0 = signal_lp(y, g3_min=0.0)
    g = r0.x
    print(f"  without pedestrian minimum: g={g[0]:.1f},{g[1]:.1f},{g[2]:.1f}, mu={g[3]:.3f}, x={1/g[3]:.3f}")
    r = signal_lp(y)
    g = r.x
    print(f"  with g3>=22: g={g[0]:.1f},{g[1]:.1f},{g[2]:.1f}, mu={g[3]:.4f}, x={1/g[3]:.3f}")
    # duals (HiGHS marginals are sensitivities of the minimized objective -mu)
    print(f"  marginals ineq {np.round(r.ineqlin.marginals,5)}, eq {np.round(r.eqlin.marginals,5)}")
    d_ped = -r.ineqlin.marginals[3]   # d(-mu)/d(b) for -g3 <= -22 ; b = -22
    print(f"  shadow price of total green (d mu / d s) = {-r.eqlin.marginals[0]:.5f} per s")
    print(f"  shadow price of pedestrian minimum (d mu / d g3_min) = {r.ineqlin.marginals[3]:.5f} per s")
    # check via finite differences
    r_eps = signal_lp(y, g3_min=23.0)
    print(f"  finite difference: mu(g3min=23)-mu(22) = {r_eps.x[3]-g[3]:.5f}")
    # surge
    ys = (0.45, 0.30, 0.10)
    rs = signal_lp(ys, x_max=0.95)
    print(f"  surge y={ys} with x_max=0.95: status {rs.status} ({rs.message})")
    need = [ys[0] * 100 / 0.95, ys[1] * 100 / 0.95, 22.0]
    print(f"  Farkas certificate: required greens {need[0]:.2f} + {need[1]:.2f} + {need[2]:.2f} = {sum(need):.2f} > 88")


# ---------------------------------------------------------------------------
# Example 3.3  Port appointment capacity: deterministic, stochastic, robust
#   two cranes, nominal 50 trucks each; each may lose 20 with prob 0.3 (independent)
#   profit = r*min(a, xi) - p*max(0, a - xi);  r = 1, p = 2.5
# ---------------------------------------------------------------------------
R_GAIN, P_LOSS = 1.0, 2.5
SCEN = {100: 0.49, 80: 0.42, 60: 0.09}


def profit(a, xi):
    return R_GAIN * min(a, xi) - P_LOSS * max(0, a - xi)


def exp_profit(a):
    return sum(p * profit(a, xi) for xi, p in SCEN.items())


def example_3_3():
    print("Example 3.3")
    mean_cap = sum(xi * p for xi, p in SCEN.items())
    a_det = mean_cap
    a_sto = max(range(0, 121), key=exp_profit)
    rp = exp_profit(a_sto)
    eev = exp_profit(a_det)
    ws = sum(p * profit(xi, xi) for xi, p in SCEN.items())
    print(f"  expected capacity {mean_cap:.0f}; deterministic plan a={a_det:.0f}, expected profit {eev:.2f}")
    print(f"  stochastic plan a={a_sto}, expected profit RP={rp:.2f}; VSS={rp-eev:.2f}; WS={ws:.2f}; EVPI={ws-rp:.2f}")
    print(f"  critical ratio r/(r+p) = {R_GAIN/(R_GAIN+P_LOSS):.4f}")
    rows = []
    for gamma, cap in ((0, 100), (1, 80), (2, 60)):
        a = cap
        worst = min(profit(a, xi) for xi in SCEN if xi >= 100 - 20 * gamma)
        rows.append((gamma, a, worst, exp_profit(a)))
        print(f"  robust Gamma={gamma}: a={a}, guaranteed profit {worst:.0f} (if <= {gamma} cranes fail), "
              f"expected profit {exp_profit(a):.2f}, nominal profit {profit(a,100):.0f}")
    print(f"  price of robustness (nominal profit lost) Gamma=1: {100-80}, Gamma=2: {100-60}")
    with open("fig03_05_data.csv", "w") as fh:
        fh.write("appointments,expected_profit,profit_cap100,profit_cap80,profit_cap60\n")
        for a in range(40, 111, 2):
            fh.write(f"{a},{exp_profit(a):.3f},{profit(a,100):.1f},{profit(a,80):.1f},{profit(a,60):.1f}\n")


# ---------------------------------------------------------------------------
# Example 3.4  Ramp metering MPC with and without a terminal set
#   q+ = max(0, q + lam - r); r in [3, 15] integer; |r - r_prev| <= 1; q <= 40
#   stage cost: 1.0 per released vehicle (mainline) + 0.1 per queued vehicle
#   arrivals: 4 veh/min for t < 12, then 14 veh/min (forecast exact)
# ---------------------------------------------------------------------------
QMAX, RMIN, RMAX, DR = 40, 3, 15, 1
LAM_TERM = 14  # terminal set designed for arrivals up to 14 veh/min


def arrivals(t):
    return 4 if t < 12 else 14


def step(q, lam, r):
    rel = min(r, q + lam)
    return q + lam - rel, rel


def terminal_set():
    """States (q, r) from which q <= 40 can be kept forever with arrivals = 14 (worst case)."""
    states = {(q, r) for q in range(0, QMAX + 1) for r in range(RMIN, RMAX + 1)}
    while True:
        keep = set()
        for (q, r) in states:
            for rn in range(max(RMIN, r - DR), min(RMAX, r + DR) + 1):
                qn, _ = step(q, LAM_TERM, rn)
                if qn <= QMAX and (qn, rn) in states:
                    keep.add((q, r))
                    break
        if keep == states:
            return states
        states = keep


def mpc_action(q, r_prev, t, N, term):
    """Exact finite horizon MPC by backward dynamic programming over (q, r) states."""
    INF = float("inf")
    # V[k][(q, r)] = optimal cost to go from step k in state (q, r)
    V = {}
    for qq in range(0, QMAX + 1):
        for rr in range(RMIN, RMAX + 1):
            V[(qq, rr)] = 0.0 if (term is None or (qq, rr) in term) else INF
    first_choice = None
    for k in range(N - 1, -1, -1):
        Vk = {}
        choice = {}
        for qq in range(0, QMAX + 1):
            for rr in range(RMIN, RMAX + 1):
                best, bu = INF, None
                for rn in range(max(RMIN, rr - DR), min(RMAX, rr + DR) + 1):
                    qn, rel = step(qq, arrivals(t + k), rn)
                    if qn > QMAX:
                        continue
                    c = 1.0 * rel + 0.1 * qn + V[(qn, rn)]
                    if c < best:
                        best, bu = c, rn
                Vk[(qq, rr)] = best
                choice[(qq, rr)] = bu
        V = Vk
        if k == 0:
            first_choice = choice
    if V[(q, r_prev)] == INF:
        return None
    return first_choice[(q, r_prev)]


def closed_loop(N, term, T=30):
    q, r = 20, 4
    cost = 0.0
    traj = []
    for t in range(T):
        u = mpc_action(q, r, t, N, term)
        if u is None:
            return {"infeasible_at": t, "q": q, "r": r, "cost": cost, "traj": traj}
        q, rel = step(q, arrivals(t), u)
        r = u
        cost += 1.0 * rel + 0.1 * q
        traj.append((t, q, r))
    return {"infeasible_at": None, "cost": cost, "traj": traj}


def example_3_4():
    print("Example 3.4")
    term = terminal_set()
    qmax_by_r = {r: max(q for (q, rr) in term if rr == r) for r in range(RMIN, RMAX + 1) if any(rr == r for (_, rr) in term)}
    print(f"  terminal set: largest safe queue by current rate {qmax_by_r}")
    a = closed_loop(3, None)
    b = closed_loop(3, term)
    c = closed_loop(15, None)
    print(f"  MPC N=3 without terminal set: infeasible at t={a['infeasible_at']} (q={a.get('q')}, r={a.get('r')})")
    print(f"  MPC N=3 with terminal set: feasible={b['infeasible_at'] is None}, closed loop cost {b['cost']:.1f}, "
          f"max queue {max(x[1] for x in b['traj'])}")
    print(f"  MPC N=15 without terminal set: feasible={c['infeasible_at'] is None}, cost {c['cost']:.1f}, "
          f"max queue {max(x[1] for x in c['traj'])}")
    with open("fig03_07_data.csv", "w") as fh:
        fh.write("t,q_N3_noterminal,r_N3_noterminal,q_N3_terminal,r_N3_terminal\n")
        for k in range(30):
            qa = a["traj"][k][1] if k < len(a["traj"]) else ""
            ra = a["traj"][k][2] if k < len(a["traj"]) else ""
            fh.write(f"{k},{qa},{ra},{b['traj'][k][1]},{b['traj'][k][2]}\n")
    return a, b


# ---------------------------------------------------------------------------
# Example 3.5  Generate and verify: language model formulation of the LP
# ---------------------------------------------------------------------------
def example_3_5():
    print("Example 3.5")
    p_ok = 0.70
    for label, miss in (("solver feasibility only", 0.70), ("independent checks", 0.05)):
        acc_wrong = (1 - p_ok) * miss
        acc = p_ok + acc_wrong
        print(f"  {label}: acceptance per attempt {acc:.3f}, expected attempts {1/acc:.2f}, "
              f"residual formulation error {acc_wrong/acc:.3f}")


# ---------------------------------------------------------------------------
# Example 3.6  When to stop the solver; the optimizer's curse
# ---------------------------------------------------------------------------
def example_3_6():
    print("Example 3.6")
    I_inf, tau_s, c = 40.0, 2.0, 4.0
    t_star = tau_s * math.log(I_inf / (tau_s * c))
    net = lambda t: I_inf * (1 - math.exp(-t / tau_s)) - c * t
    print(f"  stop at t*={t_star:.2f} min, net benefit {net(t_star):.1f} veh h; at 10 min {net(10):.1f}; at 1 min {net(1):.1f}")
    # expected maximum of 5 standard normals (numerical integration)
    from scipy.stats import norm
    from scipy.integrate import quad
    k = 5
    em = quad(lambda z: z * k * norm.pdf(z) * norm.cdf(z) ** (k - 1), -10, 10)[0]
    print(f"  E[max of {k} standard normals] = {em:.3f}; with sigma=10 the chosen plan looks {10*em:.1f} veh h better than it is")
    rng = np.random.default_rng(2027)
    est = 100 + 10 * rng.standard_normal((200000, k))
    print(f"  simulation (seed 2027): mean estimated cost of chosen plan {est.min(axis=1).mean():.1f}, true cost 100")


if __name__ == "__main__":
    example_3_1()
    example_3_2()
    example_3_3()
    example_3_4()
    example_3_5()
    example_3_6()
