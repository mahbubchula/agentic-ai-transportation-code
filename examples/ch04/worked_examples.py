"""Chapter 4 worked examples: reproduces every number printed in Examples 4.1 to 4.6.

Run:  python3 worked_examples.py
Requires numpy. Writes CSV data for Figs. 4.2, 4.3, 4.6, 4.7, 4.8 and 4.9.
"""
import itertools
import numpy as np

GAMMA = 0.95

# ===========================================================================
# Signal MDP used in Examples 4.1, 4.3, 4.5 and 4.6
#   state (q1, q2, phase); queues 0..QC; phase 0 serves approach 1, phase 1 approach 2
#   action 0 = keep the current phase, 1 = switch (one step of lost time, no discharge)
#   discharge up to 2 vehicles per step on the green approach
#   arrivals approach 1: P(0,1,2) = A1 ; approach 2: P(0,1) = A2 ; vehicles beyond QC are lost
# ===========================================================================
QC = 8


def make_signal_mdp(A1, A2, caps=(2, 2)):
    states = [(a, b, p) for a in range(QC + 1) for b in range(QC + 1) for p in (0, 1)]
    idx = {s: i for i, s in enumerate(states)}
    nS, nA = len(states), 2
    P = np.zeros((nA, nS, nS))
    C = np.zeros((nA, nS))
    D = np.zeros((nA, nS))     # expected discharge (throughput), both approaches
    D1 = np.zeros((nA, nS))    # expected discharge of the major approach only
    Q2 = np.zeros((nA, nS))    # expected minor queue after transition
    for (q1, q2, ph) in states:
        s = idx[(q1, q2, ph)]
        for a in (0, 1):
            if a == 1:
                nph, d1, d2 = 1 - ph, 0, 0
            else:
                nph = ph
                d1 = min(q1, caps[0]) if ph == 0 else 0
                d2 = min(q2, caps[1]) if ph == 1 else 0
            for (n1, p1) in enumerate(A1):
                for (n2, p2) in enumerate(A2):
                    pr = p1 * p2
                    if pr == 0:
                        continue
                    r1 = q1 - d1 + n1
                    r2 = q2 - d2 + n2
                    lost = max(0, r1 - QC) + max(0, r2 - QC)
                    nq1, nq2 = min(r1, QC), min(r2, QC)
                    s2 = idx[(nq1, nq2, nph)]
                    P[a, s, s2] += pr
                    C[a, s] += pr * (nq1 + nq2 + 5.0 * lost)
                    D[a, s] += pr * (d1 + d2)
                    D1[a, s] += pr * d1
                    Q2[a, s] += pr * nq2
    return states, idx, P, C, D, D1


def value_iteration(P, C, gamma=GAMMA, tol=1e-6, maximize=False):
    nA, nS, _ = P.shape
    V = np.zeros(nS)
    it = 0
    gaps = []
    while True:
        Q = C + gamma * P @ V
        Vn = Q.max(axis=0) if maximize else Q.min(axis=0)
        gap = np.max(np.abs(Vn - V))
        gaps.append(gap)
        V = Vn
        it += 1
        if gap < tol * (1 - gamma) / (2 * gamma):
            break
    pol = (C + gamma * P @ V)
    pol = pol.argmax(axis=0) if maximize else pol.argmin(axis=0)
    return V, pol, it, gaps


def policy_matrix(P, C, pol):
    nS = P.shape[1]
    Pp = P[pol, np.arange(nS), :]
    Cp = C[pol, np.arange(nS)]
    return Pp, Cp


def stationary(Pp):
    w, v = np.linalg.eig(Pp.T)
    k = np.argmin(np.abs(w - 1))
    pi = np.real(v[:, k])
    return pi / pi.sum()


def max_pressure_policy(states):
    """Serve the longer queue; switch only if the other queue is strictly longer."""
    pol = []
    for (q1, q2, ph) in states:
        served, other = (q1, q2) if ph == 0 else (q2, q1)
        pol.append(1 if other > served else 0)
    return np.array(pol)


def avg_stats(P, C, pol, states, D=None, Q2=None):
    Pp, Cp = policy_matrix(P, C, pol)
    pi = stationary(Pp)
    out = {"avg_cost": float(pi @ Cp)}
    out["avg_q1"] = float(sum(pi[i] * s[0] for i, s in enumerate(states)))
    out["avg_q2"] = float(sum(pi[i] * s[1] for i, s in enumerate(states)))
    out["p_q2_full"] = float(sum(pi[i] for i, s in enumerate(states) if s[1] == QC))
    if D is not None:
        out["throughput"] = float(pi @ D[pol, np.arange(len(states))])
    return out


A1_BASE = [0.5, 0.4, 0.1]   # mean 0.6 veh per step on the major approach
A2_BASE = [0.7, 0.3]        # mean 0.3 veh per step on the minor approach


def example_4_1():
    print("Example 4.1")
    states, idx, P, C, D, D1 = make_signal_mdp(A1_BASE, A2_BASE)
    V, pol, it, gaps = value_iteration(P, C)
    print(f"  states {len(states)}; value iteration converged in {it} iterations")
    print(f"  sup norm gaps: first {gaps[0]:.3f}, after 10 {gaps[9]:.4f}, ratio {gaps[10]/gaps[9]:.3f} (gamma=0.95)")
    s0 = idx[(0, 0, 0)]
    print(f"  optimal discounted cost from empty intersection: {V[s0]:.3f}")
    mp = max_pressure_policy(states)
    Pp, Cp = policy_matrix(P, C, mp)
    Vmp = np.linalg.solve(np.eye(len(states)) - GAMMA * Pp, Cp)
    print(f"  max pressure discounted cost from empty: {Vmp[s0]:.3f} (+{100*(Vmp[s0]/V[s0]-1):.1f}%)")
    so, sm = avg_stats(P, C, pol, states), avg_stats(P, C, mp, states)
    print(f"  long run average cost per step: optimal {so['avg_cost']:.3f}, max pressure {sm['avg_cost']:.3f}")
    diff = [states[i] for i in range(len(states)) if pol[i] != mp[i]]
    print(f"  states where policies differ: {len(diff)}; examples {diff[:6]}")
    # switching rule of optimal policy in phase 0: switch when?
    rows = []
    for q1 in range(QC + 1):
        sw = [q2 for q2 in range(QC + 1) if pol[idx[(q1, q2, 0)]] == 1]
        rows.append((q1, min(sw) if sw else None))
    print(f"  optimal policy in phase 0: smallest minor queue that triggers a switch, by major queue: {rows}")
    with open("fig04_02_data.csv", "w") as fh:
        fh.write("iteration,sup_norm_change\n")
        for k, g in enumerate(gaps, 1):
            fh.write(f"{k},{g:.8f}\n")
    return states, idx, P, C, D, D1, V, pol


# ===========================================================================
# Ramp metering MDP used in Examples 4.2 and 4.4
#   state (q, m): ramp queue 0..10, mainline m = 0 free, 1 dense
#   action r in {1, 2, 3} vehicles released per step
#   arrivals 0..3 with probabilities ARR (mean 1.8)
#   mainline: from free, becomes dense w.p. 0.5 if r = 3, 0.2 if r = 2, 0.05 if r = 1
#             from dense, stays dense w.p. 0.7 if r = 3, 0.5 if r = 2, 0.3 if r = 1
#   cost: ramp queue q' + 8 m' + 20 per vehicle lost to overflow
# ===========================================================================
RQ = 10
ARR = [0.1, 0.25, 0.4, 0.25]
TO_DENSE = {1: 0.05, 2: 0.2, 3: 0.5}
STAY_DENSE = {1: 0.3, 2: 0.5, 3: 0.7}
RATES = (1, 2, 3)


def make_ramp_mdp(w_main=8.0, w_queue=1.0):
    states = [(q, m) for q in range(RQ + 1) for m in (0, 1)]
    idx = {s: i for i, s in enumerate(states)}
    nS, nA = len(states), 3
    P = np.zeros((nA, nS, nS))
    Cq = np.zeros((nA, nS))
    Cm = np.zeros((nA, nS))
    for (q, m) in states:
        s = idx[(q, m)]
        for ai, r in enumerate(RATES):
            pd = TO_DENSE[r] if m == 0 else STAY_DENSE[r]
            for n, pn in enumerate(ARR):
                rel = min(r, q + n)
                raw = q + n - rel
                lost = max(0, raw - RQ)
                nq = min(raw, RQ)
                for nm, pm in ((1, pd), (0, 1 - pd)):
                    pr = pn * pm
                    P[ai, s, idx[(nq, nm)]] += pr
                    Cq[ai, s] += pr * (nq + 20.0 * lost)
                    Cm[ai, s] += pr * (8.0 * nm)
    return states, idx, P, Cq, Cm


def eval_policy(P, C, pol, gamma=GAMMA):
    nS = P.shape[1]
    Pp, Cp = policy_matrix(P, C, pol)
    return np.linalg.solve(np.eye(nS) - gamma * Pp, Cp)


def q_learning(P, C, steps, seed, eps=0.1, record_every=5000):
    rng = np.random.default_rng(seed)
    nA, nS, _ = P.shape
    Q = np.zeros((nA, nS))
    N = np.zeros((nA, nS))
    s = 0
    curve = []
    cumP = np.cumsum(P, axis=2)
    for t in range(1, steps + 1):
        a = rng.integers(nA) if rng.random() < eps else int(np.argmin(Q[:, s]))
        s2 = int(np.searchsorted(cumP[a, s], rng.random()))
        s2 = min(s2, nS - 1)
        c = C[a, s]  # expected stage cost (noise free cost signal for clarity)
        N[a, s] += 1
        alpha = 1.0 / (1 + N[a, s]) ** 0.6
        Q[a, s] += alpha * (c + GAMMA * Q[:, s2].min() - Q[a, s])
        s = s2
        if t % record_every == 0:
            curve.append((t, Q.argmin(axis=0).copy()))
    return Q, curve


def example_4_2():
    print("Example 4.2")
    states, idx, P, Cq, Cm = make_ramp_mdp()
    C = Cq + Cm
    V, pol, it, _ = value_iteration(P, C)
    s0 = idx[(0, 0)]
    print(f"  states {len(states)}; DP optimal value from (0, free) = {V[s0]:.2f}")
    print(f"  optimal rate by state (q: free, dense): " +
          ", ".join(f"{q}:{RATES[pol[idx[(q,0)]]]}/{RATES[pol[idx[(q,1)]]]}" for q in range(RQ + 1)))
    for r_fixed in RATES:
        Vf = eval_policy(P, C, np.full(len(states), RATES.index(r_fixed)))
        print(f"  fixed rate {r_fixed}: value {Vf[s0]:.2f}")
    seeds = [1, 2, 3, 4, 5]
    rows = {}
    finals = []
    for sd in seeds:
        Q, curve = q_learning(P, C, 200000, sd)
        for (t, g) in curve:
            rows.setdefault(t, []).append(eval_policy(P, C, g)[s0])
        gpol = Q.argmin(axis=0)
        finals.append(eval_policy(P, C, gpol)[s0])
        agree = np.mean(gpol == pol)
        print(f"  seed {sd}: greedy policy value after 200k steps {finals[-1]:.2f}; agrees with DP in {100*agree:.0f}% of states")
    with open("fig04_03_data.csv", "w") as fh:
        fh.write("step," + ",".join(f"seed{s}" for s in seeds) + ",dp_optimum\n")
        for t in sorted(rows):
            fh.write(f"{t}," + ",".join(f"{v:.3f}" for v in rows[t]) + f",{V[s0]:.3f}\n")
    early = np.mean(rows[5000]); mid = np.mean(rows[50000])
    print(f"  mean greedy value over seeds: 5k steps {early:.2f}, 50k {mid:.2f}, 200k {np.mean(finals):.2f}; optimum {V[s0]:.2f}")
    return states, idx, P, Cq, Cm, V, pol


def example_4_3(states, idx, P, C, D, D1, pol_delay):
    print("Example 4.3")
    # reward = throughput of the major approach only (a corridor indicator)
    _, pol_t, _, _ = value_iteration(P, D1, maximize=True)
    st = avg_stats(P, C, pol_t, states, D)
    sd = avg_stats(P, C, pol_delay, states, D)
    for name, s_ in (("major throughput reward", st), ("total delay cost", sd)):
        print(f"  {name}: vehicles served {s_['throughput']:.3f}/step of 0.900 arriving; mean queues major {s_['avg_q1']:.2f}, "
              f"minor {s_['avg_q2']:.2f}; P(minor queue full) {s_['p_q2_full']:.3f}; average delay cost {s_['avg_cost']:.2f}")
    with open("fig04_06_data.csv", "w") as fh:
        fh.write("q1_major,q2_minor,switch_delay_policy,switch_major_reward_policy\n")
        for q1 in range(QC + 1):
            for q2 in range(QC + 1):
                s = idx[(q1, q2, 0)]
                fh.write(f"{q1},{q2},{int(pol_delay[s])},{int(pol_t[s])}\n")
    _, pol_all, _, _ = value_iteration(P, D, maximize=True)
    sa = avg_stats(P, C, pol_all, states, D)
    print(f"  total throughput reward (both approaches): served {sa['throughput']:.3f}/step, minor queue {sa['avg_q2']:.2f}, cost {sa['avg_cost']:.2f}")
    return st, sd


def cmdp_lp(P, Cobj, Ccon, limit, s0, gamma=GAMMA):
    """Exact constrained MDP by linear programming over discounted occupancy measures."""
    from scipy.optimize import linprog
    nA, nS, _ = P.shape
    nv = nA * nS
    c = Cobj.reshape(-1)
    A_eq = np.zeros((nS, nv)); b_eq = np.zeros(nS); b_eq[s0] = 1.0
    for a in range(nA):
        for s in range(nS):
            j = a * nS + s
            A_eq[s, j] += 1.0
            A_eq[:, j] -= gamma * P[a, s, :]
    res = linprog(c, A_ub=[Ccon.reshape(-1)], b_ub=[limit], A_eq=A_eq, b_eq=b_eq,
                  bounds=[(0, None)] * nv, method="highs")
    rho = res.x.reshape(nA, nS)
    mixed = int(np.sum((rho > 1e-9).sum(axis=0) > 1))
    return res.fun, -res.ineqlin.marginals[0], mixed


def example_4_4(states, idx, P, Cq, Cm):
    print("Example 4.4")
    s0 = idx[(0, 0)]
    QBAR = 40.0
    V0, pol0, _, _ = value_iteration(P, Cm)
    print(f"  unconstrained (mainline only): mainline {eval_policy(P, Cm, pol0)[s0]:.2f}, queue {eval_policy(P, Cq, pol0)[s0]:.2f}")
    lam, eta = 0.0, 0.005
    hist = []
    sum_q = sum_m = 0.0
    for k in range(400):
        V, pol, _, _ = value_iteration(P, Cm + lam * Cq)
        jq = eval_policy(P, Cq, pol)[s0]
        jm = eval_policy(P, Cm, pol)[s0]
        sum_q += jq; sum_m += jm
        hist.append((k, lam, jq, jm, sum_q / (k + 1), sum_m / (k + 1)))
        lam = max(0.0, lam + eta * (jq - QBAR))
    for k in (0, 10, 50, 100, 200, 399):
        h = hist[k]
        print(f"  iter {k}: lambda {h[1]:.3f}, queue {h[2]:.2f} (avg {h[4]:.2f}), mainline {h[3]:.2f} (avg {h[5]:.2f})")
    opt, mult, mixed = cmdp_lp(P, Cm, Cq, QBAR, s0)
    print(f"  exact CMDP optimum (randomized policy, LP): mainline {opt:.2f}; Lagrange multiplier {mult:.3f}; states with mixed actions {mixed}")
    best = None
    for lam_s in np.linspace(0, 1, 1001):
        V, pol, _, _ = value_iteration(P, Cm + lam_s * Cq)
        jq = eval_policy(P, Cq, pol)[s0]; jm = eval_policy(P, Cm, pol)[s0]
        if jq <= QBAR and (best is None or jm < best[1]):
            best = (lam_s, jm, jq)
    print(f"  best deterministic Lagrangian policy meeting the limit: lambda {best[0]:.3f}, mainline {best[1]:.2f}, queue {best[2]:.2f}")
    with open("fig04_07_data.csv", "w") as fh:
        fh.write("iteration,lambda,queue_cost,mainline_cost,avg_queue_cost,avg_mainline_cost,limit\n")
        for h in hist:
            fh.write(f"{h[0]},{h[1]:.5f},{h[2]:.3f},{h[3]:.3f},{h[4]:.3f},{h[5]:.3f},{QBAR}\n")
    return hist


def example_4_5(states, idx, P, C, pol_opt):
    print("Example 4.5")
    rng = np.random.default_rng(2027)
    nS = len(states)
    mp = max_pressure_policy(states)
    H = 20
    eps_b = 0.2

    def probs(det, eps):
        pr = np.full((nS, 2), eps / 2)
        pr[np.arange(nS), det] += 1 - eps
        return pr

    pb = probs(mp, eps_b)
    targets = {"near (max pressure, eps 0.05)": probs(mp, 0.05),
               "far (optimal policy, eps 0.05)": probs(pol_opt, 0.05)}
    cumP = np.cumsum(P, axis=2)
    s_start = idx[(2, 2, 0)]

    def true_value(pt):
        V = np.zeros(nS)
        for _ in range(H):
            V = (pt * (C.T + GAMMA * (P @ V).T)).sum(axis=1)
        return V[s_start]

    def run_episode(pol_probs, r):
        s = s_start; traj = []
        for t in range(H):
            a = 0 if r.random() < pol_probs[s, 0] else 1
            s2 = min(int(np.searchsorted(cumP[a, s], r.random())), nS - 1)
            traj.append((s, a, C[a, s]))
            s = s2
        return traj

    reps, n_ep = 50, 500
    results = {}
    for name, pt in targets.items():
        tv = true_value(pt)
        ests, esss = [], []
        for rep in range(reps):
            vals = []; wts = []
            for e in range(n_ep):
                traj = run_episode(pb, rng)
                w = 1.0; g = 0.0
                for t, (s, a, c) in enumerate(traj):
                    w *= pt[s, a] / pb[s, a]
                    g += (GAMMA ** t) * w * c   # per decision importance sampling
                vals.append(g); wts.append(w)
            wts = np.array(wts)
            ests.append(np.mean(vals))
            esss.append(wts.sum() ** 2 / (wts ** 2).sum())
        ests = np.array(ests)
        results[name] = (tv, ests.mean(), ests.std(), np.mean(esss))
        print(f"  target {name}: true value {tv:.2f}; IS mean {ests.mean():.2f}, std across replications {ests.std():.2f}, "
              f"mean effective sample size {np.mean(esss):.0f} of {n_ep}")
    with open("fig04_08_data.csv", "w") as fh:
        fh.write("target,true_value,is_mean,is_std,effective_sample_size\n")
        for k, v in results.items():
            fh.write(f"{k},{v[0]:.3f},{v[1]:.3f},{v[2]:.3f},{v[3]:.1f}\n")


def example_4_6():
    print("Example 4.6")
    st, idx, P_s, C_s, _, _ = make_signal_mdp(A1_BASE, A2_BASE, caps=(2, 2))   # simulator
    _, pol_sim, _, _ = value_iteration(P_s, C_s)
    cost_sim = avg_stats(P_s, C_s, pol_sim, st)["avg_cost"]
    # (a) demand error: real major demand mean 1.0 instead of 0.6
    _, _, P_d, C_d, _, _ = make_signal_mdp([0.3, 0.4, 0.3], A2_BASE, caps=(2, 2))
    _, pol_d, _, _ = value_iteration(P_d, C_d)
    a_d = avg_stats(P_d, C_d, pol_sim, st)["avg_cost"]; o_d = avg_stats(P_d, C_d, pol_d, st)["avg_cost"]
    # (b) dynamics error: real saturation flow is 1 veh per step instead of 2
    _, _, P_r, C_r, _, _ = make_signal_mdp(A1_BASE, A2_BASE, caps=(1, 1))
    _, pol_r, _, _ = value_iteration(P_r, C_r)
    a_r = avg_stats(P_r, C_r, pol_sim, st)["avg_cost"]; o_r = avg_stats(P_r, C_r, pol_r, st)["avg_cost"]
    print(f"  simulator: predicted average cost {cost_sim:.3f} per step")
    print(f"  (a) demand 67% higher: policy {a_d:.3f}, real optimum {o_d:.3f}, gap {100*(a_d/o_d-1):.1f}%")
    print(f"  (b) saturation flow halved: policy {a_r:.3f}, real optimum {o_r:.3f}, gap {100*(a_r/o_r-1):.1f}%; "
          f"realized cost is {a_r/cost_sim:.1f} times the simulator prediction")
    with open("fig04_09_data.csv", "w") as fh:
        fh.write("case,simulator_prediction,policy_in_real,real_optimum\n")
        fh.write(f"demand_error,{cost_sim:.4f},{a_d:.4f},{o_d:.4f}\n")
        fh.write(f"saturation_flow_error,{cost_sim:.4f},{a_r:.4f},{o_r:.4f}\n")


if __name__ == "__main__":
    states, idx, P, C, D, D1, V, pol = example_4_1()
    ramp = example_4_2()
    example_4_3(states, idx, P, C, D, D1, pol)
    example_4_4(ramp[0], ramp[1], ramp[2], ramp[3], ramp[4])
    example_4_5(states, idx, P, C, pol)
    example_4_6()
