"""Chapter 2 worked examples: reproduces every number printed in Examples 2.1 to 2.5.

Run:  python3 worked_examples.py
Requires only the Python standard library. Writes the CSV data for Figs. 2.3, 2.5 and 2.8.
"""
import math

# ---------------------------------------------------------------------------
# Example 2.1  Belief of a freeway bottleneck (two state hidden Markov model)
# ---------------------------------------------------------------------------
A_FB = 0.10   # P(free -> breakdown) per 5 min interval
B_BF = 0.30   # P(breakdown -> free)
P_C_B = 0.85  # P(detector says congested | breakdown)
P_C_F = 0.15  # P(detector says congested | free)
B0 = 0.20     # prior probability of breakdown
OBS = ["N", "C", "C", "N", "C", "C"]  # N = not congested, C = congested
C_METER_FREE = 3.0   # cost of metering when the bottleneck is free
C_MISS_BREAK = 7.0   # cost of not metering during a breakdown


def example_2_1():
    theta = C_METER_FREE / (C_METER_FREE + C_MISS_BREAK)
    print("Example 2.1")
    print(f"  metering threshold theta = {theta:.2f}")
    b = B0
    rows = []
    for t, o in enumerate(OBS, start=1):
        pred = b * (1 - B_BF) + (1 - b) * A_FB          # prediction step
        lik_b = P_C_B if o == "C" else 1 - P_C_B
        lik_f = P_C_F if o == "C" else 1 - P_C_F
        post = lik_b * pred / (lik_b * pred + lik_f * (1 - pred))  # update step
        meter = post >= theta
        rows.append((t, o, pred, post, meter))
        print(f"  t={t} obs={o} predicted={pred:.3f} posterior={post:.3f} meter={'yes' if meter else 'no'}")
        b = post
    with open("fig02_03_data.csv", "w") as fh:
        fh.write("interval,observation,predicted_belief,posterior_belief,meter\n")
        for r in rows:
            fh.write(f"{r[0]},{r[1]},{r[2]:.4f},{r[3]:.4f},{int(r[4])}\n")
    return rows


# ---------------------------------------------------------------------------
# Proposition 2.2 check: decay of information in a stale observation
# ---------------------------------------------------------------------------
def stale_gap(d):
    """P(x_{t+d}=B | x_t=B) - P(x_{t+d}=B | x_t=F) for the chain of Example 2.1."""
    pb, pf = 1.0, 0.0
    for _ in range(d):
        pb = pb * (1 - B_BF) + (1 - pb) * A_FB
        pf = pf * (1 - B_BF) + (1 - pf) * A_FB
    return pb - pf


def check_prop_2_3():
    print("Proposition 2.2 check (gap equals (1-a-b)^d)")
    for d in (1, 2, 3, 6):
        print(f"  d={d}: gap={stale_gap(d):.4f}, (1-a-b)^d={(1-A_FB-B_BF)**d:.4f}")


# ---------------------------------------------------------------------------
# Example 2.2  Should the agent call a corridor simulator before acting?
# ---------------------------------------------------------------------------
P_D1 = 0.60          # prior probability that diversion plan D1 is better
LOSS = 120.0         # extra delay (veh h) if the worse plan is chosen
ACC = 0.85           # simulator picks the better plan with this probability
LATENCY = 3.0        # simulator run time (min)
WAIT_COST = 6.0      # delay cost of waiting (veh h per min)


def example_2_2():
    loss_now = min(P_D1, 1 - P_D1) * LOSS
    p_say1 = P_D1 * ACC + (1 - P_D1) * (1 - ACC)
    post1 = P_D1 * ACC / p_say1
    p_say2 = 1 - p_say1
    post2 = (1 - P_D1) * ACC / p_say2
    loss_after = p_say1 * min(post1, 1 - post1) * LOSS + p_say2 * min(post2, 1 - post2) * LOSS
    voi = loss_now - loss_after
    print("Example 2.2")
    print(f"  act now: choose D1, expected loss {loss_now:.1f} veh h")
    print(f"  P(sim says D1)={p_say1:.2f}, posterior D1 better={post1:.3f}")
    print(f"  P(sim says D2)={p_say2:.2f}, posterior D2 better={post2:.3f}")
    print(f"  expected loss after simulation {loss_after:.1f} veh h; VOI={voi:.1f} veh h")
    print(f"  waiting cost {LATENCY*WAIT_COST:.1f} veh h; net benefit {voi-LATENCY*WAIT_COST:.1f}; "
          f"break even latency {voi/WAIT_COST:.1f} min")


# ---------------------------------------------------------------------------
# Example 2.3  A penalty that works today fails when demand grows
#   cost(r) = alpha r^2 + beta (lam - r) + mu max(0, lam - r - Q)
# ---------------------------------------------------------------------------
ALPHA, BETA, QMAX = 0.001, 0.25, 40.0
R_MAX = 300.0


def penalized_rate(lam, mu):
    r0 = BETA / (2 * ALPHA)
    r_pen = (BETA + mu) / (2 * ALPHA)
    need = lam - QMAX
    if need <= r0:
        r = r0
    else:
        r = min(need, r_pen)
    return min(max(r, 0.0), R_MAX)


def example_2_3():
    print("Example 2.3")
    lam0 = 200.0
    r0 = BETA / (2 * ALPHA)
    mu_crit = 2 * ALPHA * (lam0 - QMAX) - BETA
    print(f"  unpenalized optimum r0={r0:.0f} veh; at lam={lam0:.0f} queue would be {lam0-r0:.0f}")
    print(f"  critical penalty weight mu*={mu_crit:.3f}")
    mu = 0.08
    for lam in (lam0, 1.15 * lam0):
        r = penalized_rate(lam, mu)
        print(f"  mu={mu}: lam={lam:.0f} -> r={r:.0f}, queue={lam-r:.0f} (limit {QMAX:.0f}); "
              f"enforced r={max(r0, lam-QMAX):.0f}")
    print(f"  penalty enforces the limit only for lam <= {QMAX + (BETA+mu)/(2*ALPHA):.0f}")
    with open("fig02_05_data.csv", "w") as fh:
        fh.write("demand_veh,queue_penalty_mu008,queue_enforced,storage_limit\n")
        lam = 150.0
        while lam <= 260.0001:
            qp = lam - penalized_rate(lam, mu)
            qe = lam - max(r0, lam - QMAX)
            fh.write(f"{lam:.0f},{qp:.2f},{qe:.2f},{QMAX:.0f}\n")
            lam += 5.0


# ---------------------------------------------------------------------------
# Example 2.4  Robust invariant set for an on ramp queue
#   q+ = q + lam - r,  0 <= q <= Q,  r in [r_min, r_max],  lam in [0, lam_max]
# ---------------------------------------------------------------------------
def max_invariant_upper(Q, r_max, lam_max, iters=200):
    """Backward recursion S_{k+1} = S_k cap Pre(S_k) on sets of form [0, c]."""
    c = Q
    for k in range(iters):
        # Pre([0,c]) = {q : exists r <= r_max with q + lam_max - r <= c}
        c_new = min(c, c - lam_max + r_max)
        if c_new < 0:
            return None, k + 1
        if abs(c_new - c) < 1e-12:
            return c, k + 1
        c = c_new
    return c, iters


def example_2_4():
    print("Example 2.4")
    Q, r_min, r_max = 40.0, 3.0, 15.0
    for lam_max in (12.0, 17.0):
        c, k = max_invariant_upper(Q, r_max, lam_max)
        if c is None:
            print(f"  lam_max={lam_max:.0f}: maximal robust invariant set is empty (after {k} iterations)")
        else:
            print(f"  lam_max={lam_max:.0f}: maximal robust invariant set [0, {c:.0f}] (converged in {k})")
    # admissible rates for lam_max = 12
    for q in (10, 28, 35, 40):
        lo = max(r_min, q + 12 - Q)
        print(f"  q={q}: admissible r in [{lo:.0f}, {r_max:.0f}]")
    # growth when arrivals reach 17 veh/min and the meter runs at r_max
    q = 30.0
    t = 0
    while q <= Q:
        q += 17 - r_max
        t += 1
    print(f"  with lam=17 and r=r_max, a queue of 30 exceeds 40 after {t} min")


# ---------------------------------------------------------------------------
# Example 2.5  Workload aware escalation threshold
#   escalate iff e > theta;  e ~ Uniform(0, E_MAX);  operator is M/M/1
# ---------------------------------------------------------------------------
RATE = 40.0        # proposals per hour
E_MAX = 0.20       # agent error probabilities spread uniformly on [0, 0.2]
MU = 40.0          # operator reviews per hour (mean review time 1.5 min)
C_WRONG = 50.0     # cost of executing a wrong proposal (veh h)
C_REVIEW = 1.0     # cost of one review (veh h equivalent)
C_DELAY = 0.2      # cost per minute of approval delay (veh h)


def escal_rate(theta):
    return RATE * max(0.0, 1 - theta / E_MAX)


def time_in_system_min(theta):
    lam = escal_rate(theta)
    if lam >= MU:
        return float("inf")
    return 60.0 / (MU - lam)


def g(theta):
    return (C_REVIEW + C_DELAY * time_in_system_min(theta)) / C_WRONG


def expected_cost_per_hour(theta):
    lam = escal_rate(theta)
    if lam >= MU:
        return float("inf")
    wrong = RATE * theta ** 2 / (2 * E_MAX)  # executed wrong proposals per hour
    return wrong * C_WRONG + lam * (C_REVIEW + C_DELAY * time_in_system_min(theta))


def example_2_5():
    print("Example 2.5")
    naive = (C_REVIEW + C_DELAY * 1.5) / C_WRONG
    print(f"  naive threshold (review time only) = {naive:.3f}: escalations {escal_rate(naive):.1f}/h, "
          f"utilization {escal_rate(naive)/MU:.2f}, time in system {time_in_system_min(naive):.1f} min")
    lo, hi = 0.0, E_MAX
    for _ in range(100):  # bisection on theta - g(theta) (increasing)
        mid = (lo + hi) / 2
        if mid - g(mid) > 0:
            hi = mid
        else:
            lo = mid
    th = (lo + hi) / 2
    lam = escal_rate(th)
    print(f"  workload aware threshold theta* = {th:.4f}")
    print(f"  escalations {lam:.1f}/h, utilization {lam/MU:.2f}, mean approval time {time_in_system_min(th):.1f} min")
    print(f"  executed wrong proposals {RATE*th**2/(2*E_MAX):.2f}/h; expected cost {expected_cost_per_hour(th):.1f} veh h/h")
    best = min((expected_cost_per_hour(k / 10000), k / 10000) for k in range(1, 2000))
    tb = best[1]; lb = escal_rate(tb)
    print(f"  system optimal threshold (grid) = {tb:.4f}: cost {best[0]:.1f} veh h/h, escalations {lb:.1f}/h, "
          f"utilization {lb/MU:.2f}, mean approval time {time_in_system_min(tb):.1f} min, "
          f"wrong executed {RATE*tb**2/(2*E_MAX):.2f}/h")
    print(f"  naive threshold cost {expected_cost_per_hour(naive):.1f} veh h/h")
    with open("fig02_08_data.csv", "w") as fh:
        fh.write("theta,expected_cost_veh_h_per_h,utilization\n")
        for k in range(10, 201):
            t = k / 1000
            c = expected_cost_per_hour(t)
            fh.write(f"{t:.3f},{c if c != float('inf') else 'nan'},{escal_rate(t)/MU:.3f}\n")
    return th


if __name__ == "__main__":
    example_2_1()
    check_prop_2_3()
    example_2_2()
    example_2_3()
    example_2_4()
    example_2_5()
