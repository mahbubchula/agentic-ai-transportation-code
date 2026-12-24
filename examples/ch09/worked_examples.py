"""Chapter 9 worked examples: reproduces every number printed in Examples 9.1 to 9.6.

Run:  python3 worked_examples.py
Requires numpy only. Writes CSV data for the data figures of Chapter 9.

Parameters. Traffic parameters marked PUBLISHED are taken from the cited study.
Parameters marked ILLUSTRATIVE are stated assumptions chosen to be plausible for
teaching; they are varied in the exercises.
"""
import csv
import math

import numpy as np


def write_csv(name, header, rows):
    with open(name, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


# ===========================================================================
# Common parameters
# ===========================================================================
CAP_DROP = 0.10        # queue discharge 10% below capacity (PUBLISHED: Cassidy & Bertini, 1999; range 2 to 11% at 27 bottlenecks in the Twin Cities, Zhang & Levinson, 2004)
Q3 = 6000.0            # capacity of a three lane motorway section, veh/h (ILLUSTRATIVE, 2000 veh/h/lane)
INC_FACTOR = 0.36      # remaining capacity factor with one of three lanes blocked (PUBLISHED: Knoop et al., 2009)


# ===========================================================================
# Example 9.1  The value of preventing breakdown (cumulative curves)
# ===========================================================================
def queue_delay(d_peak, d_off, T, discharge):
    """Point queue: demand d_peak for T hours, then d_off; constant discharge.
    Returns peak queue (veh), clearing time after the peak (h), total delay (veh h)."""
    if d_peak <= discharge:
        return 0.0, 0.0, 0.0
    qmax = (d_peak - discharge) * T
    if d_off >= discharge:
        return qmax, math.inf, math.inf
    clear = qmax / (discharge - d_off)
    return qmax, clear, 0.5 * qmax * (T + clear)


def example_9_1():
    print("Example 9.1  value of preventing breakdown")
    d_peak, d_off, T = 6600.0, 5000.0, 1.0
    q0, c0, w0 = queue_delay(d_peak, d_off, T, (1 - CAP_DROP) * Q3)
    q1, c1, w1 = queue_delay(d_peak, d_off, T, Q3)
    print(f"  breakdown (discharge {(1-CAP_DROP)*Q3:.0f}): peak queue {q0:.0f} veh, clears {c0:.2f} h after peak, delay {w0:.0f} veh h")
    print(f"  held at capacity (discharge {Q3:.0f}): peak queue {q1:.0f} veh, clears {c1:.2f} h after peak, delay {w1:.0f} veh h")
    print(f"  delay saved {w0-w1:.0f} veh h ({100*(w0-w1)/w0:.0f}%)")
    for drop in (0.02, 0.05, 0.10, 0.11):
        q, c, w = queue_delay(d_peak, d_off, T, (1 - drop) * Q3)
        print(f"  capacity drop {drop:.2f}: delay {w:.0f} veh h, ratio to held at capacity {w/w1:.2f}")
    # cumulative curves for the figure, minute steps
    rows = []
    A = D0 = D1 = 0.0
    for m in range(0, 301):
        t = m / 60.0
        rows.append([m, round(A, 1), round(D0, 1), round(D1, 1)])
        dem = d_peak if t < T else d_off
        A += dem / 60.0
        D0 = min(A, D0 + (1 - CAP_DROP) * Q3 / 60.0) if A - D0 > 1e-9 or dem > (1 - CAP_DROP) * Q3 else A
        D1 = min(A, D1 + Q3 / 60.0)
    write_csv("fig09_02_data.csv", ["minute", "cumulative_arrivals", "departures_breakdown", "departures_held"], rows)


# ===========================================================================
# Cell transmission model with on ramps, capacity drop and a boundary flow limit
# ===========================================================================
DT = 10.0 / 3600.0     # h
L = 0.5                # km per cell
VF = 100.0             # km/h free flow speed
RHO_J_LANE = 150.0     # jam density per lane (veh/km/lane)


class Motorway:
    def __init__(self, ncell, lanes, ramps, bottleneck, drop=CAP_DROP):
        self.n = ncell
        self.lanes = np.array(lanes, float)
        self.Q = 2000.0 * self.lanes
        self.rhoj = RHO_J_LANE * self.lanes
        self.rhoc = self.Q / VF
        self.w = self.Q / (self.rhoj - self.rhoc)
        self.ramps = ramps            # dict cell -> storage (veh)
        self.b = bottleneck           # index of the cell whose outflow drops when the cell upstream is congested
        self.drop = drop

    def run(self, mainline_demand, ramp_demand, controller, minutes, limit=None):
        """controller(t_min, state) -> dict ramp_cell -> metering rate (veh/h).
        limit(t_min, state) -> flow limit (veh/h) on the boundary into the bottleneck cell, or None."""
        n = self.n
        dens = np.zeros(n)
        upq = 0.0
        rq = {c: 0.0 for c in self.ramps}
        rates = {c: 1800.0 for c in self.ramps}
        broken = False
        tts = 0.0
        spill = 0.0
        steps = int(minutes * 60 / 10)
        log = []
        dropped_steps = 0
        flim = None
        for k in range(steps):
            t = k * DT * 60.0
            if k % 6 == 0:       # control update each minute
                state = dict(dens=dens.copy(), rq=dict(rq), t=t, model=self)
                rates = controller(t, state)
                if limit is not None:
                    flim = limit(t, state)
            # sending and receiving
            S = np.minimum(VF * dens, self.Q)
            R = np.minimum(self.Q, self.w * (self.rhoj - dens))
            # capacity drop: hysteresis on congestion of the cell upstream of the bottleneck
            up = dens[self.b - 1]
            if up > 1.05 * self.rhoc[self.b - 1]:
                broken = True
            elif up < 0.9 * self.rhoc[self.b - 1]:
                broken = False
            if broken:
                S[self.b] = min(S[self.b], (1 - self.drop) * self.Q[self.b])
                dropped_steps += 1
            flows = np.zeros(n + 1)            # flows[i] = into cell i from i-1 (flows[0] from origin queue)
            ramp_in = {}
            # origin
            dem0 = mainline_demand(t)
            send0 = min(upq / DT + dem0, self.Q[0])
            flows[0] = min(send0, R[0])
            for i in range(1, n + 1):
                s = S[i - 1]
                r = R[i] if i < n else math.inf
                if i == n:
                    flows[i] = s
                    continue
                if limit is not None and flim is not None and i == self.b:
                    s = min(s, flim)
                if i in self.ramps:
                    rd = ramp_demand[i](t)
                    rs = min(rq[i] / DT + rd, rates[i])
                    tot = s + rs
                    if tot <= r:
                        flows[i] = s
                        ramp_in[i] = rs
                    else:
                        share = rs / tot if tot > 0 else 0
                        ramp_in[i] = r * share
                        flows[i] = r - ramp_in[i]
                else:
                    flows[i] = min(s, r)
            # update
            upq += (dem0 - flows[0]) * DT
            for i in range(n):
                inflow = flows[i] + ramp_in.get(i, 0.0)
                dens[i] += (inflow - flows[i + 1]) * DT / L
            for c in self.ramps:
                rq[c] += (ramp_demand[c](t) - ramp_in.get(c, 0.0)) * DT
                rq[c] = max(rq[c], 0.0)
                spill = max(spill, rq[c] - self.ramps[c])
            tts += (dens.sum() * L + upq + sum(rq.values())) * DT
            if k % 6 == 0:
                log.append([round(t, 1), round(dens[self.b - 1] / self.lanes[self.b - 1], 2),
                            round(flows[self.b + 1], 0), round(upq, 1)] +
                           [round(rq[c], 1) for c in sorted(self.ramps)] +
                           [round(rates[c], 0) for c in sorted(self.ramps)] +
                           [round(flim, 0) if flim is not None else ""])
        return dict(tts=tts, broken_min=dropped_steps * 10 / 60.0, spill=spill, log=log)


def trapezoid(base, peak, t0, t1, t2, t3):
    def f(t):
        if t < t0 or t >= t3:
            return base
        if t < t1:
            return base + (peak - base) * (t - t0) / (t1 - t0)
        if t < t2:
            return peak
        return peak + (base - peak) * (t - t2) / (t3 - t2)
    return f


# ===========================================================================
# Example 9.2  Local against coordinated ramp metering
# ===========================================================================
R1, R2 = 4, 12                      # ramp cells
STORE = {R1: 500.0, R2: 80.0}       # ramp storage, veh (ILLUSTRATIVE)
K_R = 70.0                          # ALINEA gain, (veh/h) per (veh/km), one minute updates (ILLUSTRATIVE)
RMIN, RMAX = 200.0, 1800.0
TARGET = 0.97                       # target density as a fraction of critical density


def corridor():
    return Motorway(20, [3] * 20, dict(STORE), bottleneck=R2)


MAIN = trapezoid(4300, 4800, 20, 40, 100, 120)
RAMP = {R1: trapezoid(500, 800, 20, 40, 100, 120), R2: trapezoid(400, 650, 20, 40, 100, 120)}


def no_control(t, s):
    return {R1: RMAX, R2: RMAX}


def make_local():
    mem = {R1: RMAX, R2: RMAX}

    def ctrl(t, s):
        m = s["model"]
        for c in (R1, R2):
            rho = s["dens"][c + 1] if c == R1 else s["dens"][R2 + 1]
            target = TARGET * m.rhoc[c]
            r = mem[c] + K_R * (target - rho)
            r = min(max(r, RMIN), RAMP[c](t) + s["rq"][c] * 60.0, RMAX)   # anti windup
            if s["rq"][c] > 0.9 * STORE[c]:       # queue override
                r = RMAX
            mem[c] = r
        return dict(mem)
    return ctrl


T_STORE = 2.0 / 60.0                 # horizon (h) for the storage protection of the short ramp


def make_coordinated():
    """Master and slave coordination in the spirit of HERO (Papamichail et al., 2010): a bottleneck
    ALINEA loop sets the total ramp flow; the short ramp receives the rate its storage requires and the
    long ramp absorbs the remainder."""
    tot = {"r": 2 * RMAX}

    def ctrl(t, s):
        m = s["model"]
        rho = s["dens"][R2 + 1]
        target = TARGET * m.rhoc[R2 + 1]
        d1, d2 = RAMP[R1](t), RAMP[R2](t)
        q1, q2 = s["rq"][R1], s["rq"][R2]
        cap_r = d1 + d2 + (q1 + q2) * 60.0
        tot["r"] = min(max(tot["r"] + K_R * (target - rho), 2 * RMIN), cap_r, 2 * RMAX)   # anti windup
        # short ramp: never let its queue exceed 80% of storage within the horizon
        r2_need = d2 - (0.8 * STORE[R2] - q2) / T_STORE
        share2 = tot["r"] * d2 / (d1 + d2)
        r2 = min(max(share2, r2_need, RMIN), RMAX)
        r1 = min(max(tot["r"] - r2, RMIN), RMAX)
        if q1 > 0.9 * STORE[R1]:
            r1 = RMAX
        return {R1: r1, R2: r2}
    return ctrl


def example_9_2():
    print("Example 9.2  local against coordinated ramp metering")
    res = {}
    for name, ctrl in [("no control", no_control), ("local ALINEA", make_local()), ("coordinated", make_coordinated())]:
        r = corridor().run(MAIN, RAMP, ctrl, 180)
        res[name] = r
        mx = [max(x[4] for x in r["log"]), max(x[5] for x in r["log"])]
        print(f"  {name:13s} total time {r['tts']:7.1f} veh h | breakdown {r['broken_min']:5.1f} min | "
              f"max ramp queues {mx[0]:.0f} / {mx[1]:.0f} veh | storage exceeded by {r['spill']:.0f} veh")
    base = res["no control"]["tts"]
    for k in ("local ALINEA", "coordinated"):
        print(f"  saving of {k}: {base-res[k]['tts']:.1f} veh h ({100*(base-res[k]['tts'])/base:.1f}%)")
    global K_R
    saved = K_R
    for gain in (70.0, 80.0, 90.0, 100.0):
        K_R = gain
        g = corridor().run(MAIN, RAMP, make_coordinated(), 180)
        print(f"  coordinated rule with gain {gain:.0f}: total time {g['tts']:.1f} veh h, breakdown {g['broken_min']:.1f} min")
    K_R = saved
    rows = []
    for a, b, c in zip(res["no control"]["log"], res["local ALINEA"]["log"], res["coordinated"]["log"]):
        rows.append([a[0], a[1], b[1], c[1], b[4], b[5], c[4], c[5]])
    write_csv("fig09_03_data.csv", ["minute", "density_per_lane_no_control", "density_per_lane_local",
                                    "density_per_lane_coordinated", "ramp1_queue_local", "ramp2_queue_local",
                                    "ramp1_queue_coordinated", "ramp2_queue_coordinated"], rows)
    return res


# ===========================================================================
# Example 9.3  Mainstream control with partial compliance
# ===========================================================================
LANE_DROP = 12           # cells 0..11 have four lanes, 12.. have three
Q_UP = 8000.0            # four lane capacity upstream of the drop


def lane_drop_road():
    return Motorway(20, [4] * LANE_DROP + [3] * 8, {}, bottleneck=LANE_DROP)


MAIN_LD = trapezoid(5200, 6400, 20, 35, 95, 110)
VSL_CELL = LANE_DROP - 4  # flow limit applied on the boundary into cell 8 (2 km upstream of the drop)


def make_fixed_limit(target, comp):
    def lim(t, s):
        return target, comp
    return lim


K_F = 1.0                # flow feedback gain per one minute update (ILLUSTRATIVE)
Q_SET = 5800.0           # flow set point into the lane drop (ILLUSTRATIVE)


def make_feedback_limit(comp, lo=3000.0):
    """Flow feedback: the agent adjusts the posted limit so that the measured flow crossing
    the control boundary tracks the set point, whatever the compliance."""
    mem = {"q": Q_SET}

    def lim(t, s):
        f = s.get("flow", None)
        if f is not None:
            mem["q"] = min(max(mem["q"] + K_F * (Q_SET - f), lo), Q_SET + 200.0)   # anti windup
        return mem["q"], comp
    return lim


def run_two_points(m, limit):
    """CTM with the flow limit at VSL_CELL and capacity drop at the lane drop (m.b)."""
    n = m.n
    dens = np.zeros(n)
    upq = 0.0
    broken = False
    tts = 0.0
    dropped = 0
    flim = None
    last_flow = None
    log = []
    for k in range(int(180 * 6)):
        t = k * DT * 60.0
        if k % 6 == 0 and limit is not None:
            flim = limit(t, dict(dens=dens.copy(), model=m, flow=last_flow))
        S = np.minimum(VF * dens, m.Q)
        R = np.minimum(m.Q, m.w * (m.rhoj - dens))
        up = dens[m.b - 1]
        if up > 1.05 * m.rhoc[m.b]:            # congestion upstream of the drop (density above three lane critical)
            broken = True
        elif up < 0.9 * m.rhoc[m.b]:
            broken = False
        if broken:
            S[m.b - 1] = min(S[m.b - 1], (1 - m.drop) * m.Q[m.b])
            dropped += 1
        flows = np.zeros(n + 1)
        dem0 = MAIN_LD(t)
        flows[0] = min(min(upq / DT + dem0, m.Q[0]), R[0])
        for i in range(1, n):
            s = S[i - 1]
            if flim is not None and i == VSL_CELL:
                q, comp = flim
                s = min(s, comp * q + (1 - comp) * s)     # noncompliant drivers pass at the arriving flow
            flows[i] = min(s, R[i])
        flows[n] = S[n - 1]
        upq += (dem0 - flows[0]) * DT
        dens += (flows[:n] - flows[1:]) * DT / L
        tts += (dens.sum() * L + upq) * DT
        last_flow = flows[VSL_CELL]
        if k % 6 == 0:
            log.append([round(t, 1), round(flows[m.b], 0), round(dens[m.b - 1] / 4, 2),
                        round(flim[0], 0) if flim is not None else ""])
    return dict(tts=tts, broken_min=dropped * 10 / 60.0, log=log)


def example_9_3():
    print("Example 9.3  mainstream control with partial compliance")
    m = lane_drop_road()
    print(f"  three lane capacity {m.Q[LANE_DROP]:.0f} veh/h; four lane capacity {m.Q[0]:.0f} veh/h")
    base = run_two_points(m, None)
    print(f"  no control: total time {base['tts']:.1f} veh h, breakdown {base['broken_min']:.1f} min")
    target = 5800.0
    thr = (Q_UP - Q3) / (Q_UP - target)
    print(f"  fixed limit {target:.0f} veh/h: compliance needed once a queue forms upstream of the boundary {thr:.3f}")
    rows = []
    for comp in (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 1.0):
        rf = run_two_points(lane_drop_road(), make_fixed_limit(target, comp))
        rb = run_two_points(lane_drop_road(), make_feedback_limit(comp))
        rows.append([comp, round(base["tts"], 1), round(rf["tts"], 1), round(rb["tts"], 1),
                     round(rf["broken_min"], 1), round(rb["broken_min"], 1)])
        print(f"  compliance {comp:.2f}: fixed limit {rf['tts']:.1f} veh h (breakdown {rf['broken_min']:.1f} min) | "
              f"feedback {rb['tts']:.1f} veh h (breakdown {rb['broken_min']:.1f} min)")
    write_csv("fig09_04_data.csv", ["compliance", "tts_no_control", "tts_fixed_limit", "tts_feedback",
                                    "breakdown_min_fixed", "breakdown_min_feedback"], rows)
    print(f"  feedback compliance threshold with lower limit 3000 veh/h: {(Q_UP-Q_SET)/(Q_UP-3000):.2f}")
    global K_F
    saved = K_F
    for gain in (1.0, 2.0, 3.0):
        K_F = gain
        out = [(c, run_two_points(lane_drop_road(), make_feedback_limit(c))["broken_min"])
               for c in (0.45, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)]
        print(f"  feedback gain {gain:.1f}: breakdown minutes by compliance "
              + ", ".join(f"{c:.2f}: {b:.0f}" for c, b in out))
    K_F = saved


# ===========================================================================
# Example 9.4  Perimeter control of a city centre (macroscopic fundamental diagram)
# ===========================================================================
NJ = 10000.0      # jam accumulation (veh) (ILLUSTRATIVE)
GMAX = 12000.0    # maximum trip completion rate (veh/h) at n = NJ/2 (ILLUSTRATIVE)
U_MIN = 1000.0    # minimum perimeter inflow (veh/h)
KP, KI = 20.0, 2.0   # PI gains, (veh/h) per veh, per one minute step (ILLUSTRATIVE)


def G(n):
    x = min(max(n / NJ, 0.0), 1.0)
    return 4 * GMAX * x * (1 - x)


D_INT = trapezoid(6000, 8000, 30, 45, 135, 150)    # internally generated trips (veh/h)
D_BND = trapezoid(4000, 6500, 30, 45, 135, 150)    # trips arriving at the perimeter (veh/h)


def supply(n):
    """Entry supply of the region (veh/h): unrestricted up to 80% of jam, falling to zero at jam."""
    if n <= 0.8 * NJ:
        return math.inf
    return max(0.0, 5 * GMAX * (NJ - n) / NJ)


def run_mfd(policy, minutes=300, dt=1 / 60):
    """Single region. Internal trips start inside the region; boundary trips wait at the perimeter.
    policy = 'none' or a target accumulation for PI gating (Keyvan-Ekbatani et al., 2012)."""
    n, qb, qi, tts, done = 2000.0, 0.0, 0.0, 0.0, 0.0
    u_prev, n_prev = 6000.0, 2000.0
    log = []
    for k in range(int(minutes)):
        t = float(k)
        dint, dbnd = D_INT(t), D_BND(t)
        if policy == "none":
            u = dbnd + qb / dt
        else:
            u = u_prev - KP * (n - n_prev) + KI * (policy - n)
            u = min(max(u, U_MIN), dbnd + qb / dt)
        # internal trips cannot be gated; both streams are limited by the entry supply
        want_i = dint + qi / dt
        sup = supply(n)
        tot = want_i + u
        if tot > sup:
            fi = sup * want_i / tot
            u = sup - fi
        else:
            fi = want_i
        n_prev = n
        g = G(n)
        n = max(n + (fi + u - g) * dt, 0.0)
        qb = max(qb + (dbnd - u) * dt, 0.0)
        qi = max(qi + (dint - fi) * dt, 0.0)
        u_prev = u
        tts += (n + qb + qi) * dt
        done += g * dt
        log.append([k, round(n, 0), round(qb + qi, 0), round(g, 0), round(u, 0)])
    return dict(tts=tts, done=done, nmax=max(x[1] for x in log), qmax=max(x[2] for x in log),
                n_end=log[-1][1], log=log)


def example_9_4():
    print("Example 9.4  perimeter control")
    nc = NJ / 2
    for lam in (8000.0, 11000.0):
        disc = math.sqrt(1 - lam / GMAX)
        n1, n2 = nc * (1 - disc), nc * (1 + disc)
        print(f"  constant inflow {lam:.0f}: equilibria {n1:.0f} (stable) and {n2:.0f} (unstable)")
    a = run_mfd("none")
    print(f"  no control: total time {a['tts']:.0f} veh h, trips completed {a['done']:.0f}, peak accumulation {a['nmax']:.0f}, "
          f"accumulation after 300 min {a['n_end']:.0f}, peak waiting outside {a['qmax']:.0f}")
    res = {"none": a}
    for nhat in (4000.0, 4500.0, 5000.0):
        b = run_mfd(nhat)
        res[nhat] = b
        print(f"  gating at {nhat:.0f}: total time {b['tts']:.0f} veh h, trips completed {b['done']:.0f}, "
              f"peak accumulation {b['nmax']:.0f}, peak perimeter queue {b['qmax']:.0f}")
    b = res[4500.0]
    inside = sum(x[1] for x in b["log"]) / 60
    outside = sum(x[2] for x in b["log"]) / 60
    print(f"  gating at 4500: time inside {inside:.0f} veh h, waiting at the perimeter {outside:.0f} veh h")
    rows = [[x[0], x[1], y[1], y[2], x[3], y[3]] for x, y in zip(a["log"], b["log"])]
    write_csv("fig09_05_data.csv", ["minute", "accumulation_no_control", "accumulation_gating",
                                    "waiting_outside_gating", "completion_rate_no_control",
                                    "completion_rate_gating"], rows)


# ===========================================================================
# Example 9.5  The incident timeline
# ===========================================================================
D_INC = 4500.0                         # demand during the incident, veh/h (ILLUSTRATIVE)
C_INC = INC_FACTOR * Q3                # capacity with one of three lanes blocked
MU = (1 - CAP_DROP) * Q3               # queue discharge after clearance
PHASES = {"detection": 6.0, "verification": 4.0, "response": 20.0, "clearance": 30.0}   # minutes (ILLUSTRATIVE)


def incident_delay(T_h, D=D_INC, c=C_INC, mu=MU):
    return 0.5 * (D - c) * T_h ** 2 * (mu - c) / (mu - D)


def example_9_5():
    print("Example 9.5  incident timeline")
    T = sum(PHASES.values()) / 60.0
    W = incident_delay(T)
    qmax = (D_INC - C_INC) * T
    clear = qmax / (MU - D_INC)
    print(f"  incident capacity {C_INC:.0f} veh/h, discharge after clearance {MU:.0f} veh/h, duration {T*60:.0f} min")
    print(f"  peak queue {qmax:.0f} veh, queue clears {clear*60:.0f} min after the lane reopens, total delay {W:.0f} veh h")
    marg = (D_INC - C_INC) * T * (MU - C_INC) / (MU - D_INC) / 60.0
    print(f"  marginal delay of one more minute {marg:.1f} veh h")
    # agent assisted timeline
    new = dict(PHASES)
    new["detection"], new["verification"], new["response"] = 2.0, 1.0, 16.0
    T2 = sum(new.values()) / 60.0
    W2 = incident_delay(T2)
    print(f"  agent assisted: duration {T2*60:.0f} min, delay {W2:.0f} veh h, saving {W-W2:.0f} veh h ({100*(W-W2)/W:.0f}%)")
    # sensitivity to demand and to discharge after clearance (no capacity drop)
    for D in (4000.0, 4500.0, 5000.0):
        print(f"  demand {D:.0f}: delay {incident_delay(T, D):.0f} veh h; without capacity drop after clearance "
              f"{incident_delay(T, D, mu=Q3):.0f} veh h")
    rows = []
    for m in range(0, 61):
        rows.append([m, round(incident_delay(m / 60.0), 1), round(incident_delay(m / 60.0, mu=Q3), 1)])
    write_csv("fig09_06_data.csv", ["duration_min", "delay_veh_h", "delay_no_capacity_drop_veh_h"], rows)
    return T


# ===========================================================================
# Example 9.6  Diversion to a parallel arterial (integrated corridor management)
# ===========================================================================
ART_CAP = 1800.0          # arterial capacity with existing timing (veh/h) (ILLUSTRATIVE)
ART_CAP_RETIMED = 2200.0  # with signal plans retimed for the diversion (ILLUSTRATIVE)
ART_BG = 1000.0           # background arterial demand (veh/h) (ILLUSTRATIVE)
DETOUR = 6.0 / 60.0       # extra free flow travel time of the detour (h) (ILLUSTRATIVE)


def corridor_delay(x, art_cap, T, minutes=400):
    """Diversion at rate x veh/h while the freeway queue exists. Minute steps, point queues."""
    dt = 1 / 60.0
    qf = qa = 0.0
    wf = wa = 0.0
    div_total = 0.0
    for k in range(minutes):
        t = k * dt
        cap_f = C_INC if t < T else MU
        diverting = (t < T) or (qf > 1.0)
        xd = x if diverting else 0.0
        qf = max(qf + (D_INC - xd - cap_f) * dt, 0.0)
        qa = max(qa + (ART_BG + xd - art_cap) * dt, 0.0)
        wf += qf * dt
        wa += qa * dt
        div_total += xd * dt
    return wf, wa, div_total * DETOUR, wf + wa + div_total * DETOUR


def example_9_6(T):
    print("Example 9.6  diversion to a parallel arterial")
    base = corridor_delay(0.0, ART_CAP, T)
    print(f"  no diversion: freeway delay {base[0]:.0f} veh h")
    rows = []
    best = {}
    for cap, lab in ((ART_CAP, "existing timing"), (ART_CAP_RETIMED, "retimed")):
        res = []
        for x in range(0, 2001, 50):
            wf, wa, wd, tot = corridor_delay(float(x), cap, T)
            res.append((x, wf, wa, wd, tot))
        b = min(res, key=lambda r: r[4])
        best[lab] = b
        print(f"  {lab}: best diversion {b[0]} veh/h, total {b[4]:.0f} veh h (freeway {b[1]:.0f}, arterial queues {b[2]:.0f}, detour {b[3]:.0f})")
        for x in (800, 1200, 1600):
            r = [q for q in res if q[0] == x][0]
            print(f"     diversion {x}: total {r[4]:.0f} veh h (arterial queues {r[2]:.0f})")
        for r in res:
            rows.append([lab, r[0], round(r[1], 1), round(r[2], 1), round(r[3], 1), round(r[4], 1)])
    # compliance: advised diversion share of freeway demand, realized = compliance * advised
    print("  advice needed for the retimed optimum at compliance 0.3, 0.5, 0.8: "
          + ", ".join(f"{best['retimed'][0]/(c*D_INC):.2f} of freeway demand" for c in (0.3, 0.5, 0.8)))
    full = corridor_delay(0.4 * D_INC, ART_CAP, T)
    print(f"  uncontrolled diversion of 40% of freeway demand with existing timing: total {full[3]:.0f} veh h "
          f"(arterial queues {full[1]:.0f})")
    write_csv("fig09_07_data.csv", ["arterial_timing", "diversion_veh_h", "freeway_delay", "arterial_queue_delay",
                                    "detour_time", "total"], rows)


if __name__ == "__main__":
    example_9_1()
    print()
    example_9_2()
    print()
    example_9_3()
    print()
    example_9_4()
    print()
    T = example_9_5()
    print()
    example_9_6(T)
