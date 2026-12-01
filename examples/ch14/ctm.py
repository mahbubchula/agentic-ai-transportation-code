"""Batch cell transmission model of a motorway with one metered on ramp (Chapter 14).

All replications in a batch are simulated together; every argument may be a scalar or an
array of length R. Parameters are ILLUSTRATIVE and stated in the chapter.
"""
import numpy as np

N_CELL = 14          # cells of 0.5 km
L = 0.5              # km
DT = 10.0 / 3600.0   # h (10 s)
VF = 100.0           # km/h free flow speed
RHO_J = 396.0        # veh/km jam density (3 lanes)
Q_MAIN = 6600.0      # veh/h mainline capacity
B = 8                # merge cell; the ramp joins here and its capacity is the bottleneck
P_RAMP = 0.25        # ramp share of the merge when the merge is saturated
R_MIN, R_MAX = 200.0, 1800.0
T_END = 240.0        # minutes
STEPS = int(T_END * 60 / 10)
CTRL = 6             # control interval in steps (60 s)


def profile(t_min):
    """Peak shape: 0.75 before 30 min, 1.0 from 45 to 105 min, back to 0.70 after 150 min."""
    t = np.asarray(t_min, float)
    up = np.clip((t - 30.0) / 15.0, 0, 1)
    down = np.clip((t - 105.0) / 45.0, 0, 1)
    return 0.75 + 0.25 * up - 0.30 * down


def simulate(dm, dr, cap_b=6000.0, drop=0.10, policy="none", target=None, gain=70.0,
             storage=450.0, beta=0.9, noise=None, record=False):
    """Run R replications. dm, dr: peak mainline and ramp demand (veh/h).
    cap_b: capacity of the merge cell; drop: capacity drop when the cell upstream is queued.
    policy: 'none' or 'alinea'; target: density target (veh/km) for ALINEA.
    noise: None or (mult_m, mult_r) arrays of shape (R, STEPS) multiplying demand.
    Returns dict with TTS (veh h) and, if record, time series."""
    dm, dr, cap_b, drop, gain = [np.atleast_1d(np.asarray(x, float)) for x in (dm, dr, cap_b, drop, gain)]
    R = max(len(dm), len(dr), len(cap_b), len(drop), len(gain),
            1 if target is None else len(np.atleast_1d(target)),
            1 if noise is None else noise[0].shape[0])
    bc = lambda x: np.broadcast_to(x, (R,)).astype(float)
    dm, dr, cap_b, drop, gain = bc(dm), bc(dr), bc(cap_b), bc(drop), bc(gain)
    tgt = None if target is None else bc(np.atleast_1d(np.asarray(target, float)))
    Q = np.full((R, N_CELL), Q_MAIN); Q[:, B] = cap_b
    rc = Q / VF
    W = Q / (RHO_J - rc)
    rho = np.zeros((R, N_CELL)); rho[:] = 0.6 * dm[:, None] / VF; rho[:, B] = (0.6 * (dm + dr)) / VF
    wq = np.zeros(R); q0 = np.zeros(R)
    rate = np.full(R, R_MAX)
    tts = np.zeros(R); acc = np.zeros(R)
    rec = {k: [] for k in ("up", "ramp", "down", "rho_b", "queue", "speed_up")} if record else None
    for k in range(STEPS):
        t = k * 10.0 / 60.0
        f = profile(t)
        m_m = 1.0 if noise is None else noise[0][:, k]
        m_r = 1.0 if noise is None else noise[1][:, k]
        d_m = dm * f * m_m; d_r = dr * f * m_r
        S = np.minimum(VF * rho, Q)
        queued = rho[:, B - 1] > rc[:, B - 1]
        S[:, B] = np.minimum(S[:, B], np.where(queued, (1 - drop) * cap_b, cap_b))
        Rv = np.minimum(Q, W * (RHO_J - rho))
        flow = np.minimum(S[:, :-1], Rv[:, 1:])            # flow from cell i to i+1
        # merge into cell B
        if policy == "alinea" and k % CTRL == 0 and k > 0:
            rate = rate + gain * (tgt - acc / CTRL)
            rate = np.minimum(np.maximum(rate, R_MIN), np.minimum(d_r + wq / (CTRL * DT), R_MAX))
            rate = np.where(wq > beta * storage, R_MAX, rate)
            acc[:] = 0.0
        meter = rate if policy == "alinea" else np.full(R, R_MAX)
        attempt = np.minimum(np.minimum(meter, wq / DT + d_r), R_MAX)
        Sm = S[:, B - 1]; Rb = Rv[:, B]
        fr = np.minimum(attempt, np.maximum(Rb - Sm, P_RAMP * Rb))
        fm = np.minimum(Sm, Rb - fr)
        flow[:, B - 1] = fm
        entry = np.minimum(d_m + q0 / DT, Rv[:, 0])
        out = S[:, -1]
        inflow = np.concatenate([entry[:, None], flow], 1)
        outflow = np.concatenate([flow, out[:, None]], 1)
        inflow[:, B] += fr
        rho = rho + (inflow - outflow) * DT / L
        wq = np.maximum(wq + (d_r - fr) * DT, 0.0)
        q0 = np.maximum(q0 + (d_m - entry) * DT, 0.0)
        acc += rho[:, B]
        tts += (rho.sum(1) * L + wq + q0) * DT
        if record:
            rec["up"].append(flow[:, 3].copy()); rec["ramp"].append(fr.copy())
            rec["down"].append(flow[:, 10].copy()); rec["rho_b"].append(rho[:, B].copy())
            rec["queue"].append(wq.copy())
            rec["speed_up"].append(np.minimum(VF, S[:, B - 1] / np.maximum(rho[:, B - 1], 1e-6)))
    res = {"tts": tts}
    if record:
        res.update({k: np.array(v).T for k, v in rec.items()})
    return res


def interval_flows(series, minutes=15):
    """Average a (R, STEPS) flow series over intervals of the given length (veh/h)."""
    n = int(minutes * 6)
    R, T = series.shape
    return series[:, : T // n * n].reshape(R, T // n, n).mean(2)


def geh(m, c):
    return np.sqrt(2 * (m - c) ** 2 / np.maximum(m + c, 1e-9))
