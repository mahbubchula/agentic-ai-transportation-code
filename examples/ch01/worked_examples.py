"""Chapter 1 worked examples: reproduces every number printed in Examples 1.3 and 1.4.

Run:  python3 worked_examples.py
Requires only the Python standard library.
"""

# ---------------------------------------------------------------------------
# Example 1.3  Price of bounded authority at a two phase signal
# Webster (1958) delay, first two terms:
#   d_i = C (1 - lam_i)^2 / (2 (1 - y_i)) + x_i^2 / (2 q_i (1 - x_i))
#   lam_i = g_i / C,  y_i = q_i / s,  x_i = q_i C / (s g_i)   (q in veh/s)
# ---------------------------------------------------------------------------
C = 90.0          # cycle length (s)
L = 10.0          # lost time per cycle (s)
G = C - L         # total effective green (s)
s = 1800 / 3600   # saturation flow (veh/s per phase)
q1 = 1100 / 3600  # major approach flow (veh/s)
q2 = 300 / 3600   # minor approach flow (veh/s)
G2_MIN = 15.0     # minimum green for the minor approach (pedestrian crossing), s
APPROVED_G1 = 57.0
AUTH_BAND = 3.0   # agent may move g1 by at most +/- 3 s from the approved plan


def delay_per_veh(q, g):
    lam = g / C
    y = q / s
    x = q * C / (s * g)
    if x >= 1.0:
        return float("inf")
    return C * (1 - lam) ** 2 / (2 * (1 - y)) + x ** 2 / (2 * q * (1 - x))


def total_delay_rate(g1):
    """Total delay rate in vehicle seconds per second (= vehicle hours per hour)."""
    g2 = G - g1
    return q1 * delay_per_veh(q1, g1) + q2 * delay_per_veh(q2, g2)


def argmin_on(lo, hi, step=0.001):
    best_g, best_v = None, float("inf")
    n = int(round((hi - lo) / step))
    for k in range(n + 1):
        g = lo + k * step
        v = total_delay_rate(g)
        if v < best_v:
            best_g, best_v = g, v
    return best_g, best_v


def example_1_2():
    y1, y2 = q1 / s, q2 / s
    Y = y1 + y2
    c0 = (1.5 * L + 5) / (1 - Y)
    print("Example 1.3")
    print(f"  flow ratios y1={y1:.3f}, y2={y2:.3f}, Y={Y:.3f}; Webster optimal cycle C0={c0:.1f} s")
    g1_full, D_full = argmin_on(30.0, G - G2_MIN)
    lo, hi = APPROVED_G1 - AUTH_BAND, APPROVED_G1 + AUTH_BAND
    g1_auth, D_auth = argmin_on(lo, hi)
    D_appr = total_delay_rate(APPROVED_G1)
    print(f"  full authority optimum: g1={g1_full:.1f} s, g2={G-g1_full:.1f} s, D={D_full:.3f} veh h/h")
    for name, q, g in (("major", q1, g1_full), ("minor", q2, G - g1_full)):
        print(f"     {name}: x={q*C/(s*g):.3f}, delay/veh={delay_per_veh(q, g):.1f} s")
    print(f"  approved plan g1={APPROVED_G1:.0f}: D={D_appr:.3f} veh h/h, x1={q1*C/(s*APPROVED_G1):.3f}")
    print(f"  bounded authority [{lo:.0f}, {hi:.0f}] optimum: g1={g1_auth:.1f} s, D={D_auth:.3f} veh h/h")
    pba = D_auth - D_full
    print(f"  price of bounded authority = {pba:.3f} veh h/h = {100*pba/D_full:.1f}% of optimum")
    print(f"  gain of agent over approved plan = {D_appr - D_auth:.3f} veh h/h")
    # equal saturation split (Webster rule)
    g1_ws = G * y1 / Y
    print(f"  Webster equal degree of saturation split: g1={g1_ws:.1f} s, D={total_delay_rate(g1_ws):.3f}")
    return g1_full, D_full, g1_auth, D_auth, D_appr


# ---------------------------------------------------------------------------
# Example 1.4  Reliability of a multistep workflow (Proposition 1.3)
# ---------------------------------------------------------------------------
def step_outcomes(p, d, f, r):
    q = p * f + (1 - p) * d            # probability one attempt is flagged
    geo = (1 - q ** (r + 1)) / (1 - q)  # sum_{j=0}^{r} q^j
    a_c = p * (1 - f) * geo            # accepted and correct
    a_w = (1 - p) * (1 - d) * geo      # accepted but wrong (undetected)
    e = q ** (r + 1)                   # escalated to the human after r retries
    return q, a_c, a_w, e


def workflow(p, k, d, f, r):
    q, a_c, a_w, e = step_outcomes(p, d, f, r)
    s_step = a_c + e                   # escalations are resolved correctly by the human
    return {
        "q": q, "a_c": a_c, "a_w": a_w, "e": e,
        "success": s_step ** k,
        "undetected": 1 - (1 - a_w) ** k,
        "escalations": k * e,
        "attempts": k * (1 - q ** (r + 1)) / (1 - q),
    }


def example_1_3():
    k = 8
    print("Example 1.4")
    for p in (0.95, 0.99):
        print(f"  p={p}: no verifier success p^k = {p**k:.3f}")
        for d, label in ((0.90, "independent verifier"), (0.45, "common mode, rho=0.5")):
            w = workflow(p, k, d, 0.05, 1)
            print(f"    {label} (d={d}): q={w['q']:.4f} a_c={w['a_c']:.4f} a_w={w['a_w']:.4f} e={w['e']:.5f}")
            print(f"      success={w['success']:.3f} undetected={w['undetected']:.3f} "
                  f"escalations per run={w['escalations']:.3f} expected attempts={w['attempts']:.2f}")
            print(f"      escalations per 100 runs={100*w['escalations']:.1f}")


def figure_1_8_data():
    """Data for Fig. 1.8: workflow success versus number of steps."""
    rows = []
    for k in range(1, 21):
        no_ver = 0.95 ** k
        ind = workflow(0.95, k, 0.90, 0.05, 1)["success"]
        cm = workflow(0.95, k, 0.45, 0.05, 1)["success"]
        rows.append((k, no_ver, ind, cm))
    with open("fig01_08_data.csv", "w") as fh:
        fh.write("k,no_verifier,independent_verifier,common_mode_verifier\n")
        for r in rows:
            fh.write(f"{r[0]},{r[1]:.5f},{r[2]:.5f},{r[3]:.5f}\n")
    print("  wrote fig01_08_data.csv")


def figure_1_7_data():
    """Data for Fig. 1.7: total delay versus major approach green."""
    with open("fig01_07_data.csv", "w") as fh:
        fh.write("g1_s,total_delay_veh_h_per_h\n")
        g = 45.0
        while g <= 66.0001:
            fh.write(f"{g:.1f},{total_delay_rate(g):.5f}\n")
            g += 0.5
    print("  wrote fig01_07_data.csv")


if __name__ == "__main__":
    example_1_2()
    example_1_3()
    figure_1_7_data()
    figure_1_8_data()
