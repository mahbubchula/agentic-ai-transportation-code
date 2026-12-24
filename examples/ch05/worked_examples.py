"""Chapter 5 worked examples: reproduces every number printed in Examples 5.1 to 5.6.

Run:  python3 worked_examples.py
Requires numpy only. Writes CSV data for Figs. 5.2, 5.3, 5.5, 5.7, 5.8, 5.9 and 5.11.

The language model in these examples is SIMULATED. Each example states the
probabilities with which the simulated model produces each kind of output.
Everything else (validators, the BM25 retriever, the queue checks, the
conformal calibration and the delay model) is real code. This keeps every
number exact and reproducible and independent of any commercial model version.
"""
import csv
import itertools
import json
import math
import re
from collections import Counter

import numpy as np

OUT = ""  # write CSVs next to this script


def write_csv(name, header, rows):
    with open(OUT + name, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        for r in rows:
            w.writerow(r)


# ===========================================================================
# Fig. 5.2  Temperature and the next token distribution (Proposition 5.1)
# ===========================================================================
def softmax_T(z, T):
    z = np.asarray(z, float) / T
    z = z - z.max()
    e = np.exp(z)
    return e / e.sum()


def fig_temperature():
    z = [2.0, 1.2, 0.8, 0.0, -0.5]
    labels = ["Plan A", "Plan B", "Plan C", "Plan D", "Plan E"]
    rows = []
    print("Fig 5.2  temperature")
    for T in (0.3, 0.7, 1.0, 1.5):
        p = softmax_T(z, T)
        H = -(p * np.log2(p)).sum()
        print(f"  T={T}: p={np.round(p, 3)}  entropy={H:.3f} bits")
        rows.append([T] + [round(x, 4) for x in p] + [round(H, 4)])
    write_csv("fig05_02_data.csv", ["temperature"] + labels + ["entropy_bits"], rows)


# ===========================================================================
# Example 5.1  Self consistency: plurality vote over k samples
# ===========================================================================
def plurality_accuracy(p, k):
    """Exact probability that the plurality of k iid samples from categorical p
    is option 0 (the correct plan). Ties are broken uniformly at random."""
    m = len(p)
    acc = 0.0
    for counts in itertools.product(range(k + 1), repeat=m - 1):
        s = sum(counts)
        if s > k:
            continue
        n = (k - s,) + counts
        coef = math.factorial(k)
        for c in n:
            coef //= math.factorial(c)
        prob = coef * np.prod([pi ** ci for pi, ci in zip(p, n)])
        mx = max(n)
        winners = [i for i in range(m) if n[i] == mx]
        if 0 in winners:
            acc += prob / len(winners)
    return acc


def example_5_1():
    print("\nExample 5.1  self consistency")
    p_ind = (0.62, 0.24, 0.14)
    easy, hard, h = (0.70, 0.20, 0.10), (0.30, 0.55, 0.15), 0.20
    marg = tuple((1 - h) * e + h * d for e, d in zip(easy, hard))
    print("  marginal single sample distribution of the mixture:", np.round(marg, 3))
    ks = [1, 3, 5, 7, 9, 15, 25, 41]
    rows = []
    for k in ks:
        a_ind = plurality_accuracy(p_ind, k)
        a_mix = (1 - h) * plurality_accuracy(easy, k) + h * plurality_accuracy(hard, k)
        rows.append([k, round(a_ind, 4), round(a_mix, 4)])
        print(f"  k={k:2d}: independent {a_ind:.4f}   correlated (mixture) {a_mix:.4f}")
    print(f"  limit as k grows: independent 1.0000, mixture {1 - h:.4f}")
    # Hoeffding style bound for the binary reduction (correct versus the rest
    # cannot be used for plurality with three options; we report the pairwise bound
    # for correct versus the strongest alternative at k = 9 for the text)
    gap = p_ind[0] - p_ind[1]
    for k in (9, 25):
        print(f"  pairwise bound exp(-k gap^2 / 2) at k={k}: {math.exp(-k * gap**2 / 2):.4f}"
              f"  (sum over both rivals, Proposition 5.2: {sum(math.exp(-k * (p_ind[0] - pj)**2 / 2) for pj in p_ind[1:]):.4f})")
    write_csv("fig05_03_data.csv", ["k", "independent", "correlated_mixture"], rows)


# ===========================================================================
# Example 5.2  Typed tool calls: schema, range and context checks
# ===========================================================================
REGISTRY = [f"I{n}" for n in range(101, 113)]          # 12 intersections
CORRIDOR = {"I104", "I105", "I106", "I107", "I108"}     # incident corridor
TARGET = "I106"
LOST = 10
PED_MIN = 15
CYCLE_RANGE = (60, 150)

ERR_P = {  # simulated language model, per attempt
    "correct": 0.83,
    "malformed": 0.04,
    "out_of_range": 0.05,
    "unit_error": 0.02,
    "wrong_intersection": 0.03,
    "swapped_split": 0.03,
}


def generate_call(rng):
    """Simulated language model: returns (error_type, json_text)."""
    kinds = list(ERR_P)
    kind = kinds[rng.choice(len(kinds), p=[ERR_P[k] for k in kinds])]
    call = {"intersection_id": TARGET, "cycle_s": 90, "green_s": [32, 48]}
    if kind == "malformed":
        v = rng.integers(3)
        if v == 0:
            del call["cycle_s"]
        elif v == 1:
            call["green_s"] = "32, 48"
        else:
            return kind, '{"intersection_id": "I106", "cycle_s": 90, "green_s": [32, 48]'
    elif kind == "out_of_range":
        v = rng.integers(3)
        if v == 0:
            call["green_s"] = [10, 70]          # below pedestrian minimum
        elif v == 1:
            call["cycle_s"] = 200
            call["green_s"] = [80, 110]          # cycle above maximum
        else:
            call["green_s"] = [32, 52]          # greens do not sum to cycle minus lost time
    elif kind == "unit_error":
        call["cycle_s"] = 1.5                    # minutes written where seconds required
        call["green_s"] = [0.53, 0.80]
    elif kind == "wrong_intersection":
        others = [i for i in REGISTRY if i != TARGET]
        call["intersection_id"] = others[rng.integers(len(others))]
    elif kind == "swapped_split":
        call["green_s"] = [48, 32]
    return kind, json.dumps(call)


def check_schema(text):
    try:
        c = json.loads(text)
    except json.JSONDecodeError:
        return False, None
    if set(c) != {"intersection_id", "cycle_s", "green_s"}:
        return False, None
    if not isinstance(c["intersection_id"], str) or c["intersection_id"] not in REGISTRY:
        return False, None
    if not isinstance(c["cycle_s"], (int, float)):
        return False, None
    g = c["green_s"]
    if not (isinstance(g, list) and len(g) == 2 and all(isinstance(x, (int, float)) for x in g)):
        return False, None
    return True, c


def check_range(c):
    lo, hi = CYCLE_RANGE
    if not (lo <= c["cycle_s"] <= hi):
        return False
    if min(c["green_s"]) < PED_MIN:
        return False
    if abs(sum(c["green_s"]) + LOST - c["cycle_s"]) > 1e-9:
        return False
    return True


def check_context(c):
    return c["intersection_id"] in CORRIDOR


def run_checks(text, level):
    """level 0 none, 1 schema, 2 schema+range, 3 schema+range+context.
    Returns True if the call is accepted."""
    if level == 0:
        return True
    ok, c = check_schema(text)
    if not ok:
        return False
    if level >= 2 and not check_range(c):
        return False
    if level >= 3 and not check_context(c):
        return False
    return True


def exact_tool(level, r):
    # probability that each error type passes the checks at this level
    in_corr = len(CORRIDOR - {TARGET}) / (len(REGISTRY) - 1)
    passes = {
        "malformed": 1.0 if level == 0 else 0.0,
        "out_of_range": 1.0 if level <= 1 else 0.0,
        "unit_error": 1.0 if level <= 1 else 0.0,
        "wrong_intersection": 1.0 if level <= 2 else in_corr,
        "swapped_split": 1.0,
    }
    a_w = sum(ERR_P[k] * passes[k] for k in passes)
    a_c = ERR_P["correct"]
    q = 1 - a_c - a_w
    geo = (1 - q ** (r + 1)) / (1 - q) if q < 1 else r + 1
    p_wrong = a_w * geo
    p_esc = q ** (r + 1)
    by_type = {k: ERR_P[k] * passes[k] * geo for k in passes}
    return p_wrong, p_esc, geo, by_type


def example_5_2():
    print("\nExample 5.2  typed tool calls")
    rng = np.random.default_rng(52)
    N, r = 100_000, 2
    names = ["none", "schema", "schema+range", "schema+range+context"]
    rows = []
    for level in range(4):
        pw, pe, ea, bt = exact_tool(level, r)
        # Monte Carlo with the real validators
        wrong = esc = att = 0
        wtype = Counter()
        for _ in range(N):
            for j in range(r + 1):
                att += 1
                kind, text = generate_call(rng)
                if run_checks(text, level):
                    if kind != "correct":
                        wrong += 1
                        wtype[kind] += 1
                    break
            else:
                esc += 1
        print(f"  {names[level]:22s} exact: wrong executed {pw:.4f}, escalated {pe:.5f}, "
              f"attempts {ea:.3f} | simulated: {wrong/N:.4f}, {esc/N:.5f}, {att/N:.3f}")
        print("     residual by type (exact):", {k: round(v, 4) for k, v in bt.items() if v > 0})
        rows.append([names[level]] + [round(bt[k], 5) for k in
                    ["malformed", "out_of_range", "unit_error", "wrong_intersection", "swapped_split"]]
                    + [round(pw, 5), round(pe, 6)])
    write_csv("fig05_05_data.csv",
              ["checks", "malformed", "out_of_range", "unit_error", "wrong_intersection",
               "swapped_split", "total_wrong_executed", "escalated"], rows)


# ===========================================================================
# Example 5.3  BM25 retrieval over an incident procedure manual
# ===========================================================================
CORPUS = {
    "P01": "On receipt of an incident alarm from the automatic incident detection system, the operator shall verify the incident with the nearest closed circuit television camera within two minutes.",
    "P02": "When one or more lanes are blocked by a collision, display the lane closed message on the variable message sign located upstream of the incident and confirm the message on camera.",
    "P03": "If a collision blocks the mainline downstream of an on ramp, switch the ramp meter to the incident metering plan and reduce the metering rate to the minimum permitted value.",
    "P04": "For a spill of hazardous materials, establish an exclusion zone of at least 300 metres, notify the fire service, and do not direct traffic past the spill until the fire service declares the area safe.",
    "P05": "The minimum green for any phase serving a pedestrian crossing shall not be less than the walk interval plus the pedestrian clearance interval.",
    "P06": "Cycle lengths shall not exceed 150 seconds at isolated intersections or 120 seconds at coordinated intersections, except during approved special event plans.",
    "P07": "Offsets of coordinated signals shall be changed by transition over no fewer than two cycles to avoid abrupt queue formation.",
    "P08": "Emergency vehicle preemption requests shall be served after the current pedestrian clearance interval has ended; the pedestrian clearance shall never be truncated.",
    "P09": "During heavy rainfall, reduce the advisory speed shown on variable message signs to 80 km/h and extend the all red interval at signals by one second.",
    "P10": "When visibility falls below 200 metres, activate the fog warning on the variable message signs and reduce the advisory speed to 60 km/h.",
    "P11": "Planned lane closures on the expressway are permitted only between 22:00 and 05:00 on weekdays, unless the duty manager approves an exception.",
    "P12": "Work zone tapers on roads with a speed limit of 80 km/h or more shall be at least 150 metres long and shall be preceded by advance warning signs.",
    "P13": "When rail service is suspended between two stations for more than 20 minutes, request replacement buses from the bus operator and announce the bus bridging at both stations.",
    "P14": "Hold a bus at a timing point if its headway to the bus ahead is less than half of the scheduled headway, for no longer than two minutes.",
    "P15": "Passenger information displays shall be updated within five minutes of any service disruption, with the expected duration where it is known.",
    "P16": "When a loop detector reports zero occupancy for more than ten minutes during daytime, flag the detector as failed and switch the intersection to its fallback fixed time plan.",
    "P17": "If communication with a signal controller is lost, the controller continues its local time of day plan and the operator shall raise a maintenance request.",
    "P18": "Activate the signed diversion route when the expected delay on the mainline exceeds 15 minutes and the diversion route has spare capacity.",
    "P19": "When the off ramp queue reaches the detector 150 metres from the mainline, increase the green time of the ramp approach at the terminal intersection.",
    "P20": "On detection of an overheight vehicle at the tunnel portal, show the stop signal on the portal signs and direct the vehicle to the escape lane.",
    "P21": "In case of fire in a tunnel, close the tunnel to entering traffic, activate the ventilation in the fire mode, and switch on the evacuation lighting.",
    "P22": "A stopped vehicle in a tunnel lane shall be treated as an incident; close the lane with lane control signals and dispatch the tunnel response team.",
    "P23": "Special event traffic plans shall be activated two hours before the event start, with signal timing plans approved in advance by the traffic engineer.",
    "P24": "School zone speed limits of 30 km/h apply on school days from 07:00 to 08:30 and from 14:30 to 16:00, shown by flashing beacons.",
    "P25": "Kerbside loading zones for freight are available from 06:00 to 10:00; enforcement officers may remove vehicles parked outside these hours.",
    "P26": "At the toll plaza, open additional manual lanes when the queue in any lane exceeds twenty vehicles.",
    "P27": "On detection of a wrong way vehicle, display the wrong way warning on all signs in the affected direction and notify the police immediately.",
    "P28": "Animals on the carriageway shall be reported to the police, and a warning shall be displayed on the nearest upstream variable message sign.",
    "P29": "Debris on the carriageway requires dispatch of the incident response vehicle and a lane closed message if the debris obstructs a lane.",
    "P30": "A vehicle breakdown on the hard shoulder does not require a lane closure unless the vehicle protrudes into the running lane.",
    "P31": "When the sustained wind speed on the bridge exceeds 65 km/h, restrict high sided vehicles and motorcycles from using the bridge.",
    "P32": "Close the underpass to traffic when the water depth at the gauge exceeds 15 centimetres, and display the road closed message at both approaches.",
    "P33": "During a power failure at a signalized intersection, the intersection operates as an all way stop; dispatch a portable generator and request police assistance.",
    "P34": "Video recordings from traffic cameras shall be retained for no more than 30 days, unless required as evidence for an investigation.",
    "P35": "Escalate to the duty manager any incident expected to last more than 60 minutes or involving fatalities or serious injuries.",
    "P36": "Messages on variable message signs shall not exceed three lines and shall use only approved abbreviations.",
}

QUERIES = [  # (relevant passage, lexical query, paraphrased query)
    ("P02", "lanes blocked by collision variable message sign upstream", "what should the signs say after a crash shuts a lane"),
    ("P04", "hazardous materials spill exclusion zone", "chemical leak from a tanker, how far back do we keep people"),
    ("P05", "minimum green pedestrian crossing clearance interval", "shortest time the light can stay go for people walking across"),
    ("P16", "loop detector zero occupancy failed fallback plan", "sensor in the road seems dead, which timing do we run"),
    ("P13", "rail service suspended replacement buses", "trains stopped between stations, get coaches for riders"),
    ("P27", "wrong way vehicle warning police", "car driving against the traffic on the motorway"),
    ("P31", "wind speed bridge high sided vehicles", "strong gusts, should lorries stay off the crossing"),
    ("P32", "underpass water depth close", "road under the railway is flooded"),
    ("P33", "power failure signalized intersection all way stop generator", "blackout and the traffic lights are off"),
    ("P35", "escalate duty manager incident fatalities", "who do I tell when someone is killed in the crash"),
    ("P18", "activate diversion route expected delay mainline", "when do we send drivers along another road"),
    ("P19", "off ramp queue detector terminal intersection green", "cars backing up from the exit onto the highway"),
    ("P08", "emergency vehicle preemption", "letting an ambulance through the lights quickly"),
    ("P10", "visibility fog warning advisory speed", "drivers cannot see far in thick mist"),
    ("P06", "maximum cycle length isolated intersections", "longest a full round of the lights may take"),
    ("P11", "planned lane closures expressway permitted", "what time can road crews shut a lane for repairs"),
    ("P14", "hold bus timing point headway", "a bus is running too close behind the one in front"),
    ("P21", "fire tunnel ventilation close", "smoke is coming out of the tunnel"),
]

# Domain thesaurus: lay term -> manual terms. In practice it comes from the
# agency's glossary. Here it was written by the authors, who knew the queries,
# so the expanded result is an optimistic upper bound.
THESAURUS = {
    "crash": "collision incident", "shuts": "blocked closed", "chemical": "hazardous materials",
    "leak": "spill", "tanker": "hazardous", "people": "pedestrian", "walking": "pedestrian",
    "light": "signal green", "lights": "signal signals", "go": "green", "sensor": "detector",
    "dead": "failed zero", "timing": "plan", "trains": "rail service", "coaches": "replacement buses",
    "riders": "passengers", "against": "wrong way", "motorway": "expressway mainline",
    "highway": "mainline expressway", "gusts": "wind speed", "lorries": "high sided vehicles",
    "crossing": "bridge", "flooded": "water depth close", "railway": "underpass",
    "blackout": "power failure", "killed": "fatalities", "tell": "escalate", "another": "diversion",
    "exit": "off ramp", "backing": "queue", "ambulance": "emergency vehicle preemption",
    "mist": "fog visibility", "see": "visibility", "round": "cycle length", "longest": "maximum",
    "crews": "planned", "repairs": "work closures", "close": "headway", "smoke": "fire",
}

STOP = set("""a an the of to and or for in on at by be is are as with from that this it its
any all not no do we what which who when how can may should shall into onto up out than
after before during under over about our i someone seems quickly far back along""".split())


def tokenize(text):
    toks = re.findall(r"[a-z0-9]+", text.lower())
    out = []
    for t in toks:
        if t in STOP:
            continue
        if len(t) > 3 and t.endswith("s") and not t.endswith("ss"):
            t = t[:-1]
        out.append(t)
    return out


class BM25:
    def __init__(self, docs, k1=1.2, b=0.75):
        self.ids = list(docs)
        self.toks = [tokenize(docs[i]) for i in self.ids]
        self.N = len(self.ids)
        self.avgdl = sum(len(t) for t in self.toks) / self.N
        self.k1, self.b = k1, b
        df = Counter()
        for t in self.toks:
            df.update(set(t))
        self.idf = {w: math.log(1 + (self.N - n + 0.5) / (n + 0.5)) for w, n in df.items()}
        self.tf = [Counter(t) for t in self.toks]

    def scores(self, query):
        q = tokenize(query)
        sc = np.zeros(self.N)
        for j in range(self.N):
            dl = len(self.toks[j])
            for w in q:
                f = self.tf[j].get(w, 0)
                if f:
                    sc[j] += self.idf[w] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * dl / self.avgdl))
        return sc

    def rank(self, query):
        sc = self.scores(query)
        order = sorted(range(self.N), key=lambda j: (-sc[j], self.ids[j]))
        return [self.ids[j] for j in order], sc


def expand(query):
    extra = []
    for t in re.findall(r"[a-z]+", query.lower()):
        if t in THESAURUS:
            extra.append(THESAURUS[t])
    return query + " " + " ".join(extra)


def retrieval_metrics(ranks, ks=(1, 3, 5)):
    rec = {k: float(np.mean([r <= k for r in ranks])) for k in ks}
    mrr = float(np.mean([1.0 / r for r in ranks]))
    return rec, mrr


def example_5_3():
    print("\nExample 5.3  BM25 retrieval")
    bm = BM25(CORPUS)
    print(f"  corpus: {bm.N} passages, average length {bm.avgdl:.1f} tokens after stopword removal")
    results = {}
    detail = []
    for name, f in [("lexical", lambda q: q[1]), ("paraphrased", lambda q: q[2]),
                    ("paraphrased_expanded", lambda q: expand(q[2]))]:
        ranks = []
        for q in QUERIES:
            order, sc = bm.rank(f(q))
            rnk = order.index(q[0]) + 1
            if sc[bm.ids.index(q[0])] == 0:
                rnk = bm.N  # no term overlap: treated as not retrieved (rank N)
            ranks.append(rnk)
            if name != "lexical":
                detail.append((name, q[0], rnk))
        rec, mrr = retrieval_metrics(ranks)
        results[name] = (rec, mrr, ranks)
        print(f"  {name:22s} recall@1 {rec[1]:.3f}  recall@3 {rec[3]:.3f}  recall@5 {rec[5]:.3f}  MRR {mrr:.3f}")
    miss = [(q[0], r) for q, r in zip(QUERIES, results["paraphrased"][2]) if r > 5]
    print("  paraphrased queries with the relevant passage outside the top 5:", miss)
    zero = [q[0] for q in QUERIES if bm.scores(q[2])[bm.ids.index(q[0])] == 0]
    print("  paraphrased queries with no word in common with their passage:", zero, len(zero))
    rows = []
    for k in range(1, 11):
        rows.append([k] + [round(float(np.mean([r <= k for r in results[n][2]])), 4)
                           for n in ("lexical", "paraphrased", "paraphrased_expanded")])
    write_csv("fig05_07_data.csv", ["k", "lexical", "paraphrased", "paraphrased_expanded"], rows)
    return results


# ===========================================================================
# Shared incident intersection model for Examples 5.4 and 5.6
# ===========================================================================
C, L, S = 90.0, 10.0, 1800.0      # cycle (s), lost time (s), saturation flow (veh/h)
G = C - L                          # effective green to split (s)
Q1 = 600.0                         # approach 1 flow, known (veh/h)
Q2_NOM = 650.0                     # approach 2 nominal flow (veh/h)
D_MAX = 300.0                      # diversion onto approach 2, U(0, D_MAX)


def dos(q, g):
    """degree of saturation x = q C / (s g)"""
    return q * C / (S * g)


def equal_dos_split(q2):
    """green for approach 2 that equalizes the degree of saturation"""
    return G * q2 / (Q1 + q2)


def unacceptable(g2, q2):
    g1 = G - g2
    return (g1 < PED_MIN) | (g2 < PED_MIN) | (dos(Q1, g1) > 1.0) | (dos(q2, g2) > 1.0)


BRANCH_P = {"correct": 0.80, "ignores_diversion": 0.12, "swapped": 0.05, "ped_violation": 0.03}


def lm_proposals(rng, q2_belief_correct, n):
    """Simulated language model proposals for the green of approach 2.
    q2_belief_correct: the demand estimate the model uses when it reasons correctly."""
    keys = list(BRANCH_P)
    br = rng.choice(len(keys), size=n, p=[BRANCH_P[k] for k in keys])
    g_ok = equal_dos_split(q2_belief_correct) + rng.normal(0, 2.0, n)
    g2 = g_ok.copy()
    belief = q2_belief_correct.copy()
    m1 = br == 1
    g2[m1] = equal_dos_split(Q2_NOM) + rng.normal(0, 2.0, m1.sum())
    belief[m1] = Q2_NOM
    m2 = br == 2
    g2[m2] = G - g_ok[m2]
    m3 = br == 3
    g2[m3] = G - 10.0
    return np.clip(g2, 1.0, G - 1.0), br, belief


def sim_check(g2, q2_hat, margin):
    """simulation before execution: predicted degrees of saturation within 1 - margin,
    and the hard timing constraints satisfied"""
    g1 = G - g2
    ok = (g1 >= PED_MIN) & (g2 >= PED_MIN)
    ok &= dos(Q1, g1) <= 1.0 - margin
    ok &= dos(q2_hat, g2) <= 1.0 - margin
    return ok


def example_5_4():
    print("\nExample 5.4  layered verification")
    rng = np.random.default_rng(54)
    n = 400_000
    D = rng.uniform(0, D_MAX, n)
    q2 = Q2_NOM + D
    qA = q2 * (1 + rng.normal(0, 0.08, n))     # detector feed used by the model
    qB = q2 * (1 + rng.normal(0, 0.08, n))     # independent probe feed
    g2, br, belief = lm_proposals(rng, qA, n)
    bad = unacceptable(g2, q2)
    print(f"  unacceptable proposals: {bad.mean():.4f}")
    for k, name in enumerate(BRANCH_P):
        m = br == k
        print(f"    branch {name:18s} share {m.mean():.3f}  unacceptable within branch {bad[m].mean():.3f}")
    rows = []
    margins = [0.0, 0.02, 0.04, 0.06, 0.08, 0.10, 0.12]
    for m in margins:
        acc = {
            "self_check": sim_check(g2, belief, m),
            "feed_A": sim_check(g2, qA, m),
            "feed_B": sim_check(g2, qB, m),
        }
        acc["feed_A_and_B"] = acc["feed_A"] & acc["feed_B"]
        line = [m]
        for v in ("self_check", "feed_A", "feed_B", "feed_A_and_B"):
            ua = (acc[v] & bad).mean()
            fr = (~acc[v] & ~bad).sum() / (~bad).sum()
            line += [round(ua, 5), round(fr, 4)]
        rows.append(line)
        if m in (0.0, 0.04, 0.08):
            print(f"  margin {m:.2f}: " + "  ".join(
                f"{v}: unacceptable accepted {line[1+2*i]:.4f} false rej {line[2+2*i]:.3f}"
                for i, v in enumerate(("self", "A", "B", "A&B"))))
    # Proposition 5.4: miss rates of the two simulation layers among unacceptable proposals
    m = 0.04
    aA, aB = sim_check(g2, qA, m), sim_check(g2, qB, m)
    muA, muB = aA[bad].mean(), aB[bad].mean()
    both = (aA & aB)[bad].mean()
    print(f"  margin 0.04, conditional on unacceptable: miss A {muA:.4f}, miss B {muB:.4f}, "
          f"product {muA*muB:.4f}, actual joint {both:.4f}, Frechet upper {min(muA, muB):.4f}")
    # miss rates by branch for feed A and B at margin 0.04
    for k, name in enumerate(BRANCH_P):
        mk = (br == k) & bad
        if mk.sum():
            print(f"    {name:18s} unacceptable {mk.sum():6d}  miss self {sim_check(g2, belief, m)[mk].mean():.3f}"
                  f"  miss A {aA[mk].mean():.3f}  miss B {aB[mk].mean():.3f}  miss A&B {(aA&aB)[mk].mean():.3f}")
    write_csv("fig05_08_data.csv",
              ["margin", "self_unacceptable_accept", "self_false_reject", "A_unacceptable_accept", "A_false_reject",
               "B_unacceptable_accept", "B_false_reject", "AB_unacceptable_accept", "AB_false_reject"], rows)


# ===========================================================================
# Example 5.5  Calibration and conformal risk control for answer or escalate
# ===========================================================================
def make_questions(rng, n, k=10):
    p = rng.beta(4.0, 2.0, n)                       # single sample accuracy per question
    w = 1 - p
    probs = np.stack([p, 0.6 * w, 0.4 * w], axis=1)
    counts = np.array([rng.multinomial(k, pr) for pr in probs])
    mx = counts.max(axis=1)
    # plurality with random tie breaking
    ties = counts == mx[:, None]
    u = rng.random(counts.shape) * ties
    answer = u.argmax(axis=1)
    correct = answer == 0
    score = mx / k                                  # agreement score
    # stated (verbalized) confidence: high, clustered, weakly related to p
    stated = np.clip(0.82 + 0.15 * p + rng.normal(0, 0.05, n), 0.0, 0.99)
    return correct, score, stated


def ece(conf, correct, bins=10):
    edges = np.linspace(0, 1, bins + 1)
    e = 0.0
    rows = []
    for i in range(bins):
        m = (conf > edges[i]) & (conf <= edges[i + 1]) if i else (conf >= 0) & (conf <= edges[1])
        if m.sum():
            e += m.mean() * abs(conf[m].mean() - correct[m].mean())
            rows.append((round((edges[i] + edges[i + 1]) / 2, 3), round(conf[m].mean(), 4),
                         round(correct[m].mean(), 4), int(m.sum())))
    return e, rows


LAMBDAS = np.array([0.1 * i for i in range(1, 11)] + [1.01])


def crc_threshold(score, correct, alpha):
    """Conformal risk control (Angelopoulos et al., 2024) for the loss
    L(lambda) = 1{score >= lambda and wrong}, which is nonincreasing in lambda, bound B = 1."""
    n = len(score)
    for lam in LAMBDAS:
        risk = np.mean((score >= lam - 1e-12) & ~correct)
        if (n * risk + 1.0) / (n + 1) <= alpha:
            return lam
    return LAMBDAS[-1]


def example_5_5():
    print("\nExample 5.5  calibration and conformal abstention")
    rng = np.random.default_rng(55)
    corr, sc, st = make_questions(rng, 200_000)
    print(f"  accuracy of plurality answers: {corr.mean():.4f}; mean stated confidence {st.mean():.4f}")
    e_st, rows_st = ece(st, corr)
    e_sc, rows_sc = ece(sc, corr)
    print(f"  ECE stated confidence {e_st:.4f}; ECE agreement score {e_sc:.4f}")
    def auroc(conf, y):
        order = np.argsort(conf, kind="mergesort")
        ranks = np.empty(len(conf)); ranks[order] = np.arange(1, len(conf) + 1)
        # average ranks for ties
        _, inv, cnt = np.unique(conf, return_inverse=True, return_counts=True)
        sums = np.bincount(inv, weights=ranks); ranks = (sums / cnt)[inv]
        n1, n0 = y.sum(), (~y).sum()
        return (ranks[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)
    print(f"  AUROC stated {auroc(st, corr):.4f}; AUROC agreement {auroc(sc, corr):.4f}")
    t_st = np.quantile(st, 0.2596)
    a = st >= t_st
    print(f"  stated confidence, escalating the lowest 25.96% (same rate as agreement threshold 0.6): "
          f"risk {np.mean(a & ~corr):.4f}")
    curve_st = []
    for e in np.linspace(0, 0.95, 20):
        a = st >= np.quantile(st, e) if e > 0 else np.ones(len(st), bool)
        curve_st.append([round(e, 3), round(np.mean(a & ~corr), 4)])
    write_csv("fig05_09b_stated_data.csv", ["escalation_rate", "answered_and_wrong"], curve_st)
    # naive rule
    ans = st >= 0.90
    print(f"  naive rule (answer if stated >= 0.90): answered {ans.mean():.4f}, "
          f"wrong and answered {(ans & ~corr).mean():.4f}, accuracy when answered {corr[ans].mean():.4f}")
    alpha, n_cal, n_test, trials = 0.05, 500, 2000, 2000
    risks, escal, lams, accs = [], [], [], []
    for _ in range(trials):
        c1, s1, _ = make_questions(rng, n_cal)
        c2, s2, _ = make_questions(rng, n_test)
        lam = crc_threshold(s1, c1, alpha)
        a = s2 >= lam - 1e-12
        risks.append(np.mean(a & ~c2))
        escal.append(1 - a.mean())
        lams.append(lam)
        accs.append(c2[a].mean() if a.any() else np.nan)
    risks = np.array(risks)
    print(f"  CRC alpha {alpha}: mean realized risk {risks.mean():.4f}, 5th to 95th percentile "
          f"{np.percentile(risks, 5):.4f} to {np.percentile(risks, 95):.4f}, "
          f"share of trials above alpha {np.mean(risks > alpha):.3f}")
    print(f"     mean escalation rate {np.mean(escal):.4f}; accuracy when answered {np.nanmean(accs):.4f}; "
          f"thresholds chosen {dict(Counter(np.round(lams, 2)))}")
    # risk and escalation for every threshold (population values) for Fig 5.9b
    curve = []
    for lam in LAMBDAS:
        a = sc >= lam - 1e-12
        curve.append([round(lam, 2), round(1 - a.mean(), 4), round(np.mean(a & ~corr), 4)])
        print(f"     threshold {lam:.2f}: escalation {1-a.mean():.4f}, risk {np.mean(a & ~corr):.4f}")
    write_csv("fig05_09a_data.csv", ["bin_centre", "stated_conf_mean", "stated_accuracy", "stated_n"],
              rows_st)
    write_csv("fig05_09a_score_data.csv", ["bin_centre", "score_mean", "score_accuracy", "score_n"],
              rows_sc)
    write_csv("fig05_09b_data.csv", ["threshold", "escalation_rate", "answered_and_wrong"], curve)


# ===========================================================================
# Example 5.6  Does the language model add value? Comparison with baselines
# ===========================================================================
def hcm_delay(q, g, T=0.25, k=0.5, I=1.0):
    """HCM style control delay (s/veh): uniform delay plus incremental delay."""
    cap = S * g / C
    x = q / cap
    gC = g / C
    d1 = 0.5 * C * (1 - gC) ** 2 / (1 - np.minimum(1.0, x) * gC)
    d2 = 900 * T * ((x - 1) + np.sqrt((x - 1) ** 2 + 8 * k * I * x / (cap * T)))
    return d1 + d2


def intersection_delay(g2, q2):
    g2 = np.clip(g2, 1.0, G - 1.0)
    g1 = G - g2
    return (Q1 * hcm_delay(Q1, g1) + q2 * hcm_delay(q2, g2)) / (Q1 + q2)


CLASS_MID = np.array([50.0, 150.0, 250.0])


def example_5_6():
    print("\nExample 5.6  comparison with baselines")
    rng = np.random.default_rng(56)
    n = 400_000
    lag = 0.4
    D = rng.uniform(0, D_MAX, n)
    q2 = Q2_NOM + D
    q_obs = (Q2_NOM + lag * D) * (1 + rng.normal(0, 0.08, n))     # lagged detector
    q_obsB = (Q2_NOM + lag * D) * (1 + rng.normal(0, 0.08, n))    # lagged independent probe
    cls = np.digitize(D, [100.0, 200.0])                            # true report class 0, 1, 2
    read = cls.copy()                                               # model's reading of the report
    err = rng.random(n) > 0.92
    step = rng.choice([-1, 1], size=n)
    read[err] = np.clip(cls[err] + step[err], 0, 2)
    q_text_true = np.maximum(q_obs, Q2_NOM + CLASS_MID[cls])
    q_text_lm = np.maximum(q_obs, Q2_NOM + CLASS_MID[read])

    pol = {}
    pol["(a) fixed nominal plan"] = np.full(n, equal_dos_split(Q2_NOM))
    pol["(b) detector rule"] = equal_dos_split(q_obs)
    g_lm, br, belief = lm_proposals(rng, q_text_lm, n)
    pol["(c) language model alone"] = g_lm
    acc = sim_check(g_lm, q_obsB, 0.03)
    pol["(d) language model, verified"] = np.where(acc, g_lm, equal_dos_split(q_obs))
    pol["(e) rule with operator coded report"] = equal_dos_split(q_text_true)
    pol["(g) rule with model coded report"] = equal_dos_split(q_text_lm)
    pol["(f) oracle split"] = equal_dos_split(q2)
    rows = []
    for name, g2 in pol.items():
        d = intersection_delay(g2, q2)
        u = unacceptable(g2, q2)
        rows.append([name, round(d.mean(), 2), round(np.percentile(d, 95), 2), round(u.mean(), 4)])
        print(f"  {name:38s} mean delay {d.mean():6.2f} s/veh  95th pct {np.percentile(d, 95):7.2f}  "
              f"unacceptable executed {u.mean():.4f}")
    print(f"  verified policy: share of model proposals rejected {1 - acc.mean():.4f}")
    # split by diversion size
    for lo, hi in ((0, 100), (100, 200), (200, 300)):
        m = (D >= lo) & (D < hi)
        print(f"   D in [{lo},{hi}): " + "  ".join(
            f"{k[:3]} {intersection_delay(v[m], q2[m]).mean():.1f}" for k, v in pol.items()))
    write_csv("fig05_11_data.csv", ["policy", "mean_delay_s", "p95_delay_s", "unacceptable_executed"], rows)


if __name__ == "__main__":
    fig_temperature()
    example_5_1()
    example_5_2()
    example_5_3()
    example_5_4()
    example_5_5()
    example_5_6()
