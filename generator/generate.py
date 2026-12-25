"""Generate synthetic cell-KPI snapshots with rule-based root-cause labels.

Usage:
    python generate.py --n 5000 --seed 42 --out ../data

Each record:
    {"id", "split", "snapshot": {...}, "label": {"root_cause", "data_quality_flags",
     "reference_actions"}}

Pipeline per record: pick a class -> sample a physically consistent snapshot for
that class -> re-label with rules.label() and resample until it matches ->
optionally inject a data-quality issue into a field that does not decide the
class. Stdlib only.
"""
import argparse
import copy
import json
import math
import os
import random
from collections import Counter

import rules

AREAS = {
    #            ISD range (m)   busy-hour RRC users   bands
    "dense_urban": ((300, 600), (60, 160), ["L1800", "L2100", "L2300"]),
    "urban":       ((500, 900), (40, 120), ["L1800", "L2100", "L2300"]),
    "suburban":    ((900, 1800), (20, 80), ["L900", "L1800", "L2100"]),
    "rural":       ((2000, 5000), (6, 40), ["L700", "L900", "L1800"]),
}
AREA_W = {"dense_urban": 0.25, "urban": 0.35, "suburban": 0.25, "rural": 0.15}
BW = {"L700": 10, "L900": 10, "L1800": 20, "L2100": 15, "L2300": 20}
LAYER_GAIN = {"4T4R": 1.0, "8T8R": 1.3, "32T32R": 1.8}


def r(rng, a, b, nd=1):
    return round(rng.uniform(a, b), nd)


def clamp(x, lo, hi):
    return max(lo, min(hi, x))


# ---------------------------------------------------------------- base sampler
def base_snapshot(rng, area=None, want_5g=None):
    """A healthy sector. Class samplers below perturb it."""
    area = area or rng.choices(list(AREA_W), weights=list(AREA_W.values()))[0]
    (isd_lo, isd_hi), (u_lo, u_hi), bands = AREAS[area]
    band = rng.choice(bands)
    txrx = "4T4R"
    if band == "L2300" and rng.random() < 0.35:
        txrx = rng.choice(["8T8R", "32T32R"])
    elif band in ("L1800", "L2100") and rng.random() < 0.15:
        txrx = "8T8R"
    n_carrier = rng.choice([1, 1, 2, 2, 3]) if area != "rural" else rng.choice([1, 1, 2])
    bw_total = BW[band] * n_carrier
    isd = rng.randint(isd_lo, isd_hi)

    users = rng.randint(u_lo, u_hi)
    cap_users = bw_total * 4.0 * LAYER_GAIN[txrx]          # users at ~70% PRB
    prb = users / cap_users * 70 * rng.uniform(0.8, 1.2) + rng.gauss(0, 4)
    if prb > 75:                                            # healthy sector: soft ceiling
        prb = 75 - rng.uniform(0, 12)
    prb = max(prb, 5)
    cqi = r(rng, 8.5, 11.5)
    sinr = r(rng, 7, 18)
    rsrp = r(rng, -95, -78)
    se = 0.12 * cqi
    thr = bw_total * se * LAYER_GAIN[txrx] * (1.05 - prb / 100) * rng.uniform(0.85, 1.15)
    daily_users = round(users * rng.uniform(0.6, 1.0))
    dou = rng.uniform(1.5, 4.5)

    snap = {
        "context": {
            "area": area,
            "band": band,
            "txrx": txrx,
            "n_carrier": n_carrier,
            "bandwidth_mhz_total": bw_total,
            "antenna_height_m": rng.randint(18, 45),
            "isd_m": isd,
            "planned_rsrp_dbm": None,          # filled below
            "has_5g": False,
        },
        "hours_observed": rng.choice([23, 24, 24, 24]),
        "kpi": {
            "rrc_user": users,
            "prb_dl_util_pct": round(prb, 1),
            "dl_thr_user_mbps": round(thr, 1),
            "cqi_avg": cqi,
            "rsrp_avg_dbm": rsrp,
            "bad_rsrp_pct": r(rng, 0.5, 8),
            "sinr_avg_db": sinr,
            "poor_quality_pct": r(rng, 2, 10),
            "ta_avg_m": round(isd * rng.uniform(0.25, 0.45)),
            "ta_p90_m": round(isd * rng.uniform(0.8, 1.4)),
            "cssr_pct": r(rng, 99.3, 99.95, 2),
            "drop_rate_pct": r(rng, 0.05, 0.6, 2),
            "availability_pct": r(rng, 99.5, 100, 2),
            "ul_interference_dbm": r(rng, -124, -115),
            "daily_users": daily_users,
            "payload_gb_day": round(daily_users * dou, 1),
            "dou_gb_user": round(dou, 2),
        },
        "peer_median": {},
        "nr": None,
    }
    snap["context"]["planned_rsrp_dbm"] = round(rsrp + rng.gauss(0, 2.5), 1)

    # peer median of comparable sectors in the same cluster
    k = snap["kpi"]
    snap["peer_median"] = {
        "rrc_user": round(users * rng.uniform(0.8, 1.25)),
        "prb_dl_util_pct": round(clamp(prb * rng.uniform(0.85, 1.15), 3, 80), 1),
        "dl_thr_user_mbps": round(k["dl_thr_user_mbps"] * rng.uniform(0.85, 1.15), 1),
        "rsrp_avg_dbm": round(rsrp + rng.uniform(-3, 3), 1),
        "payload_gb_day": round(k["payload_gb_day"] * rng.uniform(0.8, 1.25), 1),
    }

    if want_5g is None:
        want_5g = area in ("dense_urban", "urban") and rng.random() < 0.4
    if want_5g:
        add_5g(rng, snap)
    return snap


def add_5g(rng, snap, k_conv=None, bad_cov=None, prb=None):
    users4g = snap["kpi"]["rrc_user"]
    d_o = max(5, round(users4g * rng.uniform(0.25, 0.45)))
    k_conv = k_conv if k_conv is not None else rng.uniform(0.45, 0.8)
    snap["context"]["has_5g"] = True
    snap["nr"] = {
        "band": "NR2300",
        "ue_5g_capable_on_4g": d_o,
        "rrc_user": round(d_o * k_conv, 1),
        "prb_dl_util_pct": round(prb if prb is not None else rng.uniform(12, 30), 1),
        "bad_cov_share": round(bad_cov if bad_cov is not None else rng.uniform(0.05, 0.25), 2),
        "dl_thr_user_mbps": r(rng, 50, 150),
    }


def recompute_daily(rng, snap, dou=None):
    k = snap["kpi"]
    k["daily_users"] = round(k["rrc_user"] * rng.uniform(0.6, 1.0))
    if dou is not None:
        k["dou_gb_user"] = round(dou, 2)
    k["payload_gb_day"] = round(k["daily_users"] * k["dou_gb_user"], 1)


# ---------------------------------------------------------------- class samplers
def s_normal(rng):
    return base_snapshot(rng)


def s_coverage_weak(rng):
    s = base_snapshot(rng, area=rng.choice(["suburban", "rural", "urban"]))
    k, c = s["kpi"], s["context"]
    k["rsrp_avg_dbm"] = r(rng, -113, -97)
    k["bad_rsrp_pct"] = r(rng, 20, 55) if rng.random() < 0.8 else r(rng, 10, 19)
    k["cqi_avg"] = r(rng, 5, 8)
    k["sinr_avg_db"] = r(rng, 0.5, 8)
    k["poor_quality_pct"] = r(rng, 10, 25)
    k["ta_avg_m"] = round(c["isd_m"] * rng.uniform(0.5, 0.8))
    k["ta_p90_m"] = round(c["isd_m"] * rng.uniform(1.3, 2.3))
    k["rrc_user"] = max(3, round(k["rrc_user"] * rng.uniform(0.6, 0.95)))
    k["prb_dl_util_pct"] = r(rng, 10, 55)
    k["dl_thr_user_mbps"] = r(rng, 3.5, 12)
    recompute_daily(rng, s, dou=rng.uniform(1.0, 3.0))
    c["planned_rsrp_dbm"] = round(k["rsrp_avg_dbm"] + rng.gauss(0, 3), 1)
    return s


def s_interference(rng):
    s = base_snapshot(rng, area=rng.choice(["dense_urban", "urban", "suburban"]))
    k = s["kpi"]
    k["rsrp_avg_dbm"] = r(rng, -94, -74)
    k["sinr_avg_db"] = r(rng, -3, 2.8)
    k["poor_quality_pct"] = r(rng, 25, 50)
    k["cqi_avg"] = r(rng, 5, 7.5)
    k["dl_thr_user_mbps"] = round(k["dl_thr_user_mbps"] * rng.uniform(0.4, 0.7), 1)
    if rng.random() < 0.4:
        k["ul_interference_dbm"] = r(rng, -110, -95)
    s["context"]["planned_rsrp_dbm"] = round(k["rsrp_avg_dbm"] + rng.gauss(0, 2.5), 1)
    return s


def s_overshooting(rng):
    s = base_snapshot(rng, area=rng.choice(["dense_urban", "urban", "suburban"]))
    k, c = s["kpi"], s["context"]
    k["rsrp_avg_dbm"] = r(rng, -99, -84)
    k["bad_rsrp_pct"] = r(rng, 8, 19)
    k["sinr_avg_db"] = r(rng, -2, 2.8)
    k["poor_quality_pct"] = r(rng, 20, 40)
    k["cqi_avg"] = r(rng, 5.5, 8)
    k["ta_avg_m"] = round(c["isd_m"] * rng.uniform(0.9, 1.6))
    k["ta_p90_m"] = round(c["isd_m"] * rng.uniform(2.7, 5.0))
    k["rrc_user"] = round(k["rrc_user"] * rng.uniform(1.0, 1.4))
    recompute_daily(rng, s)
    c["antenna_height_m"] = rng.randint(32, 55)
    c["planned_rsrp_dbm"] = round(k["rsrp_avg_dbm"] + rng.gauss(0, 2.5), 1)
    return s


def s_congestion(rng):
    s = base_snapshot(rng, area=rng.choice(["dense_urban", "urban", "suburban"]))
    k = s["kpi"]
    k["rrc_user"] = round(k["rrc_user"] * rng.uniform(1.6, 2.6))
    k["prb_dl_util_pct"] = r(rng, 92, 99.5)
    k["dl_thr_user_mbps"] = r(rng, 0.8, 2.9)
    recompute_daily(rng, s, dou=rng.uniform(1.5, 3.0))
    return s


def s_high_load_ok(rng):
    s = base_snapshot(rng, area=rng.choice(["dense_urban", "urban", "suburban"]))
    k = s["kpi"]
    k["rrc_user"] = round(k["rrc_user"] * rng.uniform(1.3, 1.9))
    k["prb_dl_util_pct"] = r(rng, 80, 91)
    k["dl_thr_user_mbps"] = r(rng, 3.5, 10)
    recompute_daily(rng, s)
    return s


def s_low_demand(rng):
    s = base_snapshot(rng)
    k, p = s["kpi"], s["peer_median"]
    p["rrc_user"] = round(k["rrc_user"] * rng.uniform(1.0, 1.3))
    k["rrc_user"] = max(2, round(p["rrc_user"] * rng.uniform(0.2, 0.45)))
    k["prb_dl_util_pct"] = r(rng, 4, max(5, p["prb_dl_util_pct"]))
    k["dl_thr_user_mbps"] = round(p["dl_thr_user_mbps"] * rng.uniform(0.95, 1.3), 1)
    k["rsrp_avg_dbm"] = round(p["rsrp_avg_dbm"] + rng.uniform(-1.5, 2), 1)
    s["context"]["planned_rsrp_dbm"] = round(k["rsrp_avg_dbm"] + rng.gauss(0, 2.5), 1)
    recompute_daily(rng, s)
    p["payload_gb_day"] = round(k["payload_gb_day"] * rng.uniform(2.2, 4.5), 1)
    return s


def s_dead(rng):
    s = base_snapshot(rng)
    k = s["kpi"]
    mode = rng.choice(["stuck_prb", "outage", "sleeping"])
    if mode == "stuck_prb":
        k["prb_dl_util_pct"] = 100.0
        k["rrc_user"] = rng.randint(0, 3)
        k["dl_thr_user_mbps"] = 0.0
    elif mode == "outage":
        k["availability_pct"] = r(rng, 20, 78)
        frac = k["availability_pct"] / 100
        k["rrc_user"] = round(k["rrc_user"] * frac)
    else:
        k["rrc_user"] = 0
        k["prb_dl_util_pct"] = r(rng, 0, 2)
        k["dl_thr_user_mbps"] = 0.0
    if mode != "outage":
        k["daily_users"] = 0
        k["payload_gb_day"] = 0.0
        k["dou_gb_user"] = 0.0
        k["cqi_avg"] = 0.0
    else:
        recompute_daily(rng, s)
    return s


def s_weak_5g(rng):
    s = base_snapshot(rng, area=rng.choice(["dense_urban", "urban"]), want_5g=False)
    add_5g(rng, s, k_conv=rng.uniform(0.08, 0.38), bad_cov=rng.uniform(0.4, 0.65),
           prb=rng.uniform(4, 12))
    return s


def s_mapping_error(rng):
    s = base_snapshot(rng, area=rng.choice(["dense_urban", "urban"]), want_5g=False)
    add_5g(rng, s, k_conv=rng.uniform(1.15, 2.6))
    return s


def s_config_mismatch(rng):
    s = base_snapshot(rng)
    k, c = s["kpi"], s["context"]
    k["rsrp_avg_dbm"] = r(rng, -99, -90)
    gap = rng.uniform(10.5, 17)
    c["planned_rsrp_dbm"] = round(k["rsrp_avg_dbm"] + (gap if rng.random() < 0.8 else -gap), 1)
    k["bad_rsrp_pct"] = r(rng, 5, 18)
    return s


def s_insufficient(rng):
    cls = rng.choice([c for c in SAMPLERS if c != "insufficient_data"])
    s = SAMPLERS[cls](rng)
    h = rng.randint(6, 17)
    s["hours_observed"] = h
    k = s["kpi"]
    k["payload_gb_day"] = round(k["payload_gb_day"] * h / 24, 1)
    k["daily_users"] = round(k["daily_users"] * h / 24)
    return s


SAMPLERS = {
    "normal": s_normal,
    "coverage_weak": s_coverage_weak,
    "interference_quality": s_interference,
    "overshooting": s_overshooting,
    "congestion": s_congestion,
    "high_load_ok": s_high_load_ok,
    "low_demand": s_low_demand,
    "dead_or_sleeping_cell": s_dead,
    "weak_5g_footprint": s_weak_5g,
    "sector_mapping_error": s_mapping_error,
    "config_mismatch": s_config_mismatch,
    "insufficient_data": s_insufficient,
}


# ---------------------------------------------------------------- noise
NOISE = [
    # flag,              field,             recoverable even if decisive
    ("sentinel_value",   "cqi_avg",         False),
    ("sentinel_value",   "drop_rate_pct",   False),
    ("ratio_summed",     "cqi_avg",         False),
    ("ratio_summed",     "cssr_pct",        False),
    ("placeholder_zero", "rsrp_avg_dbm",    False),
    ("unit_mismatch",    "prb_dl_util_pct", True),
]


def inject_noise(rng, snap, cls):
    options = [n for n in NOISE
               if n[2] or n[1] not in rules.DECISIVE[cls]]
    if cls in ("dead_or_sleeping_cell", "insufficient_data"):
        options = [n for n in options if n[1] not in ("prb_dl_util_pct",)]
    if cls == "dead_or_sleeping_cell":
        options = [n for n in options if n[1] != "cqi_avg"]
    if not options:
        return []
    flag, field, _ = rng.choice(options)
    k = snap["kpi"]
    if flag == "sentinel_value":
        k[field] = -62749.18 if field == "cqi_avg" else -1.0
    elif flag == "ratio_summed":
        k[field] = r(rng, 16, 30) if field == "cqi_avg" else r(rng, 100.5, 115, 2)
    elif flag == "placeholder_zero":
        k[field] = 0.0
    elif flag == "unit_mismatch":
        k[field] = round(k[field] / 100, 3)
    return [f"{flag}:{field}"]


# ---------------------------------------------------------------- main
def make_record(rng, cls, noise_p, max_tries=200):
    for _ in range(max_tries):
        snap = SAMPLERS[cls](rng)
        if rules.label(snap) == cls:
            break
    else:
        raise RuntimeError(f"could not sample class {cls}")
    flags = []
    if rng.random() < noise_p:
        clean = copy.deepcopy(snap)
        flags = inject_noise(rng, snap, cls)
        assert rules.label(clean) == cls
    return snap, flags


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--noise", type=float, default=0.18)
    ap.add_argument("--test_frac", type=float, default=0.10)
    ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "..", "data"))
    a = ap.parse_args()
    rng = random.Random(a.seed)

    weights = {c: 1.0 for c in rules.CLASSES}
    weights["normal"] = 1.7
    weights["insufficient_data"] = 0.5
    tot = sum(weights.values())
    counts = {c: int(round(a.n * w / tot)) for c, w in weights.items()}
    counts["normal"] += a.n - sum(counts.values())

    records = []
    for cls, cnt in counts.items():
        n_test = max(1, int(round(cnt * a.test_frac)))
        for i in range(cnt):
            snap, flags = make_record(rng, cls, a.noise)
            records.append({
                "split": "test" if i < n_test else "train",
                "snapshot": snap,
                "label": {
                    "root_cause": cls,
                    "data_quality_flags": flags,
                    "reference_actions": rules.RECOMMENDATIONS[cls],
                },
            })
    rng.shuffle(records)
    for i, rec in enumerate(records):
        rec["id"] = f"rf{i:05d}"
        rec.update({k: rec.pop(k) for k in ("split", "snapshot", "label")})

    os.makedirs(a.out, exist_ok=True)
    for split in ("train", "test"):
        path = os.path.join(a.out, f"scenarios_{split}.jsonl")
        with open(path, "w", encoding="utf-8") as f:
            for rec in records:
                if rec["split"] == split:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    by = Counter((r_["label"]["root_cause"], r_["split"]) for r_ in records)
    noisy = Counter(r_["label"]["root_cause"] for r_ in records if r_["label"]["data_quality_flags"])
    print(f"{'class':24s} {'train':>6s} {'test':>5s} {'noisy':>6s}")
    for c in rules.CLASSES:
        print(f"{c:24s} {by[(c, 'train')]:6d} {by[(c, 'test')]:5d} {noisy[c]:6d}")
    print("total", len(records), "->", os.path.abspath(a.out))


if __name__ == "__main__":
    main()
