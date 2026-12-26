"""Output guardrails for a diagnosis, computed without a second model.

numeric_grounding  every number quoted in `evidence` must come from the snapshot, a playbook
                   threshold, or a quantity the playbook derives from them (5G conversion k,
                   TA p90 / ISD, 2.5 x ISD, |RSRP - planned|, ratios to peer medians). A number that
                   matches none of these is an arithmetic slip or a hallucinated value.
self_talk          the student sometimes leaks scratch-pad text ("Wait, let me re-read...") into
                   `evidence`; that is fine for a model but not for a report an engineer reads.

Both are cheap regex/arithmetic checks, run on every answer in the MCP server and in ops/eval.py.
"""
import re

import core

NUM = re.compile(r"(?<![\w.])[-\u2212]?\d+(?:\.\d+)?")
SELF_TALK = re.compile(r"\b(wait|let me|hmm+|re-?read|double[- ]check|on second thought|i made a mistake)\b", re.I)
THRESHOLDS = {abs(float(x.replace("\u2212", "-"))) for x in NUM.findall(core.PLAYBOOK)}


def _values(o, out):
    if isinstance(o, dict):
        for v in o.values():
            _values(v, out)
    elif isinstance(o, (int, float)) and not isinstance(o, bool):
        out.add(abs(float(o)))
    return out


def allowed_numbers(s):
    """Snapshot values, playbook thresholds and the derived quantities the playbook uses."""
    v = _values(s, set()) | THRESHOLDS
    k, ctx, peer = s.get("kpi", {}), s.get("context", {}), s.get("peer_median", {})
    isd = ctx.get("isd_m") or 0
    derived = []
    if isd:
        derived += [2.5 * isd, k.get("ta_p90_m", 0) / isd, k.get("ta_avg_m", 0) / isd]
    if "rsrp_avg_dbm" in k and "planned_rsrp_dbm" in ctx:
        derived.append(k["rsrp_avg_dbm"] - ctx["planned_rsrp_dbm"])
    kk = core.rules.conversion_k(s)
    if kk is not None:
        derived.append(kk)
    for f in ("rrc_user", "dl_thr_user_mbps", "prb_dl_util_pct", "payload_gb_day"):
        if peer.get(f):
            r = k.get(f, 0) / peer[f]
            derived += [r, 100 * r, 100 * (1 - r)]  # ratio, percent of peer, percent gap
    if peer.get("rrc_user"):
        derived.append(0.5 * peer["rrc_user"])
    if peer.get("dl_thr_user_mbps"):
        derived.append(0.85 * peer["dl_thr_user_mbps"])
    if "prb_dl_util_pct" in peer:
        derived += [peer["prb_dl_util_pct"] + 10, k.get("prb_dl_util_pct", 0) - peer["prb_dl_util_pct"]]
    if "rsrp_avg_dbm" in peer:
        derived += [peer["rsrp_avg_dbm"] - 2, k.get("rsrp_avg_dbm", 0) - peer["rsrp_avg_dbm"]]
    if 0 < k.get("prb_dl_util_pct", 0) <= 1:
        derived.append(100 * k["prb_dl_util_pct"])  # unit_mismatch rescale
    return v | {abs(x) for x in derived}


def _match(n, allowed):
    # numbers are quoted rounded: accept 0.051 absolute or 1.5% relative
    return any(abs(n - a) <= max(0.051, 0.015 * a) for a in allowed)


def numeric_grounding(snapshot, answer):
    allowed = allowed_numbers(snapshot)
    nums, bad = 0, []
    for e in answer.get("evidence", []):
        for x in NUM.findall(e):
            n = abs(float(x.replace("\u2212", "-")))
            nums += 1
            if not _match(n, allowed):
                bad.append(x)
    return {"n_numbers": nums, "ungrounded": bad, "rate": round(1 - len(bad) / nums, 3) if nums else 1.0}


def self_talk(answer):
    hits = sorted({m.group(0).lower() for e in answer.get("evidence", []) for m in SELF_TALK.finditer(e)})
    return hits


def check(snapshot, answer):
    g = numeric_grounding(snapshot, answer)
    st = self_talk(answer)
    warnings = []
    if g["ungrounded"]:
        warnings.append(f"evidence quotes numbers not derivable from the snapshot: {', '.join(g['ungrounded'][:5])}")
    if st:
        warnings.append(f"evidence contains scratch-pad text ({', '.join(st)})")
    return {"grounding": g, "self_talk": st, "warnings": warnings, "status": "pass" if not warnings else "warn"}
