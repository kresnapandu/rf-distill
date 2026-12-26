"""Production monitoring report from the MCP server's span log (RF_DISTILL_TRACE_FILE).

No labels exist in production, so this watches proxies: error rate by stage, model latency and
tokens, retry rate, cross-check REVIEW rate, guardrail warnings, and drift of the predicted
root-cause mix against the training label mix (total variation distance).

  python ops/trace_report.py traces/spans.jsonl
  python ops/trace_report.py traces/spans.jsonl --since-hours 24 --json report.json
Exit code 1 when an alert fires (thresholds below), so it can run from cron or CI.
"""
import argparse
import json
import os
import sys
import time
from collections import Counter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TRAIN = os.path.join(ROOT, "data", "scenarios_train.jsonl")

ALERTS = {"error_rate": 0.05, "review_rate": 0.10, "guard_warn_rate": 0.15, "retry_rate": 0.05,
          "drift_tvd": 0.25, "latency_p95_s": 30.0}
MIN_N_FOR_DRIFT = 50


def pct(xs, p):
    if not xs:
        return None
    xs = sorted(xs)
    return round(xs[min(len(xs) - 1, int(round(p / 100 * (len(xs) - 1))))], 3)


def train_mix():
    c = Counter(json.loads(l)["label"]["root_cause"] for l in open(TRAIN, encoding="utf-8"))
    n = sum(c.values())
    return {k: v / n for k, v in c.items()}


def report(spans):
    diag = [s for s in spans if s["name"] == "rf.diagnose"]
    chats = [s for s in spans if s["name"].startswith("chat ")]
    n = len(diag)
    ok = [s for s in diag if s["attributes"].get("rf.ok")]
    stages = Counter(s["attributes"].get("rf.stage") for s in diag if not s["attributes"].get("rf.ok"))
    review = sum(s["attributes"].get("rf.cross_check.status") == "REVIEW" for s in ok)
    warn = sum(s["attributes"].get("rf.guard.status") == "warn" for s in ok)
    retried = sum((s["attributes"].get("rf.attempts") or 1) > 1 for s in ok)
    mix = Counter(s["attributes"]["rf.root_cause"] for s in ok)
    rep = {
        "n_diagnoses": n, "n_ok": len(ok),
        "error_rate": round((n - len(ok)) / n, 4) if n else None, "errors_by_stage": dict(stages),
        "review_rate": round(review / len(ok), 4) if ok else None,
        "guard_warn_rate": round(warn / len(ok), 4) if ok else None,
        "retry_rate": round(retried / len(ok), 4) if ok else None,
        "latency_s": {"p50": pct([s["duration_ms"] / 1000 for s in ok], 50),
                      "p95": pct([s["duration_ms"] / 1000 for s in ok], 95)},
        "output_tokens_mean": round(sum(c["attributes"].get("gen_ai.usage.output_tokens", 0) for c in chats)
                                    / len(chats)) if chats else None,
        "root_cause_mix": dict(mix.most_common()),
    }
    if len(ok) >= MIN_N_FOR_DRIFT:
        prior = train_mix()
        obs = {k: v / len(ok) for k, v in mix.items()}
        rep["drift_tvd"] = round(0.5 * sum(abs(obs.get(k, 0) - prior.get(k, 0)) for k in set(prior) | set(obs)), 4)
    else:
        rep["drift_tvd"] = None
    alerts = []
    for k in ("error_rate", "review_rate", "guard_warn_rate", "retry_rate", "drift_tvd"):
        if rep.get(k) is not None and rep[k] > ALERTS[k]:
            alerts.append(f"{k} {rep[k]} > {ALERTS[k]}")
    if rep["latency_s"]["p95"] is not None and rep["latency_s"]["p95"] > ALERTS["latency_p95_s"]:
        alerts.append(f"latency p95 {rep['latency_s']['p95']} s > {ALERTS['latency_p95_s']} s")
    rep["alerts"] = alerts
    return rep


def main(argv=None):
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("trace_file")
    ap.add_argument("--since-hours", type=float, default=None)
    ap.add_argument("--json", help="write report JSON here")
    a = ap.parse_args(argv)
    spans = [json.loads(l) for l in open(a.trace_file, encoding="utf-8") if l.strip()]
    if a.since_hours:
        cut = time.time_ns() - int(a.since_hours * 3600e9)
        spans = [s for s in spans if s["start_unix_ns"] >= cut]
    rep = report(spans)
    print(json.dumps(rep, indent=2))
    if a.json:
        json.dump(rep, open(a.json, "w", encoding="utf-8"), indent=2)
    return 1 if rep["alerts"] else 0


if __name__ == "__main__":
    sys.exit(main())
