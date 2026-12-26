"""RF-Distill eval harness with a release gate.

Score predictions on the 500 held-out test scenarios, check them against the gate in ops/eval_gate.json
(absolute floors + regression vs a baseline), and exit 1 if any check fails.

Two input modes:
  --pred FILE        score an existing prediction file (pred_*.jsonl from a Kaggle kernel)
  --endpoint URL     run the test set through a live OpenAI-compatible endpoint (vLLM, llama.cpp,
                     or serving/mock_backend.py), via the same client the MCP server uses

  python ops/eval.py --pred kaggle/inference_bench_result/pred_w4a16.jsonl
  python ops/eval.py --endpoint http://127.0.0.1:8000/v1 --limit 100 --out runs/mock.jsonl --no-gate
  python ops/eval.py --pred ... --write-baseline ops/baseline.json

Writes a JSON report (--report) and a markdown summary (--summary, e.g. $GITHUB_STEP_SUMMARY).
"""
import argparse
import asyncio
import json
import os
import statistics
import sys
from collections import Counter, defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "serving"))
import core  # noqa: E402
import guards  # noqa: E402

TEST_FILE = os.path.join(ROOT, "data", "scenarios_test.jsonl")
GATE_FILE = os.path.join(ROOT, "ops", "eval_gate.json")


def load_test():
    return {r["id"]: r for r in (json.loads(l) for l in open(TEST_FILE, encoding="utf-8"))}


def load_pred(path):
    rows = {}
    for l in open(path, encoding="utf-8"):
        r = json.loads(l)
        rows[r["id"]] = {"answer": r.get("answer"), "latency_s": r.get("latency_s")}
    return rows


async def run_endpoint(url, model, test, limit, concurrency):
    client = core.ModelClient(base_url=url, model=model)
    sem = asyncio.Semaphore(concurrency)
    items = list(test.values())[:limit] if limit else list(test.values())

    async def one(s):
        async with sem:
            try:
                ans, meta = await client.diagnose(s["snapshot"])
                return s["id"], {"answer": ans, "latency_s": meta["latency_s"]}
            except core.ModelError as e:
                return s["id"], {"answer": None, "latency_s": None, "error": str(e)}

    try:
        return dict(await asyncio.gather(*(one(s) for s in items)))
    finally:
        await client.aclose()


def score(test, preds):
    n = len(preds)
    per_class = defaultdict(lambda: {"support": 0, "tp": 0, "predicted": 0})
    confusions = Counter()
    valid = rc = fl = both = 0
    ungrounded_answers = self_talk_answers = 0
    grounding_rates, latencies = [], []
    conf = Counter()
    for sid, p in preds.items():
        lab = test[sid]["label"]
        per_class[lab["root_cause"]]["support"] += 1
        ans = p["answer"]
        if p.get("latency_s") is not None:
            latencies.append(p["latency_s"])
        if not ans:
            continue
        valid += 1
        ok_rc = ans["root_cause"] == lab["root_cause"]
        ok_fl = core.answer_flags(ans) == sorted(lab["data_quality_flags"])
        rc += ok_rc
        fl += ok_fl
        both += ok_rc and ok_fl
        per_class[ans["root_cause"]]["predicted"] += 1
        if ok_rc:
            per_class[lab["root_cause"]]["tp"] += 1
        else:
            confusions[f"{lab['root_cause']} -> {ans['root_cause']}"] += 1
        g = guards.check(test[sid]["snapshot"], ans)
        grounding_rates.append(g["grounding"]["rate"])
        ungrounded_answers += bool(g["grounding"]["ungrounded"])
        self_talk_answers += bool(g["self_talk"])
        conf[ans["confidence"]] += 1
    classes = {}
    for c in core.CLASSES:
        d = per_class[c]
        classes[c] = {"support": d["support"],
                      "recall": round(d["tp"] / d["support"], 4) if d["support"] else None,
                      "precision": round(d["tp"] / d["predicted"], 4) if d["predicted"] else None}
    rep = {
        "n": n, "valid_json": round(valid / n, 4), "root_cause": round(rc / n, 4), "flags": round(fl / n, 4),
        "both": round(both / n, 4), "errors": n - both,
        "per_class": classes, "top_confusions": dict(confusions.most_common(8)),
        "guards": {"grounding_mean": round(statistics.mean(grounding_rates), 4) if grounding_rates else None,
                   "ungrounded_answer_rate": round(ungrounded_answers / n, 4),
                   "self_talk_rate": round(self_talk_answers / n, 4)},
        "confidence_distribution": dict(conf),
    }
    if latencies:
        q = sorted(latencies)
        rep["latency_s"] = {"p50": round(q[len(q) // 2], 3), "p95": round(q[int(0.95 * (len(q) - 1))], 3)}
    return rep


def gate(rep, gate_cfg, baseline):
    checks = []

    def add(name, value, op, limit):
        ok = value is not None and (value >= limit if op == ">=" else value <= limit)
        checks.append({"check": name, "value": value, "op": op, "limit": limit, "pass": ok})

    f = gate_cfg["floors"]
    add("valid_json", rep["valid_json"], ">=", f["valid_json"])
    add("both", rep["both"], ">=", f["both"])
    add("root_cause", rep["root_cause"], ">=", f["root_cause"])
    for c, m in rep["per_class"].items():
        if m["support"]:
            add(f"recall[{c}]", m["recall"], ">=", f["per_class_recall"])
    add("guards.ungrounded_answer_rate", rep["guards"]["ungrounded_answer_rate"], "<=", f["ungrounded_answer_rate_max"])
    add("guards.self_talk_rate", rep["guards"]["self_talk_rate"], "<=", f["self_talk_rate_max"])
    if baseline:
        r = gate_cfg["regression"]
        add("regression: both vs baseline", rep["both"], ">=", round(baseline["both"] - r["both_max_drop"], 4))
        add("regression: self_talk vs baseline", rep["guards"]["self_talk_rate"], "<=",
            round(baseline["guards"]["self_talk_rate"] + r["self_talk_max_rise"], 4))
    return checks


def markdown(rep, checks, title):
    lines = [f"## {title}", "",
             f"n = {rep['n']} | valid JSON {rep['valid_json']:.1%} | root_cause {rep['root_cause']:.1%} | "
             f"flags {rep['flags']:.1%} | **both {rep['both']:.1%}** ({rep['errors']} errors)", "",
             f"Guards: grounding {rep['guards']['grounding_mean']} | answers with ungrounded numbers "
             f"{rep['guards']['ungrounded_answer_rate']:.1%} | self-talk {rep['guards']['self_talk_rate']:.1%} | "
             f"confidence {rep['confidence_distribution']}", ""]
    if "latency_s" in rep:
        lines += [f"Latency p50 {rep['latency_s']['p50']} s, p95 {rep['latency_s']['p95']} s", ""]
    if rep["top_confusions"]:
        lines += ["Top confusions: " + ", ".join(f"`{k}` ×{v}" for k, v in rep["top_confusions"].items()), ""]
    if checks:
        failed = [c for c in checks if not c["pass"]]
        lines += [f"**Gate: {'PASS' if not failed else 'FAIL'}** ({len(checks) - len(failed)}/{len(checks)} checks)", "",
                  "| check | value | limit | |", "|---|---|---|---|"]
        for c in checks:
            if not c["pass"] or not c["check"].startswith("recall["):
                lines.append(f"| {c['check']} | {c['value']} | {c['op']} {c['limit']} | {'ok' if c['pass'] else 'FAIL'} |")
        lines.append("")
    return "\n".join(lines)


def main(argv=None):
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="RF-Distill eval harness")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--pred")
    src.add_argument("--endpoint")
    ap.add_argument("--model", default=None)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--concurrency", type=int, default=16)
    ap.add_argument("--out", help="write predictions (endpoint mode)")
    ap.add_argument("--report", help="write JSON report")
    ap.add_argument("--summary", help="append markdown summary to this file")
    ap.add_argument("--baseline", default=None, help="baseline report for regression checks")
    ap.add_argument("--write-baseline", help="save this run as the baseline report")
    ap.add_argument("--no-gate", action="store_true")
    a = ap.parse_args(argv)

    test = load_test()
    if a.pred:
        preds = load_pred(a.pred)
        title = f"Eval: {os.path.basename(a.pred)}"
    else:
        preds = asyncio.run(run_endpoint(a.endpoint, a.model, test, a.limit, a.concurrency))
        title = f"Eval: {a.endpoint}"
        if a.out:
            os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
            with open(a.out, "w", encoding="utf-8") as f:
                for sid, p in preds.items():
                    f.write(json.dumps({"id": sid, **p}, ensure_ascii=False) + "\n")
    unknown = set(preds) - set(test)
    if unknown:
        sys.exit(f"predictions for ids not in the test set: {sorted(unknown)[:5]}")

    rep = score(test, preds)
    checks = []
    if not a.no_gate:
        cfg = json.load(open(GATE_FILE, encoding="utf-8"))
        base_path = a.baseline or os.path.join(ROOT, cfg["baseline"])
        baseline = json.load(open(base_path, encoding="utf-8")) if os.path.exists(base_path) else None
        checks = gate(rep, cfg, baseline)
        rep["gate"] = {"pass": all(c["pass"] for c in checks), "checks": checks}
    md = markdown(rep, checks, title)
    print(md)
    if a.report:
        json.dump(rep, open(a.report, "w", encoding="utf-8"), indent=2)
    if a.summary:
        with open(a.summary, "a", encoding="utf-8") as f:
            f.write(md + "\n")
    if a.write_baseline:
        json.dump({k: rep[k] for k in ("n", "valid_json", "root_cause", "flags", "both", "guards")},
                  open(a.write_baseline, "w", encoding="utf-8"), indent=2)
    return 0 if not checks or rep["gate"]["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
