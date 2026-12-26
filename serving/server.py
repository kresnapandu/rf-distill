"""RF-Distill MCP server: exposes the distilled Qwen3.5-2B RF diagnosis model as MCP tools.

Run (stdio, for Claude Code / Claude Desktop / any MCP client):
  python serving/server.py
Run (streamable HTTP on http://127.0.0.1:8765/mcp):
  python serving/server.py --http --port 8765

The model itself is served separately behind an OpenAI-compatible endpoint (see core.py).
"""
import argparse
import asyncio
import re
from collections import Counter
from typing import Any

from mcp.server.mcpserver import MCPServer
from opentelemetry.trace import Status, StatusCode

import core
import guards
import telemetry

INSTRUCTIONS = (
    "RF-Distill diagnoses one 4G LTE sector from a busy-hour KPI snapshot and returns a JSON root cause "
    "(one of 12 classes), data-quality issues, evidence, reasoning and recommendations. "
    "Workflow: call check_snapshot first when the snapshot comes from a raw export, then diagnose_sector "
    "(or diagnose_sectors for many). Read rf://example-snapshot for the input format. Every diagnosis is "
    "cross-checked against the deterministic rule engine; report disagreements to the user instead of hiding them."
)

mcp = MCPServer("rf-distill", instructions=INSTRUCTIONS, version="0.1.0")
_client: core.ModelClient | None = None

EXAMPLE_SNAPSHOT = {
    "context": {"area": "urban", "band": "L2300", "txrx": "4T4R", "n_carrier": 2, "bandwidth_mhz_total": 40,
                "antenna_height_m": 39, "isd_m": 658, "planned_rsrp_dbm": -90.4, "has_5g": False},
    "hours_observed": 23,
    "kpi": {"rrc_user": 90, "prb_dl_util_pct": 33.1, "dl_thr_user_mbps": 31.3, "cqi_avg": 10.2,
            "rsrp_avg_dbm": -89.4, "bad_rsrp_pct": 5.3, "sinr_avg_db": 14.1, "poor_quality_pct": 5.4,
            "ta_avg_m": 212, "ta_p90_m": 670, "cssr_pct": 99.42, "drop_rate_pct": 0.17, "availability_pct": 99.97,
            "ul_interference_dbm": -119.6, "daily_users": 79, "payload_gb_day": 343.0, "dou_gb_user": 4.34},
    "peer_median": {"rrc_user": 81, "prb_dl_util_pct": 29.5, "dl_thr_user_mbps": 27.3, "rsrp_avg_dbm": -87.3,
                    "payload_gb_day": 290.0},
    "nr": None,
}


def client() -> core.ModelClient:
    global _client
    if _client is None:
        _client = core.ModelClient()
    return _client


# playbook check order and rule text, parsed from lines like "5. congestion: PRB >= 90% and ..."
PLAYBOOK_RULES = {m.group(2): (int(m.group(1)), m.group(3))
                  for m in re.finditer(r"^(\d+)\. (\w+): (.+)$", core.PLAYBOOK, re.M) if m.group(2) in core.CLASSES}
assert set(PLAYBOOK_RULES) == set(core.CLASSES), "playbook and class list are out of sync"


async def _diagnose_one(snapshot: dict[str, Any], cross_check: bool) -> dict[str, Any]:
    telemetry.setup()
    with telemetry.tracer().start_as_current_span("rf.diagnose") as span:
        out = await _diagnose_inner(snapshot, cross_check)
        if not out["ok"]:
            span.set_attributes({"rf.ok": False, "rf.stage": out["stage"], "rf.error_count": len(out["errors"])})
            span.set_status(Status(StatusCode.ERROR, out["stage"]))
        else:
            span.set_attributes({
                "rf.ok": True, "rf.root_cause": out["diagnosis"]["root_cause"],
                "rf.confidence": out["diagnosis"]["confidence"], "rf.attempts": out["meta"]["attempts"],
                "rf.flags": core.answer_flags(out["diagnosis"]),
                "rf.guard.status": out["guards"]["status"],
                "rf.guard.ungrounded_count": len(out["guards"]["grounding"]["ungrounded"]),
                "rf.guard.self_talk": bool(out["guards"]["self_talk"])})
            if "cross_check" in out:
                span.set_attributes({"rf.cross_check.status": out["cross_check"]["status"],
                                     "rf.cross_check.rule_root_cause": out["cross_check"]["rule_root_cause"]})
        return out


async def _diagnose_inner(snapshot: dict[str, Any], cross_check: bool) -> dict[str, Any]:
    errs = core.structural_errors(snapshot)
    if errs:
        return {"ok": False, "stage": "input", "errors": errs}
    try:
        ans, meta = await client().diagnose(snapshot)
    except core.ModelError as e:
        return {"ok": False, "stage": "model", "errors": [str(e)]}
    out = {"ok": True, "diagnosis": ans, "meta": meta, "guards": guards.check(snapshot, ans)}
    if cross_check:
        ref = core.rule_check(snapshot)
        rc_agree = ans["root_cause"] == ref["root_cause"]
        fl_agree = core.answer_flags(ans) == ref["data_quality_flags"]
        out["cross_check"] = {"rule_root_cause": ref["root_cause"], "rule_data_quality_flags": ref["data_quality_flags"],
                              "root_cause_agrees": rc_agree, "flags_agree": fl_agree,
                              "status": "agree" if rc_agree and fl_agree else "REVIEW"}
    return out


@mcp.tool(description="Validate a sector KPI snapshot before diagnosis: reports missing or mistyped fields "
                      "(blocking) and data-quality issues such as sentinel values, summed ratios, RSRP placeholder "
                      "zeros and PRB unit mismatch (non-blocking). Does not call the model.")
def check_snapshot(snapshot: dict[str, Any]) -> dict[str, Any]:
    errs = core.structural_errors(snapshot)
    if errs:
        return {"valid": False, "errors": errs, "data_quality_flags": None}
    flags = core.rule_check(snapshot)["data_quality_flags"]
    return {"valid": True, "errors": [], "data_quality_flags": flags,
            "note": "data-quality issues do not block diagnosis; the model flags and works around them"}


@mcp.tool(description="Diagnose one 4G sector with the distilled RF model. Input: snapshot with context, "
                      "hours_observed, kpi, peer_median, nr (null if no co-sited 5G); see rf://example-snapshot. "
                      "Returns the model's JSON diagnosis (data_quality, evidence, reasoning, root_cause, confidence, "
                      "recommendations), latency, output guardrails (numbers in evidence grounded in the snapshot, no "
                      "scratch-pad text; status pass or warn) and a cross-check against the rule engine "
                      "(status agree or REVIEW).")
async def diagnose_sector(snapshot: dict[str, Any], cross_check: bool = True) -> dict[str, Any]:
    return await _diagnose_one(snapshot, cross_check)


@mcp.tool(description="Diagnose many sectors concurrently (max 200). Input: list of {id, snapshot}. Returns "
                      "per-sector root cause, confidence and cross-check status, plus counts per root cause and the "
                      "ids that need review. Use diagnose_sector on a single id for the full explanation.")
async def diagnose_sectors(sectors: list[dict[str, Any]], max_concurrency: int = 8) -> dict[str, Any]:
    if len(sectors) > 200:
        return {"ok": False, "errors": ["at most 200 sectors per call"]}
    sem = asyncio.Semaphore(max(1, min(max_concurrency, 32)))

    async def one(i, item):
        sid = item.get("id", f"#{i}") if isinstance(item, dict) else f"#{i}"
        snap = item.get("snapshot") if isinstance(item, dict) else None
        async with sem:
            r = await _diagnose_one(snap, True)
        if not r["ok"]:
            return {"id": sid, "ok": False, "stage": r["stage"], "errors": r["errors"]}
        d = r["diagnosis"]
        return {"id": sid, "ok": True, "root_cause": d["root_cause"], "confidence": d["confidence"],
                "data_quality_flags": core.answer_flags(d), "cross_check": r["cross_check"]["status"],
                "rule_root_cause": r["cross_check"]["rule_root_cause"], "guards": r["guards"]["status"],
                "latency_s": r["meta"]["latency_s"]}

    rows = await asyncio.gather(*(one(i, it) for i, it in enumerate(sectors)))
    ok = [r for r in rows if r["ok"]]
    return {"n": len(rows), "n_ok": len(ok),
            "root_cause_counts": dict(Counter(r["root_cause"] for r in ok).most_common()),
            "needs_review": [r["id"] for r in ok if r["cross_check"] == "REVIEW"],
            "guard_warnings": [r["id"] for r in ok if r["guards"] == "warn"],
            "failed": [r["id"] for r in rows if not r["ok"]], "results": rows}


@mcp.tool(description="Explain a root-cause class: the playbook rule that defines it (thresholds, check order) "
                      "and the standard RF actions. Call with no argument to list all 12 classes.")
def explain_root_cause(root_cause: str | None = None) -> dict[str, Any]:
    if root_cause is None:
        return {"classes": [{"root_cause": c, "check_order": o, "rule": r}
                            for c, (o, r) in sorted(PLAYBOOK_RULES.items(), key=lambda kv: kv[1][0])]}
    if root_cause not in core.CLASSES:
        return {"error": f"unknown root_cause {root_cause!r}", "classes": core.CLASSES}
    order, rule = PLAYBOOK_RULES[root_cause]
    return {"root_cause": root_cause, "check_order": order, "rule": rule, "standard_actions": core.rules.RECOMMENDATIONS[root_cause]}


@mcp.tool(description="Check that the model endpoint is reachable and list the models it serves.")
async def backend_status() -> dict[str, Any]:
    return await client().health()


@mcp.resource("rf://playbook", mime_type="text/markdown",
              description="The RF troubleshooting playbook the teacher model was prompted with (distilled into the student).")
def playbook() -> str:
    return core.PLAYBOOK


@mcp.resource("rf://schema", mime_type="application/json", description="JSON schema of a diagnosis.")
def schema() -> dict:
    return core.SCHEMA


@mcp.resource("rf://example-snapshot", mime_type="application/json",
              description="A valid input snapshot (synthetic test scenario rf00003, label: normal).")
def example_snapshot() -> dict:
    return EXAMPLE_SNAPSHOT


@mcp.prompt(description="Triage a list of sectors: validate, diagnose, and summarise what an RF team should do first.")
def triage_sectors(scope: str = "the sectors I provide") -> str:
    return (f"Triage {scope}. For each snapshot call check_snapshot, then diagnose the valid ones with "
            "diagnose_sectors. Report: counts per root cause; sectors with cross_check REVIEW (show model vs "
            "rule root cause); data-quality issues to fix in the OSS export; and the top 3 actions ordered by "
            "impact (dead cells and congestion first, then coverage and interference, then low_demand).")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--http", action="store_true", help="serve streamable HTTP instead of stdio")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    a = ap.parse_args()
    if a.http:
        mcp.run("streamable-http", host=a.host, port=a.port)
    else:
        mcp.run("stdio")


if __name__ == "__main__":
    main()
