"""Tests for the LLMOps layer: guardrails, eval gate, tracing and the trace report."""
import json
import os
import random
import socket
import subprocess
import sys
import tempfile
import time

import httpx
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor

HERE = os.path.dirname(os.path.abspath(__file__))
SERVING = os.path.dirname(HERE)
ROOT = os.path.dirname(SERVING)
sys.path.insert(0, SERVING)
sys.path.insert(0, os.path.join(ROOT, "ops"))

import core  # noqa: E402
import eval as rf_eval  # noqa: E402
import guards  # noqa: E402
import mock_backend  # noqa: E402
import server  # noqa: E402
import telemetry  # noqa: E402
import trace_report  # noqa: E402
from mcp.client.client import Client  # noqa: E402

# one tracer provider per process (OpenTelemetry forbids replacing it): spans go to this file
TRACE_FILE = os.path.join(tempfile.mkdtemp(), "spans.jsonl")
_provider = TracerProvider()
_provider.add_span_processor(SimpleSpanProcessor(telemetry.JsonlSpanExporter(TRACE_FILE)))
telemetry._configured = False
telemetry.setup(_provider)

BENCH = os.path.join(ROOT, "kaggle", "inference_bench_result")
EVAL5 = os.path.join(ROOT, "kaggle", "student_eval_result")
TEST = rf_eval.load_test()


def preds(path):
    return [json.loads(l) for l in open(path, encoding="utf-8")]


# ---------------------------------------------------------------- guardrails
def test_grounding_passes_real_answers():
    rows = preds(os.path.join(BENCH, "pred_w4a16.jsonl"))
    assert all(not guards.numeric_grounding(TEST[r["id"]]["snapshot"], r["answer"])["ungrounded"] for r in rows)


def test_grounding_catches_real_arithmetic_slip():
    # fp16 model wrote "2.5 * 1619 m (3547.5 m)"; 2.5 x 1619 = 4047.5
    r = next(r for r in preds(os.path.join(BENCH, "pred_fp16.jsonl")) if r["id"] == "rf01058")
    g = guards.numeric_grounding(TEST["rf01058"]["snapshot"], r["answer"])
    assert g["ungrounded"] == ["3547.5"]


def test_grounding_catches_most_perturbed_values():
    rnd = random.Random(0)
    caught = total = 0
    for s in list(TEST.values())[:300]:
        k = rnd.choice(list(s["snapshot"]["kpi"]))
        v = s["snapshot"]["kpi"][k]
        if not v:
            continue
        ans = {"evidence": [f"{k} is {round(v * rnd.uniform(1.1, 1.4), 1)}"]}
        total += 1
        caught += bool(guards.numeric_grounding(s["snapshot"], ans)["ungrounded"])
    assert caught / total > 0.6  # recall estimate; misses land near another legitimate value


def test_self_talk_detected():
    assert guards.self_talk({"evidence": ["RSRP is -90 dBm. Wait, let me re-read the rule."]}) == \
        ["let me", "re-read", "wait"]
    assert guards.self_talk({"evidence": ["RSRP is -90 dBm, above the -100 dBm threshold."]}) == []


# ---------------------------------------------------------------- eval gate
def test_gate_passes_served_model():
    assert rf_eval.main(["--pred", os.path.join(BENCH, "pred_w4a16.jsonl")]) == 0


def test_gate_fails_sft_model(tmp_path):
    rep = tmp_path / "r.json"
    assert rf_eval.main(["--pred", os.path.join(EVAL5, "pred_sft_greedy.jsonl"), "--report", str(rep)]) == 1
    failed = {c["check"] for c in json.loads(rep.read_text())["gate"]["checks"] if not c["pass"]}
    assert failed == {"both", "regression: both vs baseline"}


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_eval_endpoint_mode_against_mock(tmp_path):
    port = free_port()
    mock = subprocess.Popen([sys.executable, os.path.join(SERVING, "mock_backend.py"), "--port", str(port),
                             "--wrong-every", "10"])
    try:
        for _ in range(50):
            try:
                httpx.get(f"http://127.0.0.1:{port}/v1/models", timeout=1)
                break
            except httpx.HTTPError:
                time.sleep(0.2)
        out, rep = tmp_path / "pred.jsonl", tmp_path / "rep.json"
        code = rf_eval.main(["--endpoint", f"http://127.0.0.1:{port}/v1", "--limit", "100", "--out", str(out),
                             "--report", str(rep)])
        r = json.loads(rep.read_text())
        assert code == 1 and r["n"] == 100 and r["root_cause"] == 0.9
        assert len(out.read_text().splitlines()) == 100
    finally:
        mock.terminate()
        mock.wait(10)


# ---------------------------------------------------------------- tracing + report
async def test_spans_and_trace_report():
    open(TRACE_FILE, "w").close()
    mock_backend.STATE.update(n=0, wrong_every=4)
    server._client = core.ModelClient(base_url="http://mock/v1", transport=httpx.ASGITransport(app=mock_backend.app))
    items = [{"id": s["id"], "snapshot": s["snapshot"]} for s in list(TEST.values())[:60]]
    bad = json.loads(json.dumps(items[0]["snapshot"]))
    bad.pop("kpi")
    async with Client(server.mcp) as c:
        await c.call_tool("diagnose_sectors", {"sectors": items, "max_concurrency": 1})
        await c.call_tool("diagnose_sector", {"snapshot": bad})
    spans = [json.loads(l) for l in open(TRACE_FILE, encoding="utf-8")]
    diag = [s for s in spans if s["name"] == "rf.diagnose"]
    chats = [s for s in spans if s["name"].startswith("chat ")]
    assert len(diag) == 61 and len(chats) == 60
    by_id = {s["span_id"]: s for s in diag}
    assert all(c["parent_id"] in by_id for c in chats)
    assert chats[0]["attributes"]["gen_ai.request.model"] == "rf-distill"
    assert chats[0]["attributes"]["gen_ai.response.model"] == "rf-distill-mock"
    rep = trace_report.report(spans)
    assert rep["n_diagnoses"] == 61 and rep["errors_by_stage"] == {"input": 1}
    assert rep["review_rate"] == 0.25 and rep["drift_tvd"] is not None
    assert any(a.startswith("review_rate") for a in rep["alerts"])
