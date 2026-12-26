"""Tests for the RF-Distill MCP server, using the mock backend (no GPU, no network).

  .venv\\Scripts\\python -m pytest serving/tests -q
"""
import json
import os
import socket
import subprocess
import sys
import time

import httpx

HERE = os.path.dirname(os.path.abspath(__file__))
SERVING = os.path.dirname(HERE)
ROOT = os.path.dirname(SERVING)
sys.path.insert(0, SERVING)

import core  # noqa: E402
import mock_backend  # noqa: E402
import server  # noqa: E402
from mcp.client.client import Client, StdioServerParameters  # noqa: E402

TEST = [json.loads(l) for l in open(os.path.join(ROOT, "data", "scenarios_test.jsonl"), encoding="utf-8")]


def use_mock(wrong_every=0, transport=None):
    mock_backend.STATE.update(n=0, wrong_every=wrong_every)
    server._client = core.ModelClient(base_url="http://mock/v1",
                                      transport=transport or httpx.ASGITransport(app=mock_backend.app))


def data(result):
    assert not result.is_error, result.content
    return result.structured_content


def mock_client():
    use_mock()
    return Client(server.mcp)


async def test_lists_tools_resources_prompts():
    async with mock_client() as mcp_client:
        tools = {t.name for t in (await mcp_client.list_tools()).tools}
        assert tools == {"check_snapshot", "diagnose_sector", "diagnose_sectors", "explain_root_cause", "backend_status"}
        uris = {str(r.uri) for r in (await mcp_client.list_resources()).resources}
        assert uris == {"rf://playbook", "rf://schema", "rf://example-snapshot"}
        assert [p.name for p in (await mcp_client.list_prompts()).prompts] == ["triage_sectors"]


async def test_example_snapshot_is_valid():
    async with mock_client() as mcp_client:
        r = await mcp_client.read_resource("rf://example-snapshot")
        snap = json.loads(r.contents[0].text)
        assert core.structural_errors(snap) == []
        assert snap == TEST[0]["snapshot"]


async def test_diagnose_agrees_with_labels():
    async with mock_client() as mcp_client:
        for s in TEST[:40]:
            out = data(await mcp_client.call_tool("diagnose_sector", {"snapshot": s["snapshot"]}))
            assert out["ok"]
            assert out["diagnosis"]["root_cause"] == s["label"]["root_cause"]
            assert out["cross_check"]["status"] == "agree"
            assert out["cross_check"]["rule_data_quality_flags"] == sorted(s["label"]["data_quality_flags"])


async def test_rule_check_matches_all_test_labels():
    for s in TEST:
        ref = core.rule_check(s["snapshot"])
        assert ref["root_cause"] == s["label"]["root_cause"], s["id"]
        assert ref["data_quality_flags"] == sorted(s["label"]["data_quality_flags"]), s["id"]


async def test_batch_flags_wrong_answers_for_review():
    use_mock(wrong_every=4)
    async with Client(server.mcp) as c:
        items = [{"id": s["id"], "snapshot": s["snapshot"]} for s in TEST[:20]]
        out = data(await c.call_tool("diagnose_sectors", {"sectors": items, "max_concurrency": 1}))
    assert out["n"] == out["n_ok"] == 20
    assert len(out["needs_review"]) == 5
    assert sum(out["root_cause_counts"].values()) == 20


async def test_structural_errors_block_diagnosis():
    async with mock_client() as mcp_client:
        bad = json.loads(json.dumps(TEST[0]["snapshot"]))
        del bad["kpi"]["rsrp_avg_dbm"]
        bad["context"]["has_5g"] = "yes"
        bad.pop("nr")
        chk = data(await mcp_client.call_tool("check_snapshot", {"snapshot": bad}))
        assert not chk["valid"]
        assert set(chk["errors"]) == {"kpi.rsrp_avg_dbm: missing or not a number", "context.has_5g: wrong type str",
                                      "nr: missing (use null when the sector has no co-sited 5G)"}
        out = data(await mcp_client.call_tool("diagnose_sector", {"snapshot": bad}))
        assert not out["ok"] and out["stage"] == "input"


async def test_data_quality_flags_do_not_block():
    async with mock_client() as mcp_client:
        s = next(s for s in TEST if s["label"]["data_quality_flags"])
        chk = data(await mcp_client.call_tool("check_snapshot", {"snapshot": s["snapshot"]}))
        assert chk["valid"] and chk["data_quality_flags"] == sorted(s["label"]["data_quality_flags"])


async def test_invalid_model_json_is_retried_then_reported():
    calls = {"n": 0}

    def handler(req):
        calls["n"] += 1
        return httpx.Response(200, json={"choices": [{"message": {"content": '{"root_cause": "normal"'}}]})

    use_mock(transport=httpx.MockTransport(handler))
    async with Client(server.mcp) as c:
        out = data(await c.call_tool("diagnose_sector", {"snapshot": TEST[0]["snapshot"]}))
    assert not out["ok"] and out["stage"] == "model" and "invalid JSON after 2 attempts" in out["errors"][0]
    assert calls["n"] == 2


async def test_unreachable_backend_is_reported():
    server._client = core.ModelClient(base_url="http://127.0.0.1:9/v1", timeout_s=2)
    async with Client(server.mcp) as c:
        st = data(await c.call_tool("backend_status", {}))
        out = data(await c.call_tool("diagnose_sector", {"snapshot": TEST[0]["snapshot"]}))
    assert st["ok"] is False
    assert not out["ok"] and "unreachable" in out["errors"][0]


async def test_explain_root_cause():
    async with mock_client() as mcp_client:
        allc = data(await mcp_client.call_tool("explain_root_cause", {}))
        assert [c["check_order"] for c in allc["classes"]] == list(range(1, 13))
        assert allc["classes"][0]["root_cause"] == "insufficient_data"
        assert all(c["rule"] for c in allc["classes"])
        one = data(await mcp_client.call_tool("explain_root_cause", {"root_cause": "congestion"}))
        assert one["check_order"] == 5 and "PRB >= 90%" in one["rule"] and one["standard_actions"]
        bad = data(await mcp_client.call_tool("explain_root_cause", {"root_cause": "aliens"}))
        assert "error" in bad


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


async def test_end_to_end_stdio_with_http_mock():
    """Real processes: mock backend over HTTP, MCP server over stdio, as an MCP host would run it."""
    port = free_port()
    mock = subprocess.Popen([sys.executable, os.path.join(SERVING, "mock_backend.py"), "--port", str(port)])
    try:
        for _ in range(50):
            try:
                httpx.get(f"http://127.0.0.1:{port}/v1/models", timeout=1)
                break
            except httpx.HTTPError:
                time.sleep(0.2)
        params = StdioServerParameters(command=sys.executable, args=[os.path.join(SERVING, "server.py")],
                                       env={**os.environ, "RF_DISTILL_BASE_URL": f"http://127.0.0.1:{port}/v1"})
        async with Client(params) as c:
            st = data(await c.call_tool("backend_status", {}))
            assert st["ok"] and st["models"] == ["rf-distill-mock"]
            out = data(await c.call_tool("diagnose_sector", {"snapshot": TEST[1]["snapshot"]}))
            assert out["ok"] and out["cross_check"]["status"] == "agree"
    finally:
        mock.terminate()
        mock.wait(10)
