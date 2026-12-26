"""Shared logic for the RF-Distill MCP server: input checks, model client, rule cross-check.

The model runs behind any OpenAI-compatible chat endpoint (vLLM `vllm serve`, llama.cpp `llama-server`,
or `serving/mock_backend.py` for tests). Configure it with environment variables:

  RF_DISTILL_BASE_URL   default http://127.0.0.1:8000/v1
  RF_DISTILL_MODEL      default rf-distill (the --served-model-name)
  RF_DISTILL_API_KEY    optional bearer token
  RF_DISTILL_TIMEOUT_S  default 120
"""
import json
import os
import sys
import time

import httpx
import jsonschema
from opentelemetry.trace import Status, StatusCode

import telemetry

HERE = os.path.dirname(os.path.abspath(__file__))
for sub in ("generator", "teacher", "student"):
    sys.path.insert(0, os.path.join(HERE, "..", sub))
import prompt as teacher_prompt  # noqa: E402
import prompt_student  # noqa: E402
import rules  # noqa: E402

SCHEMA = teacher_prompt.SCHEMA
PLAYBOOK = teacher_prompt.SYSTEM
STUDENT_SYSTEM = prompt_student.SYSTEM
CLASSES = rules.CLASSES

# ---------------------------------------------------------------- snapshot input contract
CONTEXT_FIELDS = {"area": str, "band": str, "txrx": str, "n_carrier": int, "bandwidth_mhz_total": (int, float),
                  "antenna_height_m": (int, float), "isd_m": (int, float), "planned_rsrp_dbm": (int, float),
                  "has_5g": bool}
KPI_FIELDS = ["rrc_user", "prb_dl_util_pct", "dl_thr_user_mbps", "cqi_avg", "rsrp_avg_dbm", "bad_rsrp_pct",
              "sinr_avg_db", "poor_quality_pct", "ta_avg_m", "ta_p90_m", "cssr_pct", "drop_rate_pct",
              "availability_pct", "ul_interference_dbm", "daily_users", "payload_gb_day", "dou_gb_user"]
PEER_FIELDS = ["rrc_user", "prb_dl_util_pct", "dl_thr_user_mbps", "rsrp_avg_dbm", "payload_gb_day"]
NR_FIELDS = ["band", "ue_5g_capable_on_4g", "rrc_user", "prb_dl_util_pct", "bad_cov_share", "dl_thr_user_mbps"]


def _num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def structural_errors(s):
    """Missing or mistyped fields. A snapshot with errors here cannot be diagnosed at all.

    Values that are present but implausible (sentinels, summed ratios...) are NOT errors: they are
    data-quality issues the model is trained to flag, see `rule_check`.
    """
    if not isinstance(s, dict):
        return ["snapshot must be a JSON object"]
    errs = []
    ctx = s.get("context")
    if not isinstance(ctx, dict):
        errs.append("context: missing object")
    else:
        for f, t in CONTEXT_FIELDS.items():
            if f not in ctx:
                errs.append(f"context.{f}: missing")
            elif not isinstance(ctx[f], t) or (t is not bool and isinstance(ctx[f], bool)):
                errs.append(f"context.{f}: wrong type {type(ctx[f]).__name__}")
    if not _num(s.get("hours_observed")):
        errs.append("hours_observed: missing or not a number")
    for block, fields in (("kpi", KPI_FIELDS), ("peer_median", PEER_FIELDS)):
        b = s.get(block)
        if not isinstance(b, dict):
            errs.append(f"{block}: missing object")
            continue
        errs += [f"{block}.{f}: missing or not a number" for f in fields if not _num(b.get(f))]
    nr = s.get("nr", "absent")
    if nr == "absent":
        errs.append("nr: missing (use null when the sector has no co-sited 5G)")
    elif nr is not None:
        if not isinstance(nr, dict):
            errs.append("nr: must be an object or null")
        else:
            errs += [f"nr.{f}: missing" for f in NR_FIELDS if f not in nr]
    return errs


def rule_check(s):
    """Deterministic reference diagnosis: the same rules that labeled the training data.

    Used as a guardrail next to the model, not as a replacement: on real OSS data the rules only
    cover the 12 textbook patterns, while the model also explains the evidence.
    """
    cleaned, flags = rules.detect_quality_issues(s)
    return {"root_cause": rules.label(cleaned), "data_quality_flags": sorted(flags),
            "conversion_k": rules.conversion_k(s), "reference_actions": rules.RECOMMENDATIONS[rules.label(cleaned)]}


def answer_flags(ans):
    return sorted(f"{i['type']}:{i['field']}" for i in ans.get("data_quality", {}).get("issues", []))


# ---------------------------------------------------------------- model client
class ModelError(RuntimeError):
    pass


class ModelClient:
    def __init__(self, base_url=None, model=None, api_key=None, timeout_s=None, transport=None):
        self.base_url = (base_url or os.environ.get("RF_DISTILL_BASE_URL", "http://127.0.0.1:8000/v1")).rstrip("/")
        self.model = model or os.environ.get("RF_DISTILL_MODEL", "rf-distill")
        key = api_key or os.environ.get("RF_DISTILL_API_KEY")
        headers = {"Authorization": f"Bearer {key}"} if key else {}
        self.http = httpx.AsyncClient(timeout=float(timeout_s or os.environ.get("RF_DISTILL_TIMEOUT_S", 120)),
                                      headers=headers, transport=transport)

    async def aclose(self):
        await self.http.aclose()

    def request_body(self, snapshot, temperature=0.0):
        return {
            "model": self.model,
            "messages": [{"role": "system", "content": STUDENT_SYSTEM},
                         {"role": "user", "content": prompt_student.user_message(snapshot)}],
            "temperature": temperature,
            "max_tokens": 2000,
            "response_format": {"type": "json_schema",
                                "json_schema": {"name": "diagnosis", "schema": SCHEMA, "strict": True}},
            "chat_template_kwargs": {"enable_thinking": False},
        }

    async def health(self):
        try:
            r = await self.http.get(f"{self.base_url}/models", timeout=5)
            r.raise_for_status()
            return {"ok": True, "base_url": self.base_url, "models": [m["id"] for m in r.json().get("data", [])]}
        except Exception as e:  # noqa: BLE001
            return {"ok": False, "base_url": self.base_url, "error": f"{type(e).__name__}: {e}"}

    async def diagnose(self, snapshot, retries=1):
        """Call the model; parse and schema-validate its JSON. Retries once on an invalid answer."""
        last = None
        for attempt in range(retries + 1):
            temperature = 0.0 if attempt == 0 else 0.7
            with telemetry.tracer().start_as_current_span(f"chat {self.model}") as span:
                span.set_attributes({"gen_ai.operation.name": "chat", "gen_ai.provider.name": "openai-compatible",
                                     "gen_ai.request.model": self.model, "gen_ai.request.temperature": temperature,
                                     "gen_ai.request.max_tokens": 2000, "server.address": self.base_url,
                                     "rf.attempt": attempt + 1})
                t0 = time.perf_counter()
                try:
                    r = await self.http.post(f"{self.base_url}/chat/completions",
                                             json=self.request_body(snapshot, temperature))
                except httpx.HTTPError as e:
                    span.set_status(Status(StatusCode.ERROR, "unreachable"))
                    raise ModelError(f"model endpoint {self.base_url} unreachable: {type(e).__name__}: {e}") from e
                if r.status_code != 200:
                    span.set_status(Status(StatusCode.ERROR, f"HTTP {r.status_code}"))
                    raise ModelError(f"model endpoint returned HTTP {r.status_code}: {r.text[:300]}")
                body = r.json()
                usage = body.get("usage") or {}
                span.set_attributes({"gen_ai.response.model": body.get("model", self.model),
                                     "gen_ai.usage.input_tokens": usage.get("prompt_tokens") or 0,
                                     "gen_ai.usage.output_tokens": usage.get("completion_tokens") or 0,
                                     "gen_ai.response.finish_reasons": [body["choices"][0].get("finish_reason") or ""]})
                text = body["choices"][0]["message"]["content"] or ""
                try:
                    ans = json.loads(text)
                    jsonschema.validate(ans, SCHEMA)
                except (json.JSONDecodeError, jsonschema.ValidationError) as e:
                    last = f"{type(e).__name__}: {str(e)[:200]}"
                    span.add_event("invalid_json", {"error": last})
                    span.set_status(Status(StatusCode.ERROR, "invalid_json"))
                    continue
                return ans, {"model": body.get("model", self.model),
                             "latency_s": round(time.perf_counter() - t0, 3),
                             "completion_tokens": usage.get("completion_tokens"), "attempts": attempt + 1}
        raise ModelError(f"model returned invalid JSON after {retries + 1} attempts ({last})")
