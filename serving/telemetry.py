"""OpenTelemetry tracing for the MCP server.

Exporters, chosen by environment:
  OTEL_EXPORTER_OTLP_ENDPOINT  send spans over OTLP/HTTP (Langfuse, Phoenix, Jaeger, Grafana Tempo...);
                               needs `pip install opentelemetry-exporter-otlp-proto-http`
  RF_DISTILL_TRACE_FILE        append one JSON line per finished span (read by ops/trace_report.py)
Neither set: spans are created but not exported (no overhead beyond the API calls).

Span layout per diagnosis:
  rf.diagnose                  rf.* attributes: root cause, cross-check, guard status, input errors
    chat <model>               gen_ai.* attributes (OpenTelemetry GenAI semantic conventions): model,
                               token usage, temperature, attempt; event `invalid_json` on a retry
"""
import json
import os
import threading

from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor, SimpleSpanProcessor, SpanExporter, SpanExportResult

_lock = threading.Lock()
_configured = False


class JsonlSpanExporter(SpanExporter):
    def __init__(self, path):
        self.path = path
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)

    def export(self, spans):
        with _lock, open(self.path, "a", encoding="utf-8") as f:
            for s in spans:
                f.write(json.dumps({
                    "name": s.name,
                    "trace_id": format(s.context.trace_id, "032x"),
                    "span_id": format(s.context.span_id, "016x"),
                    "parent_id": format(s.parent.span_id, "016x") if s.parent else None,
                    "start_unix_ns": s.start_time,
                    "duration_ms": round((s.end_time - s.start_time) / 1e6, 2),
                    "status": s.status.status_code.name,
                    "attributes": dict(s.attributes or {}),
                    "events": [{"name": e.name, "attributes": dict(e.attributes or {})} for e in s.events],
                }, ensure_ascii=False, default=str) + "\n")
        return SpanExportResult.SUCCESS

    def shutdown(self):
        pass


def setup(provider=None):
    """Configure the global tracer provider once. Tests may pass their own provider."""
    global _configured
    if _configured:
        return
    _configured = True
    if provider is None:
        provider = TracerProvider(resource=Resource.create({"service.name": "rf-distill-mcp",
                                                             "service.version": "0.1.0"}))
        path = os.environ.get("RF_DISTILL_TRACE_FILE")
        if path:
            provider.add_span_processor(SimpleSpanProcessor(JsonlSpanExporter(path)))
        if os.environ.get("OTEL_EXPORTER_OTLP_ENDPOINT"):
            try:
                from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
                provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter()))
            except ImportError:
                import sys
                print("OTEL_EXPORTER_OTLP_ENDPOINT set but opentelemetry-exporter-otlp-proto-http is not installed",
                      file=sys.stderr)
    trace.set_tracer_provider(provider)


def tracer():
    return trace.get_tracer("rf-distill")
