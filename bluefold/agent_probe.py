"""One-shot, process-local instrumentation for an explicitly approved Python script.

Launched by absolute path with the project's interpreter. The only imports outside
the standard library are the selected adapter's dependencies. Do not import Loopomi
or send arbitrary provider attributes, exception strings or file names. Optional
local labels must match a unique function definition in the approved entry.
"""

import ast
import contextlib
import functools
import http.client
import json
import os
import queue
import runpy
import sys
import threading
import time
from pathlib import Path
from urllib.parse import urlsplit

_MAX_SPANS = 2000
_OPERATIONS = {
    "invoke_agent": "agent", "invoke_workflow": "agent", "execute_tool": "tool", "tool_call": "tool",
    "retrieval": "retrieval", "chat": "model", "generate_content": "model", "responses": "model",
    "text_completion": "model", "completion": "model", "generate_text": "model", "embeddings": "model",
}
_KINDS = {"AGENT": "agent", "TOOL": "tool", "LLM": "model", "EMBEDDING": "model", "RETRIEVER": "retrieval"}


def _arguments(raw):
    """Only complete, structured input can identify a repeat. Reject obvious masks."""
    if not isinstance(raw, str) or not 0 < len(raw) <= 16384:
        return None

    def unique(pairs):
        result = dict(pairs)
        if len(result) != len(pairs):
            raise ValueError
        return result

    try:
        value = json.loads(raw, object_pairs_hook=unique)
        if isinstance(value, (dict, list)):
            text = json.dumps(value, sort_keys=True, allow_nan=False)
            if not any(token in text.lower() for token in ("redacted", "masked", "truncated", "***", "...")):
                return text
    except (ValueError, RecursionError):
        pass
    return None


class Channel:
    """Private loopback destination with no redirects, proxy or blocking span callbacks."""

    def __init__(self):
        url = urlsplit(os.environ.pop("BLUEFOLD_CAPTURE_URL"))
        token = os.environ.pop("BLUEFOLD_CAPTURE_TOKEN")
        if url.scheme != "http" or url.hostname != "127.0.0.1" or not url.port or not token:
            raise ValueError
        self.port, self.path = url.port, url.path or "/"
        self.headers = {"Content-Type": "application/json", "Authorization": "Bearer " + token}
        self.pending = queue.Queue(2 * _MAX_SPANS + 4)
        self.failed = False
        self.suppress = contextlib.nullcontext
        self.thread = threading.Thread(target=self._drain, daemon=True)

    def post(self, event):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=2)
        try:
            conn.request("POST", self.path, json.dumps(event).encode(), self.headers)
            with conn.getresponse() as response:
                if response.status != 200:
                    raise OSError
                response.read(16)
        finally:
            conn.close()

    def _drain(self):
        try:
            # An application tracing its own HTTP client must not recursively
            # report the loopback delivery requests as steps of the agent.
            with self.suppress():
                while (event := self.pending.get()) is not None:
                    self.post(event)
        except (OSError, http.client.HTTPException):
            self.failed = True

    def emit(self, event):
        self.pending.put_nowait(event)

    def finish(self):
        self.emit(None)
        self.thread.join(timeout=5)
        return not self.thread.is_alive() and not self.failed


def definitions(entry):
    """Only names defined once in this script. Matches are hints, not stack frames."""
    found = {}
    try:
        with open(entry, "rb") as source:
            data = source.read(512 * 1024 + 1)
        if len(data) <= 512 * 1024:
            for node in ast.walk(ast.parse(data)):
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and len(node.name) <= 80:
                    found[node.name] = node.lineno if node.name not in found else None
    except (OSError, SyntaxError, ValueError, RecursionError):
        return {}
    return {key: line for key, line in found.items() if line}


class Capture:
    """Keep original identifiers and argument comparisons inside this invocation."""

    def __init__(self, emit, symbols=None):
        self.symbols = symbols or {}
        self.emit = emit
        self.lock = threading.RLock()
        self.ids, self.starts, self.aliases, self.matches = {}, {}, {}, {}
        self.nodes = {}
        self.graph_root = None
        self.overflow = False
        self.epoch = time.time_ns()

    def script(self, status=None):
        return dict(type="span", row=dict(id="1", parent=None, kind="agent", running=status is None,
                                         status=status or "unknown", startMs=0,
                                         durationMs=None if status is None else (time.time_ns() - self.epoch) / 1e6))

    def reference(self, name):
        if name in self.symbols:
            return {"definition": self.symbols[name]}
        return {}

    def graph(self, compiled):
        # Only the first outer graph is a reliable description of this run.
        with self.lock:
            if self.nodes:
                return
            graph = compiled.get_graph()
            if not graph.nodes or len(graph.nodes) > 100 or len(graph.edges) > 300:
                return
            nodes = {name: str(i) for i, name in enumerate(graph.nodes, 1)}
            edges = [{"from": nodes[e.source], "to": nodes[e.target]} for e in graph.edges]
            boundaries = {"__start__": "Start", "__end__": "End"}
            labels = [dict(id=key, label=boundaries.get(name, "Node " + key), **self.reference(name)) for name, key in nodes.items()]
            self.nodes = nodes
            self.emit(dict(type="graph", nodes=labels, edges=edges))

    def step(self, trace, ident, parent, kind, *, status=None, start=None, end=None, name=None,
             args=None, inputs=None, outputs=None, node=None):
        with self.lock:
            key = (trace, ident)
            if key not in self.starts:
                if len(self.starts) >= _MAX_SPANS - 1:
                    self.overflow = True
                    return
                self.starts[key] = start if start is not None else time.time_ns()
            local = self.ids.setdefault(key, str(len(self.ids) + 2))
            begin = self.starts[key]
            # Reserve a stable ID even for a parent which arrives late or was sampled out.
            owner = "1" if parent is None else self.ids.setdefault((trace, parent), str(len(self.ids) + 2))
            if self.nodes and self.graph_root is None and parent is None:
                self.graph_root = local
            row = dict(id=local, parent=owner, kind=kind, status=status or "unknown",
                       running=status is None, startMs=max(0, begin - self.epoch) / 1e6, durationMs=None)
            if status is not None:
                row["durationMs"] = max(0, (end or time.time_ns()) - begin) / 1e6
            if kind == "model":
                for label, value in (("inputTokens", inputs), ("outputTokens", outputs)):
                    if type(value) is int and 0 <= value < 2**53:
                        row[label] = value
            if kind == "tool" and isinstance(name, str) and name.strip() and len(name) <= 256:
                row["alias"] = self.aliases.setdefault(name, f"Tool {len(self.aliases) + 1}")
                row.update(self.reference(name))
                if status and (structured := _arguments(args)):
                    match = (trace, owner, name, structured)
                    row["match"] = self.matches.setdefault(match, str(len(self.matches) + 1))
            if owner == self.graph_root and node in self.nodes:
                row["node"] = self.nodes[node]
                row["alias"] = "Node " + self.nodes[node]
            self.emit(dict(type="span", row=row))

    def otel(self, span, ended):
        ctx = span.get_span_context()
        attrs = span.attributes or {}
        oi = _KINDS.get(attrs.get("openinference.span.kind"))
        gen = _OPERATIONS.get(attrs.get("gen_ai.operation.name"))
        kind = "other" if oi and gen and oi != gen else oi or gen or "other"
        status = None
        if ended:
            status = {"ERROR": "error", "OK": "ok"}.get(span.status.status_code.name, "unknown")
        node = None
        if self.nodes and span.name in self.nodes:
            if not ended:
                node = span.name
            elif attrs.get("openinference.span.kind") == "CHAIN":
                metadata = attrs.get("metadata")
                if isinstance(metadata, str) and len(metadata) <= 16384:
                    try:
                        if json.loads(metadata).get("langgraph_node") == span.name:
                            node = span.name
                    except (AttributeError, ValueError, RecursionError):
                        pass
        self.step(ctx.trace_id, ctx.span_id, span.parent.span_id if span.parent else None,
                  kind, status=status, start=span.start_time, end=span.end_time if ended else None, node=node,
                  name=attrs.get("gen_ai.tool.name", attrs.get("tool.name")),
                  args=attrs.get("gen_ai.tool.call.arguments", attrs.get("input.value")),
                  inputs=attrs.get("gen_ai.usage.input_tokens", attrs.get("llm.token_count.prompt")),
                  outputs=attrs.get("gen_ai.usage.output_tokens", attrs.get("llm.token_count.completion")))


def _optional(callback, *args):
    """A missing attribute or unsupported graph must never interrupt the application."""
    try:
        callback(*args)
    except Exception:
        pass


def _graph_hooks(capture):
    try:
        from langgraph.graph.state import CompiledStateGraph
    except ImportError:
        return

    def observe(method):
        @functools.wraps(method)
        def wrapped(graph, *args, **kwargs):
            if not capture.nodes:
                _optional(capture.graph, graph)
            return method(graph, *args, **kwargs)

        return wrapped

    for name in ("stream", "astream"):
        setattr(CompiledStateGraph, name, observe(getattr(CompiledStateGraph, name)))


def _otel(capture, langchain):
    from opentelemetry import trace
    from opentelemetry.sdk.trace import SpanProcessor, TracerProvider

    class Observer(SpanProcessor):
        def on_start(self, span, parent_context=None):
            _optional(capture.otel, span, False)

        def on_end(self, span):
            _optional(capture.otel, span, True)

    if langchain:
        from openinference.instrumentation.langchain import LangChainInstrumentor

        provider = TracerProvider()
        provider.add_span_processor(Observer())
        LangChainInstrumentor().instrument(tracer_provider=provider)
    else:
        # Keep the application's provider, sampling policy and existing exporters.
        provider = trace.get_tracer_provider()
        if isinstance(provider, TracerProvider):
            provider.add_span_processor(Observer())
        init = TracerProvider.__init__

        @functools.wraps(init)
        def attach(self, *args, **kwargs):
            init(self, *args, **kwargs)
            self.add_span_processor(Observer())

        TracerProvider.__init__ = attach
    _optional(_graph_hooks, capture)


def _openai(capture):
    from agents.tracing import TracingProcessor, add_trace_processor

    def observe(span, ended):
        data = span.span_data
        kind = {"agent": "agent", "function": "tool", "generation": "model", "response": "model"}.get(data.type, "other")
        usage = getattr(data, "usage", None) or {}
        response_usage = getattr(getattr(data, "response", None), "usage", None)
        capture.step(span.trace_id, span.span_id, span.parent_id, kind,
                     status=("error" if span.error else "ok") if ended else None,
                     name=getattr(data, "name", None), args=getattr(data, "input", None),
                     inputs=usage.get("input_tokens", getattr(response_usage, "input_tokens", None)),
                     outputs=usage.get("output_tokens", getattr(response_usage, "output_tokens", None)))

    class Observer(TracingProcessor):
        def on_span_start(self, span):
            _optional(observe, span, False)

        def on_span_end(self, span):
            _optional(observe, span, True)

        def on_trace_start(self, trace):
            pass

        def on_trace_end(self, trace):
            pass

        def force_flush(self):
            pass

        def shutdown(self):
            pass

    add_trace_processor(Observer())


def main(adapter, entry):
    try:
        channel = Channel()
        dependencies = os.environ.pop("BLUEFOLD_INSTRUMENT_PATH", "")
        if dependencies:
            if not os.path.isabs(dependencies):
                return 78
            sys.path.append(dependencies)
        symbols = definitions(entry) if os.environ.pop("BLUEFOLD_SOURCE_LINES", "") == "1" else {}
        capture = Capture(channel.emit, symbols)
        if adapter in {"langchain", "otel"}:
            _otel(capture, adapter == "langchain")
            with contextlib.suppress(ImportError):
                from opentelemetry.instrumentation.utils import (
                    suppress_http_instrumentation,
                )
                channel.suppress = suppress_http_instrumentation
        elif adapter == "openai-agents":
            _openai(capture)
        elif adapter != "custom":
            return 78
    except Exception:
        return 78

    capture.epoch = time.time_ns()
    try:
        channel.post(capture.script())
    except (OSError, http.client.HTTPException):
        return 69
    channel.thread.start()
    sys.argv = [entry]
    sys.path.insert(0, str(Path(entry).parent))
    code = 0
    try:
        runpy.run_path(entry, run_name="__main__")
    except SystemExit as exc:
        code = exc.code if type(exc.code) is int else (0 if exc.code is None else 1)
    except BaseException:
        code = 1
    finally:
        channel.emit(capture.script("error" if code else "ok"))
        delivered = channel.finish()
    if capture.overflow:
        return 75
    # Do not confuse a user exit status with an internal capture failure.
    if code and (not 0 < code < 256 or code in (69, 75, 78)):
        code = 1
    return code if delivered else 69


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
