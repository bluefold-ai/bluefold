"""The two CLI files came from Codex 0.180.0 and Claude Code 2.1.353, each
pointed at a local stand-in (IDs and setup details removed). The OTLP file
uses opentelemetry-proto 1.46.2 with the OTLP hex encoding of span IDs.
"""

import json
from pathlib import Path

import pytest

from bluefold.engine import Problem
from bluefold.trace_readers import INCOMPLETE, parse_trace

FILES = Path(__file__).parent / "files"
SECRET = "PRIVATE_RAW_DATA"
EPOCH = 1_784_000_000_000_000_001
TRACE_ID = "bf" * 16
TURN = {"type": "turn.started"}
END = {"type": "turn.completed", "usage": {"input_tokens": 10, "output_tokens": 8, "reasoning_output_tokens": 2, "cached_input_tokens": 6}}


def stream(*rows):
    return "\ufeff" + "\r\n".join(json.dumps(row) for row in rows) + "\n"


def item(tag, key, kind, **more):
    return dict(type=f"item.{tag}", item=dict(id=key, type=kind, command=SECRET, text=SECRET, **more))


def span(i, operation="execute_tool", status=1, start=0, end=1, **fields):
    return dict(traceId=TRACE_ID, spanId=f"{i:016x}", name=SECRET, startTimeUnixNano=str(EPOCH + start), endTimeUnixNano=str(EPOCH + end),
                status={"code": status, "message": SECRET}, attributes=[dict(key="gen_ai.operation.name", value=dict(stringValue=operation))], **fields)


def otlp(*groups):
    return json.dumps(dict(resourceSpans=[dict(scopeSpans=[dict(spans=group)]) for group in groups]))


@pytest.mark.parametrize("source,usage", [("codex", (8, 1)), ("claude", (10, 1)), ("otlp", (None, None))])
def test_exports(source, usage):
    file = next(FILES.glob(f"trace-{source}.*"))
    result = parse_trace(file.read_text())
    assert result["source"] == source and result["status"] == "ok"
    assert (result["inputTokens"], result["outputTokens"]) == usage
    assert all(set(e) == {"kind", "label", "status", "parent", "startMs", "durationMs"} for e in result["events"])
    if source == "codex":
        assert result["events"][1]["label"] == "Warning" and result["events"][1]["status"] != "error"
    elif source == "otlp":
        assert [e["status"] for e in result["events"]] == ["ok", "unknown", "error"]
        assert result["durationMs"] == 4


def test_codex_parallel_items_and_redaction():
    result = parse_trace(stream(
        dict(type="thread.started", thread_id=SECRET), TURN,
        item("started", "a", "command_execution"), item("updated", "a", "command_execution"), item("started", "b", "mcp_tool_call"),
        item("completed", "b", "mcp_tool_call", error=dict(message=SECRET)), item("completed", "a", "command_execution", exit_code=0),
        item("completed", "c", "agent_message"), END, TURN, item("completed", "d", SECRET), END,
    ))
    assert SECRET not in json.dumps(result)
    assert result["status"] == "ok"
    assert (result["inputTokens"], result["outputTokens"]) == (20, 16)
    events = result["events"]
    assert [(e["kind"], e["status"], e["parent"]) for e in events[2:5]] == [
        ("tool", "ok", 1), ("tool", "error", 1), ("message", "ok", 1)]
    assert events[-2]["status"] == "unknown"
    assert all(e["startMs"] is None and e["durationMs"] is None for e in events)


def test_codex_no_merging_across_turns_and_missing_usage():
    result = parse_trace(stream(
        TURN, item("started", "id", "command_execution"), dict(type="turn.failed", error=SECRET),
        TURN, item("completed", "id", "command_execution", exit_code=5),
        item("completed", "other", "command_execution", exit_code=False), END,
    ))
    assert result["inputTokens"] is result["outputTokens"] is None
    assert [e["status"] for e in result["events"]] == ["error", "unknown", "error", "ok", "error", "unknown", "ok"]
    assert result["notes"] and SECRET not in json.dumps(result)


def test_claude_nested_calls_partial_messages_and_error_result():
    def message(role, block, parent=None):
        return dict(type=role, message=dict(content=[block]), parent_tool_use_id=parent, session_id=SECRET)

    result = parse_trace(stream(
        dict(type="system", subtype="init", cwd=SECRET),
        dict(type="stream_event", event=dict(delta=SECRET)),
        message("assistant", dict(type="tool_use", name=SECRET, id="outer", input=SECRET)),
        message("assistant", dict(type="tool_use", name=SECRET, id="inner", input=SECRET), "outer"),
        message("user", dict(type="tool_result", content=SECRET, tool_use_id="inner", is_error=True), "outer"),
        message("user", dict(type="tool_result", content=SECRET, tool_use_id="outer")),
        message("assistant", dict(type="text", text=SECRET)),
        dict(type="result", subtype="success", result=SECRET, is_error=True, duration_ms=83,
             usage=dict(input_tokens=8, output_tokens=2, cache_creation_input_tokens=3, cache_read_input_tokens=5)),
    ))
    assert result["status"] == "error" and SECRET not in json.dumps(result)
    assert (result["durationMs"], result["inputTokens"], result["outputTokens"]) == (83, 16, 2)
    assert [(e["kind"], e["status"], e["parent"]) for e in result["events"][1:]] == [
        ("tool", "ok", None), ("tool", "error", 1), ("message", "ok", None), ("agent", "error", None)]


def test_partial_stream_never_implies_success():
    for text in (stream(TURN), stream(TURN, END) + '{"text":"' + SECRET, stream(dict(type="system", subtype="init"))):
        result = parse_trace(text)
        assert result["status"] == "unknown" and INCOMPLETE in result["notes"]
        assert SECRET not in json.dumps(result)


def test_otlp_nested_order_overlap_token_counts_and_privacy():
    parent = span(1, "invoke_agent", end=3_000_000)
    model = span(2, "chat", 0, 1, 2_000_030, parentSpanId=parent["spanId"])
    model["attributes"].extend([dict(key="gen_ai.usage.input_tokens", value=dict(intValue="10")), dict(key="gen_ai.usage.output_tokens", value=dict(intValue=4))])
    failed = span(3, "execute_tool", "STATUS_CODE_ERROR", 1_500_000, 2_200_000, parentSpanId=parent["spanId"])
    unknown = span(4, SECRET, True, 1_500_000, 1_500_000, parentSpanId="f" * 16)
    result = parse_trace("\ufeff" + otlp([failed, unknown], [model, parent]))
    assert result["status"] == "ok"
    assert (result["inputTokens"], result["outputTokens"], result["durationMs"]) == (10, 4, 3)
    events = result["events"]
    assert [(e["kind"], e["status"], e["parent"]) for e in events] == [
        ("agent", "ok", None), ("model", "unknown", 0), ("tool", "error", 0), ("other", "unknown", None)]
    assert [e["startMs"] for e in events] == [0, 0.000001, 1.5, 1.5]
    assert [e["durationMs"] for e in events] == [3, 2.000029, 0.7, 0]
    assert result["notes"]
    for redacted in (SECRET, TRACE_ID, parent["spanId"], str(EPOCH)):
        assert redacted not in json.dumps(result)


@pytest.mark.parametrize("when", [None, 0, False, -1, 1e18, str(1 << 64), str(EPOCH + 2), {}, SECRET])
def test_otlp_invalid_or_reversed_timing(when):
    result = parse_trace(otlp([span(1, status="UNSET"), {**span(2, parentSpanId="0" * 15 + "1"), "startTimeUnixNano": when}]))
    assert result["durationMs"] is None and result["status"] == "unknown" and result["notes"]
    assert all(e["startMs"] is None and e["durationMs"] is None for e in result["events"])


@pytest.mark.parametrize("text", [
    None, "", " \n", "{}", SECRET, stream(dict(type=SECRET)), stream(TURN) + SECRET + "\n" + json.dumps(END),
    stream(TURN, dict(type="system", subtype="init")), stream(dict(type="thread.started", thread_id="a"), dict(type="thread.started", thread_id=SECRET)),
    otlp([]), otlp([None]), otlp([span(1), span(1)]), otlp([span(1), {**span(2), "traceId": "ab" * 16}]),
    otlp([span(1, parentSpanId="0" * 15 + "2"), span(2, parentSpanId="0" * 15 + "1")]), "[" * 2000 + SECRET,
])
def test_bad_input_never_echoes_text(text):
    with pytest.raises(Problem) as error:
        parse_trace(text)
    assert SECRET not in json.dumps(error.value.as_dict())


def test_size_and_event_limits_are_inclusive():
    line = json.dumps(END) + "\n"
    padded = line.rstrip().ljust(2 * 1024 * 1024)
    assert len(parse_trace(padded)["events"]) == 1
    with pytest.raises(Problem, match="2 MiB"):
        parse_trace(padded[:-1] + "✓")
    assert len(parse_trace(line * 5000)["events"]) == 5000
    with pytest.raises(Problem, match="5000"):
        parse_trace(line * 5001)
    spans = [dict(traceId=TRACE_ID, spanId=f"{i + 1:016x}") for i in range(5001)]
    assert len(parse_trace(otlp(spans[:-1]))["events"]) == 5000
    with pytest.raises(Problem, match="5000"):
        parse_trace(otlp(spans))
    with pytest.raises(Problem, match="5000"):
        parse_trace(stream(dict(type="assistant", parent_tool_use_id=None, message=dict(content=[dict(type="text")] * 5001))))

def test_claude_retry_preserves_failed_tool_attempt():
    result = parse_trace(stream(
        dict(type="system", subtype="init"),

        dict(
            type="assistant",
            message=dict(content=[
                dict(
                    type="tool_use",
                    name="search",
                    id="first_attempt",
                    input=SECRET,
                )
            ]),
        ),

        dict(
            type="user",
            message=dict(content=[
                dict(
                    type="tool_result",
                    tool_use_id="first_attempt",
                    content=SECRET,
                    is_error=True,
                )
            ]),
        ),

        dict(
            type="assistant",
            message=dict(content=[
                dict(
                    type="tool_use",
                    name="search",
                    id="retry_attempt",
                    input=SECRET,
                )
            ]),
        ),

        dict(
            type="user",
            message=dict(content=[
                dict(
                    type="tool_result",
                    tool_use_id="retry_attempt",
                    content=SECRET,
                    is_error=False,
                )
            ]),
        ),

        dict(
            type="result",
            subtype="success",
            is_error=False,
            duration_ms=100,
            usage=dict(input_tokens=10, output_tokens=5),
            result=SECRET,
        ),
    ))

    tool_statuses = [
        event["status"]
        for event in result["events"]
        if event["kind"] == "tool"
    ]

    assert tool_statuses == ["error", "ok"]
    assert result["status"] == "ok"
    assert SECRET not in json.dumps(result)
