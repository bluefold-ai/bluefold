import pytest

from examples.improvement.cli_cues44 import cues


@pytest.mark.parametrize(
    ("text", "present", "absent"),
    [
        (
            "Read the existing TensorBoard events without exporting any files.",
            {"existing+telemetry", "read+telemetry"},
            {"write", "write+telemetry"},
        ),
        (
            "Write the metrics to TensorBoard instead of reading the old trace.",
            {"outgoing", "metrics", "write+telemetry"},
            {"read"},
        ),
        (
            "Keep the MLflow record in this workspace.",
            {"bring_in", "tracking", "local"},
            {"launch", "write"},
        ),
        (
            "Show my history of comparisons. Don't calculate the change again.",
            {"display", "historical+comparison"},
            {"difference", "measure"},
        ),
        (
            "Compare two scored benchmark reports and measure the difference.",
            {"pair", "multiple+evaluation", "difference", "measure"},
            {"single", "historical"},
        ),
        (
            "Summarize the single evaluation file in this export.",
            {"single", "read", "evaluation"},
            {"pair", "write", "multiple"},
        ),
        (
            "Instead of starting another job, monitor the one already running.",
            {"ongoing", "observe", "job"},
            {"launch"},
        ),
        (
            "Start a job now. I’ll export the metrics later.",
            {"launch", "future", "job"},
            {"write"},
        ),
        (
            "I just generated the predictions. Now verify the files.",
            {"validate", "predictions", "existing"},
            {"create"},
        ),
    ],
)
def test_cues(text, present, absent):
    found = set(cues(text))
    assert present <= found
    assert not found.intersection(absent)


def test_stable_binary_cues():
    result = cues("Read the trace. Read the trace.")
    assert result == tuple(sorted(set(result)))
    assert result == cues("   READ   THE   TRACE")
    assert cues("Don’t start it") == cues("Don't start it")
    assert cues("Job 134") == cues("Job 98")
    assert not cues("   ")
