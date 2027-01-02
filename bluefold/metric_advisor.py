"""Ask a chosen agent to interpret a reviewed set of local metric relationships."""

import json
import math
from pathlib import Path

from . import diagnosis, metric_relations, traces
from .engine import Problem
from .engine.api import call
from .engine.files import digest, home

_GUIDE = """Write explanations in English. Preserve source text, identifiers and values.
Investigate the supplied metric findings using only these measurements.
Each row includes the aligned reading count, Pearson r when available and selected
samples in chronological order. Samples start with an ordinal shared across rows,
then metric values in the listed order. Focus is the flagged ordinal. Rows may
overlap. Shared trends, sparse data and confounders can produce misleading correlations.
Cite 1 to 3 distinct row numbers in evidence. Describe an observation using its values,
a tentative hypothesis and a competing alternative. Propose one experiment changing
one variable and keeping the workload fixed. Give measurable verification criteria
against the baseline, including a quality guardrail. If evidence is weak, explain what
to measure first. Do not tune on final test data or claim an action or verification
has occurred. Use plain text, up to 900 characters per field, without commands."""
_FIELDS = ("observation", "hypothesis", "alternative", "experiment", "verification")
_SCHEMA = diagnosis._object(**dict.fromkeys(_FIELDS, diagnosis.TEXT),
                            evidence=dict(type="array", items=dict(type="integer")))
_CHANGED = "The metric evidence changed. Review the latest findings before asking your agent."


def _finite(value):
    return type(value) in (float, int) and -math.inf < value < math.inf


def packet(domain, findings, *, hardware=None):
    """Build a compact preview. Bind every aligned point, including omitted ones, to the approval."""
    if domain not in ("inference", "training"):
        return None
    labels = metric_relations.INFERENCE if domain == "inference" else metric_relations._TRAINING
    rows, snapshots = [], []
    offset = 1 if hardware else 0
    for finding in findings[:6 - offset]:
        keys = [finding["primary"]]
        if finding.get("secondary") is not None:
            keys.append(finding["secondary"])
        # Only static labels and units can cross this boundary. Ignore free text from findings.
        if any(not isinstance(k, str) or k not in labels for k in keys):
            continue
        metrics = [dict(label=labels[k][0], unit=labels[k][1]) for k in keys]
        points = finding["points"]
        if not 1 <= len(points) <= 120:
            continue
        if any(len(p) != 3 or not all(_finite(v) for v in p[:len(keys) + 1]) for p in points):
            continue
        focus = next((i for i, p in enumerate(points) if p[0] == finding["at"]), None)
        if focus is None:
            continue
        indices = {0, max(0, focus - 1), focus, len(points) - 1}
        # Keep the lowest validation loss visible even if it occurred mid-run.
        if finding.get("code") == "validation_divergence":
            indices.add(min(range(len(points)), key=lambda i: points[i][1]))
        samples = [list(points[i][:len(keys) + 1]) for i in sorted(indices)]
        r = finding.get("correlation")
        correlation = round(r, 4) if len(keys) == 2 and _finite(r) and -1 <= r <= 1 else None
        rows.append(dict(row=len(rows) + 1 + offset, metrics=metrics, count=len(points), r=correlation,
                         focus=points[focus][0], samples=samples))
        snapshots.append([keys, points])
    if not rows and not hardware:
        return None
    # Replace times and steps with shared positions. A missing sample stays missing.
    timeline = sorted({p[0] for _, points in snapshots for p in points})
    ordinals = {x: i for i, x in enumerate(timeline, 1)}
    for row in rows:
        row["focus"] = ordinals[row["focus"]]
        for sample in row["samples"]:
            sample[0] = ordinals[sample[0]]
    guide = _GUIDE
    if hardware:
        rows.insert(0, dict(row=1, gpuScreen=hardware))
        guide += """
Explain why generation may be slow on this GPU and which specific setting to test first.
Row 1 compares earlier and recent medians of two equal halves of n consecutive polls.
The code is a local hypothesis. Published limits are full-board references, not actual
throughput. Device-wide activity does not establish worker placement, memory bandwidth
or causality. Treat a missing counter as unknown. Address a competing explanation and
specify how to verify the service outcome and the hardware explanation independently."""
    message = guide + "\n\n" + json.dumps(dict(domain=domain, findings=rows), allow_nan=False)
    return dict(message=message, stamp=digest([message, snapshots]))


def _folder(source):
    if source.get("project"):
        return Path(source["project"]).expanduser().resolve()
    if source.get("path"):
        path = Path(source["path"]).expanduser().resolve()
        return path if path.is_dir() else path.parent
    return home()


@call
def review_metric_diagnosis(source, stamp, preview, agent, model=None, effort=None, approved=False):
    """Send exactly the reviewed summary. Return advice only, with validated evidence references."""
    from . import metric_loop

    if approved is not True or not isinstance(source, dict):
        raise Problem("Review and approve the metric summary before sending it.")
    request = metric_loop.current_packet(source)
    if not request:
        raise Problem(_CHANGED, "not_ready")
    # A live log can advance or a packet can expire while the agent works.
    # Check consent before sending and validate citations against that frozen window.
    count = len(json.loads(request["message"].split("\n\n")[-1])["findings"])
    reply = diagnosis._request(_folder(source), request, stamp, preview, agent, model, effort, _SCHEMA, "analysis")
    refs = reply["evidence"]
    if (not isinstance(refs, list) or not 1 <= len(refs) <= 3
            or any(type(n) is not int or not 1 <= n <= count for n in refs) or len(set(refs)) != len(refs)):
        raise Problem("The agent must cite one to three different findings from this summary.", "agent_reply")
    try:
        advice = {key: traces.field(reply[key], 900, "a short explanation", multiline=True) for key in _FIELDS}
    except Problem as error:
        raise Problem(f"The agent returned an invalid explanation. {error}", "agent_reply") from None
    return dict(**advice, evidence=refs)
