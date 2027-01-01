"""Send only aggregate results to a selected Yoomi agent with explicit approval."""

import argparse
import json
from pathlib import Path

from replay import summarize

from bluefold.flow_advisor import flow_agent_preview, review_flow

HERE = Path(__file__).resolve().parent


def review(record, agent, question, approved):
    summary = summarize(record)
    rows = []
    for arm, trace in zip(summary["arms"], record["profiles"], strict=True):
        rows.append(
            dict(
                label="vLLM offline AG News, one generated token, batch "
                + str(arm["batch"]),
                metrics=arm,
            )
        )
        for top in trace["top"][:2]:
            rows.append(
                dict(
                    label=top["kernel"][:108],
                    metrics=dict(
                        batch=trace["batch"],
                        articles=16,
                        totalLaunches=trace["launches"],
                        calls=top["calls"],
                        summedMicroseconds=top["us"],
                    ),
                )
            )
    if "changed" in summary:
        rows.append(
            dict(
                label="Paired test on 256 new articles",
                metrics={
                    k: summary[k] for k in ("changed", "fixed", "lost", "minSpeedup")
                },
            )
        )
        for i, (a, b, ratio) in enumerate(summary["pairedRates"], 1):
            rows.append(
                dict(
                    label=f"Same 256 articles, pair {i}",
                    metrics=dict(serialRate=a, batchedRate=b, speedup=ratio),
                )
            )
    request = dict(source="trace", question=question, rows=rows, checks=[])
    packet = flow_agent_preview(**request)
    if not approved:
        print(packet["message"])
        return
    response = review_flow(
        **request,
        agent=agent,
        stamp=packet["stamp"],
        preview=packet["message"],
        approved=True,
    )
    print(json.dumps(dict(agent=agent, request=request, reply=response), indent=2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("agent", choices=["codex", "claude"])
    cli.add_argument("--approve", action="store_true")
    args = cli.parse_args()
    if args.agent == "codex":
        name = "pilot"
        goal = (
            "Choose one offline submission batch size (4, 8 or 16) to improve articles/s on a Modal T4. "
            "Qwen2.5 3B FP16, vLLM eager, independent short news inputs ready upfront. "
            "First sentence of experiment must name your choice. Consider overhead vs GPU work. "
            "Require 1.5x speedup in all four pairs on 256 fresh items, batch p95 under 100 ms, "
            "no changed predictions. Profiling is separate. Keep fields under 400 characters."
        )
    else:
        name = "results"
        goal = (
            "Review this T4 offline batch change for Qwen2.5 3B FP16 with vLLM eager. "
            "All rates and batchP95Ms (pooled) are from those same four pairs. Require 1.5x in each, pooled and every round p95 under 100 ms, "
            "zero changed predictions. Which claims are justified and what should we avoid? "
            "Separate offline adoption from online serving. Keep fields under 400 characters."
        )
    review(
        json.loads((HERE / (name + ".json")).read_text()),
        args.agent,
        goal,
        args.approve,
    )
