"""Convert a torch.profiler Chrome trace with flow.token.N and flow.layer.L.module CPU ranges."""

import argparse
import gzip
import json
import re
from collections import defaultdict
from pathlib import Path

_TOKEN = re.compile(r"flow\.token\.([1-9][0-9]{0,7})")
_MODULE = re.compile(r"flow\.layer\.([0-9]{1,8})\.([a-zA-Z0-9_.]{1,128})")
_OP = re.compile(r"[a-zA-Z0-9_]+::[a-zA-Z0-9_.]+")
_RUNTIME = ("cuda_runtime", "cuda_driver")


def first_token_us(events: list[dict]) -> float:
    """Use an annotated CPU timestamp as a common reference across profiler windows."""
    starts = (
        e["ts"]
        for e in events
        if e.get("cat") == "user_annotation"
        and e.get("ph") == "X"
        and _TOKEN.fullmatch(e["name"])
    )
    try:
        return min(starts)
    except ValueError:
        raise ValueError(
            "Capture a flow.token.N CPU range before extracting kernels."
        ) from None


def _count(value):
    return value if type(value) is int and value >= 0 else None


def _operator(event):
    name = event["name"]
    if not _OP.fullmatch(name):
        return "other", ()
    # Omit scalars, IDs, tensor values and all other free-form profiler arguments.
    dims = event.get("args", {}).get("Input Dims", [])
    shapes = []
    for arg in dims:
        if not isinstance(arg, list) or not arg:
            continue
        # aten::cat records a list of tensors as one argument. Keep their
        # individual dimensions in order, including the old and new KV lengths.
        for shape in arg if isinstance(arg[0], list) else [arg]:
            if (
                isinstance(shape, list)
                and shape
                and all(_count(x) is not None for x in shape)
            ):
                shapes.append(tuple(shape))
    return name, tuple(shapes)


def _dispatches(events, correlations):
    threads = defaultdict(list)
    for event in events:
        if event.get("ph") != "X":
            continue
        cat = event.get("cat")
        if cat in _RUNTIME:
            if event.get("args", {}).get("correlation") not in correlations:
                continue
        elif cat not in ("user_annotation", "cpu_op"):
            continue
        threads[event["pid"], event["tid"]].append(event)

    # Kineto writes many events in completion order. Sweep each CPU thread in
    # start order with parents first. GPU execution may begin much later.
    result = {}
    for thread in threads.values():
        thread.sort(key=lambda e: (e["ts"], -e["dur"], e["cat"] in _RUNTIME))
        active = []
        for event in thread:
            start = event["ts"]
            end = start + event["dur"]
            while active and active[-1][0] <= start:
                active.pop()
            if event["cat"] not in _RUNTIME:
                active.append((end, event))
                continue
            correlation = event["args"]["correlation"]
            if correlation in result:
                # A reused ID cannot reliably identify which call submitted the work.
                result[correlation] = None
                continue
            token = module = op = None
            for stop, parent in reversed(active):
                if stop < end:
                    continue
                if parent["cat"] == "cpu_op":
                    if op is None:
                        op = _operator(parent)
                    continue
                token = _TOKEN.fullmatch(parent["name"])
                if token:
                    break
                if module is None:
                    module = _MODULE.fullmatch(parent["name"])
            result[correlation] = None
            if token:
                layer, label = (int(module[1]), module[2]) if module else (0, "other")
                api = event.get("name", "")
                result[correlation] = (
                    int(token[1]),
                    layer,
                    label,
                    op or ("other", ()),
                    start,
                    event["dur"],
                    api if re.fullmatch(r"cu[A-Za-z0-9_]{1,95}", api) else "other",
                )
    return result


def _xyz(dims):
    return isinstance(dims, list) and len(dims) == 3 and all(_count(d) for d in dims)


def extract(events: list[dict], origin_us=None) -> dict:
    """Extract one profiler window. Correlation IDs may repeat in later windows."""
    if origin_us is None:
        origin_us = first_token_us(events)
    kernels = [e for e in events if e.get("cat") == "kernel" and e.get("ph") == "X"]
    calls = _dispatches(
        events, {e.get("args", {}).get("correlation") for e in kernels} - {None}
    )
    specs, launches, indices = [], [], {}

    def ns(ts):
        return round((ts - origin_us) * 1000)

    for kernel in sorted(kernels, key=lambda e: e["ts"]):
        args = kernel.get("args", {})
        correlation = _count(args.get("correlation"))
        call = calls.get(correlation)
        stream, device = _count(args.get("stream")), _count(args.get("device"))
        grid, block = args.get("grid"), args.get("block")
        if (
            not call
            or stream is None
            or device is None
            or not _xyz(grid)
            or not _xyz(block)
        ):
            continue
        step, layer, module, (op, shapes), start, duration, api = call
        registers = _count(args.get("registers per thread"))
        shared = _count(args.get("shared memory"))
        occupancy = args.get("est. achieved occupancy %")
        if type(occupancy) not in (int, float) or not 0 <= occupancy <= 100:
            occupancy = None
        key = (
            kernel["name"],
            api,
            op,
            shapes,
            tuple(grid),
            tuple(block),
            registers,
            shared,
            occupancy,
            device,
        )
        if key not in indices:
            indices[key] = len(specs)
            specs.append(
                dict(
                    name=kernel["name"],
                    api=api,
                    op=op,
                    shapes=list(map(list, shapes)),
                    grid=grid,
                    block=block,
                    registers=registers,
                    sharedBytes=shared,
                    occupancy=occupancy,
                    device=device,
                )
            )
        launches.append(
            [
                step,
                layer,
                module,
                indices[key],
                stream,
                correlation,
                ns(kernel["ts"]),
                round(kernel["dur"] * 1000),
                ns(start),
                round(duration * 1000),
            ]
        )
    return dict(specs=specs, launches=launches, unmapped=len(kernels) - len(launches))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "trace", type=Path, help="One annotated Chrome JSON or JSON.gz file"
    )
    parser.add_argument("output", type=Path, help="New compact kernel JSON file")
    parser.add_argument(
        "--metadata",
        required=True,
        type=Path,
        help="Run metadata in yoomi.kineto.v1 format",
    )
    args = parser.parse_args(argv)
    fields = "format project model revision torch cuda gpu framework attention layers inputTokens outputTokens cache sameTokens"
    try:
        metadata = json.loads(args.metadata.read_text(encoding="utf-8"))
        if (
            not isinstance(metadata, dict)
            or set(metadata) != set(fields.split())
            or metadata["format"] != "yoomi.kineto.v1"
            or not all(type(v) in (str, int, bool) for v in metadata.values())
        ):
            parser.error(
                "Provide yoomi.kineto.v1 metadata with exactly these fields: " + fields
            )
        reader = gzip.open if args.trace.suffix == ".gz" else open
        with reader(args.trace, "rt", encoding="utf-8") as source:
            trace = json.load(source)
        events = trace.get("traceEvents") if isinstance(trace, dict) else trace
        if not isinstance(events, list) or not all(isinstance(e, dict) for e in events):
            parser.error("Expected a Chrome traceEvents array.")
        data = extract(events)
        if not data["launches"]:
            parser.error(
                "No kernel launches linked to flow.token.N CPU ranges. Check CUDA profiling."
            )
        if any(
            row[0] > metadata["outputTokens"] or row[1] > metadata["layers"]
            for row in data["launches"]
        ):
            parser.error(
                "The recorded token or layer numbers exceed the supplied metadata."
            )
        encoded = json.dumps(metadata | data, separators=(",", ":"), allow_nan=False)
        with args.output.open("x", encoding="utf-8") as target:
            target.write(encoded)
    except FileExistsError:
        parser.error("Choose a new output file.")
    except (
        OSError,
        ValueError,
        KeyError,
        IndexError,
        AttributeError,
        TypeError,
        OverflowError,
    ):
        parser.error("Check the trace, CPU annotations, metadata and output location.")


if __name__ == "__main__":
    main()
