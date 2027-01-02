"""Recompute the T4 Kineto trace and paired grouped-decode comparisons from local recordings."""

import argparse
import gzip
import json
import math
from collections import Counter, defaultdict
from itertools import pairwise
from pathlib import Path
from random import Random
from statistics import median

TRACE = Path(__file__).resolve().parents[3] / "site/assets/runs/t4-long.json"
INPUT, OUTPUT, LAYERS = 4096, 24, 28
STACK = dict(model="Qwen/Qwen2.5-1.5B-Instruct", revision="989aa7980e4cf806f80c7fef2b1adb7bc71aa306",
             gpu="Tesla T4", torch="2.7.1+cu126", framework="4.53.3", cuda="12.6", outputTokens=OUTPUT)


def _decode(row):
    return row["arrivalsMs"][-1] - row["arrivalsMs"][0]


def _profile(capture):
    # Launch fields 6 and 7 are GPU start and duration, in nanoseconds.
    counts, ns, launches = Counter(), Counter(), Counter()
    coverage = defaultdict(Counter)
    specs = capture["specs"]
    for token, layer, module, index, _, _, _, duration, *_ in capture["launches"]:
        if not (1 <= token <= OUTPUT and 0 <= layer <= LAYERS and 0 <= index < len(specs)
                and type(duration) is int and duration > 0):
            raise ValueError("Invalid kernel launch")
        launches[token] += 1
        if token == 1:
            continue  # Prefill produces the first output.
        counts["decode"] += 1
        ns["decode"] += duration
        if module != "self_attn":
            continue
        op, shapes = specs[index]["op"], specs[index]["shapes"]
        length = INPUT + token - 1
        if op == "aten::copy_":
            if shapes != [[4, 2, 6, length, 128]] * 2:
                raise ValueError("Unexpected attention copy shapes")
            group = "copy"
        elif op == "aten::cat":
            if shapes == [[4, 2, length - 1, 128], [4, 2, 1, 128]]:
                counts["append"] += 1
                ns["append"] += duration
                coverage[token, layer]["append"] += 1
            elif shapes not in ([[4, 12, 1, 64]] * 2, [[4, 2, 1, 64]] * 2):
                raise ValueError("Unexpected attention concatenation shapes")
            group = "cat"
        elif op == "aten::_efficient_attention_forward":
            if shapes != [[4, 1, 12, 128], [4, length, 12, 128], [4, length, 12, 128]]:
                raise ValueError("Unexpected attention input shapes")
            group = "attention"
        else:
            continue
        counts[group] += 1
        ns[group] += duration
        coverage[token, layer][group] += 1

    # These counts describe this pinned capture, not a requirement on other implementations.
    expected = dict(copy=2, cat=4, append=2, attention=1)
    if (launches[1] != 1169 or any(launches[t] != 1197 for t in range(2, OUTPUT + 1))
            or any(coverage[t, layer] != expected for t in range(2, OUTPUT + 1) for layer in range(1, LAYERS + 1))):
        raise ValueError("Incomplete token or layer coverage")
    for values in (counts, ns):
        values["movement"] = values["copy"] + values["cat"]
    return {key: dict(count=counts[key], ms=total / 1e6, pct=100 * total / ns["decode"])
            for key, total in ns.items()}


def summarize(capture):
    """Compute the per-operator GPU time sums for one cached four-prompt batch."""
    if (any(capture.get(key) != value for key, value in STACK.items())
            or capture["format"] != "yoomi.kineto.v1" or capture["attention"] != "sdpa"
            or (capture["inputTokens"], capture["layers"]) != (INPUT, LAYERS)
            or capture["cache"] is not True or capture["sameTokens"] is not True or capture["unmapped"]):
        raise ValueError("Unexpected configuration or incomplete cached trace")
    return dict(inputTokens=INPUT, outputTokens=OUTPUT, batch=4, decodeSteps=OUTPUT - 1, layers=LAYERS,
                **_profile(capture))


def load():
    return summarize(json.loads(TRACE.read_text(encoding="utf-8")))


SWEEP = Path(__file__).with_name("sweep.json.gz")
LENGTHS = (128, 1024, 4096)
TASKS = ("routing", "retries", "latency", "deploy")
ARMS = ("stock", "grouped")
STEPS = (2, 12, 24)


def _schedule(seed):
    """Recover the exact four shuffled rounds from the recorder's seed."""
    rng = Random(seed)
    orders = {}
    for length in LENGTHS:
        for case in (*TASKS, "batch"):
            order = [ARMS, ARMS, ARMS[::-1], ARMS[::-1]]
            rng.shuffle(order)
            orders[length, case] = order
    for i in range(4):
        cases = list(orders)
        rng.shuffle(cases)
        for length, case in cases:
            for arm in orders[length, case][i]:
                yield i + 1, length, case, arm


def _validate_tokens(row):
    batch = len(TASKS) if row["case"] == "batch" else 1
    if (row["batch"] != batch or len(row["tokens"]) != OUTPUT
            or any(len(step) != batch or any(type(t) is not int or t < 0 for t in step) for step in row["tokens"])):
        raise ValueError("Expected 24 token IDs per sequence")


def _measure(row):
    _validate_tokens(row)
    times = row["arrivalsMs"]
    if (len(times) != OUTPUT or any(not math.isfinite(t) or t <= 0 for t in times)
            or any(a >= b for a, b in pairwise(times)) or "samples" in row
            or type(row["peakBytes"]) is not int or row["peakBytes"] <= 0):
        raise ValueError("Invalid timed sweep trial")
    # Inputs were already tokenized. The last host arrival ends this timer.
    return dict(firstTokenMs=times[0], elapsedMs=times[-1], decodeMs=_decode(row),
                interTokenMs=_decode(row) / (OUTPUT - 1), peakBytes=row["peakBytes"],
                outputTokensPerSecond=OUTPUT * row["batch"] * 1000 / times[-1])


def _sample(row, sample):
    """Summarize the recorded copy and attention launches at one sampled step."""
    grouped = row["arm"] == "grouped"
    batch, context = row["batch"], row["inputTokens"] + sample["token"] - 1
    queries, heads = (6, 2) if grouped else (1, 12)
    query = [batch, queries, heads, 128]
    kv = [batch, context, heads, 128]
    big, small = [batch, 2, 6, context, 128], [batch, 2, 6, 128]
    ns = dict(copy5d=[], copy4d=[], attention=[])
    for op, shapes, kernel, duration in sample["kernels"]:
        if type(duration) is not int or duration <= 0:
            raise ValueError("Invalid sampled kernel time")
        if op == "aten::_efficient_attention_forward" and shapes == [query, kv, kv]:
            ns["attention"].append(duration)
        elif op == "aten::copy_" and "direct_copy_kernel_cuda" in kernel and shapes[:2] == [big, big]:
            ns["copy5d"].append(duration)
        elif op == "aten::copy_" and "direct_copy_kernel_cuda" in kernel and shapes[:2] == [small, small]:
            ns["copy4d"].append(duration)
        else:
            raise ValueError("Unexpected sampled operation or shape")
    # Coverage for this pinned backend and workload. A missing sample is not proof of zero copies.
    copies = (0, LAYERS) if grouped else (2 * LAYERS, 0)
    if (len(ns["attention"]) != LAYERS or (len(ns["copy5d"]), len(ns["copy4d"])) != copies):
        raise ValueError("Incomplete or unexpected sampled launch counts")
    result = {}
    for name, shape in (("attention", query), ("copy5d", big), ("copy4d", small)):
        times = ns[name]
        result[name] = dict(count=len(times), ms=sum(times) / 1e6, shape=shape if times else None)
    result["attention"]["kvShape"] = kv
    return result


def _compare_ids(stock, grouped):
    """Count all changed positions. Keep the first difference per sequence for inspection."""
    cases = TASKS if stock["case"] == "batch" else (stock["case"],)
    mismatches = []
    for i, case in enumerate(cases):
        changes = [j + 1 for j, (a, b) in enumerate(zip(stock["tokens"], grouped["tokens"], strict=True))
                   if a[i] != b[i]]
        if changes:
            j = changes[0] - 1
            mismatches.append(dict(inputTokens=stock["inputTokens"], case=case, batch=stock["batch"],
                                   trial=stock.get("trial"), changedIds=len(changes), firstToken=j + 1,
                                   stockId=stock["tokens"][j][i], groupedId=grouped["tokens"][j][i]))
    return mismatches


def _samples(profiles):
    for row in profiles.values():
        _validate_tokens(row)
        if "arrivalsMs" in row or [s["token"] for s in row["samples"]] != list(STEPS):
            raise ValueError("Expected separate profiles of tokens 2, 12 and 24")
    return [dict(token=step, **{arm: _sample(row, row["samples"][i]) for arm, row in profiles.items()})
            for i, step in enumerate(STEPS)]


def _group(length, batch, trials, profiles):
    cases = TASKS if batch == 1 else ("batch",)
    pairs = [trials[length, case, i] for case in cases for i in range(1, 5)]
    mismatches = []
    matched = 0
    by_case = defaultdict(list)
    for pair in pairs:
        by_case[pair["stock"]["case"]].append({arm: _measure(row) for arm, row in pair.items()})
        differences = _compare_ids(pair["stock"], pair["grouped"])
        mismatches.extend(differences)
        matched += not differences

    def typical(metric):
        # Give each prompt (or four-prompt batch) equal weight after its four paired runs.
        return median(median(metric(p) for p in rows) for rows in by_case.values())

    def reduction(key):
        return typical(lambda p: 100 * (1 - p["grouped"][key] / p["stock"][key]))

    def arm_stats(arm):
        return {k: typical(lambda p, key=k: p[arm][key]) for k in by_case[cases[0]][0][arm]}

    count = len(pairs)
    sequences = count * batch
    profiled = profiles[length, cases[0]]
    row = dict(inputTokens=length, batch=batch, cases=len(cases), pairs=count,
               stock=arm_stats("stock"), grouped=arm_stats("grouped"),
               decodeReductionPct=reduction("decodeMs"), elapsedReductionPct=reduction("elapsedMs"),
               matchingPairs=matched, sequences=sequences, matchingSequences=sequences - len(mismatches),
               totalIds=sequences * OUTPUT, matchingIds=sequences * OUTPUT - sum(m["changedIds"] for m in mismatches),
               mismatches=mismatches, profileCase=cases[0], samples=_samples(profiled),
               profileMismatches=_compare_ids(profiled["stock"], profiled["grouped"]))
    for name in ("decode", "elapsed"):
        key = name + "Ms"
        deltas = [p["stock"][key] - p["grouped"][key] for rows in by_case.values() for p in rows]
        row[name + "Wins"] = sum(d > 0 for d in deltas)
        row[name + "Losses"] = sum(d < 0 for d in deltas)
        row[name + "Ties"] = sum(d == 0 for d in deltas)
    return row


def summarize_sweep(raw):
    """Report every paired run, including any pairs with different outputs."""
    if (raw.get("useCache") is not True or raw.get("seed") != 815
            or any(raw.get(k) != v for k, v in STACK.items())):
        raise ValueError("Unexpected sweep configuration")
    trials, profiles = defaultdict(dict), defaultdict(dict)
    for row, expected in zip(raw["runs"], _schedule(raw["seed"]), strict=True):
        if (row["trial"], row["inputTokens"], row["case"], row["arm"]) != expected:
            raise ValueError("Unexpected order or missing timing pair")
        trials[row["inputTokens"], row["case"], row["trial"]][row["arm"]] = row
    order = [(n, case, arm) for n in LENGTHS for case in ("routing", "batch") for arm in ARMS]
    for row, expected in zip(raw["profiles"], order, strict=True):
        if (row["inputTokens"], row["case"], row["arm"]) != expected:
            raise ValueError("Unexpected profile order or missing capture")
        profiles[row["inputTokens"], row["case"]][row["arm"]] = row
    groups = [_group(n, b, trials, profiles) for n in LENGTHS for b in (1, 4)]
    counts = ("pairs", "decodeWins", "decodeLosses", "decodeTies", "elapsedWins", "elapsedLosses",
              "elapsedTies", "matchingPairs", "matchingSequences", "sequences", "matchingIds", "totalIds")
    return dict(groups=groups, **{k: sum(row[k] for row in groups) for k in counts},
                mismatches=[m for row in groups for m in row["mismatches"]],
                profileMismatches=[m for row in groups for m in row["profileMismatches"]])


def sweep():
    with gzip.open(SWEEP, "rt", encoding="utf-8") as f:
        return summarize_sweep(json.load(f))


def _print_tables(kineto, report):
    def outcomes(row, name):
        return "/".join(str(row[name + k]) for k in ("Wins", "Losses", "Ties"))

    print("T4 Kineto trace, batch of four 4,096-token inputs, KV cache enabled")
    print(f"{kineto['decodeSteps']} decode steps, {kineto['layers']} layers, "
          f"{kineto['decode']['count']:,} launches. Summed GPU durations can overlap.")
    print("Operation         Launches   Total ms    Decode share")
    for label, key in (("All kernels", "decode"), ("Attention", "attention"),
                       ("Copies", "copy"), ("Concatenation", "cat"), ("  Append subset", "append")):
        stat = kineto[key]
        print(f"{label:16} {stat['count']:9,} {stat['ms']:10.2f} {stat['pct']:13.2f}%")
    print("\nT4 sweep, KV on in both arms, synthetic inputs, 24 output tokens per sequence")
    print("Times in ms from input transfer. Decode spans the 23 gaps. Rate includes all sequences.")
    print(" Input   B  Variant      TTFT    Decode      Gap     Total    tok/s   Peak MiB")
    for row in report["groups"]:
        for arm in ARMS:
            m = row[arm]
            print(f"{row['inputTokens']:6} {row['batch']:3}  {arm:8} {m['firstTokenMs']:8.2f} {m['decodeMs']:9.2f}"
                  f" {m['interTokenMs']:8.2f} {m['elapsedMs']:9.2f} {m['outputTokensPerSecond']:8.2f} {m['peakBytes']/2**20:10.2f}")
    print("\nTime reduction vs stock, median of four paired reductions per case, then median across cases")
    print(" Input   B   Decode    Total    Decode W/L/T   Total W/L/T   Same sequences   Same IDs")
    for row in report["groups"]:
        print(f"{row['inputTokens']:6} {row['batch']:3} {row['decodeReductionPct']:+7.2f}% {row['elapsedReductionPct']:+7.2f}%"
              f" {outcomes(row, 'decode'):>15} {outcomes(row, 'elapsed'):>13} {row['matchingSequences']:12}/{row['sequences']}"
              f" {row['matchingIds']:9}/{row['totalIds']}")
    print(f"Grouped decode wins {report['decodeWins']}/{report['pairs']}. "
          f"Identical outputs {report['matchingSequences']}/{report['sequences']} sequences "
          f"and {report['matchingIds']}/{report['totalIds']} IDs.")
    print("\nSeparate samples at output tokens 2, 12 and 24. Batch 1 profiles only the routing case.")
    print(" Input   B  Token  Variant   Attention count/ms   Query shape    KV shape         Copy count/ms and shape")
    for row in report["groups"]:
        for sample in row["samples"]:
            for arm in ARMS:
                data = sample[arm]
                attn = data["attention"]
                copies = " ".join(f"{c['count']}/{c['ms']:.4f} {_shape(c['shape'])}"
                                  for c in (data["copy5d"], data["copy4d"]) if c["count"])
                print(f"{row['inputTokens']:6} {row['batch']:3} {sample['token']:6}  {arm:8} {attn['count']:6}/{attn['ms']:.4f}"
                      f"       {_shape(attn['shape']):14} {_shape(attn['kvShape']):16} {copies or 'none'}")
    print("\nOutput equality is separate from answer quality. All timed pairs are included.")
    for source in ("mismatches", "profileMismatches"):
        for mismatch in report[source]:
            print(source, mismatch)


def _shape(dims):
    return "x".join(map(str, dims))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="Print the cached trace and sweep as JSON")
    args = parser.parse_args()
    kineto = load()
    report = sweep()
    if args.json:
        print(json.dumps(dict(kineto=kineto, sweep=report), indent=2, allow_nan=False))
    else:
        _print_tables(kineto, report)


if __name__ == "__main__":
    main()
