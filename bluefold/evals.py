"""More evaluation tools whose results can be compared question by question, next to the ones the engine reads.

EvalScope 1.16.0   reviews/<model>/<benchmark>.jsonl
                   https://github.com/modelscope/evalscope/blob/v1.16.0/evalscope/api/evaluator/cache.py (ReviewResult), api/metric/scorer.py (Score, SampleScore)
DeepEval 4.3.7     test_run_*.json in the results folder, or .deepeval/.latest_run_full.json
                   https://github.com/confident-ai/deepeval/blob/python-v4.3.7/deepeval/test_run (test_run.py, api.py)
NeMo Gym 0.7.1     the file with rollouts, one line per try
                   https://github.com/NVIDIA-NeMo/Gym/blob/v0.7.1/nemo_gym/rollout_collection.py, base_resources_server.py (BaseVerifyResponse)
"""

from .engine import results
from .engine.results import File, Series, key, number, put, shown


def words(content):
    """The text of a message: a text, or a list of parts."""
    if isinstance(content, list):
        return "".join(p.get("text") or "" for p in content if isinstance(p, dict))
    return content if isinstance(content, str) else None


def asked(messages):
    """The whole question: every message up to the last one of the user."""
    if isinstance(messages, str):
        return messages
    told = [m for m in messages or [] if isinstance(m, dict) and words(m.get("content", m.get("text")))]
    last = max((i for i, m in enumerate(told) if m.get("role") == "user"), default=-1)
    return "\n".join(words(m.get("content", m.get("text"))) for m in told[: last + 1]) or None


def evalscope(path, rows):
    file, series = File(path, "EvalScope"), Series(path.parent.name, path.stem)
    tries = {}
    for r in rows:
        sample = r["sample_score"]
        score = sample["score"]
        id = next(str(v) for v in (sample.get("group_id"), sample.get("sample_id"), r["index"]) if v is not None)
        repeat = sample.get("generation_index")
        repeat = tries.get(id, 0) if repeat is None else repeat
        tries[id] = tries.get(id, 0) + 1
        values = {k: number(v) for k, v in (score.get("value") or {}).items() if number(v) is not None}
        for k in values:
            series.metrics.setdefault(k, None)
        question = asked(r.get("messages"))
        target = r.get("target")
        put(file, series, id, repeat, values, shown(score.get("extracted_prediction") or score.get("prediction")), content=key(question), text=question, right=target if isinstance(target, str) else " or ".join(target) if target else None)
    file.series = [series]
    return file


def deepeval(path, given):
    file, series = File(path, "DeepEval"), Series(given.get("identifier") or path.stem, given.get("datasetAlias"))
    for n, case in enumerate(given.get("testCases") or [], 1):
        scores = {}
        for m in case.get("metricsData") or []:
            scores[m["name"]] = None if m.get("error") else number(m.get("score"))
            series.metrics.setdefault(m["name"], None)
        if case.get("success") is not None:
            scores["passed"] = float(case["success"])
            series.metrics["passed"] = True
        question = case.get("input")
        put(file, series, str(case.get("order", n)), 0, scores, shown(case.get("actualOutput")), content=key(question), text=shown(question), right=shown(case.get("expectedOutput")))
    if given.get("conversationalTestCases"):
        file.notes.append("Conversations were left out. Loopomi compares single questions")
    file.series = [series]
    return file


def nemo_gym(path, rows):
    file, series = File(path, "NeMo Gym"), Series(path.stem, None, metrics={"reward": True})
    out = 0
    for r in rows:
        question = asked((r.get("responses_create_params") or {}).get("input"))
        masked = r.get("mask_sample") is True  # "not a valid measurement of the evaluated system"
        out += masked
        series.model = (r.get("response") or {}).get("model") or series.model
        put(file, series, str(r["_ng_task_index"]), r.get("_ng_rollout_index") or 0, dict(reward=None if masked else number(r.get("reward"))), None, content=key(question), text=question)
    if out:
        file.notes.append(f"{out} {'try is' if out == 1 else 'tries are'} marked as failed by the environment and left out")
    file.series = [series]
    return file


def read(path, given):
    if isinstance(given, dict):
        given = given.get("testRunData") if isinstance(given.get("testRunData"), dict) else given
        return deepeval(path, given) if "testCases" in given and "eval" not in given else None
    if not isinstance(given, list) or not given or not all(isinstance(r, dict) for r in given):
        return None
    if all(isinstance(r.get("sample_score"), dict) and "index" in r for r in given):
        return evalscope(path, given)
    if all("_ng_task_index" in r and "reward" in r for r in given):
        return nemo_gym(path, given)
    return None


if read not in results.MORE:
    results.MORE.append(read)
