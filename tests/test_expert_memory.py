"""Historical routing decisions use only later groups from the training split."""

import json

import pytest

from bluefold.engine import Problem
from bluefold.engine.files import digest
from yoomi import expert_memory, pair_experts
from yoomi import research_program as programs

from .test_intent_experts import ACTIONS, BASE, group, shop


def arrivals(labels=("issue", "void")):
    # Deliberately out of alphabetical order. The first two customers form one
    # window and the last two form the next.
    templates = (
        ("zoe", "Can the clerk help me {}?"),
        ("aly", "Is it too late to {}?"),
        ("rob", "Could I {} by phone?"),
        ("bea", "I need to {} by Friday."),
    )
    return [
        dict(id=f"{name}-{y}", prompt=template.format(ACTIONS[y]), expected=y)
        for name, template in templates
        for y in labels
    ]


def probes(monkeypatch, *windows):
    calls = []

    def probe(training, held, group, ops, seed, actions):
        assert {group(r["id"]) for r in training}.isdisjoint(
            group(r["id"]) for r in held
        )
        calls.append((list(training), list(held)))
        return windows[len(calls) - 1] if windows else []

    monkeypatch.setattr(expert_memory, "_probe", probe)
    return calls


def test_earlier_wins_revive_a_pair_missing_from_current_nominations(monkeypatch):
    before, later = shop(), arrivals()
    rows = before + later
    [prior] = programs.discover_intents(before, group, BASE)
    assert prior["labels"] == ["issue", "void"]
    assert programs.discover_intents(rows, group, BASE) == []

    calls = probes(
        monkeypatch,
        [
            [0, "void", "issue", 40, True],
            [1, "issue", "void", 50, True],
            [2, "issue", "void", 25, False],
            [3, "void", "issue", 75, True],
        ],
        [],
    )
    [route] = programs.discover_routes(rows, group, BASE)
    assert calls == [(before, later[:4]), (before + later[:4], later[4:])]
    assert route["labels"] == prior["labels"]
    assert route["remembered"] is True
    assert route["gapPct"] == 50
    assert route["evidence"] == dict(fixes=2, losses=0, reviews=3)
    assert all(type(v) is int for v in route["evidence"].values())
    assert route["directions"] == [1, 1] and route["support"] == [9, 9]
    assert route["examples"]


def test_a_later_loss_narrows_the_route_even_with_wins_at_wider_gaps(monkeypatch):
    rows = shop() + arrivals(ACTIONS)
    probes(
        monkeypatch,
        [[0, "void", "issue", 10, True], [1, "issue", "void", 40, True]],
        [[0, "issue", "void", 25, True], [1, "issue", "void", 75, True]],
    )
    [route] = programs.discover_routes(rows, group, BASE)
    assert route["remembered"] is False
    assert route["gapPct"] == 10
    assert route["evidence"] == dict(fixes=1, losses=0, reviews=1)


@pytest.mark.parametrize(
    "events",
    [
        [[0, "issue", "void", 10, True], [1, "issue", "void", 10, True]],
        [[0, "issue", "void", 25, True], [1, "issue", "void", 40, True]],
        [[0, "void", "issue", 10, False]],
        [[0, "send", "void", 25, True]],  # both guesses wrong
    ],
)
def test_no_revival_without_a_safe_fix(monkeypatch, events):
    probes(monkeypatch, events)
    assert programs.discover_routes(shop() + arrivals()[:4], group, BASE) == []


def test_current_pair_defaults_to_25_without_historical_reviews(monkeypatch):
    calls = probes(monkeypatch)
    [route] = programs.discover_routes(shop(), group, BASE)
    assert calls == []
    assert route["remembered"] is False
    assert route["gapPct"] == 25
    assert route["evidence"] == dict(fixes=0, losses=0, reviews=0)


def test_bank_cap_prioritizes_proven_fixes_over_current_nominations(monkeypatch):
    monkeypatch.setattr(pair_experts, "LIMIT", 1)
    rows = shop() + arrivals(ACTIONS)[:6]
    [current] = programs.discover_intents(rows, group, BASE)
    assert current["labels"] == ["issue", "void"]
    probes(monkeypatch, [[2, "issue", "send", 40, True]])
    [winner] = programs.discover_routes(rows, group, BASE)
    assert winner["labels"] == ["issue", "send"]
    assert winner["remembered"] is True


def test_project_cache_replays_only_matching_windows_without_prompts(
    monkeypatch, tmp_path
):
    before, later = shop(), arrivals()
    prefix, rows = before + later[:4], before + later
    win = [[0, "void", "issue", 40, True]]
    calls = probes(monkeypatch, win, [], win, [])
    programs.discover_routes(prefix, group, BASE, project=tmp_path)
    plan = programs.discover_routes(rows, group, BASE, project=tmp_path)
    assert plan[0]["evidence"] == dict(fixes=1, losses=0, reviews=1)
    assert programs.discover_routes(rows, group, BASE, project=tmp_path) == plan
    assert calls == [(before, later[:4]), (prefix, later[4:])]
    cache = (tmp_path / "eval" / "expert-routes.json").read_text()
    assert all(r["prompt"] not in cache for r in [*rows, *plan[0]["examples"]])
    assert (
        programs.discover_routes(rows, group, BASE, project=tmp_path / "other") == plan
    )
    assert calls[2:] == calls[:2]


def test_cache_keys_cover_groups_row_order_text_and_recipe(monkeypatch, tmp_path):
    rows = shop() + arrivals()[:4]
    calls = probes(monkeypatch)

    def discover(data=rows, source=group, ops=BASE, **options):
        programs.discover_routes(data, source, ops, project=tmp_path, **options)

    discover()
    discover()
    assert len(calls) == 1
    discover(source=lambda name: "other-" + group(name))
    discover([*rows[:-2], rows[-1], rows[-2]])
    discover([dict(rows[0], prompt="Could I print my receipt here?"), *rows[1:]])
    discover(ops=("word_ngrams",))
    discover(seed=[("My order needs canceling.", "void")])
    discover(actions={})
    assert len(calls) == 7


def test_modified_cached_events_are_rejected(monkeypatch, tmp_path):
    rows = shop() + arrivals()[:4]
    probes(monkeypatch, [[0, "void", "issue", 25, True]])
    programs.discover_routes(rows, group, BASE, project=tmp_path)
    path = tmp_path / "eval" / "expert-routes.json"
    data = json.loads(path.read_text())
    [record] = data.values()
    record["events"][0][-1] = False
    path.write_text(json.dumps(data))
    with pytest.raises(Problem, match="history"):
        programs.discover_routes(rows, group, BASE, project=tmp_path)


@pytest.mark.parametrize(
    "events",
    [
        None,
        {},
        [None],
        [[0, "void", "issue", 25]],
        [[-1, "void", "issue", 25, True]],
        [[4, "void", "issue", 25, True]],
        [[False, "void", "issue", 25, True]],
        [[0, "void", "issue", 25, True], [0, "issue", "void", 40, False]],
        [[1, "void", "issue", 25, True], [0, "issue", "void", 40, False]],
        [[0, "issue", "issue", 25, True]],
        [[0, "refund", "issue", 25, True]],
        [[0, "void", "refund", 25, True]],
        [[0, [], "issue", 25, True]],
        [[0, "void", {}, 25, True]],
        [[0, "void", "issue", 25.0, True]],
        [[0, "void", "issue", 35, True]],
        [[0, "void", "issue", 25, 1]],
    ],
)
def test_invalid_cache_events_are_rejected_even_with_matching_digest(
    monkeypatch, tmp_path, events
):
    # A label that first appears in this window cannot be a historical prediction.
    rows = shop() + [dict(arrivals()[0], expected="refund"), *arrivals()[1:4]]
    probes(monkeypatch, [])
    expert_memory._history(rows, group, BASE, (), None, tmp_path)
    path = tmp_path / "eval" / "expert-routes.json"
    [stamp] = json.loads(path.read_text())
    record = dict(events=events, digest=digest([stamp, events]))
    path.write_text(json.dumps({stamp: record}))
    with pytest.raises(Problem, match="history"):
        expert_memory._history(rows, group, BASE, (), None, tmp_path)


@pytest.mark.parametrize(
    "record", [None, {}, {"events": []}, {"digest": "missing events"}]
)
def test_incomplete_cache_record_raises_a_project_error(record):
    with pytest.raises(Problem, match="history"):
        expert_memory._cached_events(record, "stamp", shop(), arrivals())


@pytest.mark.parametrize("argument", ["seed", "supplements"])
def test_supplement_cannot_supply_a_held_out_answer(argument, tmp_path):
    rows = shop() + arrivals()
    duplicate = [(rows[-1]["prompt"].upper(), rows[-1]["expected"])]
    with pytest.raises(Problem, match="separate"):
        programs.discover_routes(
            rows, group, BASE, project=tmp_path, **{argument: duplicate}
        )
    assert not (tmp_path / "eval/expert-routes.json").exists()


def test_training_guard_only_tightens_and_rechecks_after_dropping_a_pair(monkeypatch):
    first = dict(labels=["issue", "void"], gapPct=50, remembered=False)
    second = dict(labels=["send", "void"], gapPct=40, remembered=True)
    checked = []

    def votes(training, held, plan, labels, score):
        checked.append(len(plan))
        if len(plan) == 2:
            # A ceiling of 40 removes the only win supporting the revival.
            return [[2, "send", "void", 40, True]]
        return [[0, "issue", "void", 40, True]]

    monkeypatch.setattr(expert_memory, "_events", votes)
    rows = shop()
    assert rows[0]["expected"] == "issue" and rows[2]["expected"] == "send"
    history = {("send", "void"): [(40, True, dict(response="void", expected="send"))]}
    [item] = expert_memory._guard([first, second], rows, BASE, [], history)
    assert item["gapPct"] == 25 and item["unsafeFromPct"] == 40
    assert not item["evidence"]["fixes"]
    assert checked == [2, 1]


def test_completed_history_windows_survive_appending_more_groups():
    first = list(expert_memory._windows(24))
    assert first == [(n, n + 2) for n in range(4, 24, 2)]
    assert list(expert_memory._windows(25)) == first + [(24, 25)]
    windows = list(expert_memory._windows(5000))
    assert windows[: len(first)] == first and len(windows) <= 18
    assert [i for start, end in windows for i in range(start, end)] == list(
        range(4, 5000)
    )
