"""Contrast pair quality, split boundaries and matching unaugmented controls."""

import json

import pytest

from bluefold import api, home_stream
from bluefold.auto_improve import key
from bluefold.engine import Problem
from yoomi import contrast_pairs as pairs
from yoomi import local_classifier

from .test_local_classifier import suite


def case(name, prompt, label, response=None):
    return dict(id=name, prompt=prompt, expected=label, response=response or label)


def tickets():
    # One source group per row. Only the first source supplies a confusion.
    prompts = [
        ("How do I buy my ticket?", "How would I refund my ticket?"),
        ("Could I buy a ticket?", "How would I refund a ticket?"),
        ("How would I buy my train ticket?", "Can I refund my train ticket?"),
        ("Can I buy my bus ticket?", "Could you refund my bus ticket?"),
    ]
    rows = []
    for n, (buy, refund) in enumerate(prompts):
        rows.append(case(f"{n}-buy", buy, "buy", "refund" if n == 0 else "buy"))
        rows.append(case(f"{n}-refund", refund, "refund"))
    return rows


def setup_runs(place, validation="Buy a ticket to Boston."):
    rows = tickets()
    api.import_agent_run(place, "dev", rows)
    api.import_agent_run(place, "test", [case("held", validation, "buy", "refund")])
    return rows


def train(place):
    return api.train_agent_classifier(
        place, "dev", "test", trials=2, paired=True, max_ms=100
    )


def test_support_must_be_correct_and_uses_a_shared_frame():
    rows = tickets()
    rows.append(case("reverse", "Can I refund this private purchase?", "refund", "buy"))
    batch = pairs.generate(rows)
    assert batch == pairs.generate(rows) and batch["confusions"] == 1
    assert batch["accepted"] == 2
    valid = {r["id"]: r["expected"] for r in rows if r["expected"] == r["response"]}
    for pair in batch["examples"]:
        left, right = pair["left"], pair["right"]
        assert left["label"] == valid[left["source"]] == "buy"
        assert right["label"] == valid[right["source"]] == "refund"
        assert left["prompt"].replace("buy", "refund") == right["prompt"]
    prompts = {key(q) for q, _ in pairs.examples(batch)}
    assert len(prompts) == 4 and prompts.isdisjoint(key(r["prompt"]) for r in rows)
    assert pairs.generate(rows, limit=1)["accepted"] == 1


@pytest.mark.parametrize(
    ("left", "right", "reason"),
    [
        ("buy my ticket $10", "refund my ticket", "unsupported wording"),
        ("buy my ticket", "refund this please", "too little context"),
        ("buy my ticket", "Buy my ticket", "conflicting labels"),
        ("buy my ticket", "ticket my buy", "indistinguishable actions"),
    ],
)
def test_one_bad_side_rejects_the_whole_pair(left, right, reason):
    rows = [
        case("wrong", "Please handle ticket", "buy", "refund"),
        case("a", f"Could I {left}?", "buy"),
        case("b", f"Can I {right}?", "refund"),
    ]
    batch = pairs.generate(rows)
    assert batch["accepted"] == 0 and pairs.examples(batch) == []
    assert batch["rejected"][reason] == 1


def test_documented_actions_rank_by_error_terms_and_respect_seed():
    rows = [case("miss", "My annual pass is expiring.", "buy", "refund")]
    actions = {
        label: [
            dict(
                verbs=[label],
                objects=["a bus ticket", "my annual pass"],
                source="guide",
            )
        ]
        for label in ("buy", "refund")
    }

    def best(**kwargs):
        return pairs.generate(rows, actions=actions, per_edge=1, **kwargs)

    focused, control = best(), best(focused=False)
    assert focused["accepted"] == control["accepted"] == 1
    assert all("annual pass" in q for q, _ in pairs.examples(focused))
    assert all("bus ticket" in q for q, _ in pairs.examples(control))
    seed = [
        (frame.format("refund my annual pass").upper(), "refund")
        for frame in pairs.FRAMES
    ]
    seed.extend(
        (frame.format("refund a bus ticket"), "refund") for frame in pairs.FRAMES
    )
    blocked = best(seed=seed)
    assert not blocked["examples"] and blocked["rejected"]["duplicate pair"]


def test_pair_study_builds_each_fold_from_its_own_training_groups(place, monkeypatch):
    rows = setup_runs(place)
    before = api.traces(place)
    calls = {}
    generate = pairs.generate

    def record(training, **kwargs):
        batch = generate(training, **kwargs)
        ids = frozenset(r["id"] for r in training)
        assert all(
            item["source"] in ids
            for pair in batch["examples"]
            for item in pair.values()
        )
        calls[ids] = batch["accepted"]
        return batch

    monkeypatch.setattr(pairs, "generate", record)
    frames = []
    with home_stream.window(frames.append):
        report = train(place)
    assert report["grouped"] and report["cv"]["sizes"] == [2] * 4
    assert len(calls) == 5
    for fold in range(4):
        ids = frozenset(r["id"] for r in rows if not r["id"].startswith(f"{fold}-"))
        assert calls[ids] == (0 if fold == 0 else 2)
    study = report["pairStudy"]
    assert study["accepted"] == study["selectedPairs"] == 2
    assert study["control"] == "words" and report["chosen"] == "words + pairs"
    scores = {r["name"]: r["correct"] for r in report["cv"]["rounds"]}
    assert (
        scores[report["chosen"]] > scores[study["control"]] == study["controlCorrect"]
    )
    assert report["model"]["extra"] == 4
    assert report["validation"]["fixed"] == ["held"]
    assert study["validation"] == dict(plain=1, paired=1, total=1, regressed=[])
    assert report["decision"] == "blocked" and "matching refit" in report["reasons"][0]
    assert "Boston" not in json.dumps(report) and "ticket" not in json.dumps(frames)
    assert api.traces(place) == before


def test_paired_fit_requires_strict_gain_over_the_same_recipe(place, monkeypatch):
    setup_runs(place)
    validate = local_classifier.cross_validate

    def tie(*args, **kwargs):
        result = validate(*args, **kwargs)
        # Force a tie with the augmented model listed first.
        plain, augmented = result["rounds"]
        plain.update(
            correct=augmented["correct"],
            folds=augmented["folds"],
            worst=augmented["worst"],
        )
        result["ranking"] = [augmented["name"], plain["name"]]
        return result

    monkeypatch.setattr(local_classifier, "cross_validate", tie)
    report = train(place)
    assert report["chosen"] == "words"
    assert report["pairStudy"]["selectedPairs"] == report["model"]["extra"] == 0


@pytest.mark.parametrize(
    "prompt",
    [
        "HOW WOULD I BUY MY BUS TICKET!",
        "How would I refund my bus ticket?",
        "I need to refund a ticket.",  # appears only in subsampled folds
    ],
)
def test_generated_text_cannot_overlap_independent_inputs(place, prompt):
    setup_runs(place, prompt)
    with pytest.raises(Problem, match="overlap"):
        train(place)


def test_generated_text_cannot_overlap_a_held_development_fold(place):
    rows = tickets()
    rows[2]["prompt"] = "HOW WOULD I BUY MY BUS TICKET!"
    api.import_agent_run(place, "dev", rows)
    api.import_agent_run(
        place, "test", [case("held", "Buy a ticket to Boston.", "buy", "refund")]
    )
    with pytest.raises(Problem, match="overlap"):
        train(place)


def test_no_usable_examples_uses_plain_controls_only(place):
    suite(place)
    report = train(place)
    assert report["pairStudy"]["rejected"] == {"missing support": 1}
    assert [r["name"] for r in report["history"]] == ["words"]
    plain = api.train_agent_classifier(place, "dev", "test", trials=1, max_ms=100)
    assert "pairStudy" not in plain and plain["model"] == report["model"]


@pytest.mark.parametrize(
    "options",
    [
        dict(focused=1),
        dict(limit=49),
        dict(limit=True),
        dict(per_edge=0),
        dict(per_edge=7),
        dict(per_edge=1.5),
    ],
)
def test_generator_limits(options):
    with pytest.raises(Problem):
        pairs.generate(tickets(), **options)


@pytest.mark.parametrize(
    "options",
    [
        dict(paired=1),
        dict(paired=True, trials=3),
        dict(paired=True, research=True),
        dict(paired=True, share_memory=True),
    ],
)
def test_paired_training_options(place, options):
    with pytest.raises(Problem, match="paired|contrast pairs|sharing"):
        api.train_agent_classifier(place, "dev", "test", **options)


@pytest.mark.parametrize("loss", [True, False])
def test_validation_must_preserve_control_passes_even_with_net_gain(
    place, monkeypatch, loss
):
    api.import_agent_run(place, "dev", tickets())
    api.import_agent_run(
        place,
        "test",
        [
            case(city, f"Buy a ticket to {city}.", "buy", "refund")
            for city in ("Boston", "Chicago", "Seattle")
        ],
    )
    classifier = local_classifier._classifier

    def build(model):
        predict = classifier(model)

        def route(q):
            if q.startswith("Buy a ticket to "):
                if model["extra"]:
                    passed = not loss or "Boston" not in q
                else:
                    passed = "Boston" in q
                return "buy" if passed else "refund"
            return predict(q)

        return route

    monkeypatch.setattr(local_classifier, "_classifier", build)
    report = api.train_agent_classifier(
        place, "dev", "test", trials=2, paired=True, max_ms=100, goal=60
    )
    assert report["pairStudy"]["validation"] == dict(
        plain=1, paired=2 if loss else 3, total=3, regressed=["Boston"] if loss else []
    )
    assert report["decision"] == ("blocked" if loss else "review")
    assert report["reasons"] == (
        ["Generated pairs lost validation passes from the matching refit."]
        if loss
        else []
    )
