from yoomi.strategies import select


def test_same_name_in_two_families_preserves_the_first_fix():
    rows = [
        dict(id=q, prompt=q, expected="yes", response="yes" if q == "a" else "no")
        for q in "dcba"
    ]

    def first(q):
        return "yes" if q in "ab" else "no"

    strategies = {
        "prompt": {"local": lambda _: first},
        "route": {"local": lambda _: lambda q: "no" if q == "b" else "yes"},
    }
    report, winner, answers = select(rows, strategies, None, goal=75, budget=2)

    assert winner is first
    assert answers == {q: first(q) for q in "abcd"}
    assert report["strategy"] == {"kind": "prompt", "name": "local"}
    assert report["development"] == dict(
        total=4, correct=2, fixed=["b"], failed=["c", "d"], regressed=[]
    )
    assert report["history"][1] == dict(
        kind="route",
        name="local",
        correct=3,
        fixed=["c", "d"],
        lost=["b"],
        accepted=False,
    )
    assert report["stop"] == "budget"


def test_decimal_goal_at_exact_case_count_stops_before_building():
    rows = [
        dict(
            id=str(i),
            prompt=str(i),
            expected="yes",
            response="yes" if i < 161 else "no",
        )
        for i in range(250)
    ]

    def unused(pairs):
        raise AssertionError("Already at 64.4%")

    report, winner, _ = select(
        rows, {"prompt": {"skip": unused}}, None, goal=64.4, budget=1
    )
    assert winner is None and report["stop"] == "goal" and not report["history"]
