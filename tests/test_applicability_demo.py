import pytest

from examples.improvement import applicability


def test_live_imports_reuse_then_explore_within_budget(monkeypatch):
    checks = []

    def watch(loader):
        def load():
            checks.append(loader.__name__)
            return loader()

        return load

    for name in ("domestic_check", "overseas_check"):
        monkeypatch.setattr(applicability, name, watch(getattr(applicability, name)))

    domestic, overseas = applicability.reports()
    assert checks == ["domestic_check", "overseas_check"]
    for report in domestic, overseas:
        plan = report["plan"]
        assert plan["applicability"]["decision"] == "reuse"
        assert plan["cold"][0] == "day-first"
        assert plan["transfer"] == ["month-first", "month-first-slash", "day-first"]
        assert report["decision"] == "review"
        assert report["validation"]["baseline"]["correct"] == 1
        assert report["validation"]["metrics"]["correct"] == 3
        assert report["validation"]["name"] == report["selected"]

    support = domestic["plan"]["evidence"]["month-first"]
    assert support["projects"] == support["accepted"] == 2
    sources = domestic["plan"]["applicability"]["sources"]
    assert sorted(s["similarity"] for s in sources) == pytest.approx([1 / 3, 1, 1])
    assert sorted(s["reason"] for s in sources) == [
        "dissimilar",
        "eligible",
        "eligible",
    ]
    assert [t["name"] for t in domestic["history"]] == ["month-first"]
    assert "fallback" not in domestic

    assert overseas["budget"] == 2
    assert [t["name"] for t in overseas["history"]] == ["month-first", "day-first"]
    assert not overseas["history"][0]["accepted"]
    assert overseas["fallback"]["method"] == "month-first"
    assert overseas["selected"] == "day-first"
