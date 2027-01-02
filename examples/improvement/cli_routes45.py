"""Reuse the frozen P44 recordings and meter the extra P45 predictions."""

from . import cli_check44, cli_fit44, cli_search44, cli_signals43
from .cli_discovery import _read
from .cli_signals43 import _digest

FREEZE = "ba6ca31f16cf14d3b4e360791dc262e612fefc119a69c1faf0e76f25ab1ded3c"
HISTORY = "0c1dca1f5299745449db30c63e8ad616d2e4d0e2c7c37d0ddb75b19477094e72"


def archive(folder):
    """Reduce the verified prior experiment to its two arms and executable head."""
    cli_check44.verify(folder, FREEZE)
    result = _read(folder / "search.json")
    plan = result["search"]
    conf = dict(
        heads=dict(combined=_read(folder / "heads.json")["combined"]),
        plan={k: plan[k] for k in ("rules", "blocked", "sources", "seed")},
    )
    sig = _read(folder / "signals.json")["signals"]
    primary = {k: r["primary"] for k, r in sig.items()}
    previous = cli_search44.route(
        conf["plan"], sig, _read(folder / "scores.json")["records"]
    )[0]
    former = _read(folder / "blind.json")["routes"]
    return dict(
        conf=conf,
        routes=dict(
            baseline=primary | former["baseline"],
            previous=previous | former["selected"],
        ),
        costs=[
            {k: c["totalMs"] for k, c in arm.items() if k != "seed"}
            for arm in (result["costs"], _read(folder / "acceptance.json")["costs"])
        ],
    )


def collect(conf, rows, **paths):
    plan = conf["plan"]
    primary = cli_signals43.collect(rows, rules=plan["seed"], **paths)
    active = cli_check44._active(rows, primary["signals"], plan)
    semantic = cli_fit44.predict(paths["encoder"], conf["heads"], active)
    return dict(primary=primary, semantic=semantic)


def replay(conf, rows, doc):
    routes, costs = cli_check44._routes(rows, conf["plan"], conf["heads"], doc)
    return dict(baseline=routes["baseline"], previous=routes["selected"]), dict(
        baseline=costs["baseline"], previous=costs["selected"]
    )


def details(folder, rows):
    history = _read(folder / "history.json")
    if _digest(history) != HISTORY:
        raise ValueError("Changed P44 policy or archived predictions.")
    routes, costs = replay(history["conf"], rows, _read(folder / "probe.json"))
    for arm in routes:
        routes[arm].update(history["routes"][arm])
        costs[arm] = (
            sum(
                part["selected" if arm == "previous" else arm]
                for part in history["costs"]
            )
            + costs[arm]["totalMs"]
        )
    return routes, costs
