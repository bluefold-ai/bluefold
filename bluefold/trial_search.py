"""One-factor Optuna proposals without opening a database or running an objective."""

import math

from .engine import Problem
from .engine.api import call


def _number(value):
    return type(value) in (float, int) and abs(value) < 2**53 and math.isfinite(value)


@call
def suggest_trial(trials, choices, direction):
    """Input contains only one numeric parameter and the recorded score per attempt."""
    if direction not in ("minimize", "maximize"):
        raise Problem("Choose whether a lower or higher score is better.")
    if (not isinstance(choices, list) or not 2 <= len(choices) <= 256
            or not all(map(_number, choices)) or len(set(choices)) != len(choices)):
        raise Problem("Provide 2 to 256 distinct numeric choices including previous settings.")
    if not isinstance(trials, list) or not 1 <= len(trials) <= 2048:
        raise Problem("Choose a study with up to 2,048 trials.")
    observations, tried = [], set()
    for trial in trials:
        if (not isinstance(trial, dict) or not _number(trial.get("setting")) or trial["setting"] not in choices
                or trial.get("state") not in ("COMPLETE", "PRUNED", "FAIL", "RUNNING", "WAITING")):
            raise Problem("Include every recorded setting and check the trial states.")
        tried.add(trial["setting"])
        if trial["state"] == "COMPLETE":
            if not _number(trial.get("score")):
                raise Problem("Each completed trial needs a finite objective.")
            observations.append((trial["setting"], trial["score"]))
    if not observations:
        raise Problem("At least one completed trial with an objective is required.")
    if not set(choices) - tried:
        raise Problem("All allowed settings have already been tried or scheduled.")
    try:
        import optuna
    except ImportError:
        raise Problem("The Python backend needs the optional loopomi[search] extra to propose trials.", "not_installed") from None
    sampler = optuna.samplers.TPESampler(seed=42, n_startup_trials=2)
    study = optuna.create_study(direction=direction, sampler=sampler)
    dist = optuna.distributions.CategoricalDistribution(choices)
    for setting, score in observations:
        study.add_trial(optuna.trial.create_trial(value=score, params={"setting": setting}, distributions={"setting": dist}))
    # Ignore repeats. A bounded fallback remains explicit when the sampler favors seen choices.
    for _ in range(16):
        asked = study.ask()
        proposal = asked.suggest_categorical("setting", choices)
        if proposal not in tried:
            return dict(setting=proposal, method="Optuna TPE" if len(observations) >= 2 else "Optuna warmup")
        study.tell(asked, state=optuna.trial.TrialState.FAIL)
    return dict(setting=next(c for c in choices if c not in tried), method="First untried choice after 16 repeated proposals")
