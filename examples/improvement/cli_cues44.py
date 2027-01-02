"""English cues for a learned intent model. These features never choose a command.

Action words are taken from affirmative clauses. Objects and state remain
visible in background clauses, e.g. a document created earlier or elsewhere.
This is a small hand-written vocabulary, not a parser or a model of negation.
"""

import re


def _compile(entries):
    return {
        name: re.compile(r"\b(?:" + words + r")\b") for name, words in entries.items()
    }


_ACTIONS = _compile(
    {
        "read": r"read|inspect|view|parse|extract|look through|contents?|contains?|summari[sz]e|what(?: is|.s) (?:in|inside)",
        "display": r"show|print|display|see|look at|bring up|tell me|pull up",
        "enumerate": r"list|browse|inventory|catalog|collection|all the|which (?:ones|pairs|jobs)",
        "write": r"writ(?:e|ing)|export(?:ing)?|save|output to|send to|convert|turn .{1,45} into",
        "create": r"create|build|produce|generate|mak(?:e|ing)|prepare|initiali[sz]e|set up",
        "bring_in": r"bring (?:in|into)|import|register|add|load|associate|attach|keep",
        "launch": r"start(?:ing)?|launch(?:ing)?|begin|kick off|execute|get .{1,30} going",
        "observe": r"follow|monitor|stream|track|snapshot|how far|status|progress|updates",
        "halt": r"abort|cancel|stop|terminate|end|quit|shut down",
        "resume": r"resume|continue|recover|finish|pick .{1,12} up|remaining",
        "validate": r"validate|validation pass|verify|sanity.check|dry run|errors?|mistakes?",
        "partition": r"divide|separate|split|partition|subsets?|portions?|carve",
        "authorize": r"unlock|unseal|allow|grant|access|permission|lift|make .{1,35} available",
        "replace": r"replace|swap|assign|substitute|update",
        "measure": r"measure|count|calculate|how (?:many|much)|estimate|total|average|rate|fraction",
        "difference": r"difference|change|better|beat|improve[ds]?|gains?|losses|winner|worse|go (?:up|down)|ahead",
        "pair": r"compare|against|between|versus|vs",
        "visualize": r"plots?|charts?|graph|visuali[sz]\w*|dashboard",
        "install": r"install|apply|unpack|deploy",
    }
)
_CONTEXT = _compile(
    {
        "single": r"one|single|only|individual|just this",
        "multiple": r"two|both|old and new|new and old|each|either|baseline|candidate",
        "existing": r"existing|already|created|started|recorded|collected|produced|written|saved|generated|on disk|exported|have|got",
        "historical": r"history|previous\w*|past|earlier|compared|last (?:time|week)|yesterday|so far|ever|prior",
        "external": r"external|outside|elsewhere|third.party|another|different|other|teammate|colleague",
        "ongoing": r"ongoing|currently|active|running|underway|still|live|midway",
        "interrupted": r"interrupted|paused|unfinished|crash\w*|halfway|lost",
        "future": r"future|later|tomorrow|before|next|not yet",
        "incoming": r"from|into (?:my|this|the|our) (?:project|workspace)|into yoomi|alongside",
        "outgoing": r"(?:to|for|as|into) (?:an? )?(?:tensorboard|file|event|folder|directory)|out to",
        "local": r"project|workspace|local|here|this machine",
        "training": r"train(?:ing|ed)?|epochs?|fine.tun\w*|trainers?",
        "job": r"jobs?|runs?|experiments?|sessions?",
        "search": r"planners?|plans?|optim\w*|trials?|rounds?|campaigns?|automated",
        "time": r"time|cutoff|timeouts?|deadlines?|duration|hours?|minutes?",
        "telemetry": r"tensorboard|events?|streams?|traces?|logs?|trainer_state(?:\.json)?",
        "tracking": r"tracking|mlflow|trackio",
        "metrics": r"metrics?|steps?|loss|learning (?:rate|curve)|progression|series",
        "files": r"files?|csv|jsonl?|archives?|directories|directory|folder",
        "evaluation": r"scores?|reports?|benchmark\w*|evaluations?|results?|accuracy|grading|graded",
        "comparison": r"comparisons?|compar(?:ing|ed|e)|pairs?|paired|matchups?|side.by.side|head.to.head",
        "quality_gate": r"ci|pull request|regression\w*|fail\w*|passing|breaks?|broken",
        "held_out": r"test|held.out|reserved|final|sealed|assessment",
        "predictions": r"predictions?|responses?|replies|answers?|outputs?",
        "model": r"models?|checkpoints?|weights?|adapters?|lora",
        "bundle": r"offline|disconnected|air.gapped|bundle\w*|usb|portable",
    }
)
_BOUNDARY = re.compile(r"[,;.!?]|\b(?:but|instead|now|then)\b(?! of)")
_EXCLUDE = re.compile(
    r"\b(?:without|no need|not|never|don't|avoid|rather than|instead of|before)\b"
)
_BACKGROUND = re.compile(
    r"\b(?:^(?:i|we)(?:'ve| have)? (?:already |just )?(?:created|generated|wrote|saved|started|exported|compared|trained)|later$)\b"
)


def cues(text: str) -> tuple[str, ...]:
    """Return a sparse, deterministic set of binary features without IDs or labels."""
    text = " ".join(text.casefold().replace("’", "'").split())
    parts = [_EXCLUDE.split(part, 1)[0] for part in _BOUNDARY.split(text)]
    active = "\n".join(part for part in parts if not _BACKGROUND.search(part.strip()))
    # A saved export is an input noun. Keep the artifact, discard the verb cue.
    active = re.sub(r"\b(?:this|an|the|my|our|that|a) export\b", "artifact", active)
    found = {key for key, pattern in _CONTEXT.items() if pattern.search(text)}
    found.update(key for key, pattern in _ACTIONS.items() if pattern.search(active))
    for a, b in (
        ("read", "telemetry"),
        ("write", "telemetry"),
        ("existing", "telemetry"),
        ("historical", "comparison"),
        ("multiple", "evaluation"),
    ):
        if a in found and b in found:
            found.add(f"{a}+{b}")
    return tuple(sorted(found))
