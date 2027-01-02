"""Yoomi Agent Manager. Select a specialist locally and bind it to one approved data source."""

import re
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from urllib.parse import urlsplit

from . import (
    agent_accounts,
    agent_loop,
    agent_reviews,
    agent_tools,
    agents,
    platforms,
    projects,
    research_investigation,
    team_runtime,
    traces,
)
from .agent_preview import CREDENTIAL
from .core import control, memory
from .core.agent import Skill
from .engine import Problem
from .engine.files import digest, home

CHANGED = "The approved source or recipient changed. Review a new investigation."
_REVIEWS = partial(agent_loop.investigate, tools=agent_reviews, verdicts=("review", "insufficient"))
_SKILLS = {
    "research": Skill("research", research_investigation.ROLE, (research_investigation.READ,),
                      research_investigation.snapshot, lambda _: research_investigation.TOOLS.copy(),
                      research_investigation.investigate),
    "inference": Skill("inference", agent_loop.ROLE, ("quality", "performance", "ranking"),
                       lambda run, project: agent_tools.snapshot(run, None if run == "example" else project),
                       agent_tools.tools, partial(agent_loop.investigate, tools=agent_tools)),
    "training": Skill("training", "Review training signals and practice scores. " + agent_reviews.ROLE,
                      tuple(agent_reviews.TRAINING), agent_reviews.training, agent_reviews.tools, _REVIEWS),
    "evaluation": Skill("evaluation", "Review regression outcomes and tool errors. " + agent_reviews.ROLE,
                        tuple(agent_reviews.EVALUATION), agent_reviews.evaluation, agent_reviews.tools, _REVIEWS),
}


def capabilities():
    return [dict(name=skill.name, tools=list(skill.permissions), readOnly=True, limits=agent_loop.LIMITS.copy())
            for skill in _SKILLS.values()]


def _specialist(run):
    if isinstance(run, str):
        if run == "research":
            return "research"
        if re.fullmatch("example|benchmark-[0-9a-f]{32}", run):
            return "inference"
        if re.fullmatch(r"training:(example|run-\d{4,})", run):
            return "training"
        if run.startswith("evaluation:"):
            version = run.removeprefix("evaluation:")
            if traces.field(version, 40, "a regression version") == version:
                return "evaluation"
    raise Problem("Choose a saved investigation source.")


def _destination(target, model, profile):
    """Show the resolved destination without URL secrets, command arguments or file paths."""
    origin = None
    if address := target.get("address"):
        try:
            url = urlsplit(address)
            if url.scheme not in ("https", "http") or not url.hostname:
                raise ValueError
            host = f"[{url.hostname}]" if ":" in url.hostname else url.hostname
            origin = f"{url.scheme}://{host}" + (f":{url.port}" if url.port else "")
        except ValueError:
            raise Problem("Check the address of this model server.") from None
    return dict(name=target["name"], kind="server" if origin else "program", origin=origin,
                model=model or target.get("model"), profile=profile.name if profile else None)


def _recipient(agent, model, effort, account, target):
    agents.session_target(agent, model, effort, account)
    # Resolve the chat's explicit selection for preview and restore. At dispatch
    # verify the actual pinned profile inside agents.ask, including its identity.
    profile = agents.active_profile(agent) if account is None or target is not None else agent_accounts.get(agent, account)
    target = target or agents.wanted(agent, model, effort)
    if target.get("own") and "program" in target and model:
        raise Problem("This custom command uses its own model. Choose the default model.")
    if target.get("address") and not (model or target.get("model")):
        raise Problem("Choose a model for this investigation before reviewing the request.")
    if account is not None and (not profile or profile.id != account):
        raise Problem("The selected account changed. Check the recipient.", "account_changed")
    # Bind the configured endpoint or custom command, never the contents of a credential.
    config = [target.get(key) for key in ("name", "program", "commandStamp", "address", "style", "model", "key")]
    identity = digest([config, team_runtime.binding(profile) if profile else None])
    return identity, _destination(target, model, profile)


@dataclass(frozen=True)
class AgentManager:
    run: str
    project: str | None
    skill: Skill

    @classmethod
    def open(cls, run, project):
        name = _specialist(run)
        if name == "research":
            if project is not None:
                raise Problem("Research investigations belong to the shared library.")
        elif project is not None or run not in ("example", "training:example"):
            if (not isinstance(project, str | Path) or str(project) not in projects.known()
                    or not Path(project).is_absolute() or Path(project).is_symlink()):
                raise Problem("Open the project containing this source.", "not_found")
            project = str(project)
        return cls(run, project, _SKILLS[name])

    def preview(self, id, question, agent, model, effort, account, *, selection=None, target=None):
        platforms.require_training()
        if (selection is not None) != (self.skill.name == "research"):
            raise Problem("Use the research preview to choose passages.")
        question = traces.field(question, 500 if selection is not None else 1200, "an investigation question", multiline=True)
        if CREDENTIAL.search(question):
            raise Problem("Remove possible credentials before investigating.")
        identity, recipient = _recipient(agent, model, effort, account, target)
        snapshot = self.skill.snapshot(selection) if selection is not None else self.skill.snapshot(self.run, self.project)
        try:
            allowed = self.skill.available(snapshot)
        except ValueError:
            raise Problem("The specialist requested an unavailable tool.", "not_ready") from None
        packet = dict(id=id, specialist=self.skill.name, recipient=recipient, snapshot=snapshot,
                      tools=allowed, limits=agent_loop.LIMITS.copy())
        stamp = digest(["investigation-v2", str(home()), self.project, self.run, question, agent, model, effort, account,
                        identity, selection, self.skill.role, packet])
        return dict(packet, stamp=stamp)

    def resume_preview(self, row, selection, original, now):
        remaining = control.Budget.remaining(row, now)
        if not remaining.permits_resume(row):
            raise Problem("This investigation cannot continue. Review a new investigation.", "not_ready")
        packet = self.approved(row, selection, original)
        # Bind the deadline and checkpoint, never the ticking countdown.
        receipt = digest(["continue-v1", original, row])
        return dict(packet, stamp=receipt, question=row["question"], attempt=row["attempt"],
                    uncertain=control.uncertain(row), remaining=remaining.public())

    def approved(self, row, selection, stamp, target=None):
        try:
            packet = self.preview(row["id"], row["question"], row["agent"], row["model"], row["effort"], row["account"],
                                  selection=selection, target=target)
        except Problem as exc:
            raise Problem(CHANGED, "changed") from exc
        if packet["stamp"] != stamp or row["limits"] != packet["limits"] or row["specialist"] != self.skill.name:
            raise Problem(CHANGED, "changed")
        return packet

    def invoke(self, row, packet, **callbacks):
        # The same projection supplies both the review screen and the runtime registry.
        return self.skill.investigate(row, packet["snapshot"], approved_tools=packet["tools"], **callbacks)

    def history(self, rows):
        return [memory.recall(self.checked(row)) for row in rows]

    def checked(self, row):
        if self.skill.name == "research" and row["state"] == "done":
            return research_investigation.checked(row)
        return row

    def ask(self, row, prompt, schema, *, check, reserve, seconds):
        return agents.ask(row["agent"], prompt, schema, model=row["model"], effort=row["effort"], role=self.skill.role,
                          keep_out=[home(), projects.place(), *projects.known()], check=check, before_send=reserve,
                          account=row["account"], seconds=seconds,
                          use="research" if self.skill.name == "research" else "analysis")["answer"]
