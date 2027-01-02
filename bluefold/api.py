"""Every call of Yoomi, for the command line, the window and your own scripts. Described in docs/api.md.

The training engine's calls are here under their own names. Everything in and out is plain JSON, nothing is printed,
and what cannot be done raises Problem.
"""

import datetime
import sys
import tempfile
from pathlib import Path

from . import __version__
from . import agent_accounts as _accounts
from . import agent_login as _login
from . import agents as _agents
from . import begin as _begin
from . import catalog as _catalog
from . import choices as _choices
from . import computers as _computers
from . import endpoint as _endpoint
from . import evals as _evals  # noqa: F401 - adds its readers to the engine's
from . import iterations as _iterations
from . import logs as _logs
from . import model_servers as _model_servers
from . import paper_agent as _paper_agent
from . import papers as _papers
from . import platforms as _platforms
from . import projects as _projects
from . import reading as _reading
from . import spent as _spent
from . import traces as _traces
from .agent_capture import (
    agent_capture,
    capture_preview,
    receive_agent_traces,
    run_agent_capture,
    stop_agent_capture,
)
from .agent_checks import (
    agent_check_options,
    agent_check_preview,
    run_agent_check,
    stop_agent_check,
)
from .agent_discovery import inspect_agent_project, setup_preview, suggest_setup
from .agent_routing import agent_routing, recommend_agent, set_agent_routing
from .agent_runs import (
    agent_capabilities,
    agent_memory,
    agent_run_status,
    agent_session_events,
    delete_agent_run,
    latest_agent_run,
    list_agent_sessions,
    list_research_runs,
    preview_agent_resume,
    preview_agent_run,
    preview_research_run,
    resume_agent_run,
    start_agent_run,
    start_research_run,
    stop_agent_run,
)
from .automatic_diagnosis import automatic_diagnosis, diagnosis_groups
from .benchmark_advisor import benchmark_advisor_preview, review_benchmark
from .benchmark_example import benchmark_example
from .benchmarks import (
    benchmark_case,
    benchmark_options,
    benchmark_preview,
    benchmark_result,
    cancel_benchmark,
    recent_benchmarks,
    remove_benchmark,
    review_optimization,
    run_benchmark,
)
from .code_edits import (
    apply_code,
    check_code,
    code_file,
    code_preview,
    code_project,
    discard_code,
    draft_code,
    run_code_tests,
    stop_code_tests,
    undo_code,
)
from .diagnosis import (
    diagnose_traces,
    diagnosis_preview,
    prompt_preview,
    run_prompt_trial,
)
from .engine import Problem
from .engine import api as engine
from .engine import hold as _hold
from .engine import job as _job
from .engine import tasks as _tasks
from .engine.api import *  # noqa: F403 - the engine's calls are part of this list
from .engine.api import call
from .engine.models import find_model
from .engine.project import Project
from .experiments import experiment_preview, run_experiment
from .flow_advisor import flow_agent_preview, review_flow
from .goal_experiments import (
    goal_experiment_example,
    preview_goal_experiment,
    run_goal_experiment,
)
from .goal_routing import route_example, run_routing
from .goal_training import (
    goal_training_example,
    goal_training_model,
    goal_training_result,
    goal_training_runs,
    preview_goal_training,
    start_goal_training,
)
from .gpu_hardware import gpu_architectures
from .home_agent import (
    ask_home_agent,
    home_agent_preview,
    home_agent_status,
    stop_home_agent,
)
from .home_chats import (
    copy_home_chat,
    delete_home_chat,
    delete_home_draft,
    favorite_home_chat,
    home_chat,
    list_home_chats,
    list_home_drafts,
    rate_home_turn,
    rename_home_chat,
    save_home_draft,
)
from .inference_experiments import (
    inference_comparison,
    inference_preview,
    inference_versions,
    save_inference_comparison,
)
from .inference_live import (
    inference_live_options,
    inference_live_preview,
    inference_live_sample,
    start_inference_live,
    stop_inference_live,
)
from .inference_range import (
    inference_range,
    inference_range_import,
    inference_range_preview,
)
from .investigation import (
    inference_sources_for_capture,
    observation_history,
    training_sources_for_log,
    verification_plan,
)
from .metric_advisor import review_metric_diagnosis
from .notification_center import (
    check_announcements,
    dismiss_notification,
    mark_notifications_read,
    notification_inbox,
    send_notification,
)
from .optimization import (
    harness_optimization_options,
    harness_optimization_preview,
    save_harness_optimization,
)
from .optimization_agent import draft_harness, harness_draft_preview
from .preferences import client_preferences, set_client_preferences
from .profile_reader import profile_reader_preview, read_profile
from .project_experiments import organize_experiment, project_experiments
from .project_overview import (
    import_project,
    project_file,
    project_import_preview,
    project_overview,
    project_review_preview,
    review_project,
)
from .project_reports import project_report
from .project_runner import (
    project_run_preview,
    project_run_status,
    start_project_run,
    stop_project_run,
)
from .prompt_draft import draft_preview, draft_prompt
from .reading_analysis import reading_analysis
from .reading_annotations import (
    reading_annotations,
    remove_reading_annotation,
    save_reading_annotation,
)
from .reading_experiments import (
    preview_reading_experiment,
    reading_method_history,
    save_reading_experiment,
)
from .reading_inference import (
    preview_reading_inference,
    reading_inference_options,
    review_reading_inference,
    save_reading_inference,
)
from .reading_loop import preview_reading_loop, run_reading_loop
from .reading_outcomes import reading_outcome
from .reading_planner import reading_plan
from .reading_proposal import (
    advise_reading_plan,
    explain_reading_outcome,
    propose_reading_change,
)
from .reading_retry import (
    preview_reading_retry,
    reading_retry_options,
    save_reading_retry,
)
from .reading_retry_loop import (
    preview_reading_retry_loop,
    reading_retry_results,
    run_reading_retry_loop,
)
from .reading_reuse import reading_methods, remove_reading_method, share_reading_method
from .reading_suggestions import reading_issues, reading_suggestions
from .reading_training import (
    draft_reading_training,
    preview_reading_training,
    reading_training_options,
    reading_training_source,
)
from .reading_view import dismiss_reading_item, keep_reading_view, reading_view
from .refund_demo import try_refund_fix
from .remote_jobs import remote_jobs
from .replay import replay_case, replay_options
from .reproduction import (
    remove_reproduction,
    reproduction_preview,
    reproduction_result,
    run_reproduction,
)
from .research_answers import (
    remove_research_answer,
    research_answer,
    research_answer_detail,
    research_answer_preview,
    research_answers,
)
from .research_context import (
    link_research_case,
    rate_research_source,
    research_cases,
    research_recommendations,
)
from .research_questions import (
    add_research_excerpt,
    link_research_report,
    remove_research_excerpt,
    remove_research_question,
    research_question,
    research_questions,
    save_research_question,
)
from .research_search import search_research
from .research_trials import (
    research_trial_preview,
    research_trials,
    run_research_trials,
    stop_research_trials,
)
from .routing_evaluation import (
    agent_routing_example,
    agent_routing_preview,
    evaluate_agent_routing,
    routing_evaluation_status,
    run_routing_evaluation,
    stop_routing_evaluation,
)
from .studies import (
    remove_research_report,
    research_brief,
    research_plan,
    research_report,
    research_reports,
    research_sources,
    review_research_finding,
)
from .study_drafts import (
    remove_research_draft,
    research_draft,
    research_drafts,
    research_source,
    save_research_draft,
)
from .team import (
    archive_team,
    save_team_file,
    start_team,
    team_activity,
    team_check_history,
    team_context,
    team_control,
    team_diff,
    team_file,
    team_files,
    team_list,
    team_manager_control,
    team_patch,
    team_status,
    team_terminal,
)
from .team_evidence import team_evidence
from .team_explore import ask_project, project_question_preview
from .team_loop import keep_team_trial, start_team_loop
from .team_memory import team_memory, team_memory_action
from .team_plan import team_models, team_plan, team_preview, team_refine
from .team_trials import team_loop_preview, team_settings
from .tool_inventory import tool_inventory, tool_support
from .training_adapter import training_adapter
from .training_audit import review_training_data, training_data_audit
from .training_comparison import training_comparison_case, training_comparison_example
from .training_fetch import training_fetch, training_hub_files
from .training_loop import start_training_loop, training_loop_preview
from .training_optimization import draft_training_optimization, training_optimization
from .training_preparation import (
    prepare_training_data,
    preview_training_preparation,
    suggest_training_mapping,
    training_inventory,
)
from .training_recipe import training_recipe
from .training_reviews import (
    record_training_review,
    training_comparison,
    training_review,
)
from .training_rollouts import training_reward_columns, training_rollouts
from .training_sources import training_source
from .training_sweep import (
    draft_training_sweep,
    recommend_training_trial,
    training_sweep,
)
from .training_tracker import training_tracker
from .training_workflow import (
    draft_training_trial,
    review_training,
    training_log,
    training_workflow,
)
from .trial_search import suggest_trial
from .usage import usage_overview
from .version_reviews import compare_versions, version_review
from .workflows import run_workflow, workflow_preview, workflow_stability, workflows
from .zotero import zotero_library

__all__ = [
    "agent_capabilities", "agent_memory", "agent_session_events", "list_agent_sessions", "preview_agent_resume", "resume_agent_run",
    "agent_run_status", "delete_agent_run", "latest_agent_run", "preview_agent_run", "start_agent_run", "stop_agent_run",
    "project_run_preview", "project_run_status", "start_project_run", "stop_project_run",
    "ask_project", "project_question_preview", "team_activity",
    "team_evidence", "team_memory", "team_memory_action", "team_settings", "team_loop_preview", "start_team_loop", "keep_team_trial",
    "archive_team", "save_team_file", "start_team", "team_check_history", "team_context", "team_control", "team_manager_control", "team_diff", "team_file",
    "team_files", "team_list", "team_models", "team_patch", "team_status", "team_terminal", "team_plan", "team_preview", "team_refine",
    "import_project", "project_import_preview", "project_overview", "project_file", "project_review_preview", "review_project",
    "compare_versions", "version_review",
    "project_experiments", "project_report", "organize_experiment", "inference_versions", "inference_preview", "inference_comparison", "save_inference_comparison",
    "flow_agent_preview", "review_flow", "home_agent_preview", "ask_home_agent", "home_agent_status", "stop_home_agent",
    "copy_home_chat", "favorite_home_chat", "save_home_draft", "list_home_drafts", "delete_home_draft",
    "list_home_chats", "home_chat", "rename_home_chat", "delete_home_chat",
    "gpu_architectures", "review_metric_diagnosis", "inference_live_options", "inference_live_preview", "start_inference_live", "inference_live_sample", "stop_inference_live",
    "benchmark_advisor_preview", "review_benchmark", "benchmark_example", "benchmark_options", "benchmark_preview", "run_benchmark", "benchmark_result", "benchmark_case", "cancel_benchmark", "remove_benchmark", "recent_benchmarks", "review_optimization",
    "tool_inventory", "tool_support", "training_reward_columns", "inference_range", "inference_range_import", "inference_range_preview",
    "remote_jobs", "zotero_library", "training_adapter", "training_tracker", "profile_reader_preview", "read_profile", "suggest_trial",
    "training_recipe", "training_inventory", "suggest_training_mapping", "preview_training_preparation", "prepare_training_data",
    "training_loop_preview", "start_training_loop",
    "training_sweep", "recommend_training_trial", "draft_training_sweep",
    "training_source", "training_fetch", "training_hub_files",
    "review_training_data", "training_data_audit", "training_comparison", "training_comparison_case", "training_comparison_example", "record_training_review", "training_review",
    "inference_sources_for_capture", "training_sources_for_log", "observation_history", "verification_plan",
    "training_log", "training_rollouts", "training_workflow", "review_training", "draft_training_trial", "training_optimization", "draft_training_optimization",
    "agent_check_options", "agent_check_preview", "run_agent_check", "stop_agent_check",
    "inspect_agent_project", "setup_preview", "suggest_setup", "capture_preview", "run_agent_capture", "agent_capture", "stop_agent_capture", "receive_agent_traces",
    "check_code", "run_code_tests", "stop_code_tests",
    "code_project", "code_file", "code_preview", "draft_code", "discard_code", "apply_code", "undo_code",
    "harness_optimization_options", "harness_optimization_preview", "save_harness_optimization", "harness_draft_preview", "draft_harness",
    "replay_options", "replay_case", "reproduction_preview", "run_reproduction", "reproduction_result", "remove_reproduction",
    "try_refund_fix", "workflows", "workflow_preview", "run_workflow", "workflow_stability",
    "client_preferences", "set_client_preferences", "reading_view", "keep_reading_view", "dismiss_reading_item",
    "notification_inbox", "check_announcements", "send_notification", "mark_notifications_read", "dismiss_notification",
    "agent_routing_example", "agent_routing_preview", "evaluate_agent_routing", "run_routing_evaluation", "routing_evaluation_status", "stop_routing_evaluation",
    "agent_routing", "set_agent_routing", "recommend_agent", "rate_home_turn",
    "agent_preference", "set_agent_preference", "usage_overview", "add_model_server", "forget_model_server", "model_servers",
    "agent_accounts", "add_agent_account", "forget_agent_account", "switch_agent_account", "set_agent_auto_switch",
    "chatgpt_login", "chatgpt_sign_out", "agent_session",
    "start_agent_login", "agent_login_status", "cancel_agent_login",
    "steer_agent", "steering_status", "stop_agent_turn",
    "list_research_runs", "preview_research_run", "start_research_run",
    "search_research", "research_answer_preview", "research_answer", "research_answers", "research_answer_detail", "remove_research_answer",
    "research_recommendations", "rate_research_source", "research_cases", "link_research_case",
    "research_trial_preview", "research_trials", "run_research_trials", "stop_research_trials",
    "research_questions", "research_question", "save_research_question", "remove_research_question",
    "add_research_excerpt", "remove_research_excerpt", "link_research_report",
    "research_plan", "research_sources", "research_brief", "research_reports", "research_report", "remove_research_report",
    "review_research_finding", "research_source", "save_research_draft", "research_drafts", "research_draft", "remove_research_draft",
    "paper_query", "search_papers", "lookup_paper", "recommend_papers", "save_papers", "paper_library", "update_paper", "remove_paper", "download_paper", "read_paper",
    "download_pdf", "keep_place", "keep_reading_place", "ask_reading_passage", "reading_list", "refresh_reading_list",
    "reading_annotations", "save_reading_annotation", "remove_reading_annotation",
    "preview_reading_experiment", "propose_reading_change", "save_reading_experiment",
    "reading_method_history", "reading_retry_options", "preview_reading_retry", "save_reading_retry",
    "reading_analysis", "reading_methods", "share_reading_method", "remove_reading_method",
    "reading_plan", "advise_reading_plan", "reading_outcome", "explain_reading_outcome",
    "preview_reading_loop", "run_reading_loop",
    "preview_reading_retry_loop", "run_reading_retry_loop", "reading_retry_results",
    "reading_issues", "reading_suggestions",
    "reading_inference_options", "preview_reading_inference", "save_reading_inference", "review_reading_inference",
    "reading_training_options", "preview_reading_training", "draft_reading_training", "reading_training_source",
    "read_post", "save_post", "saved_posts", "update_post", "remove_post",
    "train_agent_classifier", "auto_improve_agent", "agent_failure_analysis", "import_agent_run", "agent_efficiency", "case_contrast", "decision_report", "agent_scorecard", "trace_reliability", "plan_trace_change", "research_experiments", "record_iteration", "iterations", "delete_iteration",
    "automatic_diagnosis", "diagnosis_groups", "diagnosis_preview", "diagnose_traces", "prompt_preview", "run_prompt_trial",
    "goal_training_example", "goal_training_model", "goal_training_result", "goal_training_runs", "preview_goal_training", "start_goal_training",
    "goal_experiment_example", "preview_goal_experiment", "run_goal_experiment",
    "route_example", "run_routing",
    "draft_preview", "draft_prompt", "experiment_preview", "run_experiment", "prompt_experiments", "experiment_result",
    "discover_sessions", "preview_session", "import_sessions", "link_trace",
    "preview_trace", "import_trace", "poll_trace", "save_trace_snapshot", "traces", "monitor_insights", "trace", "example_traces", "remove_trace", "label_trace", "trace_message", "review_trace", "compare_traces", "regression_suite", "regression_memory", "score_traces", "trace_training_data",
    *engine.__all__, "add_computer", "agent_choices", "agent_questions", "agents", "begin", "carry_on", "computers", "endpoint", "find_file", "forget_computer", "forget_project", "improve", "improvements", "keep_log", "look_at_computer", "make_project", "merge", "merged", "message_to_agent",
    "open_project", "pack", "platform", "local_training_active", "projects", "read_log", "sample", "sent_to_agent", "split", "test_agent", "unpack", "verdict", "verdicts", "write_log",
]  # fmt: skip


def version():
    return __version__


def platform():
    """The operating system hosting the API. WSL uses the Linux backend."""
    return {"win32": "windows", "darwin": "macos"}.get(sys.platform, sys.platform)


@call
def local_training_active():
    """Check the training lock across projects without exposing run or project details."""
    return (_hold.holder() or {}).get("kind") == "run"


# Projects


@call
def projects():
    """The project folders Yoomi has opened, the last one first."""
    return _projects.listing()


@call
def open_project(folder=None):
    """Remember this folder as a project. Without one: the last project, or null."""
    return _projects.current(folder)


@call
def make_project(name):
    """A new empty project in ~/Yoomi."""
    return _projects.make(name)


@call
def forget_project(folder):
    return _projects.forget(folder)


@call
def sample():
    """Files, base model, system prompt and settings of the bundled sample, ready for `begin`."""
    return _begin.sample()


@call
def begin(project, files, tool, method="sft", model=None, revision=None, system="", settings=None, note="", on=None, go=True, audit_stamp=None):
    """Task. Installs the tool and downloads the base model if they are missing, then makes the run and starts it."""
    _platforms.require_training()
    return _begin.start(project, files, tool, method, model, revision, system, settings, note, on, go, audit_stamp)


@call
def find_file(path):
    """The full path of a file on this computer. ~ is your home folder."""
    file = Path(path).expanduser().absolute()
    if not file.is_file():
        raise Problem(f"File not found: {file}", "not_found")
    return dict(path=str(file), name=file.name)


@call
def split(project, file, method="sft"):
    """One file of examples, in any of the common formats, as the three files a run needs. The file itself is not changed."""
    from . import convert

    return convert.split(project, file, method)


# Tools


@call
def tools():
    """Every tool Yoomi knows: what it does with it (`label`, `how`, `connect`), what was tried (`tested`), and whether it is installed."""
    return _catalog.listing()


# Without internet


@call
def pack(folder, tools=(), models=()):
    """Task. A new folder with Yoomi, these tools and these models, for a computer of the same kind without internet."""
    _platforms.require_training()
    from . import kit

    return kit.pack(folder, tools, models)


@call
def unpack(folder):
    """Task. Installs the tools and models of such a folder. Downloads nothing."""
    _platforms.require_training()
    from . import kit

    return kit.unpack(folder)


# Runs. `on` is the name of a computer of your own, see computers.py. Without it, everything happens here.


@call
def create_run(project, train, practice, test=None, tool="trl", method="sft", model=None, revision=None, model_dir=None, chat_template=None, device=None, on=None, thinking=False, **options):
    """As in the engine. With `on`, the job is made for that computer, and the base model need not be on this one. A model that is here only once needs no revision."""
    _platforms.require_training()
    if model and not revision and not model_dir and not on:
        here = [m["revision"] for m in engine.models() if m["name"] == model]
        if not here:
            raise Problem(f"{model} is not on this computer. Download it first: yoomi models download {model} --yes", "not_found")
        if len(here) > 1:
            raise Problem(f"{model} is here {len(here)} times. Say which one, with its revision: {', '.join(here)}")
        revision = here[0]
    with tempfile.TemporaryDirectory(prefix="bluefold-") as place:
        if on:
            device = device or (None if _computers.exports(tool) else _computers.device(on))
            if model and not model_dir and not chat_template and (not revision or not find_model(model, revision)[2]):
                if method == "dpo" and tool == "trl":
                    raise Problem("TRL takes the chat template for DPO from the base model, so the model has to be on this computer as well. Download it first, or choose LlamaFactory or ms-swift", "not_found")
                model, revision, text = _computers.template(model, revision, thinking)
                chat_template = Path(place) / "chat_template.jinja"
                chat_template.write_text(text, encoding="utf-8")
        return engine.create_run(project, train, practice, test, tool, method, model=model, revision=revision, model_dir=model_dir, chat_template=chat_template, device=device, thinking=thinking, **options)


@call
def settings(tool, method, rows=None):
    """As in the engine. With the number of training rows, `usual` of `epochs` is how many times a run goes through them if nobody says."""
    found = engine.settings(tool, method)
    return [dict(s, usual=_job.passes(rows, method)) if rows and s["name"] == "epochs" else s for s in found]


@call
def runs(project):
    return _computers.shown(Project(project), engine.runs(project))


@call
def run(project, run):
    return _computers.shown(Project(project), [engine.run(project, run)])[0]


@call
def metrics(project, run, after=0):
    p = Project(project)
    if engine.run(project, run)["state"] == "ready" and _computers.where(p, run):
        rows = _computers.numbers(p, run)
        return dict(rows=rows[after:], next=max(after, len(rows)))
    return engine.metrics(project, run, after)


@call
def start(project, run, on=None):
    _platforms.require_training()
    p = Project(project)
    if on:
        _computers.start(p, run, on)
        return globals()["run"](project, run)
    if _computers.where(p, run) and _computers.going(p, run):
        raise Problem(f"{run} is already going on", "not_ready")
    return {**engine.start(project, run), "computer": None}


@call
def stop(project, run):
    _platforms.require_training()
    p = Project(project)
    if _computers.where(p, run) and _computers.going(p, run):
        _computers.stop(p, run)
    else:
        engine.stop(project, run)
    return globals()["run"](project, run)


@call
def set_time_limit(project, run, minutes):
    p = Project(project)
    if _computers.where(p, run) and _computers.going(p, run):
        raise Problem(f"The time limit of {run} was sent along with it and cannot be changed any more", "not_ready")
    engine.set_time_limit(project, run, minutes)
    return globals()["run"](project, run)


@call
def answer(project, run, part="practice", base=False):
    """Test questions of a run from another computer are answered there, before and after training in one task."""
    _platforms.require_training()
    p = Project(project)
    if part == "test" and _computers.where(p, run):
        return _computers.answer_test(p, run)
    return engine.answer(project, run, part, base)


@call
def cancel(id):
    """A run on another computer is ended there as well, and what it did so far is brought back."""
    task = engine.task(id)
    if task["kind"] == "away" and task["state"] not in _tasks.ENDED and "train" in task["about"]["steps"]:
        return _computers.stop(Project(task["about"]["project"]), task["about"]["run"])
    return engine.cancel(id)


# Computers of your own


@call
def computers():
    """The computers you added, as they were when Yoomi last looked."""
    return _computers.listing()


@call
def add_computer(name, host):
    _platforms.require_training()
    return _computers.add(name, host)


@call
def look_at_computer(name):
    _platforms.require_training()
    return _computers.look(name)


@call
def forget_computer(name):
    return _computers.forget(name)


# Logs of other tools


@call
def read_log(path, tags=None):
    """What a file or a folder with logs holds: TensorBoard, MLflow, Trackio, trainer_state.json, lines of JSON, or CSV.
    `{path, kind, tags, shown, runs: [{name, steps, updatedAt, numbers}], series: {tag: {run: [[step, value], …]}}}`, with the points of `tags`, or of the first six."""
    return _logs.show(path, tags)


@call
def keep_log(project, path, run=None, adapter=None, name=""):
    """A new run in this project from one of the runs in such a log. `adapter` is the folder with the trained part, if you have it."""
    return _logs.keep(project, path, run, adapter, name)


@call
def write_log(project, run, folder=None):
    """This run as a TensorBoard file, by default in the project's folder tensorboard/. Most tools that show runs can read it."""
    p = Project(project)
    about = engine.run(project, run)
    rows = globals()["metrics"](project, run)["rows"]
    if not rows:
        raise Problem(f"{run} has no numbers yet", "not_ready")
    place = Path(folder).expanduser().absolute() if folder else p.root.resolve() / "tensorboard"
    started = datetime.datetime.fromisoformat(about["startedAt"] or about["createdAt"]).timestamp()
    file = _logs.write_events(place / run, rows, started, "gpu/memory_gib" if about["device"] == "cuda" else "computer/memory_gib")
    return dict(folder=str(place), file=str(file), commands=_logs.commands(place))


# The finished model


@call
def merge(project, run):
    """Task. The base model and what was trained on it as one model in the project's models/, for Ollama, vLLM and others."""
    _platforms.require_training()
    from . import merge as m

    return m.begin(project, run)


@call
def merged(project, run):
    """That model, once it is made, and the command that starts it in each program. Null before."""
    from . import merge as m

    return m.shown(project, run)


@call
def endpoint(project, run):
    """Where other tools on this computer can question this run, in OpenAI's format, and how each finds it: `{address, key, model, before, commands}`.
    `address` is null while the window is closed: the window's server answers."""
    return _endpoint.info(project, run)


# Agents


@call
def agent_preference():
    return _agents.preference()


@call
def set_agent_preference(agent, model=None, effort=None):
    return _agents.set_preference(agent, model, effort)


@call
def model_servers():
    """Saved remote model profiles without contacting any provider."""
    return [_agents.show_server(id, a) for id, a in _model_servers.agents().items()]


@call
def add_model_server(name, address, model, key_env=None):
    """Save an OpenAI-compatible inference endpoint. Only the environment variable name is stored."""
    return _agents.add_server(name, address, model, key_env)


@call
def forget_model_server(agent):
    """Remove one managed profile by agent ID. This leaves the server and agents.json alone."""
    return _agents.forget_server(agent)


@call
def agents(agent=None):
    """Who can plan runs. Give an agent ID to check just that agent."""
    if agent is None:
        return _agents.listing()
    if not isinstance(agent, str):
        raise Problem("Choose an agent by ID")
    return [_agents.look(agent)]


@call
def agent_accounts(agent, refresh=False):
    """Named CLI profiles. Only explicit refresh checks each one's sign-in."""
    if refresh is True:
        _platforms.require_training()
    return _agents.accounts(_accounts.listing(agent), refresh is True)


@call
def agent_session(agent, account=None, refresh="old"):
    """Check a chat recipient without changing the active account or sending a prompt."""
    _platforms.require_training()
    _agents.session_target(agent, account=account)
    if refresh not in (None, "old", "usage", "all"):
        raise Problem("Choose what to refresh.")
    profile = _accounts.get(agent, account) if account is not None else None
    with _agents.account_scope(agent, profile=profile) as selected:
        row = _agents.look(agent)
        ready = row["installed"] and (row["signedIn"] is True if selected else row["signedIn"] is not False)
        # Server discovery already returned the catalog. Reuse it for this session.
        if row.get("kind") == "server" and not row.get("chatgpt"):
            models = [_choices.model(name) for name in row["models"] or []]
            catalog = dict(_choices.NOTHING, agent=agent, models=models)
        else:
            catalog = _choices.look(agent, refresh) if ready else None
        return dict(agent=row, choices=catalog)


@call
def chatgpt_login(action="status", account=None):
    from . import chatgpt

    return chatgpt.login(action, account)


@call
def chatgpt_sign_out(account):
    from . import chatgpt

    return chatgpt.sign_out(account)


@call
def start_agent_login(agent, account):
    """Launch browser authorization for a saved Claude Code profile."""
    _platforms.require_training()
    return _login.start(agent, account)


@call
def agent_login_status(id):
    """Check a browser sign-in operation, without exposing any CLI output."""
    return _login.status(id)


@call
def cancel_agent_login(id):
    """Stop waiting for browser authorization. This never signs out a user."""
    return _login.status(id, cancel=True)


@call
def add_agent_account(agent, name, directory=None):
    _platforms.require_training()
    return _agents.accounts(_accounts.add(agent, name, directory))


@call
def switch_agent_account(agent, account):
    _platforms.require_training()
    return _agents.accounts(_accounts.select(agent, account))


@call
def forget_agent_account(agent, account):
    _platforms.require_training()
    profile = _accounts.get(agent, account)
    if _login.pending(profile):
        raise Problem("Finish or cancel sign-in before forgetting this account.", "busy")
    state = _accounts.forget(agent, account)
    with _agents.account_scope(agent, profile=profile):
        _choices.forget(agent)
    return _agents.accounts(state)


@call
def set_agent_auto_switch(agent, enabled):
    _platforms.require_training()
    return _agents.accounts(_accounts.set_auto(agent, enabled))


@call
def steer_agent(request_id, text):
    """Send an additional instruction to this running turn only."""
    from . import steering

    return steering.steer(request_id, text)


@call
def steering_status(request_id):
    from . import steering

    return steering.status(request_id)


@call
def stop_agent_turn(request_id):
    from . import steering

    return steering.cancel(request_id)


@call
def agent_choices(agent, refresh=None):
    """Its models, how hard each can think, and how much of your plan is used. What it said last, or null, and nothing is started.
    `refresh` asks its program, which takes some seconds: "old" for what is no longer new, "usage" for the usage, "all" for the models as well."""
    if refresh:
        _platforms.require_training()
    return _choices.for_window(agent, refresh)


@call
def agent_questions(days=30):
    """What Yoomi itself asked every agent in these days, with the tokens: together, for each model, and for what it was."""
    return _spent.totals(days)


@call
def test_agent(agent, model=None, effort=None):
    _platforms.require_training()
    return _agents.test(agent, model, effort)


@call
def improve(project, run, agent="fixed", runs=3, minutes=60, goal="", examples=0, model=None, on=None, effort=None):
    """Task. Up to `runs` new runs like `run`, planned by an agent, or by the fixed plan, which has no AI and needs no internet.
    `examples` also sends an agent that many practice questions."""
    _platforms.require_training()
    from . import improve as i

    return i.start(project, run, agent, runs, minutes, goal, examples, model, on, effort)


@call
def carry_on(project, id):
    """Task. An improvement that was interrupted or stopped, from the round it was in."""
    _platforms.require_training()
    from . import improve as i

    return i.carry_on(project, id)


@call
def message_to_agent(project, run, runs=3, minutes=60, goal="", examples=0):
    """The first message `improve` would send, word for word. Nothing is sent."""
    from . import improve as i

    return i.message(Project(project), run, runs, minutes, goal, examples)


@call
def improvements(project):
    from . import improve as i

    return i.sessions(project)


@call
def sent_to_agent(project, id, round):
    from . import improve as i

    return i.sent(project, id, round)


# The last check


@call
def verdict(project, run):
    """Task. Uses the test questions of this run, once, and says better, worse or uncertain."""
    _platforms.require_training()
    from . import verdict as v

    return v.start(project, run)


@call
def verdicts(project):
    from . import verdict as v

    return v.listing(project)


# Agent evaluation. Raw files are parsed before any project write.


@call
def discover_sessions(provider, project=None):
    """List local session metadata, marking snapshots saved in this project."""
    from .connect import discover

    return discover(provider, project)


@call
def preview_session(provider, session):
    """Read the selected local snapshot without creating a trace."""
    from .session_discovery import load_session

    return _preview_steps(load_session(provider, session))


@call
def import_sessions(provider, sessions, version="Local", project=None, new_project=None, name=None, baseline=None, observed=""):
    """Import structural traces from one source project into one local destination."""
    from .connect import import_selected

    return import_selected(provider, sessions, version, project, new_project, name, baseline, observed)


@call
def link_trace(project, id, revision, baseline, observed="", version=None):
    """Match one imported runtime trace to an explicitly selected regression case."""
    from .connect import link_saved

    return link_saved(project, id, revision, baseline, observed, version)


def _preview_steps(parsed):
    # Matching links and request counters stay in the reader until the user imports.
    return {key: value for key, value in parsed.items() if key != "harness"}


@call
def preview_trace(text):
    from .trace_readers import parse_trace

    return _preview_steps(parse_trace(text))


@call
def import_trace(project, text, name, version):
    from .trace_readers import parse_trace

    return _traces.save(project, parse_trace(text), name, version)


@call
def poll_trace(path, previous=None, project=None):
    from .trace_watch import poll

    result = poll(project, path, previous)
    if result["trace"]:
        result["trace"] = _preview_steps(result["trace"])
    return result


@call
def save_trace_snapshot(project, path, cursor, name, version):
    from .trace_watch import poll

    snapshot = poll(project, path)
    if not snapshot["trace"] or snapshot["cursor"] != cursor:
        raise Problem("This log changed. Review the current snapshot and try again.", "not_ready")
    return _traces.save(project, snapshot["trace"], name, version)


@call
def traces(project, include_decisions=False):
    rows = _traces.listing(project)
    if include_decisions and rows:
        from .agent_run import mark_reviewed

        mark_reviewed(rows, _iterations.listing(project))
    return rows


@call
def prompt_experiments(project, source):
    """List locally saved paired experiments for a case without loading the answers."""
    from .experiment_results import listing

    return listing(project, source)


@call
def experiment_result(project, id):
    """Load a saved experiment and verify the identity of every result."""
    from .experiment_results import result

    return result(project, id)


@call
def monitor_insights(project, selection=None):
    """Summarize up to 100 selected records in one local read snapshot."""
    from .insights import report

    return report(project, selection)


@call
def trace(project, id):
    return _traces.get(project, id)


@call
def example_traces(project):
    return _traces.examples(project)


@call
def remove_trace(project, id, revision):
    return _traces.remove(project, id, revision)


@call
def label_trace(project, id, revision, prompt, expected, actual, use):
    return _traces.label(project, id, revision, prompt, expected, actual, use)


@call
def plan_trace_change(project, id, revision, kind, note, target="", paper_id="", metric="correctness", threshold=None, report_id=None, diagnosis_stamp=None):
    """Save a change. Omit report_id to preserve its link or pass an empty string to detach it."""
    return _traces.plan_change(project, id, revision, kind, note, target, paper_id, metric, threshold, report_id, diagnosis_stamp)


@call
def research_experiments(project, report_id):
    """Read only this report’s plans and recorded decisions from one project snapshot."""
    return _traces.research_experiments(project, report_id)


@call
def record_iteration(project, id, revision, candidate_id, candidate_revision, decision, note,
                     stamp=None, deadline_ms=None, budget_usd=None, require_checks=False):
    """Save a decision and close its active plan in the same transaction."""
    return _iterations.record(project, id, revision, candidate_id, candidate_revision, decision, note,
                              stamp, deadline_ms, budget_usd, require_checks)


@call
def iterations(project):
    return _iterations.listing(project)


@call
def delete_iteration(project, id):
    return _iterations.remove(project, id)


@call
def trace_message(project, id):
    from .trace_review import preview

    return preview(trace(project, id))


@call
def review_trace(project, id, revision, agent, preview, model=None, effort=None):
    return _traces.review(project, id, revision, agent, model, preview, effort)


@call
def compare_traces(project, before, after):
    return _traces.compare(project, before, after)


@call
def agent_scorecard(project, before, after, deadline_ms=None, budget_usd=None, require_checks=False, plan_id=None, *, for_regression=False):
    """Use one snapshot for both the rates and their linked cases. Never replay an agent."""
    from . import decision_report as reviews

    if type(for_regression) is not bool:
        raise Problem("Choose whether to include regression checks.")
    return reviews.preview(project, before, after, plan_id, deadline_ms, budget_usd, require_checks, for_regression=for_regression)


@call
def decision_report(project, before, after, plan_id=None, deadline_ms=None, budget_usd=None, require_checks=False, stamp=None):
    """Prepare an aggregate Markdown report locally without sharing a task or identifier."""
    from .decision_report import report

    return report(project, before, after, plan_id, deadline_ms, budget_usd, require_checks, stamp)


@call
def trace_reliability(project, baseline, stamp, trials, k, require_checks=False):
    """Measure independent trials against the selected reference. Do not retain responses."""
    from . import repeats

    with _traces.store(project) as db:
        cases = _traces.regression(db, baseline)
        if not cases or stamp != _traces.suite_stamp(cases):
            raise Problem("The baseline changed. Load the cases again before checking trials.")
        return repeats.summarize({name: t["expected"] for name, t in cases.items()}, trials, k, require_checks, cases=cases)


@call
def import_agent_run(project, version, answers):
    """Save a labelled baseline from an agent's own results in one local transaction."""
    from .agent_run import import_run

    return import_run(project, version, answers)


@call
def train_agent_classifier(project, baseline, validation, goal=100, trials=8, max_ms=1, stamp=None, research=False, previous=None, share_memory=False, paired=False, architectures=False, experts=False, gaps=False, intent=False, routing=False, scope=False):
    """Train and benchmark local label classifiers on independent recorded inputs."""
    from yoomi.local_classifier import train

    if type(scope) is not bool or (scope and routing is not True):
        raise Problem("Enable routing limits for experts to distinguish what to keep.")
    if type(routing) is not bool or (routing and intent is not True):
        raise Problem("Enable current-request experts to learn routing limits.")
    if type(intent) is not bool or (intent and gaps is not True):
        raise Problem("Enable gap training with pair experts to focus on the current request.")
    if type(gaps) is not bool or (gaps and experts is not True):
        raise Problem("Enable pair experts to fill expert gaps.")
    if type(experts) is not bool or (experts and (research is not False or paired is not False or architectures is not False)):
        raise Problem("Train pair experts separately during initial training.")
    if type(architectures) is not bool or (architectures and (research is not False or paired is not False)):
        raise Problem("Compare architectures separately during initial training.")
    if type(paired) is not bool or (paired and research is not False):
        raise Problem("Use contrast pairs only during initial training.")
    if type(share_memory) is not bool or (share_memory and research is not True):
        raise Problem("Use local sharing only for a research run.")
    if research is True:
        from yoomi.classifier_memory import session

        with session(project):
            return train(project, baseline, validation, goal, trials, max_ms, stamp, research=True, previous=previous, share_memory=share_memory)
    return train(project, baseline, validation, goal, trials, max_ms, stamp, research=research, previous=previous, paired=paired, architectures=architectures, experts=experts, gaps=gaps, intent=intent, routing=routing, scope=scope)


@call
def agent_failure_analysis(project, version):
    """Group observed failures across the labelled suite before choosing an intervention."""
    from .auto_improve import diagnose

    with _traces.store(project) as db:
        rows = _traces.regression(db, version)
        if not rows or len(rows) > 5000:
            raise Problem("Choose a version with 1 to 5,000 labelled cases.")
        return dict(version=version, cases=len(rows), stamp=_traces.suite_stamp(rows), groups=diagnose(rows))


@call
def auto_improve_agent(project, baseline, goal=100, trials=8, validation=None, stamp=None):
    """Replay local label policies. No provider calls or writes to agent files."""
    from .auto_improve import optimize

    return optimize(project, baseline, goal=goal, trials=trials, validation=validation, stamp=stamp)


@call
def agent_efficiency(project, version, example=False):
    """Inspect one local version and propose a change without reading task text or running an agent."""
    from . import efficiency

    version = _traces.field(version, 40, "a version")
    if type(example) is not bool:
        raise Problem("Choose whether to inspect sample data")
    with _traces.store(project) as db:
        records = _traces.records(db, version=version, summaries=True)
        return efficiency.analyze(t for t in records if t["example"] == example)


@call
def case_contrast(project, id, revision):
    """Show where the same response was right on a different input in this baseline."""
    from .agent_run import contrast

    return contrast(project, id, revision)


@call
def regression_suite(project, version):
    return _traces.suite(project, version)


@call
def regression_memory(project, baseline, history):
    """Retest current and historical failures first, keeping every passing control."""
    from .regression_memory import memory

    return memory(project, baseline, history)


@call
def score_traces(project, baseline, version, stamp, answers):
    return _traces.score(project, baseline, version, stamp, answers)


@call
def trace_training_data(project, method, ids):
    return _traces.training(project, method, ids)


# Research


@call
def ask_reading_passage(quote, question, agent, model=None, effort=None, history=None, request_id=None, document=None):
    """Ask about a selection, supplied document context or neither. No library access or saved transcript."""
    return _paper_agent.passage(quote, question, agent, model, effort, history, request_id, document)


@call
def paper_query(topic, agent, model=None, effort=None):
    """Suggest keywords. Only a later, separate search sends them to a public index."""
    return _paper_agent.plan(topic, agent, model, effort)


@call
def search_papers(query):
    return _papers.search(query)


@call
def lookup_paper(identifier):
    return _papers.lookup(identifier)


@call
def recommend_papers(topic, refs, agent, model=None, effort=None):
    return _papers.recommend(topic, refs, agent, model, effort)


@call
def save_papers(refs):
    return _papers.save(refs)


@call
def paper_library():
    return _papers.library()


@call
def update_paper(id, revision, notes, read):
    return _papers.update(id, revision, notes, read)


@call
def remove_paper(id, revision):
    return _papers.remove(id, revision)


@call
def download_paper(id, *, figures=False):
    return _papers.read_text(id, download=True, figures=figures)


@call
def read_paper(id):
    return _papers.read_text(id)


@call
def download_pdf(id):
    """Keep the PDF of a saved paper on this computer. The window shows it from there."""
    return _papers.download_pdf(id)


@call
def keep_place(id, page):
    return _papers.keep_place(id, page)


@call
def keep_reading_place(kind, id, position, mode):
    return _papers.keep_reading_place(kind, id, position, mode)


@call
def reading_list():
    return _reading.reading_list()


@call
def refresh_reading_list(source=None):
    """Ask the public feeds and Hugging Face Papers for what is new. Nothing about you or your projects is sent."""
    return _reading.refresh_reading_list(source)


@call
def read_post(id, cached=False):
    """The page of a blog post as its site sent it. Treat it as foreign text: it is not cleaned."""
    return _reading.read_post(id, cached=cached)


@call
def save_post(id):
    return _reading.save_post(id)


@call
def saved_posts():
    return _reading.saved_posts()


@call
def update_post(id, revision, notes, read):
    return _reading.update_post(id, revision, notes, read)


@call
def remove_post(id, revision):
    return _reading.remove_post(id, revision)
