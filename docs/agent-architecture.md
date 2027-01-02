# Yoomi agent architecture

An investigation lets a model decide which approved evidence to inspect next. Yoomi controls what each request can disclose, how much work remains and which conclusions it can publish. A user can close Desktop, inspect progress later and decide whether to continue an interrupted investigation.

## Target architecture

```text
                                Yoomi Desktop
                                      │
                             Yoomi Agent Manager
                                      │
             ┌────────────────────────┼────────────────────────┐
       Agent Runtime               Memory                Control Plane
       · Agent loop                · Project knowledge   · Sessions
       · Planning                  · Experiment history  · Events
       · Tools                     · Research evidence   · Budget
       · Skills                    · Past outcomes       · Permissions
             │
             ├────────────────┬─────────────────┬─────────────────┐
       Research Agent   Inference Agent   Training Agent   Evaluation Agent
             └────────────────┴────────┬────────┴─────────────────┘
                          Codex / Claude / Local models
```

The diagram shows responsibilities. The P0 design shares one Python runtime across four read-only skills. Planning happens one decision at a time. Memory covers the current session and local history for the selected source. Cross-session retrieval, longer plans and delegation are P1 design goals.

## P0 ownership

| Component | Responsibility |
| --- | --- |
| `bluefold/agent_manager.py` | Select the skill for a source. Expose the supported capabilities through `agent_capabilities()`. |
| [Runtime](../bluefold/core/agent/) | Offer available reads, accept one `Call`, `Revise` or `Finish` per turn and reserve the last turn for a decision. |
| [Memory](../bluefold/core/memory/evidence.py) | Reconstruct the approved view of completed reads and any outstanding correction. `agent_memory(run, project=None)` provides local summaries for review. New prompts exclude earlier sessions by default. |
| [Control plane](../bluefold/core/control/sessions.py) | Check approval, calculate the remaining session budget, track attempts and serve ordered activity after a cursor. |
| [Session host](../bluefold/agent_runs.py) and [SQLite store](../bluefold/agent_store.py) | Resolve inputs and recipient, coordinate detached work, save checkpoints and reject stale worker writes. |
| [Provider adapter](../bluefold/agents.py) | Send one structured request to the selected agent program or model server under the approved account. |

The [investigation loop](../bluefold/agent_loop.py) joins these components. Each skill owns its tool allowlist, public evidence fields and local checks on a proposed answer. A skill grants no authority to launch training, run benchmarks, change files or fetch new sources.

| Skill | Source | Decision inputs |
| --- | --- | --- |
| Research | `research` in the shared library | User-selected passages. The first turn receives titles and anonymous labels. Later requests can cite only opened text. |
| Inference | `example` or a saved benchmark | Paired quality, performance and ranking when available. |
| Training | `training:example` or a saved run such as `training:run-0001` | Reviewed training measurements. Keep final test answers out of the investigation. |
| Evaluation | `evaluation:<version>` | Local regression summaries for the selected version. |

Keep the original single-question approval separate. Research uses `preview_research_run` and `start_research_run`. The other skills use `preview_agent_run` and `start_agent_run`. See the [API](api.md) for call arguments. [Team](../bluefold/team_worker.py) also uses the shared loop and retains its own command approval, workspace controls and worker lifecycle.

## Recovering a session

The session ID identifies the user's investigation. An attempt identifies the worker allowed to write to it. Use `list_agent_sessions(run, project=None)` to find a session and `agent_run_status` to load its checkpoint. Poll `agent_session_events(id, run, project=None, after=0)` with the last returned cursor. Events describe activity. The checkpoint holds evidence and counters. Reading either makes no model request.

1. Reserve a request before dispatch. If the worker disappears, a request may already have reached the provider. Its reservation stays spent.
2. Commit a completed local read with its evidence. Stop and cancellation must win over a late reply. Keep provider I/O outside SQLite transactions.
3. For an eligible `interrupted` session, call `preview_agent_resume` and show the remaining budget and recipient. Require a fresh user decision before passing the returned stamp to `resume_agent_run` with `approved=True`. Recheck the original selection and recipient. Reject expired, exhausted or incompatible checkpoints. Completed, failed and cancelled sessions stay closed.
4. Keep the same session ID, advance the attempt and consume previously used tool handles while restoring observations. Continue from the next decision. The original five-minute deadline and six-request, five-read limits span every attempt.

For example, if a worker records passage P2 after request 1 and loses contact during request 2, the next approved turn is request 3. The model can see P2, cannot request it again and has at most four requests left. The provider may bill request 2. Yoomi cannot infer its outcome from an activity event.

See the [session tests](../tests/test_agent_sessions.py) for simultaneous resume requests, missing workers and changes to sources or recipients. A new skill needs a test that compares the next provider request before and after restoring a checkpoint. Check the remaining handles, evidence fields and budget.

## Source decisions and P1 extensions

| Reference | Mechanism reviewed | Yoomi decision |
| --- | --- | --- |
| P0 · Pi [context conversion](https://github.com/earendil-works/pi/blob/145f6b3a1f9239e82e587ad60a17290227ae1b55/packages/agent/src/agent-loop.ts#L390-L409) and [tool preparation](https://github.com/earendil-works/pi/blob/145f6b3a1f9239e82e587ad60a17290227ae1b55/packages/agent/src/agent-loop.ts#L708-L758) | Pi transforms context before provider conversion and validates arguments before its pre-execution hook. | Build the model view from approved fields. Check each handle and revalidate authority before the read. Stop on context overflow to preserve exact quotations. |
| P0 · T3 Code [architecture](https://github.com/pingdotgg/t3code/blob/3aabae7befea8326cbc1767ccc1cfbbc1f7b50ed/docs/internals/01_architecture.md), [event commits](https://github.com/pingdotgg/t3code/blob/3aabae7befea8326cbc1767ccc1cfbbc1f7b50ed/apps/server/src/orchestration-v2/EventSink.ts#L628-L652) and [effect worker](https://github.com/pingdotgg/t3code/blob/3aabae7befea8326cbc1767ccc1cfbbc1f7b50ed/apps/server/src/orchestration-v2/EffectWorker.ts#L1000-L1030) | T3 distinguishes durable commands and projections from buffered progress. A worker rechecks cancellation after claiming work. | Persist the session snapshot and event sequence together. Keep one worker per attempt for bounded reads. Require explicit approval after interruption. |
| P1 · Deep Agents [overview](https://docs.langchain.com/oss/python/deepagents/overview), [approval](https://docs.langchain.com/oss/python/deepagents/human-in-the-loop) and [subagent state](https://github.com/langchain-ai/deepagents/blob/0fa5bc9503ff5810186b4335267bb38b622406c2/libs/deepagents/deepagents/middleware/subagents.py#L456-L485) | Planning, action-specific approval and selective context transfer. | Persist a plan with explicit dependencies. Give each child a reviewed subset of evidence and an allowance deducted from the parent. Require separate approval for any write. |
| P1 · Orca [orchestration](https://orca.dev/docs/cli/orchestration), [task settlement](https://github.com/stablyai/orca/blob/5828489408e1702a84ced267d364778d540688b6/src/main/runtime/orchestration/db/dispatch-context/attempt-task-settlement.ts), [decision gates](https://github.com/stablyai/orca/blob/5828489408e1702a84ced267d364778d540688b6/src/main/runtime/orchestration/db/decision-gates/decision-gate-store.ts#L128-L171) and [worktrees](https://orca.dev/docs/model/worktrees) | A task can have several dispatch attempts. A resolved gate rejects conflicting answers. Workers can have separate checkouts. | Assign one owner per attempt. Record each approval once, reject stale completions and give concurrent writers isolated worktrees. Check execution and network permissions separately. |

For richer memory, start with the existing [experiment history](experiment-memory.md). Require explicit project scope and source selection before adding past outcomes to another model request. Preserve each observation's origin and evaluation conditions so the reader can check whether two results are comparable.

### Reuse boundary

The reviewed [Pi](https://github.com/earendil-works/pi/blob/145f6b3a1f9239e82e587ad60a17290227ae1b55/LICENSE), [T3 Code](https://github.com/pingdotgg/t3code/blob/3aabae7befea8326cbc1767ccc1cfbbc1f7b50ed/LICENSE), [Deep Agents SDK](https://github.com/langchain-ai/deepagents/blob/0fa5bc9503ff5810186b4335267bb38b622406c2/libs/deepagents/LICENSE) and [Orca](https://github.com/stablyai/orca/blob/5828489408e1702a84ced267d364778d540688b6/LICENSE) sources carry MIT licenses. P0 implements these patterns in Yoomi's own Python code. This keeps the runtime independent of TypeScript hosts and LangGraph. Yoomi owns the corresponding recovery and compatibility tests.

For future source reuse, pin the upstream revision and file, check any more specific license, retain the applicable copyright and permission notice with distributed copies, and test the adaptation against Yoomi's approval and recovery rules.
