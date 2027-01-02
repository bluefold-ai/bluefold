import { useContext, useLayoutEffect, useRef, useState } from "react"
import { ArrowLeft, ArrowRight, ChevronRight, FolderOpen, GitBranch, LockKeyhole, Plus, Sparkles } from "lucide-react"
import { call, useAction, useCall, type AgentAccountsState } from "@/api"
import { Button } from "@/components/ui/button"
import { DropdownMenu, DropdownMenuContent, DropdownMenuItem, DropdownMenuTrigger } from "@/components/ui/dropdown-menu"
import { Input } from "@/components/ui/input"
import { SegmentedControl, SegmentedControlItem } from "@/components/ui/segmented-control"
import { Textarea } from "@/components/ui/textarea"
import type { Area, Team, TeamPlan, TeamPreview, WorkerSpec } from "@/lib/team"
import { RunProject, type RunHandle } from "@/parts/project-run"
import { wantsProjectRun } from "@/lib/project-run"
import { AskProject } from "./ask-project"
import { EvidencePicker, type Evidence } from "@/parts/team-evidence"
import { MemoryPicker, type MemoryRef } from "@/parts/team-memory"
import { newAssignment, planMembers, planRouting, removeMember } from "@/lib/team-roster"
import { suggestGoalArea } from "@/lib/team-inference"
import { TeamMeasurement, type TeamIntent } from "@/parts/team-launch"
import { ProblemNote } from "@/parts/state"
import { areas, identity, matches, provider, Review, Sources, ToolScope } from "@/parts/team-common"
import { RolePreparation } from "./team-expertise"
import { Assignment, useTeamModels } from "./team-assignment"

const examples = {
  agent: "Fix the most common tool routing failure and add a regression test.",
  inference: "Reduce time to first token without lowering throughput. Compare the same prompts before and after.",
  training: "Improve validation accuracy without changing the test set or increasing the training budget.",
}

type NewTeamProps = {
  project: string; initial: string; initialArea: Area; intent?: TeamIntent; onStart: (team: Team) => void
}

export function NewTeam(props: NewTeamProps) {
  const [root, setRoot] = useState(props.initial)
  const [chosen, setArea] = useState<Area | undefined>(props.intent?.area)
  const run = useRef<RunHandle>(null)
  const [goal, setGoal] = useState(props.intent?.goal ?? "")
  const area = chosen ?? suggestGoalArea(goal) ?? props.initialArea
  const { measure } = useContext(TeamMeasurement)
  const snapshot = props.intent?.area === area ? props.intent.snapshot : undefined
  const [plan, setPlan] = useState<TeamPlan>()
  const action = useAction()
  const pick = window.bluefoldChooseAgentFolder
  if (plan) return <Plan {...props} area={area} goal={goal.trim()} plan={plan} back={() => setPlan(undefined)} />

  return <div className="flex min-h-0 flex-1 flex-col overflow-auto px-5">
    <form className="mx-auto my-auto grid w-full max-w-2xl gap-4 pt-6 pb-[10vh]" onSubmit={event => {
      event.preventDefault()
      if (root.trim() && wantsProjectRun(goal)) { run.current?.open(); return }
      if (goal.trim() && root.trim() && !action.going) void action.run(async () => {
        setPlan(await call<TeamPlan>("team_plan", { project: props.project, root: root.trim(), goal: goal.trim(), area }))
      })
    }}>
      <div className="flex flex-wrap items-center justify-between gap-3">
        <h1 className="text-xl font-semibold tracking-tight">What should we improve?</h1>
        <SegmentedControl aria-label="Goal area" value={area} onValueChange={value => setArea(value as Area)} disabled={action.going}>
          {Object.entries(areas).map(([id, label]) => <SegmentedControlItem value={id} key={id}>{label}</SegmentedControlItem>)}
        </SegmentedControl>
      </div>
      {snapshot?.readings.length ? <section aria-label="Captured readings" className="grid gap-2 border-y py-3">
        <div className="flex flex-wrap items-baseline justify-between gap-2">
          <h2 className="font-medium">{snapshot.title}</h2>
          <span className="text-xs text-muted-foreground">Original snapshot</span>
        </div>
        <dl className="grid grid-cols-2 gap-x-3 gap-y-2 sm:flex sm:flex-wrap sm:justify-between">
          {snapshot.readings.map((m, i) => <div key={i}>
            <dt className="text-xs text-muted-foreground">{m.label}</dt>
            <dd className="mt-0.5 text-sm font-medium tabular-nums">{m.value}</dd>
          </div>)}
        </dl>
      </section> : <p className="text-sm text-muted-foreground">Yoomi splits your goal into tasks. Choose Codex or Claude Code for each member.</p>}
      <div className="overflow-hidden rounded-2xl border border-outline-border bg-field-surface shadow-sm focus-within:border-input-focus">
        <Textarea aria-label="Goal" value={goal} maxLength={4000} disabled={action.going} onChange={e => setGoal(e.target.value)}
          placeholder={examples[area]} className="max-h-[28dvh] min-h-28 resize-none rounded-none border-0 bg-transparent p-4 focus-visible:ring-0" />
        <div className="flex flex-wrap items-center gap-1.5 border-t bg-muted/30 p-2.5">
          <div className="relative min-w-44 flex-1">
            <FolderOpen className="pointer-events-none absolute top-1/2 left-2 size-4 -translate-y-1/2 text-muted-foreground" />
            <Input size="sm" aria-label="Source folder" placeholder="Path to a local Git repository" className="pl-8 md:text-xm" value={root}
              disabled={action.going} spellCheck={false} autoComplete="off" onChange={e => setRoot(e.target.value)} />
          </div>
          {pick && <Button type="button" variant="ghost" disabled={action.going} onClick={() => void action.run(async () => {
            const path = await pick()
            if (path) setRoot(path)
          })}>Choose folder</Button>}
          <RunProject project={props.project} root={root.trim()} watch={false} ref={run}
            started={() => { if (wantsProjectRun(goal)) setGoal(value => value === goal ? "" : value) }} diagnose={setGoal}/>
          {!wantsProjectRun(goal) && <><AskProject key={root} project={props.project} root={root} initial={goal}/>
          <Button type="submit" disabled={!goal.trim() || !root.trim()} loading={action.going}>Plan with Yoomi<ArrowRight /></Button></>}
        </div>
      </div>
      <div className="flex flex-wrap items-center justify-between gap-2 text-xs text-muted-foreground">
        <p className="flex items-start gap-1.5"><LockKeyhole className="size-3.5 shrink-0" />Planning stays local. Review the files and tasks before sharing.</p>
        {!goal && <Button type="button" variant="outline" size="xs" disabled={action.going} onClick={() => setGoal(examples[area])}>Use example goal</Button>}
      </div>
      {!props.intent && area !== "agent" && goal.trim() && <div className="flex flex-wrap items-center justify-between gap-2 border-t pt-3 text-xs">
        <span className="min-w-48 flex-1 text-muted-foreground">Collect evidence first. Open the team workspace from the readings to include them with your goal.</span>
        <Button type="button" variant="outline" size="sm" disabled={action.going}
          onClick={() => measure({ area, goal: goal.trim(), root: root.trim() })}>
          {area === "inference" ? "Measure on GPU" : "Analyze training logs"}<ArrowRight/>
        </Button>
      </div>}
      <ProblemNote problem={action.problem} />
    </form>
  </div>
}

function FilePicker({ plan, files, change }: { plan: TeamPlan; files: string[]; change: (paths: string[]) => void }) {
  const [query, setQuery] = useState("")
  const filtered = [...plan.selected, ...plan.files.filter(path => !plan.selected.includes(path))].filter(path => matches(path, query))
  const summary = files.map(file => file.split("/").at(-1)).join(", ")
  return <details className="group min-w-0 border-t pt-3">
    <summary className="flex cursor-pointer items-start gap-1 rounded-sm font-medium focus-ring">
      <ChevronRight className="mt-0.5 size-4 shrink-0 group-open:rotate-90"/>
      <span className="grid min-w-0 gap-1">Shared files
        <span className="truncate text-xs font-normal text-muted-foreground group-open:hidden" title={files.join("\n")}>{summary || "No files selected"}</span>
      </span>
      <span className="ml-auto shrink-0 text-xs text-muted-foreground">{files.length} / 8</span>
    </summary>
    <div className="mt-2 grid min-w-0 gap-2">
      <p className="text-xs text-muted-foreground">Up to 128 KB across all files.</p>
      <Input aria-label="Find files" placeholder="Find files" value={query} onChange={e => setQuery(e.target.value)} size="sm" suggestions={plan.files} />
      <div className="max-h-[35dvh] overflow-auto rounded-lg border p-1">
        {filtered.map(path => <label key={path} className="flex cursor-pointer items-start gap-2 rounded-md px-2 py-1.5 hover:bg-ghost-hover">
          <input type="checkbox" className="mt-0.5 shrink-0" aria-label={"Select " + path} checked={files.includes(path)} disabled={files.length >= 8 && !files.includes(path)}
            onChange={e => change(e.target.checked ? [...files, path] : files.filter(p => p !== path))} />
          <code className="text-xs break-all">{path}</code>
        </label>)}
        {!filtered.length && <p className="p-2 text-muted-foreground">No matching files</p>}
      </div>
      {plan.truncated && <p className="text-xs text-warning">Only part of this repository is listed.</p>}
    </div>
  </details>
}

function ReferencePicker({ plan, files, value, set }: {
  plan: TeamPlan; files: string[]; value: string[]; set: (paths: string[]) => void
}) {
  const [query, search] = useState("")
  const related = plan.index.filter(r => files.includes(r.path)).flatMap(r => r.dependencies)
  const imports = [...new Set([...related, ...plan.index.filter(r => r.dependencies.some(d => files.includes(d))).map(r => r.path)])]
    .filter(p => !files.includes(p))
  const options = [...new Set([...imports, ...plan.files])].filter(p => !files.includes(p) && matches(p, query))
  return <details className="grid min-w-0 gap-2 border-t pt-3 text-xs">
    <summary className="cursor-pointer rounded-sm text-xm font-medium focus-ring">Read-only references · {value.length} / 24</summary>
    <p className="text-muted-foreground">Up to 384 KiB from this commit. Agents with tools can browse these dependencies on demand. They cannot edit them.</p>
    {imports.length > 0 && <Button size="xs" variant="outline" onClick={() => set([...new Set([...value, ...imports])].slice(0, 24))}>Include related files</Button>}
    <Input aria-label="Filter references" placeholder="Find dependencies" value={query} onChange={e => search(e.target.value)} size="sm"/>
    <div className="grid max-h-48 gap-1 overflow-auto">
      {options.map(p => <label className="flex items-start gap-2 py-1" key={p}>
        <input type="checkbox" aria-label={"Reference " + p} checked={value.includes(p)}
          disabled={!value.includes(p) && value.length === 24}
          onChange={e => set(e.target.checked ? [...value, p] : value.filter(v => v !== p))}/>
        <code className="min-w-0 break-all">{p}</code>
        {imports.includes(p) && <span className="ml-auto text-muted-foreground">Linked</span>}
      </label>)}
    </div>
  </details>
}

function Plan({ project, area, goal, plan, back, onStart, intent }: NewTeamProps & { area: Area; goal: string; plan: TeamPlan; back: () => void }) {
  const [evidence, setEvidence] = useState<Evidence[]>([])
  const [memory, setMemory] = useState<MemoryRef[]>([])
  const [includeProject, setIncludeProject] = useState(true)
  const [members, setMembers] = useState(() => planMembers(plan.workers))
  const [managed, setManaged] = useState(true)
  const [blind, setBlind] = useState(true)
  const [repair, setRepair] = useState(true)
  const { workers, manager, canBlind } = planRouting(members, managed, { blind, repair })
  const staged = !!manager?.reviewers.length
  const firstGroup = workers.flatMap((_, i) => manager?.reviewers.includes(i) ? [] : [i])
  const roster = useRef<HTMLDivElement>(null)
  const adding = useRef(false)
  const [editing, setEditing] = useState<number>()
  const models = useTeamModels()
  const [files, setFiles] = useState(plan.selected)
  const [references, setReferences] = useState<string[]>([])
  const toolsOn = workers.some(w => w.tools)
  const context = toolsOn ? references.filter(p => !files.includes(p)) : []
  const [review, setReview] = useState<{ preview: TeamPreview; refine: boolean }>()
  const action = useAction()
  const codex = useCall<AgentAccountsState>("agent_accounts", { agent: "codex" })
  const claude = useCall<AgentAccountsState>("agent_accounts", { agent: "claude" })
  const accounts = { codex: codex.data, claude: claude.data }
  const request = { project, root: plan.root, head: plan.head, goal, area, files, workers, manager, context, includeProject, evidence: evidence.map(({ id, stamp }) => ({ id, stamp })), memory }
  const valid = (files.length > 0 || !workers.some(w => w.edit)) && workers.every(w => w.role.trim() && w.instruction.trim())
  const preview = (refine: boolean) => void action.run(async () => {
    setReview({ preview: await call<TeamPreview>("team_preview", request), refine })
  })
  function add(kind: "engineer" | "reviewer") {
    adding.current = true
    setMembers([...members, { worker: newAssignment(workers, kind, !!files.length), reviewer: kind === "reviewer" }])
    setEditing(workers.length)
  }
  // Focus before the first keystroke. A delayed focus can redirect edits from the instructions.
  useLayoutEffect(() => {
    if (!adding.current) return
    const role = roster.current?.querySelector<HTMLInputElement>("section:last-of-type input")
    role?.focus({ preventScroll: true })
    role?.select()
    role?.scrollIntoView({ block: "nearest" })
  }, [workers.length])
  const first = provider[workers[0].agent]
  const checks = plan.checks.filter(check => check !== plan.objective)
  return <div className="@container flex min-h-0 flex-1 flex-col">
    <div className="min-h-0 flex-1 overflow-auto">
      <fieldset disabled={action.going} className="mx-auto grid w-full max-w-5xl min-w-0 gap-7 px-4 py-5 @xl:px-7">
        <header className="grid gap-2">
          <div className="flex min-w-0 items-center gap-2 text-xs text-muted-foreground">
            <Button variant="ghost" size="xs" className="-ml-1.5" onClick={back}><ArrowLeft />Edit goal</Button>
            <GitBranch className="size-3.5 shrink-0" /><span className="truncate" title={plan.root + " · " + plan.head}>{plan.root.split(/[\\/]/).at(-1)} · {plan.branch || plan.head.slice(0, 8)}</span>
          </div>
          <h1 className="text-lg font-semibold tracking-tight [overflow-wrap:anywhere]">{goal.split("\n")[0]}</h1>
          {goal.includes("\n") && <details className="text-xs">
            <summary className="cursor-pointer rounded-sm text-action-ink focus-ring">Review full goal and evidence</summary>
            <p className="mt-2 whitespace-pre-wrap [overflow-wrap:anywhere]">{goal}</p>
          </details>}
          <p className="text-muted-foreground">{plan.objective}</p>
          {plan.dirty && <p className="text-xs text-warning">Local changes are excluded. Each task starts from the last commit.</p>}
        </header>
        <div className="grid min-w-0 items-start gap-7 @3xl:grid-cols-[minmax(0,1fr)_minmax(14rem,28%)] @3xl:gap-10">
          <div ref={roster} className="@container min-w-0">
            <div className="mb-3 flex flex-wrap items-center gap-3">
              <h2 className="font-medium">Team <span className="ml-1 text-xs font-normal text-muted-foreground tabular-nums">{workers.length} / 4</span></h2>
              <DropdownMenu modal={false}>
                <DropdownMenuTrigger asChild>
                  <Button size="sm" variant="outline" disabled={workers.length >= 4}><Plus/>Add member</Button>
                </DropdownMenuTrigger>
                <DropdownMenuContent align="end" className="data-[state=closed]:animate-none!" onCloseAutoFocus={event => {
                  if (adding.current) event.preventDefault()
                  adding.current = false
                }}>
                  <DropdownMenuItem onSelect={() => add("engineer")}>Add engineer</DropdownMenuItem>
                  <DropdownMenuItem onSelect={() => add("reviewer")}>Add reviewer</DropdownMenuItem>
                </DropdownMenuContent>
              </DropdownMenu>
              <span className="ml-auto hidden w-60 text-xs text-muted-foreground @lg:block">Agent and model</span>
            </div>
            {workers.map((w, i) => <Assignment key={i} index={i + 1} worker={w} accounts={accounts} models={models}
              open={editing === i} toggle={() => setEditing(editing === i ? undefined : i)}
              reviewer={members[i].reviewer}
              review={manager?.dependencies?.[i].length ? {
                blind: !!manager.blind, first: firstGroup, workers, selected: manager.dependencies[i],
                change: dependsOn => setMembers(members.map((m, j) => i === j ? { ...m, dependsOn } : m)),
              } : undefined}
              onReviewerChange={managed && workers.length > 1 ? reviewer => setMembers(members.map((m, j) => i === j ? { ...m, reviewer } : m)) : undefined}
              update={patch => setMembers(members.map((m, j) => i === j ? { ...m, worker: { ...m.worker, ...patch } } : m))}
              remove={workers.length > 1 ? () => {
                setEditing(undefined)
                setMembers(removeMember(members, i))
              } : undefined} />)}
            {staged && <div className="grid gap-1.5 border-t pt-3 text-xs">
              {canBlind && <div className="flex flex-wrap gap-x-4 gap-y-2">
                <label className="flex items-center gap-1.5">
                  <input type="checkbox" checked={blind} onChange={e => setBlind(e.target.checked)}/>Blind review
                </label>
                {blind && <label className="flex items-center gap-1.5">
                  <input type="checkbox" checked={repair} onChange={e => setRepair(e.target.checked)}/>Allow one fix and recheck
                </label>}
              </div>}
              <p className="text-muted-foreground">{manager.blind
                ? "Reviewers see the assigned changes without the authors’ reports."
                : "Reviewers see the reports and changes from their assigned teammates."}</p>
            </div>}
            <ProblemNote problem={codex.problem || claude.problem} />
          </div>
          <aside className="grid min-w-0 gap-3">
            <h2 className="flex h-control-sm items-center font-medium">Shared context</h2>
            <FilePicker plan={plan} files={files} change={next => {
              setFiles(next)
              setReferences(references.filter(p => !next.includes(p)))
            }} />
            {toolsOn && <ReferencePicker plan={plan} files={files} value={context} set={setReferences}/>}
            <EvidencePicker project={project} area={area} intent={intent} value={evidence} change={setEvidence} />
            <MemoryPicker project={project} area={area} value={memory} onChange={setMemory} />
            <label className="flex items-start gap-2 border-t pt-3">
              <input type="checkbox" className="mt-0.5" checked={includeProject} onChange={e => setIncludeProject(e.target.checked)} />
              <span>Include project metrics<span className="mt-0.5 block text-xs text-muted-foreground">Automatically match past trials and read-only MCP summaries.</span></span>
            </label>
            {!!checks.length && <details className="group min-w-0 border-t pt-3">
              <summary className="flex cursor-pointer items-center gap-1 rounded-sm font-medium focus-ring">
                <ChevronRight className="size-4 group-open:rotate-90"/>How to verify
              </summary>
              <ul className="mt-2 list-disc space-y-1.5 pl-4 text-muted-foreground">{checks.map(check => <li key={check}>{check}</li>)}</ul>
            </details>}
          </aside>
        </div>
      </fieldset>
    </div>
    <ProblemNote problem={action.problem} className="max-h-36 overflow-auto" />
    <div className="flex flex-wrap items-center justify-end gap-2 border-t px-3 py-3 @xl:px-5">
      <div className="mr-auto flex flex-wrap items-center gap-x-3 gap-y-1">
        <label className="flex cursor-pointer items-center gap-1.5 font-medium">
          <input type="checkbox" checked={managed} disabled={action.going} onChange={e => setManaged(e.target.checked)}/>Yoomi Manager
        </label>
        {valid
          ? <p className="hidden text-xs text-muted-foreground @3xl:block">{!managed ? "Members work independently."
            : workers.length === 1 ? "Uses this member’s reply."
            : staged ? "Coordinates reviews and summarizes results." : "Runs everyone in parallel and summarizes results."}</p>
          : <p role="status" className="text-xs text-warning">{!files.length ? "Select files or turn off edits." : "Fill in each role and its instructions."}</p>}
      </div>
      <Button variant="ghost" disabled={!valid || action.going} onClick={() => preview(true)}><Sparkles />Refine with {first}</Button>
      <Button disabled={!valid || action.going} onClick={() => preview(false)}>Review plan<ArrowRight /></Button>
    </div>
    {review && <Review title={review.refine ? "Refine the plan with " + first : "Review your team"}
      description={review.refine ? "Send the goal, assignments, selected context and files to " + first + " for revised instructions. You can edit them before starting. Usage charges may apply."
        : "Each agent receives the goal, its task and the selected context and files. Edits stay in separate worktrees until you apply them. Usage charges may apply."}
      confirm={review.refine ? "Refine plan" : "Start team"} cancel={() => setReview(undefined)}
      submit={async () => {
        const approved = { ...request, stamp: review.preview.stamp, approved: true }
        if (review.refine) {
          const refined = await call<WorkerSpec[]>("team_refine", approved)
          setMembers(members.map((m, i) => ({ ...m, worker: refined[i] })))
          setReview(undefined)
        } else onStart(await call<Team>("start_team", approved))
      }}>
      <p className="font-medium whitespace-pre-wrap">{goal}</p>
      {(review.refine || review.preview.requestLimit) && <p className="font-medium">{review.refine
        ? "One provider request to refine the plan."
        : review.preview.expertise
          ? <>Up to {review.preview.totalRequestLimit} provider requests including {review.preview.expertise.setupLimit} role {review.preview.expertise.setupLimit === 1 ? "check" : "checks"}.</>
          : "Up to " + review.preview.requestLimit + " provider " + (review.preview.requestLimit === 1 ? "request" : "requests") + " this round."}</p>}
      {!review.refine && review.preview.expertise && <RolePreparation expertise={review.preview.expertise} workers={workers} preview />}
      {!review.refine && manager && <div className="grid gap-1 border-t pt-2">
        <p className="font-medium">Yoomi Manager</p>
        <p className="text-muted-foreground">{workers.length === 1 ? "Uses this member’s reply directly. No extra request." : <>
          {staged ? (manager.blind ? "Read-only reviewers see assigned changes without the authors’ reports. "
            : "Reviewers see reports and changes from assigned teammates. ") : "All members start together. "}
          {manager.repair && "Each author can receive findings and make one fix. Affected reviewers recheck once. Fixes and rechecks run without tools. "}
          The first member’s {first} model summarizes all reports and shared file changes in one extra read-only request.
          The manager cannot run commands or apply edits.
        </>}</p>
      </div>}
      {workers.map((w, i) => <div key={i} className="grid gap-1 border-t pt-2">
        <p className="font-medium">{staged && "#" + (i + 1) + " "}{w.role}{staged && (manager.dependencies?.[i].length
          ? " · Reviews " + manager.dependencies[i].map(j => "#" + (j + 1)).join(", ") : " · Starts first")} · {w.edit ? "Can edit" : "Read only"}{w.tools && " · Tools on"}</p>
        {!review.refine && w.tools && <ToolScope edit={w.edit} budget={w.budget}/>}
        <p className="text-xs text-muted-foreground">{identity(w, accounts[w.agent]?.accounts.find(p => p.id === w.account)?.name ?? w.account)}</p>
        <p className="whitespace-pre-wrap">{w.instruction}</p>
      </div>)}
      {!review.refine && <ul className="list-disc space-y-1 pl-4 text-muted-foreground">
        {plan.checks.map(check => <li key={check}>{check}</li>)}
      </ul>}
      <Sources preview={review.refine ? { ...review.preview, references: undefined } : review.preview} />
    </Review>}
  </div>
}
