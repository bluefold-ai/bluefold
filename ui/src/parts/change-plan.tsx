import { useEffect, useState } from "react"
import { Paperclip } from "lucide-react"
import { call, useAction, useCall } from "@/api"
import { Button } from "@/components/ui/button"
import { Dialog, DialogContent, DialogDescription, DialogFooter, DialogHeader, DialogTitle } from "@/components/ui/dialog"
import { Input } from "@/components/ui/input"
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select"
import { Textarea } from "@/components/ui/textarea"
import { ProblemNote } from "@/parts/state"
import { ReadingMethod } from "@/parts/reading-source"
import { reductionMeasures } from "@/parts/suite-goal"
import { changeKinds, changeMetrics, type Trace } from "@/parts/trace"
import { useNativeWindows } from "@/platform"

type Kind = keyof typeof changeKinds
type Metric = keyof typeof changeMetrics
type Paper = NonNullable<Trace["changePaper"]>
type Props = {
  project: string; trace: Trace; initialKind?: string; reload: () => void; close: () => void
  suggestion?: { kind: Kind; note: string; target: string; metric: Metric; paper?: Paper; reportId?: string; requestGoal?: boolean; diagnosisStamp?: string }
}

const starters: Record<Kind, { experiment: string; check: string }> = {
  prompt: {
    experiment: "Add one instruction to the prompt. “Only report success when a tool returns a receipt.”",
    check: "Replay 5 missing-receipt cases and 5 confirmed ones. Require 10 correct answers."
  },
  tools: {
    experiment: "Call a read-only status tool after a timeout before retrying the original action.",
    check: "Simulate 5 timeouts. Verify 5 correct status reports and zero duplicate actions."
  },
  context: {
    experiment: "Keep the most recent tool result in the final model input when trimming long histories.",
    check: "Test 10 long conversations. All 10 replies must use the latest result."
  },
  memory: {
    experiment: "Expire a saved preference when the user replaces it in a later session.",
    check: "Run 5 changed and 5 unchanged preferences across sessions. Require 10 correct recalls."
  },
  workflow: {
    experiment: "Stop after two failed lookups and hand the task to a person with the last error.",
    check: "Replay 5 persistent errors. Require 5 handoffs and no third lookup."
  },
  model: {
    experiment: "Swap in a second model and keep the prompt, tools and decoding settings fixed.",
    check: "Compare 20 held-out tasks. Fix at least 2 misses without losing any previous passes."
  },
  routing: {
    experiment: "Route ambiguous requests to the stronger model and keep routine requests on the smaller one.",
    check: "Replay 10 requests of each kind. Check the selected model and require at least 19 correct answers."
  },
  data: {
    experiment: "Correct mislabeled training examples for failed tool calls and rerun the same training recipe.",
    check: "Compare 20 unseen failures. Require at least 18 correct responses and no drop on normal cases."
  },
  finetune: {
    experiment: "Train an SFT adapter on verified corrections. Keep the regression inputs out of training.",
    check: "Compare the base model and adapter on 20 held-out cases. Require 3 new passes and no regressions."
  },
  rl: {
    experiment: "Run an external RL experiment that rewards verified task completion and penalizes duplicate actions.",
    check: "Check 20 held-out rollouts against the actual task state. Require 18 successes and zero duplicate actions."
  },
  other: {
    experiment: "Validate the response schema before returning a result and flag malformed outputs.",
    check: "Replay 10 valid and 10 malformed responses. Accept all valid results and reject all malformed ones."
  }
}

const checks: Record<Exclude<Metric, "correctness">, string> = {
  latency: "Reduce P95 duration by 20% on the same 20 tasks without losing a pass.",
  cost: "Reduce cost per pass by 15% on the same suite without losing a pass.",
  tokens: "Reduce tokens per pass by 20% on the same suite without losing a pass.",
  reliability: "Repeat each case 5 times. Require 5 passes on every case."
}

function PaperField({ paper, select }: { paper: Paper | null; select: (paper: Paper | null) => void }) {
  const [browse, setBrowse] = useState(false)
  const { data, problem } = useCall<Paper[]>(browse ? "paper_library" : null)
  if (paper) return <div className="flex min-w-0 items-center gap-2 text-xm">
    <Paperclip className="size-3.5 shrink-0" />
    <span className="min-w-0 flex-1 truncate" title={paper.title}>{paper.title}</span>
    <Button type="button" size="xs" variant="ghost" onClick={() => select(null)}>Remove paper</Button>
  </div>
  if (!browse) return <Button type="button" variant="link" size="sm" className="w-fit" onClick={() => setBrowse(true)}>
    <Paperclip />Attach a saved paper
  </Button>
  return <div className="grid min-w-0 gap-1.5 text-xm">
    <ProblemNote problem={problem} />
    {!data && !problem && <p>Opening your local library…</p>}
    {data && (data.length ? <>
      <label htmlFor="plan-paper" className="font-medium">Saved paper</label>
      <Select value="" onValueChange={id => {
        const item = data.find(p => p.id === id)
        if (item) { select({ id, title: item.title }); setBrowse(false) }
      }}>
        <SelectTrigger id="plan-paper"><SelectValue placeholder="Choose from your library" /></SelectTrigger>
        <SelectContent position="popper" className="w-[var(--radix-select-trigger-width)]">
          {data.map(p => <SelectItem key={p.id} value={p.id} className="h-auto [overflow-wrap:anywhere]">{p.title}</SelectItem>)}
        </SelectContent>
      </Select>
      <p className="text-muted-foreground">Only the title and ID are saved with the plan. Your reading notes stay private.</p>
    </> : <p className="text-muted-foreground">Save a paper in Research first. You can attach it later.</p>)}
  </div>
}

export function ChangePlan({ project, trace, initialKind, suggestion, reload, close }: Props) {
  const windows = useNativeWindows()
  const proposed = trace.changeKind ? undefined : suggestion
  const fallback = initialKind && Object.hasOwn(changeKinds, initialKind) ? initialKind as Kind : trace.toolErrors ? "tools" : "prompt"
  const [start] = useState({
    kind: trace.changeKind ?? proposed?.kind ?? fallback,
    metric: proposed?.metric ?? trace.changeMetric ?? "correctness",
    threshold: trace.changeThreshold?.toString() ?? (proposed?.requestGoal ? "" : null),
    note: proposed?.note ?? trace.changeNote ?? "",
    target: proposed?.target ?? trace.changeTarget ?? "",
    diagnosisStamp: proposed?.diagnosisStamp,
    reportId: proposed?.reportId ?? trace.changeReportId,
    paper: proposed?.paper ?? trace.changePaper ?? null
  })
  const [kind, setKind] = useState<Kind>(start.kind)
  const [metric, setMetric] = useState<Metric>(start.metric)
  // null means no automated check. An empty string is a goal awaiting a percentage.
  const [threshold, setThreshold] = useState(start.threshold)
  const validGoal = threshold === null || (threshold !== "" && Number(threshold) >= 0 && Number(threshold) <= 100)
  // A starter follows the selected experiment until the user types their own text.
  const [draftNote, setNote] = useState<string | undefined>(start.note)
  const [draftTarget, setTarget] = useState<string | undefined>(start.target)
  const { experiment, check } = starters[kind]
  const validation = metric === "correctness" ? check : checks[metric]
  const note = draftNote ?? experiment
  const target = draftTarget ?? validation
  const [linked, setLinked] = useState(!!start.reportId)
  const [paper, setPaper] = useState(start.paper)
  const [confirm, setConfirm] = useState<"remove" | "discard" | null>(null)
  const action = useAction()
  const dirty = kind !== start.kind || metric !== start.metric || note !== start.note
    || linked !== !!start.reportId || threshold !== start.threshold || target !== start.target || paper?.id !== start.paper?.id
  useEffect(() => {
    if (!dirty) return
    const warn = (e: BeforeUnloadEvent) => { e.preventDefault(); e.returnValue = true }
    window.addEventListener("beforeunload", warn)
    return () => window.removeEventListener("beforeunload", warn)
  }, [dirty])
  const dismiss = () => {
    if (action.going) return
    if (confirm) setConfirm(null)
    else if (dirty) setConfirm("discard")
    else close()
  }
  const save = (remove: boolean) => void action.run(async () => {
    await call("plan_trace_change", {
      project, id: trace.id, revision: trace.revision, kind: remove ? "" : kind, note: remove ? "" : note,
      metric: remove ? "correctness" : metric, target: remove ? "" : target, paper_id: remove ? "" : paper?.id ?? "",
      report_id: remove || !start.reportId ? undefined : linked ? start.reportId : "",
      diagnosis_stamp: start.diagnosisStamp,
      threshold: remove || threshold === null ? undefined : Number(threshold)
    })
    reload()
    close()
  })
  return <Dialog open onOpenChange={open => { if (!open) dismiss() }}>
    <DialogContent>
      {confirm ? <>
        <DialogHeader>
          <DialogTitle>{confirm === "remove" ? "Remove this change?" : "Discard unsaved changes?"}</DialogTitle>
          <DialogDescription>{confirm === "remove" ? "This clears the plan only. Labels, reviews and results stay in place."
            : "Your edits to this plan will be lost."}</DialogDescription>
        </DialogHeader>
        <ProblemNote problem={action.problem} />
        <DialogFooter>
          <Button variant="outline" onClick={dismiss} disabled={action.going}>{confirm === "remove" ? "Cancel" : "Keep editing"}</Button>
          <Button variant="destructive" loading={action.going} onClick={() => confirm === "remove" ? save(true) : close()}>
            {confirm === "remove" ? "Remove change" : "Discard"}
          </Button>
        </DialogFooter>
      </> : <form className="grid min-w-0 gap-4" onSubmit={event => {
        event.preventDefault()
        if (!action.going && note.trim() && validGoal) save(false)
      }}>
        <DialogHeader>
          <DialogTitle>{trace.changeKind ? "Edit change" : "Plan a change"}</DialogTitle>
          <DialogDescription>Save a private plan in this project. You apply the change and check the results.</DialogDescription>
        </DialogHeader>
        <fieldset className="grid min-w-0 gap-3.5 text-sm" disabled={action.going}>
          {trace.changeReading && <ReadingMethod source={trace.changeReading} />}
          <div className="grid gap-3 sm:grid-cols-[3fr_2fr]">
            <div className="grid gap-1.5">
              <label className="font-medium" htmlFor="change-kind">What to change</label>
              <Select value={kind} onValueChange={v => setKind(v as Kind)}>
                <SelectTrigger id="change-kind"><SelectValue /></SelectTrigger>
                <SelectContent>{Object.entries(changeKinds).map(([key, name]) => <SelectItem key={key} value={key}>{name}</SelectItem>)}</SelectContent>
              </Select>
            </div>
            <div className="grid gap-1.5">
              <label className="font-medium" htmlFor="change-metric">Metric</label>
              <Select value={metric} onValueChange={v => {
                if (v !== metric) setThreshold(null)
                setMetric(v as Metric)
              }}>
                <SelectTrigger id="change-metric"><SelectValue /></SelectTrigger>
                <SelectContent>{Object.entries(changeMetrics).map(([key, name]) => <SelectItem key={key} value={key}>{name}</SelectItem>)}</SelectContent>
              </Select>
            </div>
          </div>
          {kind === "rl" && <p className="text-xm text-muted-foreground">Run reinforcement learning outside Loopomi, then import the results for comparison.</p>}
          {(kind === "finetune" || kind === "data") && <p className="text-xm text-muted-foreground">
            {windows ? "Use WSL 2 for training." : "Start a separate run in Train after saving."} Keep regression cases out of training data.
          </p>}
          <div className="grid gap-1.5">
            <div className="flex items-center justify-between gap-2">
              <label className="font-medium" htmlFor="change-note">Proposed change</label>
              {(!note.trim() || !target.trim()) && <Button type="button" variant="link" size="xs" onClick={() => {
                if (!note.trim()) setNote(undefined)
                if (!target.trim()) setTarget(undefined)
              }}>{!note.trim() && !target.trim() ? "Use starter" : !note.trim() ? "Use experiment" : "Use target"}</Button>}
            </div>
            <Textarea id="change-note" className="max-h-40 min-h-20" placeholder={experiment} required maxLength={2000} value={note} onChange={e => setNote(e.target.value)} />
            {trace.review?.nextCheck && !note && <Button className="w-fit" type="button" variant="link" size="xs" onClick={() => setNote(trace.review!.nextCheck)}>Use the review’s next check</Button>}
          </div>
          <div className="grid gap-1.5">
            <label htmlFor="change-target" className="font-medium">Target</label>
            <Textarea id="change-target" className="max-h-32 min-h-16" placeholder={validation} maxLength={500} value={target} onChange={e => setTarget(e.target.value)} />
          </div>
          {metric !== "reliability" && <div className="grid min-w-0 gap-1.5 text-xm">
            <label className="flex w-fit items-center gap-2">
              <input type="checkbox" checked={threshold !== null} onChange={e => setThreshold(e.target.checked ? "" : null)} />
              Set a suite goal
            </label>
            {threshold !== null && <>
              <div className="flex items-center justify-between gap-3">
                <label htmlFor="change-threshold">{metric === "correctness" ? "Minimum pass rate (%)" : `Minimum reduction in ${reductionMeasures[metric]} (%)`}</label>
                <Input id="change-threshold" type="number" size="sm" className="w-24 shrink-0" min="0" max="100" step="any"
                  required placeholder="0–100" value={threshold} onChange={e => setThreshold(e.target.value)}
                  aria-invalid={threshold !== "" && !validGoal} aria-describedby="goal-hint" />
              </div>
              <p id="goal-hint" className="text-xs text-muted-foreground">
                {threshold !== "" && !validGoal && <span className="text-destructive">Enter a number from 0 to 100. </span>}
                Verify checks the full suite. All cases must match and every previous pass must still pass.
                {metric !== "correctness" && " Efficiency goals include every workflow attempt."}
              </p>
            </>}
          </div>}
          {start.reportId && <label className="flex items-start gap-2 text-xm">
            <input type="checkbox" checked={linked} onChange={e => setLinked(e.target.checked)} className="mt-1" />
            <span>Link this plan and its decision to the research report
              <span className="block text-xs text-muted-foreground">The link stores just the report ID. Case results stay out of the research export.</span>
            </span>
          </label>}
          <PaperField paper={paper} select={setPaper} />
        </fieldset>
        <ProblemNote problem={action.problem} />
        <DialogFooter>
          {trace.changeKind && <Button className="mr-auto" type="button" variant="ghost" onClick={() => setConfirm("remove")} disabled={action.going}>Remove change…</Button>}
          <Button type="button" variant="outline" onClick={dismiss} disabled={action.going}>Cancel</Button>
          <Button type="submit" loading={action.going} disabled={!note.trim() || !validGoal}>Save change</Button>
        </DialogFooter>
      </form>}
    </DialogContent>
  </Dialog>
}
