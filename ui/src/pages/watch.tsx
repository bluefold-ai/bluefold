import { reports, reportRoute } from "@/lib/tool-reports"
import { usePreferences } from "@/parts/preferences"
import { useNativeWindows } from "@/platform"
import { useEffect, useMemo, useState } from "react"
import { FolderOpen, Pause, Play, RotateCw } from "lucide-react"
import { call, useAction, useCall, type Log } from "@/api"
import { Badge } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"
import { Input } from "@/components/ui/input"
import { PageHeader, SectionHeader } from "@/components/ui/page-header"
import { cn } from "@/lib/utils"
import { ago, count } from "@/lib/words"
import { LinesChart } from "@/parts/lines"
import { ProblemNote } from "@/parts/state"
import { TrainingRollouts } from "@/parts/training-rollouts"
import { TrainingWorkflow, type TrainingReport } from "@/parts/training-workflow"
import { at, go } from "@/route"

const COLOURS = [1, 2, 3, 4, 5].map(n => `var(--run-${n})`)
const MANY = 24
function recent(): string[] {
  try {
    const paths = JSON.parse(localStorage.getItem("bluefold-logs") ?? "[]")
    return Array.isArray(paths) ? paths.filter(path => typeof path === "string").slice(0, 6) : []
  } catch { return [] }
}
const chip = "inline-flex h-7 max-w-full items-center gap-1.5 rounded-full border px-2.5 text-xs transition-colors focus-ring"

/** Reads what any training tool writes, also while it is training. */
export function WatchPage({ project, path, example, rollouts }: { project: string | null; path?: string; example?: boolean; rollouts?: boolean }) {
  if (rollouts) return <TrainingRollouts />
  if (example) return <Open key="demo" project={null} path="" example />
  return path ? <Open key={path} project={project} path={path} /> : <Choose />
}

function Choose() {
  const windows = useNativeWindows()
  const [text, setText] = useState("")
  const pick = window.bluefoldChooseAgentFolder
  const choose = useAction()
  const { prefs } = usePreferences()
  const earlier = prefs.rememberLogs ? recent() : []
  return (
    <div className="grid grid-cols-1 gap-5">
      <PageHeader title="Watch" description="Open a training folder to detect the recipe, follow metrics and plan the next experiment." />
      <form className="grid max-w-2xl gap-2" onSubmit={e => { e.preventDefault(); if (text.trim()) go("watch", text.trim()) }}>
        <div className="flex min-w-0 flex-wrap gap-2"><Input className="min-w-40 flex-1" autoFocus aria-label="Folder or file with logs" autoComplete="off" spellCheck={false} value={text} onChange={e => setText(e.target.value)} placeholder={windows ? "C:\\Training\\logs" : "~/verl/outputs/tensorboard"} />
          {pick && <Button variant="outline" type="button" className="h-field" loading={choose.going} onClick={() => void choose.run(async () => {
            const folder = await pick()
            if (folder) go("watch", folder)
          })}>Choose folder</Button>}
          <Button type="submit" className="h-field" disabled={!text.trim()}><FolderOpen aria-hidden="true" />Open</Button></div>
        <ProblemNote problem={choose.problem} />
        <p className="text-xs leading-5 text-muted-foreground">Yoomi reads logs and nearby training configs or scripts locally. It does not run code, edit files or connect to a GPU.</p>
        <details className="text-xm text-muted-foreground">
          <summary className="w-fit cursor-pointer focus-ring">Supported training logs</summary>
          <p className="mt-1">TensorBoard, MLflow, Trackio, trainer_state.json, or JSON and CSV rows with a step number. Open a DeepSpeed or Megatron-LM console log as a .log or .txt file. Other supported logs include those from verl, OpenRLHF, NeMo RL, LlamaFactory, ms-swift, Axolotl and TRL.</p>
        </details>
      </form>
      <div className="flex flex-wrap items-center gap-x-4 gap-y-1 text-xm">
        <span className="text-muted-foreground">Analyze saved reports</span>
        {reports.filter(r => r.shared || ("workspace" in r && r.workspace === "training")).map(r => <a key={r.id}
          className="underline underline-offset-4 focus-ring" href={reportRoute(r, "training")}>{r.title}</a>)}
      </div>
      <section className="grid max-w-2xl gap-2 border-t border-border pt-5">
        <SectionHeader title="When should training stop?" description="Follow a simulated fine-tuning run where training and validation loss move apart. No model or GPU needed." />
        <Button asChild variant="outline" className="w-fit"><a href={at("watch", "example", "sft")}>Explore example</a></Button>
      </section>
      <section className="grid max-w-2xl gap-2 border-t border-border pt-5">
        <SectionHeader title="Do rewards distinguish better answers?" description="Review a saved rollout file or explore four simulated prompt groups." />
        <Button asChild variant="outline" className="w-fit"><a href={at("watch", "inspect", "rollouts")}>Inspect rollouts</a></Button>
      </section>
      {earlier.length > 0 && (
        <section className="grid gap-2">
          <SectionHeader title="Recent logs" />
          <ul className="divide-y divide-border border-y border-border">{earlier.map(p => <li key={p}><a href={at("watch", p)} className="block rounded-sm py-2.5 font-mono text-xs [overflow-wrap:anywhere] focus-ring hover:bg-gray-alpha-50">{p}</a></li>)}</ul>
        </section>
      )}
    </div>
  )
}

type TrainingLog = Log & { focus: string | null; workflow: TrainingReport; snapshots?: TrainingReport[] }

function Example({ log }: { log: TrainingLog }) {
  const snapshots = log.snapshots ?? [log.workflow]
  const end = snapshots.length - 1
  const [index, setIndex] = useState(end)
  const [playing, setPlaying] = useState(false)
  const report = snapshots[index]
  const step = report.step ?? 0
  const low = report.metrics.find(m => m.key === "evalLoss")
  useEffect(() => {
    if (!playing) return
    if (index === end) { setPlaying(false); return }
    const timer = setTimeout(() => setIndex(i => i + 1), 1050)
    return () => clearTimeout(timer)
  }, [index, playing, end])
  return <>
    <div className="flex min-w-0 flex-wrap items-center gap-3">
      <Button size="sm" variant="outline" onClick={() => { if (index === end) setIndex(0); setPlaying(!playing) }}>
        {playing ? <Pause /> : <Play />}{playing ? "Pause" : index === end ? "Replay steps" : "Play"}
      </Button>
      <input type="range" aria-label="Training step" className="min-w-24 flex-1 accent-foreground" min={0} max={end}
        value={index} aria-valuetext={"Step " + step} onChange={e => { setPlaying(false); setIndex(e.target.valueAsNumber) }} />
      <span className="text-xs text-muted-foreground tabular-nums">Step {step} / {log.workflow.step}</span>
    </div>
    <TrainingWorkflow report={report} source={{ run: log.focus }} example pause={() => setPlaying(false)}
      seek={target => {
        const next = snapshots.findIndex(s => s.step === target)
        if (next >= 0) setIndex(next)
      }} />
    <LinesChart name="Loss by step" low={low && low.count > 1 && low.bestStep != null && low.best != null ?
      { step: low.bestStep, value: low.best, colour: COLOURS[1] } : undefined}
      runs={["loss", "eval_loss"].map((tag, i) => ({
        name: i ? "Validation" : "Training", colour: COLOURS[i], points: log.series[tag][log.focus!].filter(([s]) => s <= step)
      }))} />
  </>
}
function Open({ project, path, example = false }: { project: string | null; path: string; example?: boolean }) {
  const [focus, setFocus] = useState<string>()
  const [tags, setTags] = useState<string[] | null>(null)
  // A run keeps its place, and with it its colour, while others come and go.
  const [places, setPlaces] = useState<(string | null)[] | null>(null)
  const [search, setSearch] = useState("")
  const { prefs: { logRefresh, rememberLogs } } = usePreferences()
  const [paused, setPaused] = useState(false)
  const { data: log, problem, reload } = useCall<TrainingLog>("training_log", { path, tags, run: focus, example },
    example ? undefined : () => paused ? undefined : logRefresh * 1000)
  useEffect(() => { if (problem?.code === "not_found" && focus) setFocus(undefined) }, [problem, focus])
  const act = useAction()
  const found = log !== undefined
  useEffect(() => { if (found && rememberLogs && path) try { localStorage.setItem("bluefold-logs", JSON.stringify([path, ...recent().filter(p => p !== path)].slice(0, 6))) } catch { /* it is only a shortcut */ } }, [found, path, rememberLogs])

  const chosen = useMemo(() => places ?? COLOURS.map((_, i) => log?.runs[i]?.name ?? null), [places, log?.runs])
  const shown = tags ?? log?.shown ?? []
  const charts = useMemo(() => shown.map(tag => ({
    tag, runs: chosen.flatMap((name, i) => { const points = name ? log?.series[tag]?.[name] : undefined; return points ? [{ name: name!, colour: COLOURS[i], points }] : [] }),
  })).filter(c => c.runs.length), [shown, chosen, log?.series])

  if (!log) return <div className="grid gap-6"><PageHeader title="Watch" />{problem && <ProblemNote problem={problem}><a href={at("watch")} className="rounded-sm underline underline-offset-2 focus-ring">Choose another</a></ProblemNote>}</div>
  const newest = Math.max(0, ...log.runs.map(r => r.updatedAt ?? 0))
  const names = log.tags.filter(t => t.toLowerCase().includes(search.toLowerCase()))
  const rewards = log.tags.filter(t => /^(?:(?:train|training|eval|validation|val)[/_])?rewards\/[\w.-]{1,64}\/(?:mean|std)$/i.test(t))
  const full = !chosen.includes(null)

  return (
    <div className="grid gap-6">
      <div className="grid gap-2">
        <PageHeader title={example ? "Receipt assistant" : "Watch"} actions={<>
          {!example && <>
            <Button size="sm" variant="ghost" aria-pressed={paused} title="Only the automatic refresh changes. Training continues."
              onClick={() => { setPaused(!paused); reload() }}>{paused ? <><Play />Resume updates</> : <><Pause />Pause updates</>}</Button>
            <Button size="icon-sm" variant="ghost" aria-label="Refresh log" title="Refresh log" onClick={reload}><RotateCw /></Button>
          </>}
          <Button asChild variant="outline"><a href={at("watch")}>Open another</a></Button>
        </>} />
        <div className="flex flex-wrap items-center gap-x-3 gap-y-1 text-sm text-muted-foreground"><Badge variant="secondary">{log.kind}</Badge><span className="min-w-0 font-mono text-xs [overflow-wrap:anywhere]">{log.path}</span>{newest > 0 && <span>Last number {ago(new Date(newest * 1000).toISOString())}</span>}</div>
      </div>
      {paused && <p role="status" className="text-xs text-muted-foreground">Automatic updates paused. Refresh manually to read the latest metrics.</p>}
      <ProblemNote problem={problem ?? act.problem} />

      {example ? <Example log={log} /> : <>
      {log.runs.length > 0 && <section aria-label="Runs" className="grid gap-2">
        <ul className="max-h-72 divide-y divide-border overflow-y-auto border-y border-border">
          {log.runs.map(r => {
            const place = chosen.indexOf(r.name)
            return (
              <li key={r.name} className="flex min-w-0 flex-wrap items-center gap-2 py-1.5 text-sm">
                <button type="button" aria-pressed={place >= 0} disabled={place < 0 && full} title={place < 0 && full ? "Five runs at a time" : undefined} className="flex min-w-0 flex-1 items-center gap-2.5 rounded-sm py-1 text-left focus-ring disabled:opacity-50"
                  onClick={() => setPlaces(chosen.map((n, i) => place >= 0 ? i === place ? null : n : i === chosen.indexOf(null) ? r.name : n))}>
                  <i aria-hidden="true" className={cn("h-1 w-4 shrink-0 rounded-full", place < 0 && "bg-gray-alpha-300")} style={place >= 0 ? { background: COLOURS[place] } : undefined} />
                  <span className={cn("min-w-0 truncate", place < 0 && "text-muted-foreground")} title={r.name}>{r.name}</span>
                </button>
                <span className="shrink-0 text-xs text-muted-foreground tabular-nums">step {r.steps.toLocaleString("en")}</span>
                {log.runs.length > 1 && <Button variant={r.name === log.focus ? "secondary" : "outline"} size="xs" aria-pressed={r.name === log.focus}
                  aria-label={"Analyze " + r.name} onClick={() => setFocus(r.name)}>{r.name === log.focus ? "Analyzing" : "Analyze"}</Button>}
                {project && <Button size="xs" variant="outline" disabled={act.going} onClick={() => act.run(async () => { const made = await call<{ run: string }>("keep_log", { project, path, run: r.name }); go("runs", made.run) })}>Keep as a run</Button>}
              </li>
            )
          })}
        </ul>
        <p className="text-xs text-muted-foreground">{count(log.runs.length, "run")}, up to five in the charts. {project ? "Keep as a run saves supported training and validation metrics. A loss series is required." : <>To keep a run, <a href={at("runs")} className="underline underline-offset-2">open a project</a> first.</>}</p>
      </section>}
      {!log.runs.length && <p role="status" className="text-sm text-muted-foreground">
        {log.kind === "Recipe" ? "Viewing a recipe only. Open the run folder to follow metrics as they arrive." :
          log.workflow.findings.length ? "No finite measurements to plot yet. Check the findings below." :
          paused ? "Waiting for training metrics." : "Waiting for training metrics. This view refreshes automatically."}
      </p>}
      {rewards.length > 0 && <div className="flex flex-wrap items-center gap-2 text-xs text-muted-foreground">
        <Button size="sm" variant="outline" onClick={() => setTags([...new Set([...shown, ...rewards.slice(0, 12)])])}>Show reward components</Button>
        <span>Add up to 12 TRL means and standard deviations to the local charts.</span>
      </div>}
      <TrainingWorkflow key={JSON.stringify([path, log.focus])} report={log.workflow} paused={paused || !logRefresh} source={{ path, run: log.focus }} />

      {log.runs.length > 0 && <section aria-label="Numbers" className="grid gap-3">
        <div className="flex flex-wrap items-center gap-1.5">
          {(tags || places || search) && <Button size="xs" variant="ghost" onClick={() => { setTags(null); setPlaces(null); setSearch("") }}>Reset charts</Button>}
          {log.tags.length > MANY && <Input aria-label="Find a number" suggestions={names} value={search} onChange={e => setSearch(e.target.value)} placeholder={`Find one of ${log.tags.length}`} className="h-7 w-44 rounded-full text-xs" />}
          {[...shown, ...names.filter(t => !shown.includes(t))].slice(0, Math.max(MANY, shown.length)).map(t => (
            <button key={t} type="button" aria-pressed={shown.includes(t)} onClick={() => setTags(shown.includes(t) ? shown.filter(x => x !== t) : [...shown, t])}
              className={cn(chip, shown.includes(t) ? "border-foreground bg-foreground text-background" : "border-outline-border text-muted-foreground hover:border-outline-border-hover hover:text-foreground")}><span className="truncate">{t}</span></button>
          ))}
        </div>
        {charts.length ? <div className="grid gap-4 lg:grid-cols-2">{charts.map(c => <LinesChart key={c.tag} name={c.tag} runs={c.runs} />)}</div> : <p className="py-10 text-center text-sm text-muted-foreground">Choose a run and a number.</p>}
      </section>}
      </>}
    </div>
  )
}
