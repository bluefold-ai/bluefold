import { usePreferences } from "@/parts/preferences"
import { useEffect, useState } from "react"
import { ArrowLeft, ChevronDown, Pause, Play, Radio, Square, Terminal } from "lucide-react"
import { call, Problem, useAction } from "@/api"
import { Badge } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"
import { CodeBlock } from "@/components/ui/code-block"
import { Collapsible, CollapsibleContent, CollapsibleTrigger } from "@/components/ui/collapsible"
import { Field, FieldDescription, FieldLabel } from "@/components/ui/field"
import { Input } from "@/components/ui/input"
import { PageHeader, SectionHeader } from "@/components/ui/page-header"
import { ProblemNote } from "@/parts/state"
import { Overview, sourceName, type Snapshot } from "@/parts/trace"
import { AgentMap } from "@/parts/agent-map"
import { at } from "@/route"
import { useNativeWindows } from "@/platform"

type Reading = { cursor: string; changed: boolean; trace: Snapshot | null }
type Props = { project: string | null; ensureProject: () => Promise<string>; onSaved: (id: string) => void }

function Collector() {
  return (
    <Collapsible className="min-w-0 border-t border-border pt-4">
      <CollapsibleTrigger className="group flex items-center gap-2 rounded-sm text-left text-sm font-medium focus-ring">
        <Terminal aria-hidden="true" className="size-4 shrink-0 text-muted-foreground" />
        Collect traces with the window closed
        <ChevronDown aria-hidden="true" className="size-4 shrink-0 transition-transform group-data-[state=open]:rotate-180" />
      </CollapsibleTrigger>
      <CollapsibleContent>
        <div className="grid min-w-0 gap-3 pt-3 text-sm text-pretty text-muted-foreground">
          <p>In a Python environment with Loopomi installed, replace the example paths, case name and version. Use an existing project folder.</p>
          <CodeBlock title="Example command" label="Collector command" wrap code={'python -m loopomi.trace_watch --project "~/Loopomi/Support" --path "~/logs/refund.jsonl" --name "Refund lookup" --version v2'} />
          <p>This command saves new completed turns in the project until you press Ctrl+C. Add <code>--once</code> to import completed records already in the file and exit. Keep the original logs private.</p>
        </div>
      </CollapsibleContent>
    </Collapsible>
  )
}

/** The path stays in this view only. Avoid the shared request cache and route history. */
export function LivePage({ project, ensureProject, onSaved }: Props) {
  const windows = useNativeWindows()
  const { prefs: { liveRefresh } } = usePreferences()
  const [text, setText] = useState("")
  const [path, setPath] = useState("")
  const [paused, setPaused] = useState(false)
  const [retry, setRetry] = useState(0)
  const [reading, setReading] = useState<Reading | null>(null)
  const [focus, setFocus] = useState<{ index: number }>()
  const [checked, setChecked] = useState("")
  const [problem, setProblem] = useState<Problem | null>(null)
  const [name, setName] = useState("")
  const [version, setVersion] = useState("")
  const save = useAction()
  const snapshot = reading?.trace
  const lastError = snapshot?.events.reduce((last, e, i) => e.status === "error" ? i : last, -1) ?? -1

  useEffect(() => {
    if (!path || paused || save.going) return
    let closed = false
    let timer: ReturnType<typeof setTimeout> | undefined
    let previous: string | null = null
    async function poll() {
      try {
        const next = await call<Reading>("poll_trace", { project, path, previous })
        if (closed) return
        previous = next.cursor
        if (next.changed) setReading(next)
        setChecked(new Date().toLocaleTimeString())
        setProblem(null)
      } catch (e) {
        if (closed) return
        setProblem(e instanceof Problem ? e : new Problem("Could not read the log. Check its path and format.", "bad_input", null, null))
      }
      timer = setTimeout(poll, liveRefresh * 1000)
    }
    void poll()
    return () => { closed = true; clearTimeout(timer) }
  }, [project, path, paused, retry, save.going, liveRefresh])

  function stop() {
    setPath("")
    setText("")
    setReading(null)
    setChecked("")
    setPaused(false)
    setFocus(undefined)
    setProblem(null)
    setName("")
    setVersion("")
    save.clear()
  }

  return (
    <div className="grid min-w-0 gap-7">
      <PageHeader title="Live trace" actions={<Button variant="ghost" size="sm" asChild><a href={at("eval")}><ArrowLeft />Back to monitor</a></Button>} description={`Follow one local agent log every ${liveRefresh === 1 ? "second" : liveRefresh + " seconds"} while this page is open. Loopomi hides message text, commands and identifiers. Nothing is saved until you choose to keep a snapshot.`} />
      <div className={path ? "grid min-w-0 gap-3 bg-background sm:sticky sm:top-(--bar-height) sm:z-10" : "grid min-w-0 gap-3"}>
        {!path ? (
          <form onSubmit={e => { e.preventDefault(); setPath(text.trim()) }}>
            <Field>
              <FieldLabel htmlFor="trace-path">Log file path</FieldLabel>
              <div className="flex min-w-0 flex-wrap gap-2">
                <Input id="trace-path" className="flex-1 basis-64" autoComplete="off" spellCheck={false} value={text} onChange={e => setText(e.target.value)} placeholder={windows ? "C:\\Logs\\agent.jsonl" : "~/logs/agent.jsonl"} aria-describedby="path-hint" />
                <Button type="submit" className="h-field" disabled={!text.trim()}><Radio aria-hidden="true" />Start watching</Button>
              </div>
              <FieldDescription id="path-hint">Use the full path to a Codex JSONL or Claude Code stream-json file, or one OpenTelemetry (OTLP) JSON trace. Up to 2 MiB and 5,000 lines or spans.</FieldDescription>
            </Field>
          </form>
        ) : (
          <div className="flex min-w-0 flex-wrap items-center justify-between gap-3 rounded-(--radius-panel) border border-border p-panel">
            <div className="grid min-w-0 flex-1 basis-60 gap-1.5">
              <div className="flex flex-wrap items-center gap-2">
                <Badge variant={paused ? "secondary" : problem ? "warning" : "success"}>{paused ? "Paused" : problem ? "Retrying" : checked ? "Watching" : "Connecting"}</Badge>
                {checked && <span className="text-xs text-muted-foreground tabular-nums">Last read {checked}</span>}
              </div>
              <p className="truncate font-mono text-xs" title={path}>{path}</p>
            </div>
            <div className="flex flex-wrap items-center gap-2">
              {lastError >= 0 && <Button size="sm" variant="ghost" disabled={save.going || !!problem} onClick={() => {
                setPaused(true)
                setFocus({ index: lastError })
                document.getElementById("live-steps")?.scrollIntoView({ block: "nearest" })
              }}>Inspect latest error</Button>}
              <Button variant="outline" disabled={save.going} onClick={() => { if (paused) { save.clear(); setFocus(undefined) } setPaused(!paused) }}>{paused ? <><Play aria-hidden="true" />Resume</> : <><Pause aria-hidden="true" />Pause</>}</Button>
              <Button variant="outline" disabled={save.going} onClick={stop}><Square aria-hidden="true" />Stop</Button>
            </div>
          </div>
        )}
        <ProblemNote problem={problem}>
          <button type="button" className="rounded-sm underline underline-offset-2 focus-ring" onClick={() => { setPaused(false); setRetry(n => n + 1) }}>Retry now</button>
        </ProblemNote>
        {path && reading && !snapshot && !problem && <p role="status" className="text-sm text-muted-foreground">Waiting for a complete event.</p>}
      </div>

      {snapshot && (
        <section className="grid min-w-0 gap-4">
          <SectionHeader title={sourceName[snapshot.source] + (problem ? " · Last valid snapshot" : paused ? " · Paused snapshot" : " · Current snapshot")} />
          <Overview trace={snapshot} />
          {snapshot.notes.length > 0 && <ul className="grid gap-1 text-sm text-muted-foreground">{snapshot.notes.map(note => <li key={note}>{note}</li>)}</ul>}
          <form className="grid min-w-0 gap-2" onSubmit={e => {
            e.preventDefault()
            if (!reading || problem || save.going || !name.trim() || !version.trim()) return
            void save.run(async () => {
              const saved = await call<{ id: string }>("save_trace_snapshot", { project: await ensureProject(), path, cursor: reading.cursor, name: name.trim(), version: version.trim() })
              onSaved(saved.id)
            })
          }}>
            <div className="flex flex-wrap items-end gap-3">
              <Field className="flex-1 basis-56">
                <FieldLabel htmlFor="trace-name">Case name</FieldLabel>
                <Input id="trace-name" placeholder="Refund lookup" maxLength={80} value={name} onChange={e => setName(e.target.value)} autoComplete="off" disabled={save.going} />
              </Field>
              <Field className="flex-1 basis-28">
                <FieldLabel htmlFor="trace-version">Version</FieldLabel>
                <Input id="trace-version" placeholder="v2" maxLength={40} value={version} onChange={e => setVersion(e.target.value)} autoComplete="off" disabled={save.going} />
              </Field>
              <Button className="h-field" type="submit" loading={save.going} disabled={!!problem || !name.trim() || !version.trim()}>Save snapshot</Button>
            </div>
            <FieldDescription>{project ? "Saves the redacted trace and your labels in this project." : "Saving creates a new project for the redacted trace and your labels."} Use a consistent case name across versions.</FieldDescription>
            <ProblemNote problem={save.problem} />
          </form>
          <div id="live-steps" className="min-w-0 scroll-mt-28"><AgentMap key={focus ? "inspect" : "watch"} trace={snapshot} focus={focus} live={!paused && !problem} /></div>
        </section>
      )}
      <Collector />
    </div>
  )
}
