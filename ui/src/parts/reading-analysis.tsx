import { useState } from "react"
import { call, useAction, useCall } from "@/api"
import { Button } from "@/components/ui/button"
import { Input } from "@/components/ui/input"
import type { ReadingLane } from "@/lib/reading-method"
import { time } from "@/lib/words"
import { useCodeLaunch } from "@/parts/code-launch"
import { ProblemNote } from "@/parts/state"
import { useNativeWindows } from "@/platform"

type Props = {
  lane: ReadingLane; project: string; baseline: string; value?: number
  enabled: boolean; busy: boolean; close: () => void
}
type Folder = { root: string; files: string[]; truncated: boolean }
type Report = {
  before: number | null; after: number; fit: string; work: string; basis: string; diff: string
  estimatedUsd: number | null; estimatedSeconds?: number | null; outputUsd?: number | null
  file?: { status: keyof typeof messages; setting?: string; current?: number; diff?: string }
}
const messages = {
  found: "One numeric setting found. Check that this file controls the tested behavior.",
  different: "This file differs from the saved baseline. Verify the active configuration before testing.",
  same: "This file already uses the proposed value. Check which configuration the project loads.",
  missing: "No supported setting found. Choose a configuration file or try another source.",
  ambiguous: "Multiple settings match. Choose a file with one unambiguous value.",
  unsupported: "Couldn’t isolate a numeric literal. Try a simple Python assignment or a JSON, TOML or YAML setting.",
}
const usd = (amount: number) => amount > 0 && amount < 0.000001 ? "< $0.000001" :
  amount.toLocaleString("en-US", { style: "currency", currency: "USD", maximumFractionDigits: 6 })

function Diff({ diff }: { diff: string }) {
  return <pre className="overflow-x-auto rounded-md bg-muted p-2.5 text-xs leading-5" aria-label="Proposed setting diff" tabIndex={0}>
    {diff.split("\n").map((line, index) => <span key={index}
      className={index < 3 ? "text-muted-foreground" : line.startsWith("+") ? "text-success" : "text-destructive"}>
      {index > 0 && "\n"}{line}
    </span>)}
  </pre>
}

export function MissingBaseline({ rows, choose }: { rows: { key: string; label: string }[]; choose: (id: string) => void }) {
  return <label className="grid min-w-0 gap-2">
    The selected baseline is no longer available. Choose another to continue.
    <select className="h-control-md min-w-0 w-full truncate rounded-md border border-input bg-field-surface px-2 focus-ring"
      aria-label="Replacement baseline" value="" onChange={e => choose(e.target.value)}>
      <option value="" disabled>Choose a baseline</option>
      {rows.map(row => <option key={row.key} value={row.key}>{row.label}</option>)}
    </select>
  </label>
}

export function ReadingAnalysis({ project, lane, baseline, value, enabled, busy, close }: Props) {
  const windows = useNativeWindows()
  const launch = useCodeLaunch()
  const [source, enter] = useState("")
  const [folder, open] = useState<Folder>()
  const [path, choose] = useState("")
  const [confirm, review] = useState(false)
  const action = useAction()
  const pick = window.bluefoldChooseAgentFolder
  const checked = useCall<Report>(enabled ? "reading_analysis" : null, {
    project, lane, baseline, value, ...(path && folder ? { root: folder.root, path } : {}),
  })
  const report = checked.data
  const file = report?.file
  function reset() { open(undefined); choose(""); action.clear(); review(false) }
  async function load(path: string) {
    reset()
    enter(path)
    const data = await call<Folder>("code_project", { path: path.trim() })
    open({ ...data, files: data.files.filter(name => /\.(?:py|json|toml|ya?ml)$/i.test(name)) })
  }
  function handoff() {
    if (!folder || !file?.setting || !report || action.going || busy) return
    const instruction = `Review the active configuration. If ${file.setting} is still ${file.current}, propose changing only that setting to ${report.after}. Preserve all other behavior.`
    launch({
      source: folder.root, setting: { path, instruction },
      experiment: lane === "agent" ? undefined : { workspace: lane, name: "Review " + file.setting, instruction },
    })
    close()
  }
  const estimate = report?.estimatedUsd != null ? "Estimated " + usd(report.estimatedUsd) :
    report?.estimatedSeconds ? "Estimated " + time(report.estimatedSeconds) : "Cost unknown"
  return <details className="grid min-w-0 gap-2 text-xs leading-5" hidden={!enabled}>
    <summary className="w-fit cursor-pointer font-medium focus-ring">Project fit and cost{report && " · " + estimate}</summary>
    <div className="mt-2 grid min-w-0 gap-2">
      <ProblemNote problem={checked.problem} />
      {!report && !checked.problem && <p role="status">Checking project settings…</p>}
      {report && <>
        <p>{report.fit}</p>
        <p>{report.work}</p>
        {(report.estimatedUsd != null || report.estimatedSeconds != null || report.outputUsd != null) && <p className="text-muted-foreground">
          {(report.estimatedUsd != null || report.estimatedSeconds != null) && report.basis + " "}
          {report.outputUsd != null && "Output alone can cost up to " + usd(report.outputUsd) + " at the saved rate. "}
          {report.estimatedUsd == null && "Total cost is unknown."}
        </p>}
        {report.before == null && <p className="text-muted-foreground">The trace records retries without the configured limit.</p>}
        {!file?.diff && <Diff diff={report.diff} />}
      </>}
      {!windows && <fieldset disabled={busy || action.going} className="grid min-w-0 gap-2 border-t pt-2">
        <p>Check a local source file. Only the selected file is read. No changes are applied.</p>
        <div className="flex min-w-0 flex-wrap gap-1.5">
          <Input className="min-w-32 flex-1" size="sm" aria-label="Source folder" autoComplete="off" spellCheck={false}
            placeholder="Path to your code" value={source} onChange={e => { reset(); enter(e.target.value) }} />
          {pick && <Button size="sm" variant="ghost" onClick={() => void action.run(async () => {
            const chosen = await pick()
            if (chosen) await load(chosen)
          })}>Choose folder</Button>}
          <Button variant="outline" size="sm" disabled={!source.trim()} loading={action.going}
            onClick={() => void action.run(() => load(source))}>List files</Button>
        </div>
        <ProblemNote problem={action.problem} />
        {folder && (folder.files.length ? <label className="grid min-w-0 gap-1">Source file
          <select className="h-control-md min-w-0 w-full truncate rounded-md border border-input bg-field-surface px-2 focus-ring"
            value={path} onChange={e => { choose(e.target.value); review(false) }}>
            <option value="">Choose a file to inspect</option>
            {folder.files.map(name => <option key={name} value={name}>{name}</option>)}
          </select>
        </label> : <p>No supported Python, JSON, TOML or YAML files found.</p>)}
        {folder?.truncated && <p className="text-muted-foreground">Partial listing. Choose a smaller folder to see more files.</p>}
        {file && <p role="status">{messages[file.status]}</p>}
        {file?.diff && <>
          <p className="text-muted-foreground">Selected setting only · File unchanged</p>
          <Diff diff={file.diff} />
          {confirm ? <>
            <p>Leave this unsaved experiment? A new Code task will start with this file selected. Review the request before sending.</p>
            <div className="flex flex-wrap gap-2">
              <Button variant="outline" size="sm" onClick={() => review(false)}>Keep editing</Button>
              <Button size="sm" onClick={handoff}>Open Code task</Button>
            </div>
          </> : <Button variant="outline" size="sm" className="justify-self-start" onClick={() => review(true)}>Review in Code</Button>}
        </>}
      </fieldset>}
    </div>
  </details>
}
