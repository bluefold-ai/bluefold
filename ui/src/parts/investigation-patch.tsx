import { useEffect, useRef, useState } from "react"
import { FileDiff } from "lucide-react"
import { call, useAction } from "@/api"
import { Button } from "@/components/ui/button"
import { Dialog, DialogContent, DialogHeader, DialogDescription, DialogTitle } from "@/components/ui/dialog"
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select"
import { useNativeWindows } from "@/platform"
import { Approval } from "./agent-approval"
import { useAgentChoice } from "./agent-switcher"
import { CodeDiff, type Change } from "./code-diff"
import { ReviewRequest, type Preview } from "./code-panes"
import type { Links } from "./investigation"
import type { SourceReport } from "./project-reader"
import { ProblemNote } from "./state"

type Draft = { id: string; summary: string; changes: Change[] }
type Check = { files: { after: { ok: boolean; line: number | null } | null }[] }
const discard = (id: string) => { void call("discard_code", { id }).catch(() => {}) }

export function InvestigationPatch({ report, instruction, files, preferred }: {
  report?: SourceReport | null; instruction: string; files: Links; preferred?: string
}) {
  const windows = useNativeWindows()
  const [selected, choose] = useState<string>()
  const [review, show] = useState<{ file: string; root: string; instruction: string }>()
  if (windows || !report || !files.length) return null
  if (report.source.kind !== "local") return <p className="cd-muted">For a patch, import a local checkout of this revision. Remote sources are read-only.</p>
  const root = report.source.path
  const best = files[0].rank >= 2 && files[0].rank !== files[1]?.rank ? files[0].path : undefined
  const file = [selected, preferred, best].find(path => files.some(f => f.path === path))
  return <div className="grid min-w-0 gap-2 border-y py-3">
    <h4>Generate a patch and test plan</h4>
    <Select value={file ?? ""} onValueChange={choose}>
      <SelectTrigger className="w-full min-w-0" aria-label="Patch source"><SelectValue placeholder="Choose one source file"/></SelectTrigger>
      <SelectContent>{files.map(f => <SelectItem key={f.path} value={f.path}>{f.path}</SelectItem>)}</SelectContent>
    </Select>
    <p className="cd-muted">Review the exact request locally before sending one file and the selected evidence to an agent.</p>
    <Button className="justify-self-start" disabled={!file} onClick={() => file && show({ root, file, instruction })}>
      <FileDiff/>Preview patch request</Button>
    {review && <PatchDialog {...review} close={() => show(undefined)}/>}
  </div>
}

function PatchDialog({ file, root, instruction, close }: { file: string; root: string; instruction: string; close: () => void }) {
  const { ask } = useAgentChoice(true)
  const action = useAction()
  const [preview, setPreview] = useState<Preview>()
  const [draft, setDraft] = useState<Draft>()
  const [check, checked] = useState<Check>()
  const [undo, remember] = useState<string>()
  const handle = useRef<string | null>(null)
  const [sent, markSent] = useState(false)
  const { run } = action
  useEffect(() => {
    let alive = true
    void run(async () => {
      const data = await call<Preview>("code_preview", { root, files: [file], instruction: instruction +
        "\nEdit only the selected file. Include the hypothesis, one controlled experiment, pass and rollback criteria in your summary. Flag missing evidence. Do not run anything." })
      if (!alive) return discard(data.id)
      handle.current = data.id
      setPreview(data)
    })
    return () => { alive = false; if (handle.current) discard(handle.current); handle.current = null }
  }, [root, file, instruction, run])
  const syntax = check?.files[0]?.after
  const blocked = action.going || !check || syntax?.ok === false
  return <Dialog open onOpenChange={value => { if (!value && (!action.going || !draft)) close() }}>
    <DialogContent className="flex h-[min(88dvh,52rem)] flex-col gap-3 overflow-hidden sm:max-w-[min(64rem,94vw)]">
      <DialogHeader>
        <DialogTitle>{undo ? "Patch applied locally" : draft ? "Proposed experiment" : "Review patch request"}</DialogTitle>
        <DialogDescription className="break-all">{root}/{file}</DialogDescription>
      </DialogHeader>
      <div className="flex min-h-0 flex-1 flex-col overflow-hidden rounded-md border text-xm">
        {draft ? <>
          <p className="max-h-[35%] shrink-0 overflow-auto border-b p-3 whitespace-pre-wrap [overflow-wrap:anywhere]">{draft.summary}</p>
          {draft.changes.length > 0 && <CodeDiff changes={draft.changes} active={file} onActive={() => {}}/>}
        </> : preview ? <ReviewRequest preview={preview}/> : !action.problem && <p className="p-3">Preparing local preview…</p>}
      </div>
      <ProblemNote problem={action.problem}/>
      {sent && !draft && <div className="cd-row">
        <p className="text-xs">{action.going ? "Generating a patch and experiment plan…" : "Close this review and preview the current file to retry."}</p>
        <Button variant="outline" onClick={close}>{action.going ? "Stop request" : "Close review"}</Button>
      </div>}
      {preview && !draft && !sent && <Approval label="Patch agent" ready busy={action.going} action="Generate patch"
        description="Send this file and the experiment request to" send={choice => void run(async () => {
          markSent(true)
          const result = await ask<Draft>("draft_code", { id: preview.id, approved: true }, choice)
          if (handle.current !== preview.id) return discard(result.id)
          handle.current = result.id
          setDraft(result)
          if (result.changes.length) checked(await call<Check>("check_code", { id: result.id }))
        })}/>}
      {draft && !check && !action.going && action.problem && <Button variant="outline"
        onClick={() => void run(async () => checked(await call<Check>("check_code", { id: draft.id })))}>Retry syntax check</Button>}
      {draft && (undo ? <div className="cd-row">
        <p className="text-xs">No job was launched. Closing this review ends the undo option.</p>
        <Button variant="outline" disabled={action.going} onClick={() => void run(async () => {
          await call("undo_code", { id: undo, approved: true })
          close()
        })}>Undo patch</Button>
      </div> : draft.changes.length ? <div className="cd-row">
        <p className="text-xs">{!check ? "Waiting for syntax check" : !syntax ? "No syntax check for this file type" :
          syntax.ok ? "Syntax passed" : "Syntax failed" + (syntax.line ? " on line " + syntax.line : "")} · No project code was run.</p>
        <Button disabled={blocked} onClick={() => void run(async () => {
          const result = await call<{ undo: string }>("apply_code", { id: draft.id, approved: true })
          handle.current = result.undo
          remember(result.undo)
        })}>Apply patch locally</Button>
      </div> : <p>No edits proposed.</p>)}
    </DialogContent>
  </Dialog>
}
