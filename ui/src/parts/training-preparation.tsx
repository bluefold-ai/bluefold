import { useEffect, useRef, useState } from "react"
import { Bot, TableProperties } from "lucide-react"
import { call, useAction } from "@/api"
import { Button } from "@/components/ui/button"
import { Dialog, DialogContent, DialogDescription, DialogHeader, DialogTitle, DialogTrigger } from "@/components/ui/dialog"
import { Field, FieldDescription, FieldLabel } from "@/components/ui/field"
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select"
import { Textarea } from "@/components/ui/textarea"
import { count } from "@/lib/words"
import { useNativeWindows } from "@/platform"
import { Approval } from "./agent-approval"
import { useAgentChoice } from "./agent-switcher"
import { ProblemNote } from "./state"

const labels = { prompt: "Prompt", response: "Answer", chosen: "Chosen", rejected: "Rejected", a: "Option A", b: "Option B", pick: "Winner (A/B)" }
const modes = { sft: "SFT · Answer", dpo: "DPO · Pair", vote: "DPO · A/B votes", review: "Choose a format" }
type Role = keyof typeof labels
type Mode = keyof typeof modes
type Mapping = { source: string; mode: Mode } & Record<Role, string>
type Source = { source: string; rows: number; columns: { name: string; missing: number }[]; mapping: Mapping }
type Inventory = { sources: Source[]; message: string; stamp: string; excluded: number }
type Preview = {
  stamp: string; pools: Record<string, number>; held: number; reasons: Record<string, number>
  examples: { source: string; row: number; reason: string }[]
}
type Props = { project: string; disabled?: boolean; onPrepared: (file: { name: string; file: string }) => void }
const roles: Record<Mode, Role[]> = { sft: ["prompt", "response"], dpo: ["prompt", "chosen", "rejected"], vote: ["prompt", "a", "b", "pick"], review: [] }
const lines = (text: string) => text.split("\n").map(v => v.trim()).filter(Boolean)

function MapColumns({ info, file, value, busy, edit }: {
  info: Source; file: string; value: Mapping; busy: boolean; edit: (value: Mapping) => void
}) {
  function change(mode: Mode) {
    const next = { ...value, mode }
    for (const field of Object.keys(labels) as Role[]) {
      next[field] = roles[mode].includes(field) ? value[field] || info.mapping[field] : ""
    }
    edit(next)
  }
  return <fieldset disabled={busy} className="grid min-w-0 gap-3 border-t border-border pt-3">
    <div className="flex flex-wrap items-center gap-2">
      <div className="min-w-0 flex-1 basis-40 text-sm">
        <p className="truncate font-medium" title={file}>{info.source} · {file.split(/[/\\]/).at(-1)}</p>
        <p className="text-xs text-muted-foreground">{count(info.rows, "row")} · {count(info.columns.length, "text column")}</p>
      </div>
      <Select value={value.mode} onValueChange={v => change(v as Mode)} disabled={busy}>
        <SelectTrigger aria-label={info.source + " format"} className="w-full sm:w-48"><SelectValue>{modes[value.mode]}</SelectValue></SelectTrigger>
        <SelectContent>{(["sft", "dpo", "vote"] as const).map(id => <SelectItem key={id} value={id}>{modes[id]}</SelectItem>)}</SelectContent>
      </Select>
    </div>
    <div className="grid gap-3 sm:grid-cols-2">
      {roles[value.mode].map(role => {
        const id = "prepare-" + info.source + "-" + role
        const missing = info.columns.find(c => c.name === value[role])?.missing
        return <Field key={id} className="gap-1">
          <FieldLabel htmlFor={id}>{labels[role]}</FieldLabel>
          <Select value={value[role]} disabled={busy} onValueChange={v => edit({ ...value, [role]: v })}>
            <SelectTrigger id={id} className="w-full"><SelectValue placeholder="Choose column" /></SelectTrigger>
            <SelectContent position="popper">{info.columns.map(c => <SelectItem value={c.name} key={c.name} className="max-w-[75vw] [overflow-wrap:anywhere]">{c.name}</SelectItem>)}</SelectContent>
          </Select>
          {!!missing && <FieldDescription>{missing.toLocaleString("en")} missing or non-text</FieldDescription>}
        </Field>
      })}
    </div>
  </fieldset>
}

function PreparationForm({ project, onPrepared }: Props) {
  const windows = useNativeWindows()
  const { ask } = useAgentChoice()
  const action = useAction()
  const busy = action.going
  const mounted = useRef(true)
  useEffect(() => {
    mounted.current = true
    return () => { mounted.current = false }
  }, [])
  const [raw, setRaw] = useState("")
  const [excluded, setExcluded] = useState("")
  const [inventory, setInventory] = useState<Inventory>()
  const [mappings, setMappings] = useState<Mapping[]>([])
  const [request, setRequest] = useState(false)
  const [suggested, setSuggested] = useState(false)
  const [preview, setPreview] = useState<Preview>()
  const [method, setMethod] = useState("")
  const paths = lines(raw)
  const inputs = { paths, reserved: lines(excluded) }
  const selected = mappings.length && mappings.every(m => m.mode !== "review" && roles[m.mode].every(r => m[r]))
  const inspect = () => action.run(async () => {
    const result = await call<Inventory>("training_inventory", inputs)
    setInventory(result)
    setMappings(result.sources.map(s => s.mapping))
    setSuggested(false)
  })
  const check = () => action.run(async () => {
    setRequest(false)
    const result = await call<Preview>("preview_training_preparation", { ...inputs, mappings, stamp: inventory?.stamp })
    setPreview(result)
    setMethod(Object.keys(result.pools).find(k => result.pools[k] >= 8) ?? "")
  })
  const apply = () => action.run(async () => {
    const result = await call<{ name: string; file: string }>("prepare_training_data", {
      ...inputs, project, mappings, method, stamp: preview?.stamp, approved: true,
    })
    if (mounted.current) onPrepared(result)
  })
  const cleanup = () => { action.clear(); setPreview(undefined); setRequest(false) }

  return <>
    <DialogHeader>
      <DialogTitle>Prepare training data</DialogTitle>
      <DialogDescription>{!inventory ? "Combine local exports with different columns. Loopomi checks the files locally and keeps the originals intact."
        : preview ? "Check what will enter the run. Each pool is split separately when you use it."
        : "Check the format and columns for each source. Map only the fields you intend to train on."}</DialogDescription>
    </DialogHeader>
    {!inventory ? <>
      <Field>
        <FieldLabel htmlFor="prepare-paths">Source paths</FieldLabel>
        <Textarea id="prepare-paths" autoComplete="off" spellCheck={false} disabled={busy} value={raw}
          onChange={e => { setRaw(e.target.value); action.clear() }} placeholder={"~/data/tickets.csv\n/mnt/data/ratings.jsonl"} />
        <FieldDescription>One local or mounted file per line. Use unsplit examples with flat text columns. Combine up to 8 files and 20,000 rows across JSONL, JSON, CSV, TSV or Parquet.</FieldDescription>
      </Field>
      <Field>
        <FieldLabel htmlFor="prepare-reserved">Exclude questions</FieldLabel>
        <Textarea id="prepare-reserved" autoComplete="off" spellCheck={false} disabled={busy} value={excluded}
          onChange={e => { setExcluded(e.target.value); action.clear() }} placeholder="/mnt/data/validation.jsonl" />
        <FieldDescription>Optional. List validation or test files with prompt or messages columns. Matching prompts are held back locally. These files will not become the new splits.</FieldDescription>
      </Field>
      <Button className="justify-self-end" disabled={!paths.length || busy} loading={busy} onClick={inspect}>Inspect files</Button>
    </> : !preview ? <>
      <div className="flex flex-wrap items-center gap-2 text-xm">
        <Button size="sm" variant="outline" disabled={busy} onClick={() => { cleanup(); setInventory(undefined) }}>Change files</Button>
        {!!inventory.excluded && <span className="text-muted-foreground">{count(inventory.excluded, "reserved prompt")}</span>}
        {!windows && <Button size="sm" variant="outline" className="ml-auto" aria-expanded={request} disabled={busy}
          onClick={() => { action.clear(); setRequest(!request) }}><Bot />Ask my agent</Button>}
      </div>
      {request && <div className="grid min-w-0 gap-3 text-sm">
        <p>Review the exact request. It includes column names and counts. File paths, example values and exclusion files stay local.</p>
        <pre className="max-h-48 overflow-auto rounded-md bg-muted p-3 text-xs whitespace-pre-wrap [overflow-wrap:anywhere]">{inventory.message}</pre>
        <Approval label="Mapping" description="Send this column summary to" action="Suggest mappings" ready busy={busy}
          send={choice => void action.run(async () => {
            const reply = await ask<{ mappings: Mapping[] }>("suggest_training_mapping", {
              ...inputs, project, approved: true, stamp: inventory.stamp,
            }, choice)
            setMappings(reply.mappings)
            setSuggested(true)
            setRequest(false)
          })} />
      </div>}
      {!suggested && !request && <p className="text-xs text-muted-foreground">Review the local matches. A/B votes require a column containing A or B. Ties and missing answers go to review.</p>}
      {suggested && <p role="status" className="text-xm">Agent suggestions loaded. Check each assignment before previewing.</p>}
      {inventory.sources.map((s, i) => <MapColumns key={s.source} info={s} file={paths[i]} value={mappings[i]} busy={busy}
        edit={next => { action.clear(); setMappings(old => old.map((m, j) => i === j ? next : m)) }} />)}
      <Button className="justify-self-end" disabled={!selected || busy} loading={busy && !request} onClick={check}>Preview cleanup</Button>
    </> : <>
      <div className="grid gap-2">
        {Object.entries(preview.pools).map(([name, n]) => <label key={name} className="flex items-center gap-3 rounded-md border border-border px-3 py-2 text-sm">
          <input type="radio" name="prepared-pool" disabled={n < 8 || busy} checked={name === method} onChange={() => setMethod(name)} />
          <span className="font-medium">{name.toUpperCase()}</span>
          <span className="ml-auto tabular-nums text-muted-foreground">{count(n, "example")}{n < 8 && " · Need at least 8"}</span>
        </label>)}
      </div>
      <div className="grid gap-2 text-xm" role="status">
        <h3 className="font-medium">{count(preview.held, "row")} held for review</h3>
        {Object.entries(preview.reasons).map(([reason, n]) => <div className="flex justify-between" key={reason}>
          <span>{reason}</span><span className="tabular-nums">{n.toLocaleString("en")}</span>
        </div>)}
        {!!preview.held && <details><summary className="w-fit cursor-pointer">Review record numbers</summary>
          <ul className="mt-2 max-h-40 overflow-y-auto text-xs text-muted-foreground">{preview.examples.map(item =>
            <li key={item.source + "-" + item.row}>{item.source} · Row {item.row} · {item.reason}</li>)}</ul>
          {preview.held > preview.examples.length && <p>Showing the first {preview.examples.length} records.</p>}
        </details>}
      </div>
      <FieldDescription>Loopomi writes the selected pool and a review manifest to this project. The new run will check the splits before training.</FieldDescription>
      <div className="flex flex-wrap justify-between gap-2">
        <Button variant="outline" disabled={busy} onClick={cleanup}>Edit mappings</Button>
        <Button disabled={!method || busy} loading={busy} onClick={apply}>Use prepared data</Button>
      </div>
    </>}
    <ProblemNote problem={action.problem} />
  </>
}

export function TrainingPreparation({ project, disabled, onPrepared }: Props) {
  const windows = useNativeWindows()
  const [open, setOpen] = useState(false)
  return <Dialog open={open} onOpenChange={setOpen}>
    <DialogTrigger asChild><Button type="button" variant="outline" size="sm" disabled={disabled}><TableProperties />{windows ? "Combine files" : "Prepare data"}</Button></DialogTrigger>
    <DialogContent className="grid-cols-[minmax(0,1fr)] sm:max-w-2xl">
      <PreparationForm project={project} onPrepared={file => { setOpen(false); onPrepared(file) }} />
    </DialogContent>
  </Dialog>
}
