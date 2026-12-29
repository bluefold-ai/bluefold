import { useState } from "react"
import { call, useAction } from "@/api"
import { Button } from "@/components/ui/button"
import { Input } from "@/components/ui/input"
import { SectionHeader } from "@/components/ui/page-header"
import { EditExperiment } from "./code-launch"
import { ProblemNote } from "./state"

type Adapter = {
  rank: number; custom: boolean; pairs: number; parameters: number; ranks: number[]; dtypes: string[]
  missing: number; invalid: number; mismatched: number; other: number; base: boolean; pinned: boolean
}

function Checks({ report: r }: { report: Adapter }) {
  const issues = [
    r.missing && r.missing + " modules are missing one side of the A/B pair.",
    r.invalid && r.invalid + " pairs have incompatible matrix dimensions or dtypes.",
    r.mismatched && r.mismatched + " pairs disagree with the configured rank."
  ].filter(Boolean)
  const followups = [
    r.custom && "Custom rank patterns are present. Check each module against the intended pattern manually.",
    !r.base && "Record the base model before loading the adapter.",
    !r.pinned && "Pin the base model revision to the exact commit used for training.",
    r.other && r.other + " other tensors have byte-range checks only."
  ].filter(Boolean)
  return <section aria-label="Adapter metadata" className="grid min-w-0 gap-3 border-t pt-4">
    <SectionHeader title={issues.length ? "Review LoRA pairs" : "LoRA matrix dimensions match"}
      description="Checks cover linear LoRA A/B shapes, data types and tensor byte ranges. Loading and quality remain untested." />
    <dl className="grid min-w-0 grid-cols-2 gap-3 sm:grid-cols-3">
      {[
        ["Compatible pairs", r.pairs], ["Paired parameters", r.parameters.toLocaleString("en")], ["Configured rank", r.rank],
        ["Observed ranks", r.ranks.join(", ") || "Unknown"], ["Dtypes", r.dtypes.join(", ") || "Unknown"],
        ["Base model", !r.base ? "Missing" : r.pinned ? "Commit specified" : "Unpinned"]
      ].map(([key, value]) => <div key={key} className="min-w-0">
        <dt className="text-muted-foreground">{key}</dt><dd className="max-h-24 overflow-auto font-medium tabular-nums">{value}</dd>
      </div>)}
    </dl>
    {issues.map((issue, i) => <p key={i} className="text-warning">{issue}</p>)}
    {followups.map((note, i) => <p key={i}>{note}</p>)}
    <div><EditExperiment label="Edit adapter code" experiment={{workspace:"training", name:"LoRA export check", instruction: [
      "Review the attached PEFT LoRA export code. Configured rank " + r.rank + ". " + r.pairs + " shape-compatible linear pairs.",
      ...issues, ...followups, "Add a metadata test using synthetic matrices. Check the pinned base model and compare practice quality separately before adopting the adapter."
    ].join("\n")}} /></div>
  </section>
}

export function TrainingAdapter() {
  const [path, setPath] = useState("")
  const [report, setReport] = useState<Adapter>()
  const action = useAction()
  return <div className="grid min-w-0 gap-3 text-xs leading-5">
    <p>Check a local adapter_config.json and adapter_model.safetensors together. Loopomi reads the configuration and tensor header without loading weights, executing code or downloading the base model.</p>
    <form className="grid min-w-0 gap-2" onSubmit={e => {
      e.preventDefault()
      if (!path.trim() || action.going) return
      setReport(undefined)
      void action.run(async () => setReport(await call<Adapter>("training_adapter", {path: path.trim()})))
    }}>
      <label htmlFor="adapter-directory">PEFT adapter folder</label>
      <div className="flex min-w-0 flex-wrap gap-2">
        <Input id="adapter-directory" autoComplete="off" spellCheck={false} disabled={action.going} placeholder="~/training/checkpoint-100"
          value={path} onChange={e => {setPath(e.target.value); setReport(undefined); action.clear()}} className="min-w-40 flex-1" />
        <Button type="submit" disabled={action.going || !path.trim()}>Check adapter</Button>
      </div>
    </form>
    <ProblemNote problem={action.problem} />
    {report && <Checks report={report} />}
  </div>
}
