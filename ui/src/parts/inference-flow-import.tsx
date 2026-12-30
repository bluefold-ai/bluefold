import { useLayoutEffect, useRef, useState } from "react"
import { FileUp } from "lucide-react"
import { Button } from "@/components/ui/button"
import { Dropzone, DropzoneTrigger } from "@/components/ui/dropzone"
import { type FlowChoices, kernelChoices, requestChoices } from "@/lib/inference-flow-import"
import type { FlowSnapshot } from "@/lib/inference-flow-types"
import { type Kernel, parseNsight, profileByteLimit } from "@/lib/nsight"
import { parseVllm } from "@/lib/vllm"
import { FlowPicker } from "./inference-flow-benchmark"

type Change<T> = (choice: T | null) => void
type FileProps<T> = {
  name: string; label: string; accept: string; hint: string; limit: number
  parse: (text: string) => FlowChoices<T>; onChange: Change<T>
}

// Bound both lists even for the largest supported reports.
const batch = 320

export function FlowChoicePicker<T>({ choices, label, rank, choose }: {
  choices: FlowChoices<T>; label: string; rank: number; choose: (rank: number) => void
}) {
  const start = Math.floor(rank / batch) * batch
  const change = (next: string) => choose(Number(next))
  return <>
    {choices.size > batch && <FlowPicker label={label + " ranks"} value={String(start)} change={change}
      options={Array.from({ length: Math.ceil(choices.size / batch) }, (_, i) => [
        String(i * batch), "Ranks " + (i * batch + 1) + "–" + Math.min((i + 1) * batch, choices.size),
      ])} />}
    <FlowPicker label={label} value={String(rank)} change={change}
      options={Array.from({ length: Math.min(batch, choices.size - start) }, (_, i) => [
        String(start + i), choices.option(start + i),
      ])} />
  </>
}

export function LocalReport<T>({ name, label, accept, hint, limit, parse, onChange }: FileProps<T>) {
  const [choices, setChoices] = useState<FlowChoices<T>>()
  const [rank, setRank] = useState(0)
  const [problem, setProblem] = useState("")
  const [busy, setBusy] = useState(false)
  const request = useRef(0)
  useLayoutEffect(() => () => { request.current++; onChange(null) }, [onChange])

  function clear(message = "") {
    request.current++
    setProblem(message)
    setBusy(false)
    setChoices(undefined)
    setRank(0)
    onChange(null)
  }

  async function read(file: File) {
    if (file.size > limit) return clear("Choose a file up to " + limit / 1048576 + " MiB.")
    clear()
    const id = request.current
    setBusy(true)
    try {
      const bytes = await file.arrayBuffer()
      if (id !== request.current) return
      const result = parse(new TextDecoder("utf-8", { fatal: true }).decode(bytes))
      setChoices(result)
      onChange(result.pick(0))
    } catch (error) {
      if (id === request.current) setProblem(error instanceof Error && error.constructor === Error
        ? error.message : "Choose a readable UTF-8 file.")
    } finally {
      if (id === request.current) setBusy(false)
    }
  }

  return <div className="flex min-w-0 flex-wrap items-center gap-x-2 gap-y-1 text-xs text-muted-foreground">
    <Dropzone accept={accept} inputLabel={name} disabled={busy} onFiles={([file]) => void read(file)}
      onReject={() => { clear("Choose one " + name + " file."); return false }}
      className="min-h-0 w-fit flex-row rounded-md border-border bg-transparent p-0.5">
      <DropzoneTrigger size="sm" loading={busy}><FileUp />{choices ? "Change " : "Open "}{name}</DropzoneTrigger>
    </Dropzone>
    {choices ? <>
      {label && <FlowChoicePicker label={label} choices={choices} rank={rank}
        choose={next => { setRank(next); onChange(choices.pick(next)) }} />}
      <Button variant="ghost" size="xs" aria-label={"Clear " + name} onClick={() => clear()}>Clear</Button>
      <span role="status">{choices.note}</span>
    </> : problem ? <span role="alert" className="text-destructive">{problem}</span>
      : <span role="status">{busy ? "Reading…" : hint}</span>}
  </div>
}

export function FlowImport({ onChange }: { onChange: Change<FlowSnapshot> }) {
  return <LocalReport name="vLLM report JSON" label="Completed request" accept=".json" limit={32 * 1024 * 1024}
    hint="vllm bench serve --save-result --save-detailed · Local only · 32 MiB max"
    parse={text => requestChoices(parseVllm(text, { includeFlow: true }))} onChange={onChange} />
}

export function FlowProfile({ onChange }: { onChange: Change<Kernel> }) {
  return <LocalReport name="Nsight profile CSV" label="Profiled kernel" accept=".csv" limit={profileByteLimit}
    hint="Compute raw or Systems kernel summary · Local only · 16 MiB max"
    parse={text => kernelChoices(parseNsight(text))} onChange={onChange} />
}
