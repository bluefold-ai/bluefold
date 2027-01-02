import { useRef, useState } from "react"
import { GitCompareArrows, Upload } from "lucide-react"
import { useAction } from "@/api"
import { Button } from "@/components/ui/button"
import { Dropzone, DropzoneDescription, DropzoneHeader, DropzoneTitle, DropzoneTrigger } from "@/components/ui/dropzone"
import { SegmentedControl, SegmentedControlItem } from "@/components/ui/segmented-control"
import { Textarea } from "@/components/ui/textarea"
import { ProblemNote } from "@/parts/state"

export type VersionInput = { baseline: string; candidate: string; policy?: string; workspace: "agent" | "inference" }

type Props = {
  busy: boolean; submit: (input: VersionInput) => void
  initialPolicy?: string; initialWorkspace?: VersionInput["workspace"]
}

// Keep the original bytes' meaning, including duplicate JSON keys, for the same parser as the CLI.
async function read(file: File, label: string, policy = false) {
  if (file.size > (policy ? 64 * 1024 : 8 * 1024 * 1024))
    throw Error(label + " must be at most " + (policy ? "64 KiB." : "8 MiB."))
  const bytes = await file.arrayBuffer()
  let value: string
  try { value = new TextDecoder("utf-8", { fatal: true, ignoreBOM: true }).decode(bytes) }
  catch { throw Error("Save " + label + " as UTF-8 and choose it again.") }
  if (!value.trim()) throw Error(label + " is empty. Choose another file.")
  return value
}

function ResultFile({ title, file, change, disabled }: {
  title: string; file?: File; change: (file?: File) => void; disabled: boolean
}) {
  const [rejected, setRejected] = useState(false)
  return <Dropzone inputLabel={title + " JSONL"} disabled={disabled}
    onFiles={([next]) => { setRejected(false); change(next) }}
    onReject={() => { setRejected(true); change(); return false }}
    className="min-h-0 min-w-0 items-start gap-3 rounded-lg border border-border bg-transparent p-4 text-left">
    <DropzoneHeader className="w-full min-w-0 items-start">
      <DropzoneTitle>{title}</DropzoneTitle>
      <DropzoneDescription className="max-w-full truncate text-xm" aria-live="polite">
        {file?.name ?? "Drop a JSONL file here"}
      </DropzoneDescription>
    </DropzoneHeader>
    {rejected && <p role="alert" className="text-xs text-warning">Choose one file for this version.</p>}
    <DropzoneTrigger size="sm" aria-label={(file ? "Change " : "Choose ") + title.toLowerCase() + " file"}>
      <Upload />{file ? "Change file" : "Choose file"}
    </DropzoneTrigger>
  </Dropzone>
}

export function VersionInputs({ busy, submit, initialPolicy = "", initialWorkspace = "agent" }: Props) {
  const [baseline, setBaseline] = useState<File>()
  const [candidate, setCandidate] = useState<File>()
  const [policy, setPolicy] = useState(initialPolicy)
  const [workspace, setWorkspace] = useState(initialWorkspace)
  const upload = useRef<HTMLInputElement>(null)
  const action = useAction()
  const policyFile = useAction()
  const disabled = busy || action.going || policyFile.going
  const ready = baseline && candidate && !disabled && !policyFile.problem
  function editPolicy(value: string) {
    policyFile.clear()
    setPolicy(value)
  }

  return <form className="grid min-w-0 gap-4" onSubmit={event => {
    event.preventDefault()
    if (!ready) return
    void action.run(async () => {
      if (new TextEncoder().encode(policy).length > 64 * 1024) throw Error("Policy TOML must be at most 64 KiB.")
      const [before, after] = await Promise.all([read(baseline, "Baseline JSONL"), read(candidate, "Candidate JSONL")])
      submit({ baseline: before, candidate: after, workspace, ...(policy.trim() && { policy }) })
    })
  }}>
    <div className="flex flex-wrap items-center gap-x-3 gap-y-1">
      <span className="font-medium">Workspace</span>
      <SegmentedControl aria-label="Comparison workspace" value={workspace} disabled={disabled}
        onValueChange={value => setWorkspace(value === "inference" ? "inference" : "agent")}>
        <SegmentedControlItem value="agent">Agent</SegmentedControlItem>
        <SegmentedControlItem value="inference">Inference</SegmentedControlItem>
      </SegmentedControl>
    </div>
    <div className="grid min-w-0 gap-3 @xl:grid-cols-2">
      <ResultFile title="Baseline" file={baseline} change={file => { action.clear(); setBaseline(file) }} disabled={disabled} />
      <ResultFile title="Candidate" file={candidate} change={file => { action.clear(); setCandidate(file) }} disabled={disabled} />
    </div>
    <div className="grid gap-2 text-xs text-muted-foreground">
      <p>Match the same IDs, prompts and expected answers in both files. Use one UTF-8 JSON object per task, up to 5,000 tasks and 8 MiB per file.</p>
      <details className="min-w-0">
        <summary className="w-fit cursor-pointer rounded-sm text-foreground focus-ring">Example JSONL row</summary>
        <pre className="my-2 whitespace-pre-wrap rounded-md bg-muted p-3 text-foreground [overflow-wrap:anywhere]">{'{"id":"T-03","prompt":"Renew my membership","expected":"membership","response":"shipping","durationMs":120,"costUsd":0.01}'}</pre>
        <p>Each row needs <code>id</code>, <code>prompt</code>, <code>expected</code> and <code>response</code> as text. Include measurements on both versions for any limits you set.</p>
      </details>
    </div>
    <div className="grid min-w-0 gap-2 border-y py-3">
      <details open={!!initialPolicy}>
        <summary className="w-fit cursor-pointer rounded-sm font-medium focus-ring">
          Regression policy <span className="font-normal text-muted-foreground">· {policyFile.problem ? "Check file" : policy.trim() ? "Custom TOML" : "Default"}</span>
        </summary>
        <div className="mt-3 grid min-w-0 gap-2">
          <p className="text-xs text-muted-foreground">Use the same flat TOML file as <code>yoomi regression --policy</code>, up to 64 KiB. A minimum pass rate can allow existing failures.</p>
          <Textarea aria-label="Policy TOML" value={policy} disabled={disabled} spellCheck={false}
            className="h-40 min-w-0 field-sizing-fixed font-mono text-xs md:text-xs"
            placeholder={"min_pass_rate = 95\nrequire_checks = true\ndeadline_ms = 3000\nbudget_usd = 0.10\nmax_p95_ms = 2000\nmax_tokens_per_pass = 1200\nmax_cost_per_pass = 0.04"}
            onChange={event => { action.clear(); editPolicy(event.target.value) }} />
          <div className="flex flex-wrap gap-2">
            <input ref={upload} hidden type="file" accept=".toml" aria-label="Policy TOML file" disabled={disabled}
              onChange={event => {
                const file = event.target.files?.[0]
                event.target.value = ""
                if (file) void policyFile.run(async () => { action.clear(); setPolicy(await read(file, "Policy TOML", true)) })
              }} />
            <Button type="button" variant="secondary" size="sm" disabled={disabled} loading={policyFile.going} onClick={() => upload.current?.click()}><Upload />Open TOML</Button>
            <Button type="button" variant="ghost" size="sm" disabled={disabled} onClick={() => { action.clear(); editPolicy("") }}>Use defaults</Button>
          </div>
        </div>
      </details>
      <p className="text-xs text-muted-foreground">
        {!policy.trim() && "Every candidate task must pass. "}A new regression always fails. Missing evidence prevents a pass.
      </p>
    </div>
    <ProblemNote problem={policyFile.problem ?? action.problem} />
    <Button className="w-fit" type="submit" disabled={!ready} loading={busy || action.going}>
      <GitCompareArrows />Compare versions
    </Button>
  </form>
}
