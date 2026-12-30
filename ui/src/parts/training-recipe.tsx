import { useState } from "react"
import { Download, FileCog } from "lucide-react"
import { call, useAction } from "@/api"
import { Button } from "@/components/ui/button"
import { CodeBlock } from "@/components/ui/code-block"
import { Dialog, DialogContent, DialogDescription, DialogHeader, DialogTitle, DialogTrigger } from "@/components/ui/dialog"
import { Field, FieldDescription, FieldLabel } from "@/components/ui/field"
import { Input } from "@/components/ui/input"
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select"
import { ProblemNote } from "./state"

type Preset = { model?: string; method?: string; rows?: number; template?: string; tuning?: string }
type Recipe = {
  version: string; files: Record<string, string>; command: string; warnings: string[]; data: string
  archive: string; filename: string; batch: number; updates: number | null
}

const methods = {
  sft: "SFT", dpo: "DPO", ipo: "IPO", orpo: "ORPO", simpo: "SimPO", kto: "KTO", rm: "Reward modeling",
}
const guidance: Record<string, string> = {
  sft: "Learn a reference response for each prompt.",
  dpo: "Compare chosen and rejected responses against a reference policy.",
  ipo: "Target a preference margin using length-normalized log probabilities.",
  orpo: "Combine supervised learning and odds-ratio preference loss in one model.",
  simpo: "Learn a target margin between length-normalized response scores without a reference model.",
  kto: "Learn from a single response with a true or false feedback label. Include both labels.",
  rm: "Score pairs of responses with a reward model. Use the higher-ranked answer as chosen.",
}
const templates = ["qwen3_nothink", "qwen3", "qwen", "llama3", "llama2", "gemma2", "gemma3", "mistral", "deepseek3", "deepseekr1", "chatml", "default"]
const templateNames = Object.fromEntries(templates.map(t => [t, t]))
const modelExample = "Qwen/Qwen3-4B-Instruct-2507"

function download(result: Recipe) {
  const bytes = Uint8Array.from(atob(result.archive), ch => ch.charCodeAt(0))
  const url = URL.createObjectURL(new Blob([bytes], { type: "application/zip" }))
  const a = document.createElement("a")
  a.href = url
  a.download = result.filename
  a.click()
  setTimeout(() => URL.revokeObjectURL(url), 1000)
}

function Bundle({ result, edit }: { result: Recipe; edit: () => void }) {
  const [file, setFile] = useState("train.json")
  return <div className="grid min-w-0 gap-4 text-xm">
    <div className="flex flex-wrap items-center gap-2">
      <Button type="button" onClick={() => download(result)}><Download />Download ZIP</Button>
      <Button type="button" variant="outline" onClick={edit}>Edit recipe</Button>
      <span className="ml-auto text-xs text-muted-foreground">LLaMA-Factory {result.version} · 4 files</span>
    </div>
    <p className="text-pretty">Extract into a fresh directory and supply <b className="font-medium">{result.data}</b> beside dataset_info.json. Follow the synthetic schema below. The ZIP excludes project data.</p>
    <div className="grid min-w-0 gap-2">
      <div className="flex flex-wrap gap-1" role="group" aria-label="Recipe files">
        {Object.keys(result.files).map(name => <Button key={name} type="button" size="xs" aria-pressed={file === name}
          variant={file === name ? "secondary" : "ghost"} onClick={() => setFile(name)}>{name}</Button>)}
      </div>
      <CodeBlock title={file} label={file} wrap code={result.files[file]} className="[--code-height:28vh]" />
    </div>
    <p>Nominal batch of <strong>{result.batch.toLocaleString("en")}</strong> per optimizer step{result.updates != null && <> · {result.updates.toLocaleString("en")} estimated updates</>}.</p>
    <ul className="grid list-disc gap-1 pl-4 text-xs text-muted-foreground">{result.warnings.map(text => <li key={text}>{text}</li>)}</ul>
    <CodeBlock title="Launch on the training host" label="Launch command" code={result.command} wrap />
  </div>
}

function Builder({ model, method, rows, template, tuning: strategy }: Preset) {
  const preset = method && Object.hasOwn(methods, method) ? method : "sft"
  const [values, setValues] = useState<Record<string, string>>({
    model: model || modelExample, method: preset, tuning: strategy ?? "lora",
    template: template ?? (model && model !== modelExample ? "" : "qwen3_nothink"),
    revision: "main", devices: "1", microBatch: "1", accumulation: "8", rows: rows ? String(rows) : "",
    length: "2048", epochs: "1", seed: "42", scheduler: "cosine", precision: "bf16", warmup: "0.1",
    rank: "8", alpha: "16", dropout: "0", target: "all", beta: "0.1", gamma: "0.5", smoothing: "0",
    positiveWeight: "1", negativeWeight: "1", learningRate: "",
    prompt: "prompt", response: "response", chosen: "chosen", rejected: "rejected", kto_tag: "kto_tag",
  })
  const [checkpointing, setCheckpointing] = useState(true)
  const [packing, setPacking] = useState(false)
  const [validation, setValidation] = useState(false)
  const action = useAction()
  const [result, setResult] = useState<Recipe>()
  const { method: how, tuning } = values
  const sft = how === "sft", kto = how === "kto", adapter = tuning !== "full"
  const preferences = !sft && how !== "rm"
  const roles = sft ? ["prompt", "response"] : kto ? ["prompt", "response", "kto_tag"] : ["prompt", "chosen", "rejected"]
  const batch = Number(values.devices) * Number(values.accumulation) * Number(values.microBatch)
  const defaultRate = sft && adapter ? "0.0001" : "0.000005"

  const set = (key: string, value: string) => {
    action.clear()
    setValues(previous => ({ ...previous, [key]: value, ...(key === "model" ? { template: "" } : {}) }))
  }
  const menu = (key: string, title: string, options: Record<string, string>) => <Field>
    <FieldLabel htmlFor={"recipe-" + key}>{title}</FieldLabel>
    <Select value={values[key]} onValueChange={value => set(key, value)} disabled={action.going}>
      <SelectTrigger id={"recipe-" + key} className="w-full"><SelectValue placeholder="Choose a template" /></SelectTrigger>
      <SelectContent position="popper">{Object.entries(options).map(([value, label]) =>
        <SelectItem key={value} value={value}>{label}</SelectItem>)}</SelectContent>
    </Select>
  </Field>
  const input = (key: string, title: string, numeric = true, placeholder = "") => <Field key={key}>
    <FieldLabel htmlFor={"recipe-" + key}>{title}</FieldLabel>
    <Input id={"recipe-" + key} value={values[key]} onChange={e => set(key, e.target.value)} spellCheck={false}
      autoComplete="off" inputMode={numeric ? "decimal" : "text"} placeholder={placeholder} />
  </Field>
  function generate() {
    const numeric = ["microBatch", "accumulation", "devices", "epochs", "seed", "length", "warmup"]
    if (adapter) numeric.push("rank", "alpha", "dropout")
    if (preferences) numeric.push("beta")
    if (how === "simpo") numeric.push("gamma")
    if (how === "dpo") numeric.push("smoothing")
    if (kto) numeric.push("positiveWeight", "negativeWeight")
    const number = (value: string) => Number.isFinite(Number(value)) ? Number(value) : value
    const options = {
      model: values.model.trim(), method: how, tuning, template: values.template, revision: values.revision.trim(),
      precision: values.precision, scheduler: values.scheduler, validation, checkpointing, packing: sft && packing,
      ...(adapter ? { target: values.target } : {}),
      columns: Object.fromEntries(roles.map(key => [key, values[key].trim()])),
      rows: values.rows.trim() ? number(values.rows) : null,
      learningRate: number(values.learningRate.trim() || defaultRate),
      ...Object.fromEntries(numeric.map(key => [key, values[key].trim() ? number(values[key]) : null])),
    }
    return action.run(async () => setResult(await call<Recipe>("training_recipe", { options })))
  }
  if (result) return <Bundle result={result} edit={() => setResult(undefined)} />
  return <form className="grid min-w-0 gap-4 text-xm" onSubmit={e => { e.preventDefault(); if (!action.going) void generate() }}>
    <fieldset className="grid min-w-0 gap-3" disabled={action.going}>
      <div className="grid min-w-0 gap-3 sm:grid-cols-2">
        {menu("method", "Training objective", methods)}
        {menu("tuning", "Fine-tuning strategy", { lora: "LoRA", qlora: "QLoRA · 4-bit NF4", full: "Full fine-tuning" })}
      </div>
      <FieldDescription>{guidance[how]}</FieldDescription>
      <div className="grid min-w-0 gap-3 sm:grid-cols-[minmax(0,2fr)_minmax(0,1fr)]">
        {input("model", "Model ID", false, modelExample)}
        {menu("template", "Chat template", templateNames)}
      </div>
      <div className="grid min-w-0 grid-cols-2 gap-3 sm:grid-cols-4">
        {input("devices", "GPUs")}
        {input("microBatch", "Batch per GPU")}
        {input("accumulation", "Accumulation")}
        {input("length", "Cutoff tokens")}
      </div>
      <FieldDescription aria-live="polite">{Number.isSafeInteger(batch) && batch > 0 ? batch.toLocaleString("en") + (sft && packing ? " packed sequences" : sft || kto ? " examples" : " pairs") + " per full optimizer step." : "Enter valid GPU and batch counts."} One CUDA host.</FieldDescription>
      <div className="grid min-w-0 grid-cols-2 gap-3 sm:grid-cols-4">
        {input("epochs", "Epochs")}
        {input("learningRate", "Learning rate", true, defaultRate)}
        {menu("precision", "Precision", { bf16: "BF16", fp16: "FP16", fp32: "FP32" })}
        {preferences && input("beta", "Loss beta")}
        {how === "simpo" && input("gamma", "Target margin")}
        {how === "dpo" && input("smoothing", "Label smoothing")}
        {kto && input("positiveWeight", "Positive weight")}
        {kto && input("negativeWeight", "Negative weight")}
      </div>
      <div className="flex flex-wrap gap-x-5 gap-y-2 text-xm">
        <label className="flex items-center gap-2"><input type="checkbox" checked={checkpointing} onChange={e => setCheckpointing(e.target.checked)} />Gradient checkpointing</label>
        {sft && <label className="flex items-center gap-2"><input type="checkbox" checked={packing} onChange={e => setPacking(e.target.checked)} />Pack sequences</label>}
        <label className="flex items-center gap-2"><input type="checkbox" checked={validation} onChange={e => setValidation(e.target.checked)} />Validate each epoch</label>
      </div>
      <details className="border-t pt-3">
        <summary className="w-fit cursor-pointer font-medium">Dataset columns and validation</summary>
        <p className="my-2 text-xs text-muted-foreground">Supply train.jsonl{validation && " and validation.jsonl"} with the same flat column names. {kto ? "Use a JSON boolean for the feedback tag." : "Use plain text values."} Keep test data separate.</p>
        <div className="grid min-w-0 gap-3 sm:grid-cols-3">{roles.map(key => input(key, key === "kto_tag" ? "Feedback tag" : key[0].toUpperCase() + key.slice(1), false))}</div>
      </details>
      <details className="border-t pt-3">
        <summary className="w-fit cursor-pointer font-medium">{adapter ? "Adapter and schedule" : "Schedule and reproducibility"}</summary>
        <div className="mt-3 grid min-w-0 grid-cols-2 gap-3 sm:grid-cols-4">
          {adapter && <>
            {input("rank", "LoRA rank")}{input("alpha", "LoRA alpha")}{input("dropout", "Dropout")}
            {menu("target", "Target modules", { all: "All linear", "q_proj,v_proj": "Q and V", "q_proj,k_proj,v_proj,o_proj": "Q, K, V and O" })}
          </>}
          {menu("scheduler", "Schedule", { cosine: "Cosine", linear: "Linear", constant_with_warmup: "Flat after warmup" })}
          {input("warmup", "Warmup ratio")}{input("seed", "Seed")}{input("rows", "Training rows", true, "Optional")}
        </div>
        <div className="mt-3">{input("revision", "Model revision", false, "main or commit SHA")}</div>
        <FieldDescription className="mt-2">Pin a 40-character model commit to reproduce the weights. Row count only estimates optimizer updates.</FieldDescription>
      </details>
    </fieldset>
    <ProblemNote problem={action.problem} />
    <div className="flex flex-wrap items-center gap-3 border-t pt-4">
      <Button type="submit" disabled={!values.template || !values.model.trim()} loading={action.going}>Generate recipe</Button>
      <FieldDescription>{values.template ? "Preview the configuration and download a ZIP." : "Choose a chat template that matches the model."}</FieldDescription>
    </div>
  </form>
}

export function TrainingRecipe({ label = "Build recipe", ...props }: Preset & { label?: string }) {
  return <Dialog>
    <DialogTrigger asChild><Button type="button" variant="outline" size="sm"><FileCog />{label}</Button></DialogTrigger>
    <DialogContent className="sm:max-w-3xl">
      <DialogHeader>
        <DialogTitle>Build a training recipe</DialogTitle>
        <DialogDescription>LLaMA-Factory 0.9.5 · Export for a separate training host. Yoomi keeps your current run unchanged.</DialogDescription>
      </DialogHeader>
      <Builder {...props} />
    </DialogContent>
  </Dialog>
}
