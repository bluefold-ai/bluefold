import { useState } from "react"
import { ArrowUpRight } from "lucide-react"
import { call, exportsJobs, useAction, useCall, type Computer, type Tool } from "@/api"
import { Button } from "@/components/ui/button"
import { Input } from "@/components/ui/input"
import { reports, reportRoute } from "@/lib/tool-reports"
import { useNativeWindows } from "@/platform"
import { at } from "@/route"
import { EditExperiment } from "./code-launch"
import { ProblemNote } from "./state"
import { codeRoute, type Workspace } from "./workspaces"

export type Integration = { id: string; name: string; kind: string; what: string; actions: string[] }
type Check = { commands: string[]; packages: string[] }
export type ToolSupport = { extra: Integration[]; checks: Record<string, Check> }
export type Inventory = Check & { scannedPackages: boolean; partial: boolean }

export function markers(check: Check | undefined, inventory: Inventory | null) {
  if (!inventory || !check) return []
  return [...check.commands.filter(c => inventory.commands.includes(c)), ...check.packages.filter(p => inventory.packages.includes(p))]
}

export function Detection({ check, inventory }: { check?: Check; inventory: Inventory | null }) {
  if (!inventory || !check) return null
  const found = [...new Set(markers(check, inventory))]
  if (found.length) return <span className="text-xs text-success">Detected · {found.join(", ")}</span>
  const unchecked = inventory.partial || !inventory.scannedPackages && !check.commands.length
  return <span className="text-xs text-muted-foreground">{unchecked ? "Unchecked" : "No match"}</span>
}

export function EnvironmentCheck({ inventory, change }: {
  inventory: Inventory | null; change: (value: Inventory | null) => void
}) {
  const windows = useNativeWindows()
  const { data: computers, problem } = useCall<Computer[]>(windows ? null : "computers")
  const [target, setTarget] = useState("local")
  const [folder, setFolder] = useState("")
  const act = useAction()
  const remote = target.startsWith("ssh/")
  const machine = computers?.find(c => "ssh/" + c.name + "/" + c.host === target)
  const venv = target === "environment"
  function clear() {
    change(null)
    act.clear()
  }
  return <form aria-label="Check tool availability" className="grid min-w-0 gap-1.5 border-b pb-4"
    onSubmit={event => {
      event.preventDefault()
      if (act.going || remote && !machine || venv && !folder.trim()) return
      clear()
      void act.run(async () => {
        const scope = machine ? { computer: machine.name, host: machine.host } : venv ? { environment: folder.trim() } : {}
        change(await call<Inventory>("tool_inventory", { ...scope, approved: true }))
      })
    }}>
    <div className="flex min-w-0 flex-wrap items-center gap-2">
      <label htmlFor="tool-target" className="text-sm font-medium">Environment</label>
      <select id="tool-target" className="settings-select min-w-0 max-w-full truncate focus-ring" disabled={act.going} value={target}
        onChange={e => { setTarget(e.target.value); clear() }}>
        <option value="local">This computer</option>
        <option value="environment">Python environment</option>
        {computers?.map(c => <option key={c.name} value={"ssh/" + c.name + "/" + c.host}>{c.name} · {c.host}</option>)}
      </select>
      {venv && <Input aria-label="Python environment folder" size="sm" className="min-w-0 flex-1 basis-48" autoComplete="off" spellCheck={false}
        placeholder={windows ? "C:\\work\\.venv" : "~/project/.venv"} value={folder} disabled={act.going}
        onChange={e => { setFolder(e.target.value); clear() }} />}
      <Button type="submit" size="sm" variant="outline" loading={act.going} disabled={act.going || remote && !machine || venv && !folder.trim()}>
        {remote ? "Check over SSH" : "Check environment"}
      </Button>
      {!windows && !venv && <a className="text-xs text-muted-foreground underline underline-offset-4 focus-ring" href={at("computers")}>Manage computers</a>}
    </div>
    <p className="text-xs leading-5 text-muted-foreground [overflow-wrap:anywhere]">
      {remote ? "Connect to " + (machine?.host ?? "the saved host") + " over SSH and look up known commands on its PATH. No package scan." :
        venv ? "Check commands and Python package directory names in one virtual or Conda environment." :
        "Check commands on Loopomi’s PATH and packages in active Python environments."} No tool is launched or installed.
    </p>
    {inventory && <p role="status" className="text-xm">{inventory.commands.length} commands · {inventory.scannedPackages ? inventory.packages.length + " packages" : "Packages unchecked"}
      {inventory.partial && " · Partial results"} <span className="text-muted-foreground">· Matches do not verify versions or readiness.</span></p>}
    <ProblemNote problem={act.problem ?? problem} />
  </form>
}

const instructions: Record<string, string> = {
  deepspeed: "Inspect the ZeRO stage, gradient accumulation and micro-batch in the supplied DeepSpeed config and launcher. Isolate one change to reduce memory or step time.",
  megatron: "Check tensor, pipeline and data parallel sizes against the world size and global batch. Identify one change to reduce exposed communication or pipeline bubbles.",
  transformers: "Inspect the Trainer arguments, evaluation schedule and data collator. Isolate one change and keep validation comparable.",
  accelerate: "Check the Accelerate launch configuration, process count and mixed precision against the training entry point. Propose one change to avoid redundant work.",
  peft: "Inspect adapter targets, rank, scaling and which parameters are trainable. Propose one isolated PEFT change and a check for unintended trainable weights.",
  torchrun: "Trace local rank, device assignment and process group initialization. Check for duplicated data or rank-specific work. Propose one change.",
  cuda: "Inspect launch bounds, indexing, coalescing and synchronization. Propose one CUDA change. Include edge shapes, a numerical reference and a memory safety check.",
  triton: "Check the Triton grid, strides, tile sizes and masks for non-divisible dimensions. Propose one controlled change with a reference test.",
  "flash-attn": "Check tensor layout, dtype, causal masking and sequence lengths at the FlashAttention call site. Propose one change and a numerical equivalence test.",
}

function actionsFor(tool: Tool | Integration, windows: boolean, project: string | null) {
  if ("actions" in tool) return tool.actions
  if (tool.id === "mlflow" || tool.id === "wandb") return ["trackers", "watch", ...(tool.label === "Shows your runs" ? ["runs"] : [])]
  if (tool.id === "trl") return [...(!windows && (tool.installable || exportsJobs(tool)) ? [project ? "new" : "runs"] : []), "watch", "rollouts"]
  if (tool.label === "Listed only") return []
  switch (tool.kind) {
    case "train": return (tool.installable || exportsJobs(tool)) && !windows ? [project ? "new" : "runs", "watch"] :
      tool.id === "verl" ? ["watch", "rollouts"] : ["watch"]
    case "evaluate": return tool.label === "Tests your runs" ? ["runs", "compare"] : ["compare"]
    case "data": return [windows ? "prepare" : project ? "new" : "runs"]
    case "watch": return tool.label !== "Shows your runs" ? ["watch"] : tool.id === "wandb" ? ["runs", "watch"] : ["runs"]
    case "serve":
      if (tool.id === "vllm") return ["serving", "requests", "live", "benchmark"]
      if (tool.id === "sglang") return ["serving", "live", "benchmark"]
      return tool.id === "llama.cpp" ? ["llama", "live", "agents", "benchmark"] : ["agents", "benchmark"]
  }
}

export function ToolActions({ tool, workspace, project }: { tool: Tool | Integration; workspace: Workspace; project: string | null }) {
  const windows = useNativeWindows()
  const actions = actionsFor(tool, windows, project).filter(action =>
    !windows || !["code", "computers", "agents", "connect", "benchmark", "trainingCode", "inferenceCode"].includes(action))
  if (windows && !actions.length && "actions" in tool) return <span className="text-xs text-muted-foreground">Available in WSL 2</span>
  const links: Record<string, [string, string]> = {
    new: ["New run", at("new")], prepare: ["Prepare data", at("prepare")], runs: ["Runs", at("runs")],
    compare: ["Compare files", at("compare")], watch: ["Open logs", at("watch")], rollouts: ["Inspect rollouts", at("watch", "inspect", "rollouts")],
    live: ["Live monitor", at("inference", "live")], benchmark: ["Benchmark", at("benchmark")], requests: ["Inspect requests", at("benchmark", "vllm")],
    code: ["Open Code", at(...codeRoute(workspace))], computers: ["Computers", at("computers")], agents: ["Agents", at("agents")],
    connect: ["Connect", at("connect")], import: ["Import trace", at("import")],
  }
  const labels: Record<typeof reports[number]["id"], string> = {
    torch: "Inspect trace", nsight: "Open report", nccl: "Check bandwidth", sanitizer: "Inspect log", serving: "Compare reports", llama: "Compare runs",
    flight: "Compare ranks", perfetto: "Inspect slices", tests: "Compare tests", prometheus: "Open history", trackers: "Read metrics",
    adapter: "Inspect adapter", optuna: "Review trials", jobs: "Inspect jobs", zotero: "Browse library", mcp: "Set up MCP",
  }
  for (const report of reports) links[report.id] = [labels[report.id], reportRoute(report, workspace)]
  return <>{actions.map(action => {
    if (action === "trainingCode" || action === "inferenceCode") {
      const training = action === "trainingCode"
      const verify = training ? "Keep the dataset, effective batch, seed and step budget fixed. Compare validation loss, peak memory and step time." :
        "Hold shapes, precision and workload fixed. Verify correctness before comparing latency, throughput and memory."
      return <EditExperiment key={action} label={training ? "Review training code" : "Review kernel code"} experiment={{
        workspace: training ? "training" : "inference", name: tool.name, instruction: [instructions[tool.id], verify].join(" "),
      }} />
    }
    const link = links[action]
    return link && <a key={action} className="inline-flex items-center gap-0.5 rounded-sm text-xs font-medium hover:underline focus-ring" href={link[1]}>
      {link[0]}<ArrowUpRight className="size-3 text-muted-foreground" aria-hidden="true" /></a>
  })}</>
}
