import { lazy, Suspense, useState } from "react"
import { Activity, ArrowLeft } from "lucide-react"
import { Button } from "@/components/ui/button"
import { PageHeader } from "@/components/ui/page-header"
import { SegmentedControl, SegmentedControlItem } from "@/components/ui/segmented-control"
import { exampleFlow } from "@/lib/inference-flow"
import { getLiveFlow } from "@/lib/inference-flow-live"
import type { FlowSnapshot } from "@/lib/inference-flow-types"
import type { Kernel } from "@/lib/nsight"
import { CoDesign } from "@/parts/inference-codesign"
import { FlowBenchmark } from "@/parts/inference-flow-benchmark"
import { FlowImport, FlowProfile } from "@/parts/inference-flow-import"
import { FlowMap } from "@/parts/inference-flow-map"
import { at, go } from "@/route"

const TraceSource = lazy(() => import("@/parts/inference-trace-source"))
const KernelExplorer = lazy(() => import("@/parts/inference-kernel-explorer"))

export default function InferenceFlow({ project, source }: { project: string | null; source?: string }) {
  const mode = !source ? "example" : ["live", "vllm", "trace", "kernels"].includes(source) ? source : "benchmark"
  const [request, setRequest] = useState<FlowSnapshot | null>(() =>
    mode === "example" ? exampleFlow : mode === "live" ? getLiveFlow() : null)
  const [kernel, setKernel] = useState<Kernel | null>(null)
  return <div className="flow-page grid min-w-0 grid-cols-1 gap-4 text-xm [overflow-wrap:anywhere]">
    <PageHeader title="Inference flow" actions={<>
      <SegmentedControl value={mode} aria-label="Flow source" className="h-auto flex-wrap"
        onValueChange={key => key === "example" ? go("inference", "flow") : go("inference", "flow", key)}>
        <SegmentedControlItem value="example">Example</SegmentedControlItem>
        <SegmentedControlItem value="trace">GPU trace</SegmentedControlItem>
        <SegmentedControlItem value="kernels">CUDA kernels</SegmentedControlItem>
        <SegmentedControlItem value="benchmark">Saved run</SegmentedControlItem>
        <SegmentedControlItem value="vllm">vLLM JSON</SegmentedControlItem>
        {mode === "live" && <SegmentedControlItem value="live">Snapshot</SegmentedControlItem>}
      </SegmentedControl>
      {request && <CoDesign project={project} point={{ s: request }} profile={kernel}/>}
      <Button size="sm" variant="outline" asChild><a href={at("inference", "live")}><Activity />{mode === "live" ? "Reopen monitor" : "Live monitor"}</a></Button>
    </>} />
    {mode === "benchmark" && <FlowBenchmark project={project} id={source === "benchmark" ? undefined : source} onChange={setRequest} />}
    {mode === "vllm" && <FlowImport onChange={setRequest} />}
    {mode === "trace" && <Suspense fallback={<p role="status">Loading GPU trace…</p>}><TraceSource onChange={setRequest} /></Suspense>}
    {mode === "kernels" && <Suspense fallback={<p role="status">Loading CUDA kernels…</p>}><KernelExplorer /></Suspense>}
    {mode === "live" && !request && <p>Snapshot expired. Reopen the live monitor, select a sample and choose View flow, then Open snapshot.</p>}
    {request && <>
      <FlowMap key={JSON.stringify(request.trace ? [request.label, request.inputTokens, request.outputTokens] :
        [request.label, request.scope, request.model])} s={request} profile={kernel} />
      <div className="flex min-w-0 flex-wrap items-center justify-between gap-3">
        <FlowProfile onChange={setKernel} />
        <Button size="sm" variant="ghost" asChild><a href={at("inference")}><ArrowLeft />Inference</a></Button>
      </div>
    </>}
  </div>
}
