import type { GpuDevice } from "@/parts/gpu-architecture"
import type { LiveSample } from "@/parts/live-dashboard"
import type { FlowSnapshot } from "./inference-flow-types"

const settings = [
  "dtype", "quantization", "tensorParallel", "pipelineParallel", "maxSequences", "maxBatchedTokens",
  "maxModelLen", "maxPrefillTokens", "prefixCaching", "kvCacheDtype", "blockSize",
  "gpuMemoryUtilization", "chunkedPrefill", "enforceEager", "attentionBackend",
  "layers", "queryHeads", "kvHeads", "headDim",
]

// Keep the selected device only. A DCGM reading covers the whole device, even when
// the engine scrape is filtered to one model. UUIDs identify physical machines.
function device(gpu: GpuDevice): GpuDevice {
  const { index, name, driver, usedMemoryMiB, totalMemoryMiB, utilization, memoryBusy, powerWatts,
    temperatureC, smClockMHz, memoryClockMHz, smOccupancy, smActive, tensorActive, dramActive, architecture } = gpu
  return { index, name, uuid: "", driver, usedMemoryMiB, totalMemoryMiB, utilization, memoryBusy, powerWatts,
    temperatureC, smClockMHz, memoryClockMHz, smOccupancy, smActive, tensorActive, dramActive, architecture }
}

export function liveFlow(sample: LiveSample, gpu: GpuDevice | undefined, model: string | null): FlowSnapshot {
  const { engine } = sample
  const config: FlowSnapshot["config"] = {}
  if (engine?.version) config.version = engine.version
  if (engine) for (const key of settings) {
    const value = engine.settings[key]
    if (value != null) config[key] = value
  }
  // Cumulative token counters and independent interval percentiles must never
  // become the token counts or stage durations of an individual request.
  const metrics = engine ? Object.fromEntries(Object.entries(engine.metrics)
    .filter(([, value]) => value === null || Number.isFinite(value))) : undefined
  const scope = []
  if (engine && metrics) {
    const readings = Object.keys(metrics).filter(key => metrics[key] != null)
    scope.push(!readings.length ? "Server metrics unavailable" :
      readings.some(key => key.endsWith("P95Ms")) ? "Server sample with independent interval P95 estimates" : "Server sample")
  }
  if (gpu) scope.push("GPU " + gpu.index + " across all processes")
  return {
    source: "live", label: "Snapshot · " + new Date(sample.at).toLocaleString("en-GB"), scope: scope.join(" · "),
    framework: engine?.framework, config, metrics, gpu: gpu ? device(gpu) : null,
    model: engine && model && /^[\w-][\w.-]*(?:\/[\w-][\w.-]*)?$/.test(model) ? model : null,
  }
}

// The connection stays in the monitor. The flow receives one in-memory sample
// and drops it on navigation, even if the user returns via browser history.
let current: { path: string; snapshot: FlowSnapshot } | null = null

function onRouteChange() {
  if (current?.path === location.hash) return
  current = null
  removeEventListener("hashchange", onRouteChange)
}

export function openLiveFlow(path: string, snapshot: FlowSnapshot) {
  current = { path, snapshot }
  addEventListener("hashchange", onRouteChange)
  location.hash = path
}

export function getLiveFlow(): FlowSnapshot | null {
  return current && current.path === location.hash ? current.snapshot : null
}
