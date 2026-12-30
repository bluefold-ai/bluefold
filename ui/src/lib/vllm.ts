export type VllmResult = {
  duration: number
  failed: number
  traffic?: { maxConcurrency?: number; requestRate?: number | "inf"; burstiness?: number }
  gapsMs?: Record<number, number[]>
  rows: {
    index: number; input: number; output: number; ttft: number | null; elapsed: number; tpot: number | null
    clientQueue: number | null; serverQueue: number | null; serverTtft: number | null
  }[]
}

const detailed = "Choose a single JSON result from vllm bench serve with --save-result --save-detailed."
const failures = "The errors array must identify every failed request and match the saved totals."

function count(value: unknown): value is number {
  return typeof value === "number" && Number.isInteger(value) && value >= 0 && value <= 1_000_000_000
}

function seconds(value: unknown, limit: number): value is number {
  return typeof value === "number" && value >= 0 && value <= limit
}

function measurements(value: unknown, total: number): unknown[] {
  if (!Array.isArray(value)) throw new Error(detailed)
  if (value.length !== total) throw new Error("The request arrays must match the sum of completed and failed requests.")
  return value
}

// One stream event may contain multiple tokens. Preserve the reported intervals in order.
function streamGaps(raw: unknown, first: number, elapsed: number) {
  if (raw == null) return
  const invalid = "Check each request’s stream intervals (itls) in seconds against its latency."
  if (!Array.isArray(raw)) throw new Error(invalid)
  if (!raw.length) return
  let end = first
  const gaps = raw.map(gap => {
    if (!seconds(gap, elapsed)) throw new Error(invalid)
    end += gap
    return gap * 1000
  })
  if (!first || end > elapsed + 1e-6) throw new Error(invalid)
  return gaps
}

/** Keep duration in seconds and individual timings in ms. Discard all free text, including error details. */
export function parseVllm(text: string, { includeFlow = false } = {}): VllmResult {
  if (typeof text !== "string") throw new Error(detailed)
  if (text.length > 32 * 1024 * 1024) throw new Error("Choose a vLLM file of at most 32 MiB.")
  let parsed: unknown
  try { parsed = JSON.parse(text) } catch { throw new Error(detailed) }
  if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) throw new Error(detailed)
  const result = parsed as Record<string, unknown>
  const { duration, completed, failed, errors } = result
  if (!seconds(duration, Number.MAX_SAFE_INTEGER / 1000) || duration < 1e-9)
    throw new Error("Check the benchmark duration in seconds.")
  if (!count(completed) || !count(failed) || !completed || completed + failed > 100_000)
    throw new Error("Choose a benchmark with at least one completed request and up to 100,000 total requests.")

  const total = completed + failed
  const inputs = measurements(result.input_lens, total)
  const outputs = measurements(result.output_lens, total)
  const firsts = measurements(result.ttfts, total)
  const times = measurements(result.latencies, total)
  const intervals = includeFlow && result.itls != null ? measurements(result.itls, total) : null
  const gapsMs: Record<number, number[]> = {}
  // vLLM writes these arrays in seconds. A missing server reading is different from a measured zero.
  const runSeconds = duration
  function optional(values: unknown) {
    if (values === undefined) return () => null
    const series = measurements(values, total)
    return (index: number) => {
      const value = series[index]
      if (value == null) return null
      if (!seconds(value, runSeconds)) throw new Error("Check the queue and server timings in seconds.")
      return value * 1000
    }
  }
  const clientQueue = optional(result.queue_times), serverQueue = optional(result.server_queue_times)
  const serverTtft = optional(result.server_ttfts)
  if (errors !== undefined || failed > 0) {
    if (!Array.isArray(errors) || errors.length !== total || errors.some(error => typeof error !== "string"))
      throw new Error(failures)
  }
  const rows: VllmResult["rows"] = []
  for (let i = 0; i < total; i++) {
    const input = inputs[i], output = outputs[i], first = firsts[i], time = times[i]
    if (!count(input) || !count(output)) throw new Error("Check the input and output token counts.")
    if (!seconds(first, duration) || !seconds(time, duration))
      throw new Error("Each request time must fall within the benchmark duration.")
    // An interrupted stream may have a first token but no completion time.
    if (errors?.[i]) continue
    if (time === 0 || first > time) throw new Error("Check first-token and completion times for successful requests.")
    const elapsed = time * 1000
    const ttft = first === 0 ? null : first * 1000
    const tpot = ttft !== null && output > 1 ? (elapsed - ttft) / (output - 1) : null
    const gaps = intervals && streamGaps(intervals[i], first, time)
    if (gaps) gapsMs[i + 1] = gaps
    rows.push({ index: i + 1, input, output, ttft, elapsed, tpot,
      clientQueue: clientQueue(i), serverQueue: serverQueue(i), serverTtft: serverTtft(i) })
  }
  if (rows.length !== completed) throw new Error(failures)
  const report: VllmResult = { duration, failed, rows }
  if (includeFlow) {
    const { max_concurrency, request_rate, burstiness } = result
    const traffic: NonNullable<VllmResult["traffic"]> = {}
    if (count(max_concurrency) && max_concurrency) traffic.maxConcurrency = max_concurrency
    if (request_rate === "inf" || typeof request_rate === "number" && request_rate > 0 && Number.isFinite(request_rate)) traffic.requestRate = request_rate
    if (typeof burstiness === "number" && burstiness > 0 && Number.isFinite(burstiness)) traffic.burstiness = burstiness
    report.traffic = traffic
    report.gapsMs = gapsMs
  }
  return report
}

export type Distribution = { count: number; mean: number | null; p50: number | null; p95: number | null; p99: number | null }

/** Match the benchmark summary's nearest ranks and retain the number of valid readings. */
export function distribution(raw: (number | null)[]): Distribution {
  const readings = raw.filter((v): v is number => v != null).sort((a, b) => a - b)
  const count = readings.length
  const rank = (pct: number) => count ? readings[Math.ceil(count * pct / 100) - 1] : null
  return { count, mean: count ? readings.reduce((a, b) => a + b, 0) / count : null, p50: rank(50), p95: rank(95), p99: rank(99) }
}
