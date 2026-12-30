import type { FlowSnapshot } from "./inference-flow-types"

export type StageId = "input" | "queue" | "prefill" | "decode" | "stream"

type Reading = number | null | undefined
type Row = [string, Reading]
type Breakdown = { rows: Row[]; unit: string; note: string }

function tokenRate(ms: Reading) {
  return ms != null && ms > 0 && Number.isFinite(1000 / ms) ? 1000 / ms : null
}

// Compare only readings with compatible units. Separate bars have no implied sum.
export function stageBreakdown(id: StageId, s: FlowSnapshot): Breakdown {
  const live = s.source === "live"
  const m = s.metrics ?? {}
  const { inputTokens: input, cachedTokens: cached, outputTokens: output } = s
  const only = (note: string): Breakdown => ({ rows: [], unit: "", note })
  switch (id) {
    case "input":
      if (live && m.prefixCacheHitPct == null) return only("Collect prefix hit and lookup counters across two samples to measure reuse.")
      if (live) return { unit: "%", rows: [["Prefix hits", m.prefixCacheHitPct]],
        note: "This rate covers cache lookups across the sample. A single prompt can have a different reuse rate." }
      if (input && cached != null && cached >= 0 && cached <= input)
        return { unit: "%", rows: [["Reused", 100 * cached / input], ["Uncached", 100 * (input - cached) / input]],
          note: "A changed token can break reuse for all later positions. Keep shared instructions ahead of variable content." }
      if (input != null && output != null && input + output > 0)
        return { unit: "%", rows: [["Prompt share", 100 * input / (input + output)]],
          note: "Share of all tokens in this request. To measure reuse, capture cached_tokens in the server usage report." }
      return only("Capture prompt and cached token counts together to measure prefix reuse.")
    case "queue": {
      const { running, waiting } = m
      if (running != null && waiting != null && running + waiting > 0)
        return { unit: "%", rows: [["Waiting share", 100 * waiting / (running + waiting)]],
          note: "Waiting requests divided by waiting plus running at sample time. Check KV pressure if requests wait below the sequence limit." }
      if (live && m.queueMeanMs != null && m.requestMeanMs && m.requestMeanMs >= m.queueMeanMs)
        return { unit: "%", rows: [["Mean queue share", 100 * m.queueMeanMs / m.requestMeanMs]],
          note: "Ratio of mean queue time to mean request time across this interval." }
      if (live) return { unit: " ms", rows: [["Queue P95", m.queueP95Ms], ["Request P95", m.e2eP95Ms]],
        note: "Watch the waiting count across consecutive samples. A brief spike can clear before the next scrape." }
      const limit = s.config["Concurrency limit"] ?? s.config["Max concurrency"]
      return { unit: " ms", rows: [["Before dispatch", s.clientQueueMs], ["Inside scheduler", s.queueMs]],
        note: (limit ? "Client concurrency cap · " + limit + ". " : "") +
          "Client wait precedes the request timer. Capture server queue time separately to locate scheduler delays." }
    }
    case "prefill":
      if (live) return { unit: " ms", rows: [["Queue P95", m.queueP95Ms], ["Prefill P95", m.prefillP95Ms], ["TTFT P95", m.ttftP95Ms]],
        note: "Each percentile can describe a different request. Compare their trends across windows." }
      return { unit: " ms", rows: [["Engine prefill", s.prefillMs], ["First server output", s.serverTtftMs], ["First client output", s.ttftMs]],
        note: s.ttftMs == null ? "Enable streaming to time the first client output." :
          "These clocks can overlap. Hidden reasoning and buffering can delay the first visible text." }
    case "decode": {
      if (live) return { unit: " ms", rows: [["Per request · P95", m.tpotP95Ms], ["Per interval · P95", m.itlP95Ms]],
        note: "TPOT averages within each response. Interval measurements can expose individual stalls that the average hides." }
      if (output != null && output <= 1) return only("A second output token is needed to time a generation interval.")
      const client = tokenRate(s.tpotMs), server = tokenRate(s.serverMeanItlMs)
      if (client == null && server == null)
        return only("Capture a positive server interval or stream a longer reply to measure the generation rate.")
      return { unit: " tok/s", rows: [["Client tail", client], ["Server intervals", server]],
        note: "Rates use the reciprocal of each positive mean interval. The client tail includes time to finish the response." }
    }
    case "stream": {
      if (live) return { unit: " tok/s", rows: [["Incoming", m.inputTokensPerSecond], ["Generated", m.outputTokensPerSecond]],
        note: "Throughput covers all requests in the window. Import stream intervals to locate individual pauses." }
      const { elapsedMs, ttftMs, lastTextMs, textChunks } = s
      if (elapsedMs == null || ttftMs == null || lastTextMs == null || ttftMs > lastTextMs || lastTextMs > elapsedMs)
        return only(s.source === "vllm" ? "Include the itls array in a detailed report to inspect each gap." :
          "Enable streaming and record first and last text times to separate delivery from completion.")
      return { unit: " ms", rows: [["Mean text gap", textChunks && textChunks > 1 ? (lastTextMs - ttftMs) / (textChunks - 1) : null],
        ["After last text", elapsedMs - lastTextMs]],
        note: "The final wait can include usage data and stream closure. Individual gap positions were not recorded." }
    }
  }
}
