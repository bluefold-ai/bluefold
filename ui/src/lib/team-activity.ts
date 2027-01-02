import type { TurnActivity, Worker } from "./team"

// Completion describes the worker. A comparison describes one specific patch.
export function patchWarning(worker: Worker) {
  const check = worker.comparisons?.[0]
  if (!worker.changed.length || worker.applied || !check || check.stamp !== worker.patchStamp) return
  if (check.evidence?.verdict === "regression") return "Regression"
  if (check.evidence?.verdict === "inconclusive") return "Inconclusive"
  if (check.candidate.code !== 0 || check.baseline.code !== 0) return "Check failed"
}

export function secondsSince(start?: string | null, end: number | string = Date.now()) {
  if (!start) return undefined
  const seconds = ((typeof end === "number" ? end : Date.parse(end)) - Date.parse(start)) / 1000
  return Number.isFinite(seconds) ? Math.max(0, Math.floor(seconds)) : undefined
}

export function elapsed(seconds: number) {
  if (seconds < 60) return seconds + "s"
  if (seconds < 3600) return Math.floor(seconds / 60) + "m " + seconds % 60 + "s"
  return Math.floor(seconds / 3600) + "h " + Math.floor(seconds / 60) % 60 + "m"
}

// Older workers can still be running after a client update. Their reason
// describes the steer, so it cannot establish what the agent is doing.
export function phase(worker: Worker) {
  if (worker.reason === "Delivering instruction" || worker.reason === "Working") return "Waiting for a response"
  return worker.reason || "Starting agent"
}

// The local loop checks in every five seconds, including during provider silence.
export function workerHealth(workerAt: string | undefined, now: number) {
  const age = secondsSince(workerAt, now)
  if (age == null) return undefined
  return age <= 15 ? "Local worker responding" : "Local worker last seen " + elapsed(age) + " ago"
}

export function retryCountdown(entry: TurnActivity, now: number) {
  const due = entry.steps.at(-1)?.retryAtMs
  if (entry.endedAt || !due || !Number.isFinite(due)) return
  // Passing the deadline is not evidence that a new request succeeded.
  return due > now ? "Next attempt in " + elapsed(Math.ceil((due - now) / 1000)) : "Waiting for a provider update"
}

export function statistics(entry: TurnActivity) {
  const delay = entry.firstTextAt && secondsSince(entry.at, entry.firstTextAt)
  const { scope, inputTokens, outputTokens } = entry.usage ?? {}
  const counts = [
    inputTokens != null && inputTokens.toLocaleString("en-US") + " in",
    outputTokens != null && outputTokens.toLocaleString("en-US") + " out",
  ].filter(Boolean)
  return [
    typeof delay === "number" && "First text in " + (delay ? elapsed(delay) : "<1s"),
    counts.length > 0 && (scope === "message" ? "Message tokens " : scope === "request" ? "Request tokens " : "Turn tokens ") + counts.join(" / "),
  ].filter(Boolean).join(" · ")
}

export function receipt(worker: Worker, agent: string, now: number) {
  const seconds = secondsSince(worker.delivery?.requestedAt, now)
  const sending = worker.delivery && !worker.delivery.sentAt
  const label = sending ? "Sending to " + agent : "Waiting for " + agent + " to confirm"
  const help = sending ? "The worker has not reported sending this instruction yet." :
    agent === "Claude Code" ? "Claude Code may finish the current response before reading your update." :
      "The current turn is still open. Wait for confirmation before sending again."
  return { label, seconds, help: seconds != null && seconds >= 30 ? help : undefined }
}
