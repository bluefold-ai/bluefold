import type { Worker } from "./team"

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

export function receipt(worker: Worker, agent: string, now: number) {
  const seconds = secondsSince(worker.delivery?.requestedAt, now)
  const sending = worker.delivery && !worker.delivery.sentAt
  const label = sending ? "Sending to " + agent : "Waiting for " + agent + " to confirm"
  const help = sending ? "The worker has not reported sending this instruction yet." :
    agent === "Claude Code" ? "Claude Code may finish the current response before reading your update." :
      "The current turn is still open. Wait for confirmation before sending again."
  return { label, seconds, help: seconds != null && seconds >= 30 ? help : undefined }
}
