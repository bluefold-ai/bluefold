import assert from "node:assert/strict"
import test from "node:test"
import { elapsed, phase, receipt, retryCountdown, secondsSince, statistics, workerHealth } from "./src/lib/team-activity.ts"

test("track the original turn and its steer independently, even with a delayed receipt", () => {
  const opened = "2026-01-01T12:00:00Z"
  const requestedAt = "2026-01-01T12:00:30Z"
  const worker = { reason: "Analyzing request", delivery: { requestedAt, sentAt: null } }
  const now = Date.parse(requestedAt)
  assert.equal(receipt(worker, "Claude Code", now).label, "Sending to Claude Code")
  worker.delivery.sentAt = "2026-01-01T12:00:31Z"
  assert.equal(receipt(worker, "Claude Code", now + 29000).help, undefined)
  const waiting = receipt(worker, "Claude Code", now + 134000)
  assert.equal(phase(worker), "Analyzing request")
  assert.equal(waiting.label, "Waiting for Claude Code to confirm")
  assert.match(waiting.help, /finish the current response/)
  assert.equal(elapsed(waiting.seconds), "2m 14s")
  assert.equal(elapsed(secondsSince(opened, now + 134000)), "2m 44s")
})

test("legacy sessions and clock skew do not invent a receipt or a negative duration", () => {
  const worker = { reason: "Delivering instruction" }
  assert.equal(phase(worker), "Waiting for a response")
  assert.equal(receipt(worker, "Codex", Date.now()).seconds, undefined)
  assert.equal(secondsSince("invalid"), undefined)
  assert.equal(secondsSince("2026-01-01T00:00:00Z", 0), 0)
  assert.equal(elapsed(3671), "1h 1m")
})

test("worker check-ins and message statistics do not imply model progress", () => {
  const at = "2026-01-01T12:00:00Z"
  const now = Date.parse(at)
  assert.equal(workerHealth(undefined, now), undefined)
  assert.equal(workerHealth(at, now + 15000), "Local worker responding")
  assert.equal(workerHealth(at, now + 90000), "Local worker last seen 1m 30s ago")
  assert.equal(statistics({ at }), "")
  assert.equal(statistics({ at, firstTextAt: at }), "First text in <1s")
  assert.equal(statistics({ at, usage: { scope: "message", outputTokens: 0 } }), "Message tokens 0 out")
  assert.equal(statistics({ at, firstTextAt: "2026-01-01T12:03:05Z", usage: { scope: "turn", inputTokens: 2500, outputTokens: 20 } }),
    "First text in 3m 5s · Turn tokens 2,500 in / 20 out")
})

test("show a countdown only for the latest active retry with an explicit deadline", () => {
  const entry = { steps: [{retryAtMs: 65000}] }
  assert.equal(retryCountdown(entry, 0), "Next attempt in 1m 5s")
  assert.equal(retryCountdown(entry, 64900), "Next attempt in 1s")
  assert.equal(retryCountdown(entry, 65000), "Waiting for a provider update")
  assert.equal(retryCountdown({ ...entry, endedAt: "done" }, 0), undefined)
  entry.steps.push({text: "Receiving response"})
  assert.equal(retryCountdown(entry, 0), undefined)
})
