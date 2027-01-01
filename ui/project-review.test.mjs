import assert from "node:assert/strict"
import test from "node:test"
import { advance, clock, named, quiet, steps } from "./src/lib/project-review.ts"

const start = { id: "one", agent: "Claude Code · high", since: 0, heard: 0, text: {} }
const play = (frames, run = start) => frames.reduce((run, [at, frame]) => advance(run, frame, at), run)
const states = (run, now) => steps(run, now).map(s => s.state)

test("Steps follow what the provider reported and never run ahead of it", () => {
  assert.deepEqual(states(start, 500), ["active", "next", "next", "next", "next"])
  let run = play([[100, { type: "phase", state: "agent" }]])
  assert.deepEqual(states(run, 9000), ["done", "active", "next", "next", "next"])
  assert.equal(steps(run, 9000)[1].title, "Waiting for the first words")
  run = play([[2000, { type: "phase", state: "thinking", tokens: 50 }], [3000, { type: "phase", state: "thinking" }], [4000, { type: "phase", state: "thinking", tokens: 1250 }]], run)
  const [, thinking] = steps(run, 65100)
  assert.deepEqual([thinking.title, thinking.seconds, thinking.note], ["Thinking", 65, "About 1,250 tokens of reasoning"])
  run = play([[70100, { type: "delta", field: "observation", text: "- One" }], [70200, { type: "delta", field: "observation", text: " hub" }]], run)
  assert.deepEqual(states(run, 90000), ["done", "done", "active", "next", "next"])
  assert.equal(steps(run, 90000)[1].seconds, 70)
  assert.equal(steps(run, 90000)[2].text, "- One hub")
  run = play([[71000, { type: "delta", field: "verification", text: "Check" }]], run)
  assert.deepEqual(states(run, 90000), ["done", "done", "done", "done", "active"])
})

test("An agent without a thinking signal is shown as waiting, and a reset clears its draft", () => {
  let run = play([[0, { type: "phase", state: "agent" }], [5000, { type: "delta", field: "observation", text: "Draft" }]])
  assert.equal(steps(run, 6000)[1].title, "First words received")
  run = advance(run, { type: "reset" }, 7000)
  assert.deepEqual(run.text, {})
  assert.deepEqual(states(run, 8000), ["done", "active", "next", "next", "next"])
  assert.deepEqual(play([[8000, { type: "delta", text: "no field" }], [8100, { type: "delta", field: "other", text: "x" }]], run).text, {})
})

test("Silence is mentioned only after twenty seconds without any frame", () => {
  const run = play([[1000, { type: "phase", state: "agent" }]])
  assert.equal(quiet(run, 20900), undefined)
  assert.equal(quiet(run, 85000), 84)
  assert.equal(clock(84), "1:24")
  assert.equal(quiet(advance(run, { type: "phase", state: "thinking" }, 84000), 85000), undefined)
})

test("File names return only for known numbers and keep the surrounding format", () => {
  const modules = ["app/index.js", "web/index.js", "api/ledger.js"].map(path => ({ path }))
  assert.equal(named("file-3 imports `file-1`, **file-3** and file-33.", modules), "`ledger.js` imports `app/index.js`, **ledger.js** and file-33.")
  assert.equal(named("File-3 → file-2; profile-3, file-0", modules), "`ledger.js` → `web/index.js`; profile-3, file-0")
  assert.equal(named("Change file-3", modules, true), "Change `api/ledger.js`")
  assert.equal(named("Change file-3", undefined), "Change file-3")
})
