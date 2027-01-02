import assert from "node:assert/strict"
import test from "node:test"
import { readAgentStream } from "./src/lib/agent-stream.ts"

function body(text, split = false) {
  const bytes = new TextEncoder().encode(text)
  return new ReadableStream({
    start(controller) {
      if (split) for (const byte of bytes) controller.enqueue(Uint8Array.of(byte))
      else controller.enqueue(bytes)
      controller.close()
    },
  })
}

test("Home decodes split UTF-8 and multiple frames without treating previews as completed turns", async () => {
  const events = [
    { type: "phase", state: "agent" }, { type: "delta", text: "Test 🧪" },
    { type: "reset" }, { type: "delta", text: "Retest\nresults" }, { type: "phase", state: "tool" },
  ]
  const final = { type: "result", value: { answer: "Retest results", tool: "none" } }
  const text = [...events, final].map(event => JSON.stringify(event) + "\n").join("")
  for (const split of [true, false]) {
    const updates = []
    assert.deepEqual(await readAgentStream(body(text, split), update => updates.push(update)), final)
    assert.deepEqual(updates, events)
  }
})

test("A terminal error replaces a preview, including a stopped request", async () => {
  const error = { type: "error", value: { code: "cancelled", error: "Request stopped.", detail: null, link: null } }
  const partial = { type: "delta", text: "Partial" }
  const updates = []
  assert.deepEqual(await readAgentStream(body(JSON.stringify(partial) + "\n" + JSON.stringify(error) + "\n"),
    update => updates.push(update)), error)
  assert.deepEqual(updates, [partial])
})

test("Missing, truncated or malformed frames cannot complete a response", async () => {
  for (const text of ["", '{"type":"delta","text":"partial"}\n', '{"type":"res', 'x\n',
    '{"type":"tool"}\n', '{"type":"phase","state":"private"}\n', '{"type":"delta","text":{}}\n',
    '{"type":"result"}\n', '{"type":"error","value":null}\n']) {
    await assert.rejects(readAgentStream(body(text), () => {}))
  }
})

test("Training results and chat turns are not interchangeable", async () => {
  const result = { type: "result", value: { kind: "local-classifier", decision: "blocked" } }
  const text = JSON.stringify(result) + "\n"
  await assert.rejects(readAgentStream(body(text), () => {}))
  assert.deepEqual(await readAgentStream(body(text, true), () => {}, "train_agent_classifier"), result)
  await assert.rejects(readAgentStream(body('{"type":"result","value":{"answer":"ok","tool":"none"}}\n'), () => {}, "train_agent_classifier"))
})

test("A project review needs its three sections and may name the field and reasoning estimate", async () => {
  const frames = [{ type: "phase", state: "thinking", tokens: 50 }, { type: "delta", field: "observation", text: "One" }]
  const result = { type: "result", value: { observation: "One", experiment: "Two", verification: "Three" } }
  const lines = [...frames, result].map(frame => JSON.stringify(frame) + "\n").join("")
  const updates = []
  assert.deepEqual(await readAgentStream(body(lines, true), update => updates.push(update), "review_project"), result)
  assert.deepEqual(updates, frames)
  await assert.rejects(readAgentStream(body(lines), () => {}))
  await assert.rejects(readAgentStream(body('{"type":"result","value":{"observation":"One"}}\n'), () => {}, "review_project"))
})
