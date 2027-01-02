import assert from "node:assert/strict"
import test from "node:test"
import { runSummary, wantsProjectRun } from "./src/lib/project-run.ts"

test("direct launch requests use the local runner, including the original user inputs", () => {
  for (const prompt of [
    " Run it ", "Start the app", "Can you run this project?", "Please launch the server.", "/run",
    "\u4f60\u6765\u8dd1\u4e00\u4e0b", "\u8dd1\u4e00\u4e0b\u8fd9\u4e2a\u9879\u76ee",
  ]) assert.equal(wantsProjectRun(prompt), true, prompt)
})

test("questions, quotes, negation, parameters and compound requests stay in chat", () => {
  for (const prompt of [
    "How do I run this project?", "Run tests", "Do not run it", "> Run it", "Run it && echo test",
    "/run python3 app.py", "run it\nthen change app.py", "Run this on a remote GPU",
    "\u770b\u4e00\u4e0b\u600e\u4e48\u8dd1", "\u4e0d\u8981\u8dd1\u8fd9\u4e2a\u9879\u76ee",
  ]) assert.equal(wantsProjectRun(prompt), false, prompt)
})

test("only verified listeners get a port label", () => {
  assert.equal(runSummary({ state: "running", output: "listening on 1234" }), "Project running")
  assert.equal(runSummary({ state: "listening", ports: [3000, 8080] }), "Listening on 3000, 8080")
})
