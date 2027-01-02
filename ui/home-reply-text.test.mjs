import assert from "node:assert/strict"
import test from "node:test"
import { replyBlocks, replySpans } from "./src/lib/home-reply-text.ts"

test("keeps Unicode and line breaks, groups lists and preserves step numbers", () => {
  const blocks = replyBlocks("## Compare first\r\nSingle GPU results\r\nKeep the batch fixed\r\n\r\n- Latency\n- Throughput\n3. Change concurrency\n5) Retry")
  assert.deepEqual(blocks, [
    { type: "heading", text: "Compare first" },
    { type: "paragraph", text: "Single GPU results\nKeep the batch fixed" },
    { type: "list", ordered: false, items: [{ value: undefined, text: "Latency" }, { value: undefined, text: "Throughput" }] },
    { type: "list", ordered: true, items: [{ value: 3, text: "Change concurrency" }, { value: 5, text: "Retry" }] },
  ])
})

test("fences keep the code exactly as copied, without treating its contents as formatting", () => {
  const code = "# training\nif loss < 5:\n    print('**source**')\n\n"
  const blocks = replyBlocks("Before\n```python\n" + code + "\n```\nAfter")
  assert.deepEqual(blocks, [
    { type: "paragraph", text: "Before" },
    { type: "code", language: "python", text: code },
    { type: "paragraph", text: "After" },
  ])
})

test("keeps truncated fences and partial formatting visible", () => {
  const value = "~~~sh\n# unfinished\n\n- option **x**"
  assert.deepEqual(replyBlocks(value), [{ type: "literal", text: value }])
  for (const line of ["**not done*", "``double``", "\\*literal*", "6 * 8 * 3", "x**2 + y**2", "0.15s", "*".repeat(2400)]) {
    assert.equal(replySpans(line).map(s => s.text).join(""), line)
  }
})

test("inline markers style complete spans, including Unicode, without parsing inside code", () => {
  assert.deepEqual(replySpans("Keep **this version ✓** and `x**2`, then check *loss*.").filter(s => s.type !== "text"), [
    { type: "strong", text: "this version ✓" }, { type: "code", text: "x**2" }, { type: "em", text: "loss" },
  ])
})

test("untrusted HTML, URLs, images and links stay text", () => {
  const value = '<img src="https://example.invalid/" /> [link](javascript:foo) ![abc](https://example.invalid)'
  assert.deepEqual(replyBlocks(value), [{ type: "paragraph", text: value }])
  assert.deepEqual(replySpans(value), [{ type: "text", text: value }])
})

test("only recognize a table with matching headings, separator and data columns", () => {
  const input = "| Run | p95 |\n| --- | ---: |\n| 60 | 23 ms |\n| 90 | 19 ms |"
  assert.deepEqual(replyBlocks(input), [
    { type: "table", headings: ["Run", "p95"], rows: [["60", "23 ms"], ["90", "19 ms"]] },
  ])
  const broken = "| Run | p95 |\n| --- | ---: |\n| 60 |"
  assert.deepEqual(replyBlocks(broken), [{ type: "paragraph", text: broken }])
})
