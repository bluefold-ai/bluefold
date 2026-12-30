import assert from "node:assert/strict"
import test from "node:test"
import { replyBlocks, replySpans } from "./src/lib/home-reply-text.ts"

test("keeps Chinese and line breaks, groups lists and preserves step numbers", () => {
  const blocks = replyBlocks("## 先对比\r\n单卡结果\r\n保持批次不变\r\n\r\n- 延迟\n- 吞吐\n3. 调整并发\n5) 重试")
  assert.deepEqual(blocks, [
    { type: "heading", text: "先对比" },
    { type: "paragraph", text: "单卡结果\n保持批次不变" },
    { type: "list", ordered: false, items: [{ value: undefined, text: "延迟" }, { value: undefined, text: "吞吐" }] },
    { type: "list", ordered: true, items: [{ value: 3, text: "调整并发" }, { value: 5, text: "重试" }] },
  ])
})

test("fences keep the code exactly as copied, without treating its contents as formatting", () => {
  const code = "# training\nif loss < 5:\n    print('**原文**')\n\n"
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

test("inline markers style complete spans, including Chinese, without parsing inside code", () => {
  assert.deepEqual(replySpans("保留**这个版本**和`x**2`，再看 *loss*。").filter(s => s.type !== "text"), [
    { type: "strong", text: "这个版本" }, { type: "code", text: "x**2" }, { type: "em", text: "loss" },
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
