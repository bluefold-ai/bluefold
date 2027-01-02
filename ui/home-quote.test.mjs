import assert from "node:assert/strict"
import test from "node:test"
import { quoteDraft } from "./src/lib/home-quote.ts"

test("quote each selected line, keeping code indentation and blank lines", () => {
  assert.equal(quoteDraft("", "Concurrency 3\r\n\r\n    print(3)\n"), "> Concurrency 3\n> \n>     print(3)\n\n")
  assert.equal(quoteDraft("", "model\u2028other/model"), "> model\n> other/model\n\n")
  assert.equal(quoteDraft("My draft  ", "p95"), "My draft  \n\n> p95\n\n")
  assert.equal(quoteDraft("First\n", "Second"), "First\n\n> Second\n\n")
  assert.equal(quoteDraft(quoteDraft("", "First"), "Second"), "> First\n\n> Second\n\n")
})

test("reject empty or oversized quotes without truncating the draft or splitting Unicode", () => {
  assert.equal(quoteDraft("", " \t\n"), undefined)
  const text = "🧪".repeat(1198)
  assert.equal(quoteDraft("", text), "> " + text + "\n\n")
  assert.equal(quoteDraft("", text + "x"), undefined)
  assert.equal(quoteDraft("a", text), undefined)
  assert.equal(quoteDraft("", "a\n".repeat(301)), undefined)
})
