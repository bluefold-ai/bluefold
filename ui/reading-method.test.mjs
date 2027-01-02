import assert from "node:assert/strict"
import test from "node:test"
import { suggestReadingLane } from "./src/lib/reading-method.ts"

test("the selected method can suggest a single project control in either language", () => {
  for (const [lane, examples] of Object.entries({
    agent: ["Limit tool retries.", "Exponential backoff", "Retry twice after tool failure"],
    inference: ["Measure concurrent requests.", "IN-FLIGHT REQUESTS", "Reduce serving concurrency"],
    training: ["Set max_steps", "Fine-tune for 1,000 steps", "Training steps", "Early stopping after 200 steps"],
  })) for (const quote of examples) assert.equal(suggestReadingLane(quote), lane, quote)
})

test("ambiguous or unrelated passages leave the experiment choice open", () => {
  for (const quote of ["Retry concurrent requests", "Training steps and concurrency", "Training data", "Next steps", "Higher scores", ""]) {
    assert.equal(suggestReadingLane(quote), null, quote)
  }
})
