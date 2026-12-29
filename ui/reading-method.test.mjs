import assert from "node:assert/strict"
import test from "node:test"
import { suggestReadingLane } from "./src/lib/reading-method.ts"

test("the selected method can suggest a single project control in either language", () => {
  for (const [lane, examples] of Object.entries({
    agent: ["Limit tool retries.", "Exponential backoff", "工具失败时最多重试两次"],
    inference: ["Measure concurrent requests.", "IN-FLIGHT REQUESTS", "降低服务的并发度"],
    training: ["Set max_steps", "Fine-tune for 1,000 steps", "Training steps", "训练 200 步后早停"],
  })) for (const quote of examples) assert.equal(suggestReadingLane(quote), lane, quote)
})

test("ambiguous or unrelated passages leave the experiment choice open", () => {
  for (const quote of ["Retry concurrent requests", "训练步数和并发度", "Training data", "Next steps", "Higher scores", ""]) {
    assert.equal(suggestReadingLane(quote), null, quote)
  }
})
