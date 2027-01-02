import assert from "node:assert/strict"
import { join } from "node:path"

// Call with the post's first paragraph and the two-turn Reading assistant visible.
// Intercept translation calls only. They must not add to the question history.
export async function checkBilingual(page, screens) {
  const button = name => page.getByRole("button", { name, exact: true })
  const post = page.locator(".post:visible")
  const original = await post.innerText()
  const answers = page.locator("[data-exchange]:visible")
  const before = await answers.allTextContents()
  const requests = []
  const endpoint = "**/api/ask_reading_passage"
  const reply = async route => {
    const input = route.request().postDataJSON()
    requests.push(input)
    const symbols = input.quote.match(/⟦\d+⟧/g) ?? []
    const answer = requests.length === 1
      ? "Compare agents on the same tasks. Each score is " + symbols.join(" with ") + "."
      : "Missing formula."
    await route.fulfill({ json: { answer } })
  }
  await page.route(endpoint, reply)
  try {
    await page.evaluate(() => document.getSelection().removeAllRanges())
    await button("Bilingual reading").click()
    const panel = page.getByRole("complementary", { name: "Bilingual reading" })
    const first = panel.locator("blockquote").filter({ hasText: "Agents are measured" })
    await first.waitFor()
    assert.ok(await page.locator("body").evaluate(body => body.hasAttribute("data-reading-assistant")), "notifications should avoid the translation controls")
    const formulae = await first.locator("math").allTextContents()
    assert.ok(formulae.length >= 2)
    const target = panel.getByRole("radiogroup", { name: "Translate into" })
    assert.ok(await target.getByRole("radio", { name: "English" }).isChecked())
    assert.equal(requests.length, 0)
    await button("Translate passage").click()
    const result = panel.getByRole("region", { name: "Translation" })
    await result.getByText(/Compare agents/).waitFor()
    assert.equal(requests.length, 1)
    assert.equal(requests[0].agent, "reviewer")
    assert.deepEqual(requests[0].history, [])
    assert.match(requests[0].question, /^Translate this passage into English/)
    assert.match(requests[0].quote, /A score ⟦1⟧ belongs/)
    assert.doesNotMatch(JSON.stringify(requests), /lab.example|The judge|Why keep|regression|PRIVATE/)
    assert.deepEqual(await result.locator("math").allTextContents(), formulae)
    if (screens) await page.screenshot({ path: join(screens, "post-bilingual.png"), animations: "disabled" })

    await button("Next paragraph").click()
    await first.waitFor({ state: "detached" })
    assert.equal(await result.count(), 0)
    await button("Previous paragraph").click()
    await result.waitFor()
    await post.locator("p").filter({ hasText: "Agents are measured" }).first().evaluate(p => {
      const range = document.createRange()
      const first = p.querySelector("math")
      const start = p.firstChild
      range.setStart(start, start.textContent.indexOf("A score"))
      range.setEndAfter(first)
      document.getSelection().removeAllRanges()
      document.getSelection().addRange(range)
    })
    await button("Use full paragraph").waitFor()
    assert.equal(await panel.locator("blockquote").textContent(), "A score " + formulae[0])
    assert.equal(await result.count(), 0)
    await button("Use full paragraph").click()
    await result.waitFor()
    await target.getByRole("radio", { name: "Chinese" }).click()
    assert.equal(requests.length, 1)
    await button("Translate passage").click()
    await panel.getByText(/agent changed a formula/).waitFor()
    assert.match(requests[1].question, /^Translate this passage into Simplified Chinese/)
    assert.equal(await result.count(), 0)
    await target.getByRole("radio", { name: "English" }).click()
    await result.waitFor()
    assert.equal(requests.length, 2)
    assert.equal(await post.innerText(), original)
    await button("Close bilingual reading").click()
    await button("Ask agent").click()
    await answers.first().waitFor()
    assert.deepEqual(await answers.allTextContents(), before)
  } finally {
    await page.unroute(endpoint, reply)
  }
}
