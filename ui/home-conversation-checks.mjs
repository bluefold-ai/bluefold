// Keep the real local preview. Hold only the first agent reply until Stop, without timers or a provider.
import assert from "node:assert/strict"

export async function checkHomeConversation({ browser, root, address, env }) {
  const page = await browser.newPage({ viewport: { width: 390, height: 844 }, reducedMotion: "reduce" })
  const previews = [], calls = [], stops = [], errors = []
  const stopped = Promise.withResolvers()
  const question = "哪个并发设置适合这组请求？"
  const queued = "Private queued question"
  const draft = "Private unsent draft"
  const answer = "Use **three** workers.\n\n```python\nconcurrency = 3\n```"
  page.setDefaultTimeout(12000)
  page.on("pageerror", error => errors.push(error.message))
  await page.addInitScript(() => {
    Object.defineProperty(navigator, "clipboard", { value: { writeText: async text => { window.copied = text } } })
  })
  await page.route("**/*", async route => {
    const request = route.request()
    const url = new URL(request.url())
    const method = url.pathname.slice(5)
    if (url.origin !== new URL(address).origin || ["run_benchmark", "start", "draft_training_trial", "start_team"].includes(method)
      || [queued, draft].some(text => request.postData()?.includes(text) || decodeURIComponent(url.href).includes(text))) {
      errors.push("Unexpected request to " + url.pathname)
      return route.abort()
    }
    if (method === "agents") return route.fulfill({ json: [
      { name: "Home test", id: "home_test", installed: true, signedIn: true, kind: "program", models: null },
    ] })
    if (method === "agent_preference") return route.fulfill({ json: { agent: "home_test", model: null, effort: null } })
    if (method === "agent_choices") return route.fulfill({ json: null })
    if (method === "recent_benchmarks") return route.fulfill({ json: [] })
    if (method === "home_agent_preview") previews.push(request.postDataJSON())
    if (method === "home_agent_status") return route.fulfill({ json: { state: "agent" } })
    if (method === "stop_home_agent") {
      stops.push(request.postDataJSON())
      await route.fulfill({ json: { cancelled: true } })
      stopped.resolve()
      return
    }
    if (method === "ask_home_agent") {
      calls.push(request.postDataJSON())
      if (calls.length === 1) {
        await stopped.promise
        return route.fulfill({ status: 400, json: { error: "Request stopped.", code: "cancelled" } })
      }
      return route.fulfill({ json: { answer, experiment: "", verification: "", tool: "none", result: null } })
    }
    return route.continue()
  })
  try {
    await page.goto(address)
    const home = page.getByRole("region", { name: "Ask Yoomi" })
    const input = home.getByRole("textbox", { name: "Message for Yoomi" })
    const button = name => home.getByRole("button", { name, exact: true })
    const approval = home.getByRole("checkbox")
    const send = button("Send to agent")
    async function review(count) {
      await approval.waitFor()
      assert.equal(previews.length, count)
      assert.equal(previews.at(-1).question, question)
      assert.ok(!await approval.isChecked() && await send.isDisabled())
      await approval.check()
    }

    await input.fill("/lora")
    await page.getByRole("option", { name: /Compare LoRA runs/, selected: true }).waitFor()
    await input.press("Enter")
    assert.equal(await input.inputValue(), "Which LoRA run should I keep?")
    // Select the old prompt immediately after detaching the run. A delayed
    // caret reset must not collapse this selection before the next paste.
    const selection = await button("Remove context").evaluate(async button => {
      const box = document.querySelector('textarea[aria-label="Message for Yoomi"]')
      button.click()
      await Promise.resolve()
      box.focus()
      box.select()
      await new Promise(requestAnimationFrame)
      return [box.selectionStart, box.selectionEnd]
    })
    assert.deepEqual(selection, [0, "Which LoRA run should I keep?".length])
    await input.fill(question + " @infer")
    await page.getByRole("option", { name: /Inference example/, selected: true }).waitFor()
    await input.press("Enter")
    await button("Remove context").waitFor()
    assert.equal((await input.inputValue()).trim(), question)
    // Confirming Chinese text in an IME must not submit the draft.
    assert.ok(await input.evaluate(el => el.dispatchEvent(new KeyboardEvent("keydown", {
      key: "Enter", isComposing: true, cancelable: true, bubbles: true,
    }))), "The IME must retain ownership of Enter")
    assert.equal(previews.length, 0)
    await input.press("Enter")
    await review(1)
    await page.keyboard.press("Escape")
    await input.waitFor()
    assert.equal((await input.inputValue()).trim(), question)
    assert.equal(calls.length, 0)
    await input.press("Enter")
    await review(2)
    const firstRequest = page.waitForRequest("**/api/ask_home_agent")
    await send.click()
    const first = (await firstRequest).postDataJSON()
    assert.ok(first.approved && first.agent === "home_test" && first.request_id)
    assert.equal(first.source, "inference")
    assert.equal(first.run, "example")
    await button("Stop response").waitFor()
    await input.fill(queued)
    await input.press("Enter")
    const queue = home.getByRole("list", { name: "Queued follow-ups" })
    await queue.getByText(queued).waitFor()
    assert.equal(await input.inputValue(), "")
    await input.fill(draft)
    assert.equal(previews.length, 2)
    assert.equal(calls.length, 1)
    await button("Stop response").click()
    await button("Retry request").waitFor()
    assert.deepEqual(stops.map(stop => stop.request_id), [first.request_id])
    assert.equal(await input.inputValue(), draft)
    await queue.getByText(queued).waitFor()
    assert.equal(await button("Copy response").count(), 0)
    await button("Retry request").click()
    await review(3)
    assert.equal(calls.length, 1)
    await approval.press("Control+Enter")
    await button("Copy response").waitFor()
    assert.equal(calls.length, 2)
    assert.notEqual(calls[1].request_id, first.request_id)
    assert.ok(calls[1].approved && calls[1].request_id)
    assert.equal(calls[1].question, question)
    assert.deepEqual(calls[1].history, [])
    await button("Copy response").click()
    await page.waitForFunction(() => window.copied?.includes("three"))
    await button("Copy code").click()
    await page.waitForFunction(() => window.copied === "concurrency = 3")
    await queue.getByText(queued).waitFor()
    const discard = page.getByRole("alertdialog")
    for (const name of ["New chat", "Remove context"]) {
      await button(name).click()
      await discard.getByRole("button", { name: "Keep editing" }).click()
      await queue.getByText(queued).waitFor()
      assert.equal(await input.inputValue(), draft)
      await button("Remove context").waitFor()
    }
    await button("Edit queued question").click()
    assert.equal(await input.inputValue(), queued)
    await queue.getByText(draft).waitFor()
    await button("Edit queued question").click()
    assert.equal(await input.inputValue(), draft)
    await input.fill("")
    await input.press("ArrowUp")
    assert.equal(await input.inputValue(), question)
    assert.equal(await page.evaluate(() => document.documentElement.scrollWidth), 390)
    assert.equal(previews.length, 3)
    assert.equal(calls.length, 2)
    await input.press("ArrowDown")
    assert.equal(await input.inputValue(), "")
    await input.fill("x".repeat(1201))
    assert.equal((await input.inputValue()).length, 1201, "preserve pasted text")
    assert.ok(await button("Preview request").isDisabled())
    await input.press("Enter")
    assert.equal(previews.length, 3)
    await button("New chat").click()
    await discard.getByRole("button", { name: "Start new chat" }).click()
    await home.getByRole("log").waitFor({ state: "detached" })
    assert.equal(await input.inputValue(), "")
    assert.equal(await queue.count(), 0)
    assert.deepEqual(errors, [])
  } finally {
    stopped.resolve()
    await page.close()
  }
}
