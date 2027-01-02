// One isolated test agent. All preview, approval, tool dispatch and follow-up calls use the local API.
import assert from "node:assert/strict"
import { mkdirSync, writeFileSync } from "node:fs"
import { join } from "node:path"

export async function checkHomeChat({ browser, root, address, env }) {
  const page = await browser.newPage({ viewport: { width: 390, height: 844 }, reducedMotion: "reduce" })
  const calls = [], errors = []
  const program = join(env.HOME, "home-responder.py")
  mkdirSync(env.BLUEFOLD_HOME, { recursive: true })
  writeFileSync(join(env.BLUEFOLD_HOME, "agents.json"), JSON.stringify({
    home_test: { name: "Home test", command: [join(root, ".venv/bin/python"), "-I", program] },
  }))
  writeFileSync(program, `import sys, json
request = sys.stdin.read()
tool, args = "none", {}
if "Why that answer?" in request:
    assert "RF-030" in request and "Which LoRA run" in request
elif "Which LoRA run" in request:
    assert "RF-030" not in request and "validation_rise" in request
    tool = "compare_practice"
elif "speed up inference" in request:
    assert "RF-030" not in request and "Which LoRA run" not in request
    tool, args = "rank_benchmark", {"goal": "goodput"}
elif "How do I catch a missed tool call?" in request:
    assert "RF-030" not in request and "Which LoRA run" not in request
elif "Qwen/Qwen3-4B" in request:
    tool, args = "training_recipe", dict(model="Qwen/Qwen3-4B", template="qwen3", method="sft", tuning="lora")
else:
    raise AssertionError("Unexpected request")
print(json.dumps(dict(answer="Reviewed locally.", experiment="Change one setting.",
                      verification="Keep correct answers.", action=dict(name=tool, **args))))
`)
  page.setDefaultTimeout(12000)
  page.on("pageerror", error => errors.push(error.message))
  await page.route("**/*", route => {
    const request = route.request()
    const url = new URL(request.url())
    const method = url.pathname.slice(5)
    if (decodeURIComponent(url.href).includes("Private draft") || request.postData()?.includes("Private draft")) {
      errors.push("Research draft crossed the browser boundary")
      return route.abort()
    }
    if (url.origin !== new URL(address).origin || ["run_benchmark", "start", "draft_training_trial", "start_team"].includes(method)) {
      errors.push(url.pathname)
      return route.abort()
    }
    if (method === "agents") return route.fulfill({ json: [
      {name: "Home test", id: "home_test", installed: true, signedIn: true, kind: "program", models: null},
    ] })
    if (method === "agent_preference") return route.fulfill({ json: { agent: "home_test", model: null, effort: null } })
    if (method === "agent_choices") return route.fulfill({ json: null })
    if (method === "ask_home_agent") calls.push(request.postDataJSON())
    return route.continue()
  })
  try {
    await page.goto(address)
    const home = page.getByRole("region", { name: "Ask Yoomi" })
    const button = name => home.getByRole("button", { name, exact: true })
    const input = home.getByRole("textbox")
    const approve = home.getByRole("checkbox")
    const send = button("Send to agent")
    async function sendOnce() {
      await approve.waitFor()
      assert.ok(await send.isDisabled() && !await approve.isChecked())
      await approve.check()
      await send.click()
      await button("Stop response").waitFor({ state: "hidden" })
      await button("Copy response").last().waitFor()
      await input.waitFor()
      assert.ok(calls.at(-1).approved && calls.at(-1).agent === "home_test")
      assert.equal(await page.evaluate(() => document.documentElement.scrollWidth), 390)
    }
    const shortcuts = name => page.getByRole("group", { name: "Shortcuts" }).getByRole("button", { name, exact: true })
    await shortcuts("Post-training").click()
    await button("Which LoRA run should I keep?").click()
    await input.press("Shift+Enter")
    assert.match(await input.inputValue(), /\n/)
    await input.press("Enter")
    await approve.check()
    const projects = page.getByRole("group", { name: "Project actions" })
    assert.ok(await projects.isHidden())
    await button("Back to editing").click()
    await projects.waitFor()
    assert.equal(calls.length, 0)
    await button("Preview request").click()
    await sendOnce()
    assert.ok(await projects.isHidden())
    await home.getByText(/Simulated RF-030/).waitFor()
    await home.getByText("Simulated training metrics", { exact: true }).click()
    const metric = home.getByText(/^Validation loss · Best/)
    await metric.selectText()
    await button("Quote in reply").click()
    assert.equal(await input.inputValue(), "> " + await metric.innerText() + "\n\n")
    await input.fill("")
    await home.getByText("Simulated training metrics", { exact: true }).click()
    assert.equal(calls[0].run, "example")
    assert.equal(calls[0].source, "training")
    await button("Ask about this result").click()
    assert.match(await input.inputValue(), /latest local result/)
    assert.equal(calls.length, 1)
    await input.fill("Why that answer?")
    await button("Send").waitFor()
    await input.press("Enter")
    await button("Copy response").nth(1).waitFor()
    assert.equal(await approve.count(), 0)
    assert.equal(calls.length, 2)
    assert.equal(calls[1].history.length, 1)
    assert.match(calls[1].history[0].result, /RF-030/)
    await button("Choose context").click()
    await page.getByRole("menuitem", { name: "Inference example" }).click()
    const confirmation = page.getByRole("alertdialog")
    await confirmation.getByRole("button", { name: "Keep editing" }).click()
    assert.equal(await home.getByRole("article").count(), 2)
    await button("Choose context").click()
    await page.getByRole("menuitem", { name: "Inference example" }).click()
    await confirmation.getByRole("button", { name: "Start new chat" }).click()
    assert.equal(await home.getByRole("log").count(), 0)
    await input.fill("Can I speed up inference?")
    await input.press("Enter")
    await sendOnce()
    await home.getByText(/Simulated sweep.*concurrency 3/).waitFor()
    assert.deepEqual(calls[2].history, [])
    await button("Review benchmark").waitFor()
    await home.getByText("Compare loads").click()
    assert.ok(await home.getByRole("table").last().isVisible())
    await button("New chat").click()
    await input.fill("Prepare SFT with Qwen/Qwen3-4B and template qwen3")
    const save = home.getByRole("switch", { name: "Save chat on this device" })
    await save.click()
    await button("Send").click()
    await button("Review recipe").click()
    assert.equal(calls[3].chat, undefined)
    await page.getByRole("dialog").locator('input[value="Qwen/Qwen3-4B"]').waitFor()
    await page.keyboard.press("Escape")
    await button("New chat").click()
    await confirmation.getByRole("button", { name: "Start new chat" }).click()
    await page.goto(new URL("/#/home/inference", address).href)
    await shortcuts("Inference").click()
    await button("Plan a latency test at concurrency 1, 2 and 4.").waitFor()
    await button("Choose context").click()
    assert.deepEqual(await page.getByRole("menuitem").allTextContents(), ["Question only", "Inference example", "LoRA example"])
    await page.keyboard.press("Escape")
    await button("Can I speed up inference without losing accuracy?").click()
    await input.press("Enter")
    await sendOnce()
    await button("Review benchmark").click()
    const draft = page.getByRole("region", { name: "Experiment from Ask Yoomi" })
    await draft.getByText(/goodput test.*1 → 2 → 3 → 4/).waitFor()
    assert.equal(new URL(page.url()).hash, "#/benchmark/optimize")
    assert.equal(calls.length, 5)

    await page.goto(new URL("/#/home/agent", address).href)
    // Returning from a benchmark preserves the current chat.
    await button("Review benchmark").waitFor()
    await button("New chat").click()
    await shortcuts("Agent").click()
    await button("How do I catch a missed tool call?").click()
    await button("Send").waitFor()
    assert.ok(await save.isChecked())
    await button("Preview request").click()
    await home.getByText(/No project traces are attached/).waitFor()
    await button("Back to editing").click()
    assert.equal(calls.length, 5)
    await input.press("Enter")
    await button("Copy response").waitFor()
    assert.equal(await approve.count(), 0)
    assert.equal(calls.length, 6)
    assert.ok(calls[5].approved && calls[5].agent === "home_test" && calls[5].chat.id)
    assert.deepEqual(calls[5].history, [])
    assert.equal(calls[5].attachments, undefined)
    assert.equal(await page.evaluate(() => document.documentElement.scrollWidth), 390)
    assert.equal(calls.at(-1).source, undefined)
    assert.equal(calls.at(-1).project, undefined)
    await home.getByRole("link", { name: "Inspect agent traces" }).click()
    await page.waitForURL(/#\/cycle\/diagnose$/)
    await page.getByRole("heading", { name: "Diagnose", level: 1 }).waitFor()

    // Hand off a question locally. It must not become an automatic search, agent turn, or URL.
    await page.goto(new URL("/#/home/agent", address).href)
    await home.getByRole("link", { name: "Inspect agent traces" }).waitFor()
    await button("New chat").click()
    await input.fill("Private draft on tracing")
    await button("Draft in Research").click()
    const goal = page.locator("#research-goal")
    await goal.waitFor()
    assert.equal(await goal.inputValue(), "Private draft on tracing")
    assert.equal(await page.getByRole("searchbox", { name: "Paper search" }).inputValue(), "")
    await page.getByRole("link", { name: "Return to Home" }).click()
    await page.waitForURL(/#\/home\/agent$/)
    await input.fill("Private draft on inference")
    await button("Draft in Research").click()
    const dialog = page.getByRole("alertdialog")
    await dialog.getByRole("button", { name: "Cancel" }).click()
    assert.equal(await input.inputValue(), "Private draft on inference")
    await button("Draft in Research").click()
    await dialog.getByRole("button", { name: "Start new draft" }).click()
    await page.waitForFunction(() => document.querySelector("#research-goal")?.value === "Private draft on inference")
    await page.getByRole("link", { name: "Return to Home" }).click()
    await shortcuts("Research").click()
    await page.getByRole("link", { name: "Deep research", exact: true }).click()
    await page.getByRole("tab", { name: "Deep research", selected: true }).waitFor()
    assert.equal(calls.length, 6)
    assert.deepEqual(errors, [])
  } finally {
    await page.close()
  }
}
