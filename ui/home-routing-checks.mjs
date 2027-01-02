// Exercise the actual routing policy and request boundary with two isolated, offline commands.
import assert from "node:assert/strict"
import { writeFileSync } from "node:fs"
import { join } from "node:path"

export async function checkRouting({ browser, root, address, env }) {
  const page = await browser.newPage({ viewport: { width: 1120, height: 820 }, reducedMotion: "reduce" })
  const providers = [{ id: "writer", name: "Writer" }, { id: "reader", name: "Reader" }]
  const program = join(env.HOME, "route.py")
  writeFileSync(program, `import json, sys
sys.stdin.read()
print(json.dumps(dict(answer="Reply from " + sys.argv[1], experiment="", verification="", action=dict(name="none"))))
`)
  writeFileSync(join(env.BLUEFOLD_HOME, "agents.json"), JSON.stringify(Object.fromEntries(providers.map(a => [
    a.id, { name: a.name, command: [join(root, ".venv/bin/python"), "-I", program, a.id] },
  ]))))
  const calls = [], comparisons = [], errors = []
  page.setDefaultTimeout(10000)
  page.on("pageerror", e => errors.push(e.message))
  await page.route("**/*", route => {
    const req = route.request(), url = new URL(req.url())
    const method = url.pathname.slice(5)
    if (method === "agents") return route.fulfill({ json: providers.map(a => ({ ...a, kind: "program", installed: true, signedIn: true, models: null })) })
    if (method === "recommend_agent") {
      if (req.postData().includes("routing-test-private")) errors.push("Prompt included in ranking")
    }
    if (method === "run_routing_evaluation") comparisons.push(req.postDataJSON())
    if (method === "ask_home_agent") calls.push(req.postDataJSON())
    if (method === "test_agent" || url.origin !== new URL(address).origin) {
      errors.push("Unexpected request: " + method)
      return route.abort()
    }
    return route.continue()
  })
  const button = name => page.getByRole("button", { name, exact: true })
  const home = page.getByRole("region", { name: "Ask Yoomi" })
  const input = home.getByRole("textbox", { name: "Message for Yoomi" })
  try {
    await page.goto(address + "#/agents")
    await page.locator("summary").filter({ hasText: "Smart routing" }).click()
    for (const [agent, category] of [["Writer", "Drafting"], ["Reader", "Research"]]) {
      await page.getByRole("combobox", { name: "Routing agent" }).click()
      await page.getByRole("option", { name: agent, exact: true }).click()
      await page.getByRole("checkbox", { name: category, exact: true }).check()
      await button("Add to routing list").click()
    }
    await page.getByRole("checkbox", { name: /Automatically select from this list/ }).check()
    await button("Save routing").click()
    await page.getByText("Routing saved", { exact: true }).waitFor()
    // Replaying recorded results and previewing our own cases must never contact a model.
    await button("Evaluate routing").click()
    await button("View CLI Assistant results").click()
    const report = page.getByRole("table", { name: "Routing results" })
    await report.getByText(/38\/48/).waitFor()
    await page.getByText("Inspect answers", { exact: true }).click()
    await page.getByText(/BLIND-02/).waitFor()
    const download = page.waitForEvent("download")
    await button("Export results").click()
    const file = await (await download).path()
    await button("New comparison").click()
    await page.locator('input[type="file"][accept=".json,application/json"]').setInputFiles(file)
    await report.getByText(/44\/48/).waitFor()
    await button("New comparison").click()
    const inputs = [
      { id: "D", prompt: "Draft a reply", expected: "Reply from writer" },
      { id: "R", prompt: "Research the problem", expected: "Reply from reader" },
    ]
    await page.getByLabel("Short-answer tasks").fill(inputs.map(r => JSON.stringify(r)).join("\n"))
    await button("Preview comparison").click()
    await page.getByText(/D · Drafting · Routed to Writer/).waitFor()
    await page.getByText(/R · Research · Routed to Reader/).waitFor()
    assert.ok(await button("Run comparison").isDisabled())
    assert.equal(comparisons.length, 0)
    await page.getByRole("checkbox", { name: /Send all 4 requests/ }).check()
    await button("Run comparison").click()
    await report.getByText(/2\/2/).waitFor()
    assert.equal(await report.getByText(/1\/2/).count(), 2)
    assert.equal(comparisons.length, 1)
    assert.equal(comparisons[0].approved, true)
    await page.keyboard.press("Escape")
    await page.goto(new URL("/#/home", address).href)
    await input.fill("Draft a routing-test-private summary")
    await button("Home agent").filter({ hasText: "Auto · Writer" }).waitFor()
    await input.fill("Research a routing-test-private question")
    await button("Home agent").filter({ hasText: "Auto · Reader" }).waitFor()
    await button("Preview request").click()
    await home.getByText(/Send this request to Reader/).waitFor()
    assert.equal(calls.length, 0)
    await home.getByRole("checkbox").check()
    await button("Send to agent").click()
    await home.getByText("Reply from reader", { exact: true }).waitFor()
    assert.equal(calls.length, 1)
    assert.equal(calls[0]._route, "research")
    await button("Message actions").click()
    const rating = page.waitForResponse(r => r.url().endsWith("/api/rate_home_turn"))
    await page.getByRole("menuitem", { name: "Mark helpful", exact: true }).click()
    assert.deepEqual(await (await rating).json(), { helpful: true })
    await input.fill("Research another question")
    await button("Home agent").click()
    await button("Suggest an agent").click()
    await page.getByText(/1\/1 helpful/).waitFor()
    await page.keyboard.press("Escape")
    await input.fill("Draft something else")
    await button("Home agent").click()
    await button("Suggest an agent").click()
    await page.getByText("Suggested for drafting").waitFor()
    await page.getByText("Compare options", { exact: true }).click()
    await page.keyboard.press("Escape")
    assert.equal(await button("Home agent").innerText(), "Reader")
    // A broken policy must require a manual choice even when a global default is ready.
    await page.route("**/api/agent_preference", route => route.fulfill({ json: { agent: "writer", model: null, effort: null } }))
    writeFileSync(join(env.BLUEFOLD_HOME, "agent-routing.json"), "{")
    await page.reload()
    await input.fill("Draft another reply")
    await button("Home agent").click()
    await page.getByText(/Cannot read smart routing settings/).waitFor()
    assert.equal(await button("Home agent").innerText(), "Choose agent")
    await page.getByRole("combobox", { name: "Home agent", exact: true }).click()
    await page.getByRole("option", { name: "Writer", exact: true }).click()
    await page.keyboard.press("Escape")
    assert.equal(await button("Home agent").innerText(), "Writer")
    assert.equal(calls.length, 1)
    assert.deepEqual(errors, [])
  } catch (e) {
    console.error((await page.locator("body").innerText()).slice(-1100))
    throw e
  } finally {
    await page.close()
  }
}
