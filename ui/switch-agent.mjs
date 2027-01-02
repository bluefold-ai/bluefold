// From ui after npm run build. The store and sample traces are real. No external program is called.
import assert from "node:assert/strict"
import { spawn } from "node:child_process"
import { mkdirSync, mkdtempSync, realpathSync, rmSync } from "node:fs"
import { tmpdir } from "node:os"
import { join } from "node:path"
import { fileURLToPath } from "node:url"
import { chromium } from "playwright"

const root = fileURLToPath(new URL("../", import.meta.url))
const place = realpathSync(mkdtempSync(join(tmpdir(), "bluefold-switch-")))
const screens = process.argv[2]
if (screens) mkdirSync(screens, { recursive: true })
const env = { PATH: "/usr/bin:/bin", HOME: place, BLUEFOLD_HOME: join(place, ".bluefold"), UV_OFFLINE: "1" }
const backend = spawn(join(root, ".venv/bin/yoomi"), ["open", "--no-browser", "--port", "0"], { cwd: place, env })
let browser, page
try {
  const address = await new Promise((resolve, reject) => {
    let text = ""
    backend.stdout.on("data", chunk => {
      text += chunk
      const found = text.match(/open at (http:\S+)/)
      if (found) resolve(found[1])
    })
    backend.on("error", reject)
    backend.on("exit", () => reject(Error("Test service exited")))
  })
  const cli = { installed: true, signedIn: true, kind: "program", offline: false, models: null }
  const agents = [
    { ...cli, id: "codex", name: "Codex", maker: "OpenAI" },
    { ...cli, id: "claude", name: "Claude Code", maker: "Anthropic" },
    { ...cli, id: "cursor", name: "Cursor", maker: "Cursor" },
    { ...cli, id: "ollama", name: "Ollama", maker: "Ollama", kind: "server", offline: true, models: ["small", "large"] }
  ]
  const hours = n => new Date(Date.now() + n * 3_600_000).toISOString()
  const level = (level, model = null) => ({ level, model })
  const model = (id, name, more = {}) => ({ id, name, note: null, default: false, older: false, efforts: [], effort: null, ...more })
  const many = Array.from({ length: 40 }, (_, i) => model("claude-old-" + i, "Old " + i, { older: true }))
  const said = {
    claude: {
      usual: "Opus 5.6", usage: { plan: "Claude Max", windows: [
        { name: "5 hours", usedPercent: 16, minutes: 300, resetsAt: hours(3.4), models: null },
        { name: "Week", usedPercent: 41, minutes: 10080, resetsAt: hours(63), models: null },
        { name: "Week, Fable", usedPercent: 86, minutes: 10080, resetsAt: hours(63), models: ["claude-fable-5-2"] }] },
      models: [
        model("claude-opus-5-6", "Opus 5.6", { note: "For complex work", default: true, efforts: ["low", "medium", "high"].map(l => level(l)) }),
        model("claude-fable-5-2", "Fable 5.2", { note: "For the hardest and longest tasks", efforts: ["low", "medium", "high"].map(l => level(l)) }),
        model("claude-haiku-5-5", "Haiku 5.5", { note: "Fastest for quick answers" }), ...many]
    },
    codex: { usual: "GPT-6.1-Sol", models: [model("gpt-6.1-sol", "GPT-6.1-Sol", { default: true })], usage: { plan: "ChatGPT", windows: [{ name: "Week", usedPercent: 17, minutes: 10080, resetsAt: hours(90), models: null }] } },
    cursor: {
      usual: "Sun 5 Extended Thinking 300K Max", usage: { plan: "Cursor Pro", windows: [] }, usageNote: "Cursor's CLI does not report how much of your plan is used", usageLink: "https://cursor.com/dashboard",
      models: [model("sun-5-high", "Sun 5", { efforts: [level("low", "sun-5-low"), level("high", "sun-5-high")], effort: "high" })]
    }
  }
  const errors = [], asked = [], sent = [], writes = [], kept = new Set()
  let discoveries = 0, run = false, hold = null
  browser = await chromium.launch()
  page = await browser.newPage({ userAgent: "Mozilla/5.0 (Macintosh) BluefoldDesktop/test BluefoldNativeMenu/1", viewport: { width: 1250, height: 820 } })
  page.setDefaultTimeout(6500)
  page.on("pageerror", e => errors.push(e.message))
  await page.route("**/*", route => {
    const url = new URL(route.request().url())
    if (/\/(improve|review_trace|diagnose_traces|draft_prompt|run_experiment)$/.test(url.pathname)) {
      sent.push(route.request().postDataJSON())
      return route.fulfill({ status: 400, json: { error: "This agent is a stand-in", code: "agent_failed", detail: null, link: null } })
    }
    if (url.origin !== new URL(address).origin || /\/(recommend_papers|test_agent|paper_query)$/.test(url.pathname)) {
      errors.push(url.pathname)
      return route.abort()
    }
    if (url.pathname === "/api/set_agent_preference") writes.push(route.request().postDataJSON())
    if (url.pathname === "/api/agents") {
      discoveries++
      return Promise.resolve(hold).then(() => route.fulfill({ json: agents }))
    }
    // Like the real one: the last answer costs nothing, and only a refresh starts a program.
    if (url.pathname === "/api/agent_choices") {
      const { agent, refresh } = route.request().postDataJSON()
      if (refresh) { asked.push(agent + " " + refresh); kept.add(agent) }
      return route.fulfill({ json: said[agent] && kept.has(agent) ? { agent, takesModel: true, modelsNote: null, modelsAt: hours(0), usageNote: null, usageLink: null, usageAt: hours(0), ...said[agent] } : null })
    }
    if (run && url.pathname === "/api/runs") return route.fulfill({ json: [{ run: "run-001", state: "finished", origin: "made here", model: "sample", practiceLossAfter: 1 }] })
    return route.continue()
  })
  const button = name => page.getByRole("button", { name, exact: true })
  const settings = page.getByRole("dialog", { name: "Settings", exact: true })
  const sidebar = name => page.locator("aside").getByRole("link", { name, exact: true }).click()
  const menu = detail => page.evaluate(detail => window.dispatchEvent(new CustomEvent("bluefold-navigation", { detail })), detail)
  const field = name => page.getByLabel(name, { exact: true })
  const input = name => page.getByRole("combobox", { name, exact: true })
  const control = label => button(label + " agent")
  const options = label => page.getByRole("dialog", { name: label + " options" })
  const open = async label => {
    await control(label).click()
    await options(label).waitFor()
  }
  const close = async label => {
    await page.keyboard.press("Escape")
    await options(label).waitFor({state: "detached"})
  }
  const pick = async (field, model) => {
    await field.click()
    await page.getByRole("option", { name: model }).click()
    await page.getByRole("listbox").waitFor({state:"detached"})
  }
  const saved = () => page.evaluate(async () => (await fetch("/api/agent_preference", { method: "POST", headers: { "Content-Type": "application/json" }, body: "{}" })).json())
  const persist = async action => {
    const response = page.waitForResponse(r => r.url().endsWith("/api/set_agent_preference"))
    await action()
    assert.ok((await response).ok())
  }
  const shot = async name => {
    await page.mouse.move(405, 32)
    await page.waitForTimeout(220)
    if (screens) await page.screenshot({ path: join(screens, name + ".png") })
  }
  await page.goto(address)
  await button("Post-training").waitFor()
  assert.equal(discoveries, 0)
  assert.equal(await button("Switch agent").count(), 0)
  assert.equal(await button("Appearance").count(), 0)
  assert.equal(await page.locator("header").getByRole("button", {name:"Settings"}).count(), 0)
  assert.equal(await saved(), null)
  await menu("settings")
  let release
  hold = new Promise(done => { release = done })
  await settings.getByRole("tab", {name:"Agents"}).click()
  await settings.getByText("Checking availability…").waitFor()
  release()
  hold = null
  await persist(() => pick(input("Default agent"), "Codex"))
  await settings.getByText("Week: 17% used").waitFor()
  await settings.getByRole("button", {name:"Close"}).click()
  assert.equal(discoveries, 1)
  await page.reload()
  await button("Post-training").waitFor()
  assert.equal(discoveries, 1, "No startup discovery")
  assert.deepEqual(asked, ["codex old"], "No program started on reload")

  // Only use current quota windows. Never save temporary provider, typed model or effort changes.
  const week = said.codex.usage.windows[0], later = week.resetsAt
  week.resetsAt = hours(-1)
  await menu("research")
  await button("Use agent").click()
  await control("Research").filter({ hasText: "Codex" }).waitFor()
  await open("Research")
  await input("Research agent").waitFor()
  assert.equal(await options("Research").getByText("Week: 17% used").count(),0)
  week.resetsAt = later
  await pick(input("Research agent"), "Claude Code")
  await options("Research").getByText("Claude Max plan").waitFor()
  assert.equal(await options("Research").getByText(/Close to a limit/).count(), 0)
  await pick(input("Research model"), /^Fable 5.2/)
  await options("Research").getByText(/Close to a limit/).waitFor()
  await pick(input("Research effort"), /^High/)
  await input("Research model").click()
  const modelSearch = field("Find a model of Claude Code")
  await modelSearch.fill("claude")
  await modelSearch.press("ArrowDown")
  await modelSearch.press("Tab")
  assert.equal(await modelSearch.inputValue(), "claude-fable-5-2")
  assert.ok(await modelSearch.evaluate(el => el === document.activeElement))
  await field("Find a model of Claude Code").fill("claude-next-6")
  await page.keyboard.press("Enter")
  await input("Research model").filter({hasText:"claude-next-6"}).waitFor()
  await pick(input("Research model"), /^Opus 5.6/)
  await pick(input("Research effort"), /^Default/)
  await pick(input("Research agent"), "Cursor")
  await input("Research model").filter({hasText:"Sun 5 Extended"}).waitFor()
  assert.ok(await input("Research model").getByText("Default", { exact:true }).evaluate(e => e.scrollWidth <= e.clientWidth))
  await pick(input("Research model"), /^Sun 5/)
  await pick(input("Research effort"), /^Low/)
  assert.equal(writes.length,1)
  await persist(() => button("Set as default").click())
  assert.equal((await saved()).model, "sun-5-low")
  assert.equal((await saved()).effort, null, "Cursor uses a separate model ID per effort")
  await pick(input("Research agent"), "Claude Code")
  await input("Research model").filter({hasText:"Opus 5.6"}).waitFor()
  assert.equal((await saved()).earlier.claude, undefined, "A remembered task draft never leaks into saved preferences")
  await close("Research")
  await page.getByLabel(/^Research question/).fill("How can I measure this?")
  assert.equal(await button("Suggest keywords").isEnabled(), true)

  await menu("eval")
  await button("Open sample project").click()
  await page.getByRole("link", {name:"RF-018 · 1.7 · fail"}).click()
  await shot("trace")
  await button("Agent review").click()
  await control("Review").filter({hasText:"Sun 5"}).waitFor()
  await open("Review")
  await pick(input("Review agent"), "Claude Code")
  await pick(input("Review model"), /^Opus 5.6/)
  await shot("switch-agent")
  await page.setViewportSize({width: 320, height: 540})
  await page.waitForFunction(() => {
    const panel = document.querySelector('[aria-label="Review options"]')
    const rect = panel?.getBoundingClientRect()
    return rect && rect.x >= 0 && rect.right <= innerWidth && panel.scrollWidth === panel.clientWidth
  })
  await shot("switch-agent-narrow")
  await page.setViewportSize({width:1250,height:820})
  // A model list inside the review dialog stays scrollable.
  await field("Review model").click()
  await page.getByRole("option", { name: /^More models/ }).click()
  const list = page.getByRole("listbox", { name: "Models" })
  await list.hover()
  await page.mouse.wheel(0, 500)
  await page.waitForFunction(() => document.querySelector('[role="listbox"][aria-label="Models"]').scrollTop > 100)
  await page.keyboard.press("Escape")
  await list.waitFor({ state: "detached" })
  await page.getByRole("heading", { name: "Ask an agent to investigate" }).waitFor()
  await field("Review effort").click()
  await page.getByRole("option", { name: "Low" }).click()
  await options("Review").getByText("Week: 41% used").waitFor()
  await close("Review")
  await shot("review")
  assert.equal(writes.length,2)
  asked.length = 0
  await button("Send for review").click()
  await page.getByText("This agent is a stand-in").waitFor()
  const { agent, model: used, effort } = sent.pop()
  assert.deepEqual([agent, used, effort], ["claude", "claude-opus-5-6", "low"])
  assert.deepEqual(asked, ["claude usage"])
  await button("Cancel").click()
  await button("Agent review").click()
  await control("Review").filter({hasText:"Cursor"}).waitFor()
  await open("Review")
  await pick(input("Review agent"), "Codex")
  await persist(() => button("Set as default").click())
  await close("Review")
  await menu("home")
  await button("Cancel").click()
  run = true
  await page.goto(new URL("/#/improve", address).href)
  await page.reload()
  await button("Fixed plan").waitFor()
  assert.equal(await button("Fixed plan").getAttribute("aria-pressed"), "true")
  assert.equal(await control("Training").count(),0)
  await button("Use agent").click()
  await control("Training").filter({hasText:"Codex"}).waitFor()
  const examples = async () => { await page.locator("#examples").fill("3"); await page.locator("#examples").blur() }
  const reset = () => page.waitForFunction(() => document.querySelector("#examples")?.value === "0")
  await examples()
  await open("Training")
  await pick(input("Training model"), /^GPT-6.1-Sol/)
  await reset()
  await close("Training")
  await examples()
  await open("Training")
  await pick(input("Training agent"), "Claude Code")
  await reset()
  await pick(input("Training model"), /^Opus 5.6/)
  await pick(input("Training effort"), /^Low$/)
  await persist(() => button("Set as default").click())
  await close("Training")
  // An agent with a chosen model stays usable after the window was closed.
  await page.reload()
  await button("Use agent").click()
  await control("Training").filter({ hasText: "Opus 5.6" }).waitFor()
  await control("Training").filter({ hasText: "low effort" }).waitFor()
  await button("Plan and train").click()
  await page.getByText("This agent is a stand-in").waitFor()
  assert.deepEqual((({ agent, model, effort, examples }) => [agent, model, effort, examples])(sent.pop()), ["claude", "claude-opus-5-6", "low", 0])
  // Both training paths submit directly. Preserve the selected model and routing guard on each path.
  const routing = async enabled => {
    const response = await page.evaluate(async automatic => {
      const target = { agent: "ollama", account: null, model: "small", effort: null }
      return (await fetch("/api/set_agent_routing", { method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ automatic, routes: automatic ? [{ target, tasks: ["improve"] }] : [] }) })).status
    }, enabled)
    assert.equal(response, 200)
    await page.reload()
  }
  await routing(true)
  await button("Use agent").click()
  await control("Training").filter({ hasText: "Auto · Ollama" }).waitFor()
  await button("Plan and train").click()
  await page.getByText("This agent is a stand-in").waitFor()
  const training = body => [body.agent, body.model, body._route]
  assert.deepEqual(training(sent.pop()), ["ollama", "small", "improve"])
  await button("Auto training").click()
  await button("Use agent").click()
  await control("Auto training").filter({ hasText: "Auto · Ollama" }).waitFor()
  const preview = page.waitForRequest(r => r.url().endsWith("/api/training_loop_preview"))
  await button("Preview training loop").click()
  assert.deepEqual(training((await preview).postDataJSON()), ["ollama", "small", "improve"])
  await routing(false)
  // The analysis of many traces on Home goes out with the same choice.
  await button("Switch workspace").click()
  await page.getByRole("menuitemradio", { name: "Agent", exact: true }).click()
  await button("Agent").click()
  await page.getByRole("radio", { name: "Agent", exact: true }).click()
  await button("Preview analysis").click()
  await control("Analysis").filter({ hasText: "Opus 5.6" }).waitFor()
  await button("Send for analysis").click()
  await page.getByText("This agent is a stand-in").waitFor()
  assert.deepEqual((({ agent, model, effort }) => [agent, model, effort])(sent.pop()), ["claude", "claude-opus-5-6", "low"])
  // Both requests of a prompt experiment as well. Another effort needs a new approval, and the usage is asked again.
  await sidebar("Monitor")
  await page.getByRole("link", { name: "RF-018 · 1.7 · fail" }).click()
  await page.getByRole("link", { name: "Reply after a tool error" }).click()
  await page.getByRole("link", { name: "Prompt experiment", exact: true }).click()
  await button("Draft with agent").click()
  await field("Goal").fill("Do not confirm without a receipt.")
  await button("Preview draft request").click()
  const approval = page.getByRole("checkbox"), told = text => page.getByText(text).waitFor()
  await told(/once to Claude Code · Opus 5.6 · low effort\./)
  await approval.check()
  await open("Draft")
  await input("Draft effort").click()
  await page.getByRole("option", { name: "High", exact: true }).click()
  await input("Draft effort").filter({hasText:"High"}).waitFor()
  await close("Draft")
  await told(/once to Claude Code · Opus 5.6 · high effort\./)
  assert.equal(await approval.isChecked(), false)
  assert.equal(await button("Draft prompt").isDisabled(), true)
  await approval.check()
  asked.length = 0
  await button("Draft prompt").click()
  await page.getByText("This agent is a stand-in").waitFor()
  assert.deepEqual((({ agent, model, effort }) => [agent, model, effort])(sent.pop()), ["claude", "claude-opus-5-6", "high"])
  assert.deepEqual(asked, ["claude usage"])
  await button("Cancel draft").click()
  await field("Candidate instruction").fill("Return unknown without a receipt.")
  await button("Save and review").click()
  await field("Candidate version").fill("receipt")
  await told(/8 cases to Claude Code · Opus 5.6 · low effort\./)
  await approval.check()
  await button("Run experiment").click()
  await page.getByText("This agent is a stand-in").waitFor()
  assert.deepEqual((({ agent, model, effort, version }) => [agent, model, effort, version])(sent.pop()), ["claude", "claude-opus-5-6", "low", "receipt"])
  assert.equal(sent.length, 0)
  await page.goto(new URL("/#/improve", address).href)
  await button("Use agent").click()
  await open("Training")
  await pick(input("Training agent"), /^Ollama/)
  await input("Training model").filter({ hasText:"small" }).waitFor()
  await pick(input("Training model"), "large")
  await persist(() => button("Set as default").click())
  await close("Training")
  await page.reload()
  await sidebar("Research")
  await button("Use agent").click()
  await control("Research").filter({hasText:"large"}).waitFor()
  agents.pop()
  await open("Research")
  await button("Refresh agents").click()
  await options("Research").getByText(/large is unavailable/).waitFor()
  await close("Research")
  assert.equal(await button("Suggest keywords").isEnabled(), false)
  assert.equal(writes.length, 5, "Only one settings change and four explicit promotions")
  await page.reload()
  await menu("home")
  assert.equal(await button("Evidence").getAttribute("aria-expanded"), "false")
  await button("Evidence").click()
  assert.equal(await button("Evidence").getAttribute("aria-expanded"), "true")
  await button("Evidence").click()
  assert.equal(await button("Evidence").getAttribute("aria-expanded"), "false")
  await menu("sidebar")
  await page.locator("aside[data-collapsed]").waitFor()
  await menu("sidebar")
  await page.locator("aside:not([data-collapsed])").waitFor()
  // Settings keeps the explicitly saved defaults, even when a server disappears.
  await menu("settings")
  await settings.getByRole("tab", { name: "Agents" }).click()
  await pick(settings.getByLabel("Default agent"), "Claude Code")
  await pick(settings.getByLabel("Model", { exact: true }), /^Opus 5\.6/)
  await pick(settings.getByLabel("Reasoning effort"), /^Low$/)
  await shot("agent-settings")
  await settings.getByRole("button", { name: "Close", exact: true }).click()
  await settings.waitFor({state:"detached"})
  await page.reload()
  await button("Settings").click()
  await settings.getByRole("tab", { name: "Agents" }).click()
  await settings.getByLabel("Reasoning effort").filter({ hasText: "Low" }).waitFor()
  await persist(() => pick(settings.getByLabel("Default agent"), "No agent"))
  await settings.getByRole("button", { name: "Manage agents…" }).click()
  assert.equal(await saved(),null)
  await page.waitForURL("**/#/agents")
  await settings.waitFor({ state: "detached" })
  await button("Connect agent").click()
  const connectionMenu = page.getByRole("menu")
  await connectionMenu.getByRole("menuitem", { name: /Claude Code/ }).waitFor()
  assert.equal(await connectionMenu.getByRole("menuitem", { name: /Ollama/ }).count(), 0, "A removed server must not stay in the menu")
  await connectionMenu.getByRole("menuitem", { name: /Add model server/ }).waitFor()
  await connectionMenu.getByRole("menuitem", { name: "ChatGPT" }).click()
  await button("Continue with ChatGPT").waitFor()
  // Start browser authorization on a collapsed row. Focus must not kick off parallel checks.
  const checks = [], before = [asked.length, sent.length, writes.length]
  const claude = { ...agents.find(a => a.id === "claude"), signedIn: false, signIn: "claude auth login" }
  const providers = agents.map(a => a.id === "claude" ? claude : a)
  await page.route("**/api/agents", route => {
    const args = route.request().postDataJSON()
    checks.push(args)
    return route.fulfill({ json: args.agent ? providers.filter(a => a.id === args.agent) : providers })
  })
  await button("Refresh agents").click()
  await told("Sign in required")
  const requested = []
  let result = { id: "test", account: "default", state: "waiting", message: "Finish signing in to Claude Code in your browser." }
  await page.route("**/api/start_agent_login", route => {
    requested.push(route.request().postDataJSON())
    return route.fulfill({ json: result })
  })
  await page.route("**/api/agent_login_status", route => {
    assert.deepEqual(route.request().postDataJSON(), { id: "test" })
    return route.fulfill({ json: result })
  })
  assert.equal(await button("Claude Code details").getAttribute("aria-expanded"), "false")
  await shot("claude-signed-out")
  await button("Sign in").click()
  await told(result.message)
  await button("Claude Code details").click()
  await page.evaluate(() => window.dispatchEvent(new Event("focus")))
  assert.equal(await button("Sign in").count(), 0)
  await shot("claude-browser")
  assert.deepEqual(checks, [{}])
  result = { ...result, state: "failed", message: "Claude Code sign-in timed out." }
  await told(result.message)
  result = { ...result, state: "waiting", message: "Waiting for approval in your browser." }
  await button("Sign in").click()
  await told(result.message)
  await menu("eval")
  await page.waitForURL("**/#/eval")
  await page.getByRole("link", {name:"RF-018 · 1.7 · fail"}).waitFor()
  await page.goto(new URL("/#/agents", address).href)
  await button("Cancel sign-in").waitFor()
  claude.signedIn = true
  result = { ...result, state: "done", message: "Claude Code is signed in." }
  await button("Set Claude Code as default").waitFor()
  assert.deepEqual(requested, Array(2).fill({ agent: "claude", account: "default" }))
  assert.deepEqual(checks, [{}, { agent: "claude" }])
  assert.deepEqual([asked.length, sent.length, writes.length], before)
  // The manual fallback still works. An inconclusive result retries without a prompt.
  checks.length = 0
  claude.signedIn = false
  await button("Refresh agents").click()
  await told("Sign in required")
  if (await button("Claude Code details").getAttribute("aria-expanded") !== "true") await button("Claude Code details").click()
  await told("Claude Desktop")
  assert.equal(await button("Copy sign-in command").count(), 0)
  await page.getByText("Use Terminal instead").click()
  await told("claude auth login")
  await shot("claude-sign-in")
  claude.signedIn = null
  await page.evaluate(() => {
    window.dispatchEvent(new Event("focus"))
    window.dispatchEvent(new Event("focus"))
  })
  await told("Sign-in unconfirmed")
  assert.equal(await button("Sign in").count(), 0)
  assert.deepEqual(checks, [{}, { agent: "claude" }])
  claude.signedIn = true
  await page.getByText("Sign-in unconfirmed").waitFor({ state: "hidden", timeout: 8000 })
  assert.ok(await button("Set Claude Code as default").isEnabled())
  assert.deepEqual(checks, [{}, { agent: "claude" }, { agent: "claude" }])
  assert.deepEqual([asked.length, sent.length, writes.length], before)
  assert.equal(await saved(), null)
  // A usage refresh can also discover a temporary status failure. Check again without blocking Codex.
  await page.route("**/api/agent_choices", route => route.fulfill({
    status: 400, json: { error: "CLI status timed out", code: "agent_auth_unknown" },
  }), { times: 1 })
  assert.equal(await button("Claude Code details").getAttribute("aria-expanded"), "true", "Keep the row open when sign-in moves it to Available")
  await button("Load models and usage").click()
  await told("Sign-in unconfirmed")
  let finishCheck
  const held = new Promise(resolve => { finishCheck = resolve })
  await page.route("**/api/agents", async route => {
    await held
    return route.fulfill({ status: 400, json: { error: "Sign-in check failed", code: "tool_failed" } })
  }, { times: 1 })
  await button("Check sign-in").click()
  await page.locator('button[aria-busy="true"]').filter({hasText:"Check sign-in"}).waitFor()
  assert.ok(await button("Set Codex as default").isEnabled())
  finishCheck()
  await told("Sign-in check failed")
  await button("Check sign-in").click()
  await button("Set Claude Code as default").waitFor()
  assert.equal(await button("Claude Code details").getAttribute("aria-expanded"), "true", "Keep the row open after checking sign-in again")
  await button("Load models and usage").waitFor()
  assert.equal(await page.getByText("CLI status timed out").count(), 0)
  assert.deepEqual([asked.length, sent.length, writes.length], before)
  // A task can reconnect its own selection without changing the default or sending the draft.
  await menu("eval")
  await page.getByRole("link", {name:"RF-018 · 1.7 · fail"}).click()
  await button("Agent review").click()
  await open("Review")
  await pick(input("Review agent"), "Claude Code")
  await pick(input("Review model"), /^Opus 5.6/)
  claude.signedIn = false
  await options("Review").getByRole("button", {name:"Refresh agents"}).click()
  result = { ...result, state: "waiting", message: "Approve access in your browser." }
  const reconnect = options("Review").getByRole("button", {name:"Sign in to Claude Code"})
  // A slow status reply must not swallow a concurrent cancellation.
  let releaseStatus
  const waitForCancel = new Promise(resolve => { releaseStatus = resolve })
  await page.route("**/api/agent_login_status", async route => {
    await waitForCancel
    return route.fulfill({ json: result })
  }, { times: 1 })
  await page.route("**/api/cancel_agent_login", route => {
    assert.deepEqual(route.request().postDataJSON(), { id: "test" })
    return route.fulfill({ json: { ...result, state: "cancelled", message: "Sign-in cancelled." } })
  }, { times: 1 })
  const pendingCheck = page.waitForRequest("**/api/agent_login_status")
  await reconnect.click()
  await pendingCheck
  await options("Review").getByRole("button", {name:"Cancel sign-in"}).click()
  releaseStatus()
  await reconnect.click()
  await options("Review").getByText(result.message).waitFor()
  await shot("claude-task-sign-in")
  claude.signedIn = true
  result = { ...result, state: "done", message: "Claude Code is signed in." }
  await input("Review model").filter({hasText:"Opus 5.6"}).waitFor()
  assert.deepEqual(requested.at(-1), { agent: "claude", account: "default" })
  assert.deepEqual([sent.length, writes.length], before.slice(1))
  await page.unroute("**/api/agents")
  // Failed persistence must leave the temporary selection usable for a retry.
  await pick(input("Review agent"), "Codex")
  await page.route("**/api/set_agent_preference", route => route.fulfill({
    status:400, json: {error:"Preference unavailable",code:"tool_failed",detail:null,link:null}
  }), {times:1})
  await button("Set as default").click()
  await options("Review").getByText("Preference unavailable").waitFor()
  assert.equal(await saved(), null)
  await input("Review agent").filter({hasText:"Codex"}).waitFor()
  await persist(() => button("Set as default").click())
  assert.equal((await saved()).agent, "codex")
  assert.equal(sent.length, 0)
  assert.deepEqual(errors, [])
  console.log("Agent, model and effort choices, plan usage, persistence, macOS navigation, isolated task choices, training consent reset, fixed mode, Claude Code sign-in and unavailable providers passed.")
} catch (e) {
  if (page) console.error((await page.locator("body").innerText()).slice(-1100))
  throw e
} finally {
  await browser?.close()
  if (backend.exitCode === null && backend.pid) {
    const end = new Promise(resolve => backend.once("exit", resolve))
    backend.kill("SIGINT")
    await end
  }
  rmSync(place, { recursive: true, force: true })
}
