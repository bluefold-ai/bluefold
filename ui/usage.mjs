// Real empty store and sample project. Provider snapshots and nonempty usage rows are fixtures.
import assert from "node:assert/strict"
import { spawn } from "node:child_process"
import { mkdirSync, mkdtempSync, realpathSync, rmSync } from "node:fs"
import { tmpdir } from "node:os"
import { join } from "node:path"
import { fileURLToPath } from "node:url"
import { chromium } from "playwright"

const root = fileURLToPath(new URL("../", import.meta.url))
const place = realpathSync(mkdtempSync(join(tmpdir(), "bluefold-usage-")))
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
  const errors = []
  browser = await chromium.launch()
  page = await browser.newPage({ userAgent: "Mozilla/5.0 (Macintosh) BluefoldDesktop/test", viewport: { width: 1250, height: 820 } })
  page.setDefaultTimeout(12000)
  page.on("pageerror", e => errors.push(e.message))
  let populated = false, windows = false, expired = true, discoveries = 0
  let overviews = 0, projectReads = 0, offline = false, free = false
  const refreshes = [], histories = []
  const plans = {
    claude: { name: "Claude Code", plan: "Claude Max", used: 16 },
    codex: { name: "Codex", plan: "Plus", used: 31 },
  }
  const time = minutes => new Date(Date.now() + minutes * 60_000).toISOString()
  const spent = { questions: 12, inputTokens: 4102, outputTokens: 500, uncounted: 2 }
  const unknown = { questions: 3, inputTokens: 0, outputTokens: 0, uncounted: 3 }
  await page.route("**/*", route => {
    const request = route.request(), url = new URL(request.url())
    if (url.origin !== new URL(address).origin) {
      errors.push(url.origin)
      return route.abort()
    }
    const reply = json => route.fulfill({ json })
    if (windows && url.pathname === "/api/platform") return reply("windows")
    if (url.pathname === "/api/agents") {
      discoveries++
      return reply([{ id: "claude", name: plans.claude.name, kind: "program", installed: true, signedIn: true, models: null }])
    }
    if (url.pathname === "/api/agent_choices") {
      const { agent, refresh } = request.postDataJSON()
      if (windows) errors.push(agent)
      if (refresh) refreshes.push([agent, refresh])
      if (refresh && offline) return route.fulfill({ status: 503, json: { error: "Provider offline", code: "offline" } })
      if (!refresh && !populated) return reply(null)
      const { plan, used } = plans[agent]
      return reply({
        agent, usageAt: time(-1), models: [],
        usage: { plan, windows: [
          { name: "5 hours", usedPercent: used, resetsAt: time(150), models: null },
          { name: "Week", usedPercent: agent === "claude" ? 41 : 86, resetsAt: time(agent === "codex" && expired ? -30 : 3120), models: null },
        ] },
      })
    }
    if (url.pathname === "/api/usage_overview") {
      overviews++
      if (request.postDataJSON().project) projectReads++
    }
    if (url.pathname === "/api/agent_questions") histories.push(request.postDataJSON().days)
    if (url.pathname === "/api/set_agent_preference") errors.push("Changed default")
    if (populated && url.pathname === "/api/usage_overview") {
      if (!request.postDataJSON().project) return reply({ cachedAgents: ["claude", "codex"], project: null })
      return reply({
        cachedAgents: ["claude", "codex"],
        project: {
          traces: free ? { count: 1, tokenCount: 1, totalTokens: 0, costCount: 1, totalCostUsd: 0 } : { count: 30, tokenCount: 28, totalTokens: 36987, costCount: 0, totalCostUsd: null },
          inference: { count: 24, tokenCount: 24, totalTokens: 14500, costCount: 18, totalCostUsd: 0.014 },
        },
      })
    }
    if (populated && url.pathname === "/api/agent_questions") {
      const { days } = request.postDataJSON()
      return reply({ days, agents: days === 7 ? [] : [
        { agent: "claude", name: plans.claude.name, ...spent, lastAt: time(-2), uses: [{use:"review", ...spent}], models: [{ model: "Opus 5.6", ...spent }] },
        { agent: "codex", name: plans.codex.name, ...unknown, lastAt: time(-5), uses: [{use:"research", ...unknown}], models: [{ model: null, ...unknown }] },
      ] })
    }
    return route.continue()
  })
  const button = name => page.getByRole("button", { name, exact: true })
  const menu = page.getByRole("dialog", { name: "Usage", exact: true })
  const text = value => menu.getByText(value, { exact: true })
  const open = async () => {
    await button("Usage").click()
    await menu.waitFor()
  }
  const close = async () => {
    await page.keyboard.press("Escape")
    await menu.waitFor({ state: "detached" })
    assert.ok(await button("Usage").evaluate(el => el === document.activeElement))
  }
  const shot = async name => {
    await page.evaluate(() => document.fonts.ready)
    // The popover repositions after its contents resize. Wait for layout even without screenshots.
    if (await menu.isVisible()) await menu.evaluate(async el => {
      await Promise.all(el.getAnimations().map(a => a.finished.catch(() => {})))
      await new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve)))
    })
    if (screens) await page.screenshot({ path: join(screens, name + ".png"), animations: "disabled" })
    assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), name)
    if (await menu.isVisible()) assert.ok(await menu.evaluate(el => {
      const r = el.getBoundingClientRect()
      return r.x >= 0 && r.right <= innerWidth && r.y >= 0 && r.bottom <= innerHeight && el.scrollWidth <= el.clientWidth
    }), name)
  }
  await page.goto(address + "#/home/agent/shortcuts")
  await button("Usage").waitFor()
  assert.equal(await button("Usage").innerText(), "")
  assert.equal(await page.locator('a[href*="/usage"]').count(), 0)
  assert.equal(overviews, 0)
  assert.deepEqual(histories, [])
  await open()
  await text("No saved limits").waitFor()
  assert.equal(discoveries, 0)
  await shot("empty")
  await button("Project usage").click()
  await text("Open a project to see tokens and costs.").waitFor()
  await button("Back to usage").click()
  await button("Request history").click()
  await text("No agent requests in the last 30 days.").waitFor()
  await button("Back to usage").click()
  await button("Find agents").click()
  await button("Refresh Claude Code usage").waitFor()
  assert.equal(discoveries, 1)
  assert.deepEqual(refreshes, [])
  await button("Refresh Claude Code usage").click()
  await text("16% used").waitFor()
  assert.deepEqual(refreshes, [["claude", "usage"]])
  await close()
  await button("Open sample project").click()
  await button("Try a fix").waitFor()
  await open()
  await button("Project usage").click()
  await text("No measured traces or inference requests yet.").waitFor()
  await close()

  // Opening and inspecting usage must not navigate away or discard a draft.
  populated = true
  await page.goto(new URL("/#/live", address).href)
  await page.reload()
  const path = page.getByLabel("Log file path")
  await path.fill("/test/unsaved")
  const addressBefore = page.url()
  const scans = projectReads, reads = histories.length, before = overviews
  await shot("sidebar")
  await open()
  await text("16% used").waitFor()
  assert.equal(overviews, before + 1)
  assert.equal(projectReads, scans)
  assert.equal(histories.length, reads)
  assert.equal(await menu.getByRole("progressbar").count(), 2)
  assert.equal(discoveries, 1)
  assert.deepEqual(refreshes, [["claude", "usage"]])
  await shot("usage")
  assert.ok((await menu.boundingBox()).height < 260)
  await menu.getByRole("combobox", { name: "Usage account" }).click()
  await shot("accounts")
  await page.getByRole("option", { name: "Codex" }).click()
  await text("Reset · Refresh to update").waitFor()
  await shot("expired")
  assert.equal(await menu.getByRole("progressbar").count(), 1)
  assert.deepEqual(refreshes, [["claude", "usage"]])
  expired = false
  await button("Refresh Codex usage").click()
  await text("86% used").waitFor()
  assert.deepEqual(refreshes, [["claude", "usage"], ["codex", "usage"]])
  await button("Project usage").click()
  await text("Agent traces").waitFor()
  assert.equal(projectReads, scans + 1)
  assert.equal(histories.length, reads)
  assert.match(await menu.innerText(), /36,987.*?28 of 30.*?Not reported/s)
  assert.match(await menu.innerText(), /14,500.*?\$0\.014.*?18 of 24/s)
  await shot("project")
  await button("Back to usage").click()
  await text("86% used").waitFor()
  await page.waitForFunction(() => document.activeElement?.textContent === "Project usage")
  await button("Request history").click()
  await text("15 requests").waitFor()
  assert.match(await menu.innerText(), /4,602.*?10 of 15/s)
  await menu.locator("summary").filter({ hasText: "Claude Code" }).click()
  await text("4,102 in · 500 out").waitFor()
  await text("Trace reviews · 12").waitFor()
  assert.match(await menu.innerText(), /Opus 5.6.*?4,602.*?10 of 12/s)
  await shot("history")
  await menu.locator("summary").filter({ hasText: "Codex" }).click()
  await text("Not reported").waitFor()
  await menu.getByRole("radio", { name: "7 days" }).click()
  await text("No agent requests in the last 7 days.").waitFor()
  await menu.getByRole("radio", { name: "90 days" }).click()
  await text("15 requests").waitFor()
  assert.deepEqual(histories.slice(reads), [30, 7, 90])
  await close()
  assert.equal(page.url(), addressBefore)
  assert.equal(await path.inputValue(), "/test/unsaved")
  await page.emulateMedia({ colorScheme: "dark" })
  await page.waitForSelector("html.dark")
  await button("Toggle sidebar").click()
  await page.waitForSelector("aside[data-collapsed]")
  await open()
  await text("16% used").waitFor()
  await shot("usage-dark")
  offline = true
  await button("Refresh Claude Code usage").click()
  await text("Provider offline").waitFor()
  await text("16% used").waitFor()
  offline = false
  await path.click()
  await menu.waitFor({state:"detached"})
  await page.setViewportSize({ width: 320, height: 480 })
  await button("Open sidebar").click()
  await open()
  await text("16% used").waitFor()
  await shot("usage-narrow")
  await menu.getByRole("combobox").click()
  await page.getByRole("option", { name: "Codex" }).click()
  await text("86% used").waitFor()
  await button("Request history").click()
  await text("15 requests").waitFor()
  await shot("history-narrow")
  await menu.locator("summary").first().click()
  await menu.locator("summary").last().click()
  await text("Not reported").scrollIntoViewIfNeeded()
  await shot("expanded-narrow")
  await button("Back to usage").click()
  await text("86% used").waitFor()
  await close()
  await page.keyboard.press("Escape")
  await button("Open sidebar").waitFor()
  assert.equal(await path.inputValue(), "/test/unsaved")
  await page.setViewportSize({ width: 1250, height: 820 })
  windows = true
  free = true
  await page.reload()
  await open()
  await text("Restart with WSL 2 to check subscription limits.").waitFor()
  await button("Project usage").click()
  await text("Agent traces").waitFor()
  await text("$0").waitFor()
  await text("0").waitFor()
  assert.equal(await button("Find agents").count(), 0)
  assert.equal(discoveries, 1)
  assert.deepEqual(refreshes, [["claude", "usage"], ["codex", "usage"], ["claude", "usage"]])
  assert.deepEqual(errors, [])
  console.log("Usage popover, focus, draft, explicit refresh, project coverage and request history passed.")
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
