// From ui after npm run build. The store and sample traces are real. No external program is called.
import assert from "node:assert/strict"
import { spawn } from "node:child_process"
import { mkdirSync, mkdtempSync, realpathSync, rmSync, writeFileSync } from "node:fs"
import { tmpdir } from "node:os"
import { join } from "node:path"
import { fileURLToPath } from "node:url"
import { chromium } from "playwright"
import { checkHomeChat } from "./home-chat-checks.mjs"
import { checkHomeSessions } from "./home-session-checks.mjs"
import { checkHomeConversation } from "./home-conversation-checks.mjs"

const root = fileURLToPath(new URL("../", import.meta.url))
const place = realpathSync(mkdtempSync(join(tmpdir(), "bluefold-home-")))
mkdirSync(join(place, "refund-agent"))
writeFileSync(join(place, "refund-agent", "agent.py"), "status = 'settled'\n")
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
  await page.route("**/*", route => {
    const url = new URL(route.request().url())
    if (url.origin !== new URL(address).origin || url.pathname === "/api/agents") {
      errors.push("Unexpected connection to " + url.pathname)
      return route.abort()
    }
    return route.continue()
  })
  const button = name => page.getByRole("button", { name, exact: true })
  const link = name => page.getByRole("link", { name, exact: true })
  const shot = async name => {
    if (screens) await page.screenshot({ path: join(screens, name + ".png"), fullPage: true, animations: "disabled" })
  }
  await page.goto(address)
  const sidebar = page.getByRole("navigation", { name: "Workspace" })
  const group = name => sidebar.getByRole("button", { name, exact: true })
  const narrow = async name => {
    await page.setViewportSize({ width: 390, height: 800 })
    await button("Open sidebar").waitFor()
    assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), name)
    await shot(name)
    await page.setViewportSize({ width: 1250, height: 820 })
  }
  const main = page.locator("main")
  const training = main.getByRole("heading", { name: "Post-training", level: 2 })
  const actions = main.getByRole("group", { name: "Experiment actions" })
  const compare = actions.getByRole("button", { name: "Compare versions" })
  const checkComparisons = async project => {
    for (const [kind, title] of [["agent", "Regression"], ["inference", "Inference"]]) {
      const name = (project ? "Compare " : "Import ") + kind + " results"
      await compare.press("Enter")
      await page.getByRole("menuitem", { name, exact: true }).press("Enter")
      await main.getByRole("heading", { name: project ? title : name, exact: true }).waitFor()
      await button("Go back").click()
      await actions.waitFor()
    }
  }
  const home = async () => {
    const heading = main.getByRole("heading", { name: "Ask Yoomi", level: 1 })
    await heading.waitFor()
    const shortcuts = main.getByRole("group", { name: "Shortcuts" })
    assert.deepEqual(await shortcuts.getByRole("button").allTextContents(), ["Post-training", "Inference", "Agent", "Research"])
    assert.equal(await shortcuts.locator('[aria-expanded="true"]').count(), 0)
    const projects = main.getByRole("group", { name: "Project actions" })
    assert.ok(await projects.getByRole("link", { name: "Import project" }).isVisible())
    assert.ok(await projects.getByRole("button", { name: "New project" }).isVisible())
    assert.deepEqual(await actions.getByRole("link").allTextContents(), ["Set a goal"])
    const title = await heading.boundingBox()
    const composer = await main.getByRole("region", { name: "Ask Yoomi" }).getByRole("textbox").boundingBox()
    for (const control of [link("Import project"), button("New project")]) {
      const box = await control.boundingBox()
      assert.ok(box.x >= title.x + title.width && box.y <= title.y + title.height && box.y + box.height >= title.y,
        "Project choices sit beside the title on desktop")
      assert.ok(box.y + box.height <= composer.y, "Project choices come before the composer")
    }
    assert.ok(await compare.isVisible())
    assert.equal(await main.getByRole("region", { name: "Quick actions" }).count(), 0)
    assert.ok(await page.evaluate(() => document.documentElement.scrollHeight <= innerHeight + 1))
  }
  await home()
  await training.waitFor()
  await button("Task center").getByText("Task center", { exact: true }).waitFor()
  await button("Task center").press("Enter")
  await page.getByRole("dialog", { name: "Background tasks" }).getByText("No active tasks.").waitFor()
  await page.keyboard.press("Escape")
  await page.getByRole("dialog", { name: "Background tasks" }).waitFor({ state: "hidden" })
  assert.equal(await button("Switch workspace").innerText(), "Post-training")
  assert.deepEqual(await sidebar.getByRole("link").allTextContents(), ["Home", "Project overview", "Experiments", "Runs", "Plan runs", "Training examples", "Watch", "Compare", "Research", "Code", "Agent team"])
  await main.getByRole("heading", { name: "Inference", exact: true }).waitFor()
  assert.equal(await button("Open sample project").count(), 0)
  await shot("workbench")
  await checkHomeChat({ browser, root, address, env })
  await checkHomeConversation({ browser, root, address, env })
  await checkHomeSessions({ browser, root, address, env })
  await page.setViewportSize({ width: 320, height: 640 })
  const input = await main.getByRole("region", { name: "Ask Yoomi" }).getByRole("textbox").boundingBox()
  for (const control of [link("Import project"), button("New project")]) {
    const box = await control.boundingBox()
    assert.ok(box.y >= 0 && box.y + box.height <= Math.min(640, input.y))
    assert.ok(box.x >= 0 && box.x + box.width <= 320)
    assert.ok(await control.evaluate(el => el.scrollWidth <= el.clientWidth), "Project label fits")
  }
  await button("New project").press("Enter")
  assert.ok(await button("Create").isDisabled())
  await button("Cancel").click()
  await compare.click()
  await page.getByRole("menuitem", { name: "Import agent results" }).waitFor()
  assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth))
  await page.keyboard.press("Escape")
  await page.getByRole("menu").waitFor({ state: "hidden" })
  await narrow("workbench-narrow")
  await page.emulateMedia({ colorScheme: "dark" })
  await page.waitForSelector("html.dark")
  await shot("workbench-dark")
  await page.emulateMedia({ colorScheme: "light" })
  const palette = page.getByRole("dialog", {name: "Quick open"})
  const field = palette.getByRole("combobox")
  await button("Quick open").click()
  await palette.getByRole("button", { name: "Pages", exact: true }).click()
  assert.deepEqual(await palette.locator('[role="option"] [title]').evaluateAll(items => items.slice(0, 3).map(item => item.title)),
    ["Post-training home", "Inference", "Experiments"])
  await field.fill("goal experiment")
  await palette.getByRole("option", { name: /^Set a goal/ }).waitFor()
  await field.fill("compare versions")
  await palette.getByRole("option", { name: /^Import agent results/ }).waitFor()
  await palette.getByRole("option", { name: /^Import inference results/ }).waitFor()
  await field.fill("offline")
  await palette.getByRole("option", { name: /^Explore an SFT example/ }).waitFor()
  await palette.getByRole("option", { name: /^Explore an inference example/ }).waitFor()
  await field.fill("GPU profiling")
  await palette.getByRole("option", { name: /^Nsight/ }).waitFor()
  await field.press("Escape")
  await palette.waitFor({ state: "hidden" })
  await button("Post-training").click()
  await button("Which LoRA run should I keep?").waitFor()
  await main.getByRole("region", { name: "GPU profiling" }).waitFor()
  await button("Post-training").click()
  await main.locator("#home-panel").waitFor({ state: "detached" })
  await home()
  assert.ok(await button("Go back").isDisabled(), "Toggling a shortcut should not add extra pages to Back")
  await link("Set a goal").click()
  await main.getByRole("heading", { name: "Goal-based experiment", exact: true }).waitFor()
  await button("Go back").click()
  await sidebar.getByRole("link", { name: "Experiments", exact: true }).click()
  await main.getByRole("heading", { name: "Open a project to see its experiments" }).waitFor()
  await button("Go back").click()
  await checkComparisons(false)
  await button("Post-training").click()
  // Direct links must open offline without persisting another launch workspace or creating a project.
  for (const [shortcut, title] of [
    ["Explore an SFT example", "Validation loss rose while training loss fell"],
    ["Explore an inference example", "Inference example"],
    [/^CUDA kernel profile/, "CUDA kernel profile"],
    [/^PyTorch Profiler/, "PyTorch Profiler"],
    [/^NCCL Tests/, "NCCL Tests"],
    [/^Compute Sanitizer/, "Compute Sanitizer"],
    [/^Live monitor/, "Live monitor"],
    ["View experiments", "Open a project to see its experiments"],
    ["Open inference", "Inference"],
  ]) {
    if (shortcut === "Open inference") await button("Inference").click()
    await main.getByRole("link", { name: shortcut, exact: typeof shortcut === "string" }).click()
    await main.getByRole("heading", { name: title, exact: true }).waitFor()
    if (title === "CUDA kernel profile") {
      await button("Explore kernel example").click()
      await main.getByText(/Simulated launches/).waitFor()
    }
    await button("Go back").click()
    await training.waitFor()
  }
  await page.goto(address)
  await training.waitFor()
  await button("Projects").waitFor()
  await button("Switch workspace").click()
  assert.deepEqual(await page.getByRole("menuitemradio").evaluateAll(items => items.map(item => item.getAttribute("aria-label"))),
    ["Post-training", "Inference", "Agent"])
  await page.getByRole("menuitemradio", { name: "Agent", exact: true }).click()
  await home()
  await button("Agent").click()
  await button("How do I catch a missed tool call?").waitFor()
  await button("Open sample project").waitFor()
  assert.deepEqual(await sidebar.getByRole("link").allTextContents(), ["Home", "Project overview", "Experiments", "Monitor", "Evaluate", "Diagnose", "Improve", "Verify", "Research", "Code", "Agent team"])
  for (const name of ["Evidence", "Resources"]) assert.equal(await group(name).getAttribute("aria-expanded"), "false")
  assert.equal(await main.getByRole("region", { name: "Use your own data" }).getByRole("link").count(), 6)
  await page.getByRole("link", { name: /^Edit code with an agent/ }).waitFor()
  await page.evaluate(() => document.fonts.ready)
  const layout = await page.locator("main").evaluate(main => {
    const rows = [...main.querySelectorAll('[aria-label="Use your own data"] a')]
    return [getComputedStyle(main.querySelector("h1")).fontSize,
      getComputedStyle(rows[0]).fontSize, rows.every(row => row.getBoundingClientRect().height <= 44)]
  })
  assert.deepEqual(layout, ["24px", "13px", true], "desktop launch actions should occupy a single line")
  await shot("welcome")
  await narrow("welcome-narrow")
  await page.emulateMedia({ colorScheme: "dark" })
  await page.waitForSelector("html.dark")
  await shot("welcome-dark")
  await page.emulateMedia({ colorScheme: "light" })
  await group("Evidence").click()
  await link("Compare").click()
  await main.getByRole("heading", { name: "Compare", exact: true }).waitFor()
  await button("New project").click()
  await page.getByLabel("Name", { exact: true }).fill("Comparison")
  await button("Create").click()
  await page.getByLabel("Before results", { exact: true }).waitFor({ state: "attached" })
  await page.getByText("Supported result files").click()
  await page.getByText(/lm-eval, Inspect/).waitFor()
  await narrow("compare-narrow")
  await group("Resources").press("Enter")
  await link("Tools").click()
  await page.reload()
  await page.getByRole("heading", { name: "Tools", exact: true }).waitFor()
  assert.equal(await group("Resources").getAttribute("aria-expanded"), "true")
  assert.equal(await sidebar.getByRole("link", { name: "Tools" }).getAttribute("aria-current"), "page")
  await link("Research").click()
  await page.getByText("Starting points", { exact: true }).waitFor()
  assert.equal(await group("Resources").getAttribute("aria-expanded"), "false")
  await button("Switch workspace").click()
  await page.getByRole("menuitemradio", { name: "Post-training", exact: true }).click()
  await link("Home").click()
  await link("Runs").waitFor()
  await link("Continue experiments").click()
  await main.getByRole("heading", { name: "Experiments", exact: true }).waitFor()
  await button("Go back").click()
  await checkComparisons(true)
  await button("Quick open").click()
  await palette.getByRole("button", { name: "Pages", exact: true }).click()
  await field.fill("compare versions")
  await palette.getByRole("option", { name: /^Regression/ }).waitFor()
  await palette.getByRole("option", { name: /^Inference/ }).waitFor()
  await field.press("Escape")
  await palette.waitFor({ state: "hidden" })
  await button("Switch workspace").click()
  await page.getByRole("menuitemradio", { name: "Agent", exact: true }).click()
  await button("Agent").click()
  await page.getByRole("radio", { name: "Agent", exact: true }).click()
  await page.getByRole("region", { name: "Agent task" }).waitFor()
  await shot("agent")
  await narrow("agent-narrow")
  await page.getByRole("radio", { name: "Manual", exact: true }).click()
  await button("Open sample project").click()
  await page.getByRole("heading", { name: "RF-018", exact: true }).waitFor()
  await button("Try a fix").waitFor()
  await shot("sample")
  await button("Plan a change").click()
  const idea = "Report settlement only when a lookup returns a receipt."
  await page.getByLabel("Proposed change").fill(idea)
  await button("Save change").click()
  await link("Verify change").waitFor()
  await button("Edit code").click()
  await page.getByLabel("Source folder", { exact: true }).fill(place + "/refund-agent")
  await button("Open folder").click()
  const instruction = page.getByLabel("Describe a change", { exact: true })
  await instruction.waitFor()
  assert.equal(await instruction.inputValue(), idea)
  assert.ok(!decodeURIComponent(page.url()).includes(idea))
  await link("Home").click()
  await page.reload()
  await button("Agent").click()
  await link("Verify change").waitFor()
  assert.equal(await page.getByText(idea).count(), 0)
  assert.equal(await button("Open sample project").count(), 0)
  await page.getByText("Recent activity", { exact: true }).waitFor()
  await shot("resume")
  const activity = page.getByRole("region", {name: "Recent activity"})
  await activity.getByRole("button", {name: /^Planned/}).click()
  assert.equal(await activity.getByRole("link").count(), 1)
  await page.keyboard.press("Meta+k")
  await palette.getByRole("button", {name: "Cases"}).click()
  await palette.getByRole("option").first().waitFor()
  await palette.evaluate(el => Promise.all(el.getAnimations().map(animation => animation.finished)))
  const searchTop = (await field.boundingBox()).y
  await field.fill("RF-018")
  await palette.getByRole("option").nth(1).waitFor()
  assert.equal(await palette.getByRole("option").count(), 2)
  assert.ok(Math.abs((await field.boundingBox()).y - searchTop) < 1)
  assert.ok(!(await palette.innerText()).includes(idea))
  await field.press("ArrowDown")
  await shot("quick-open")
  const suggested = await palette.locator('[role="option"][aria-selected="true"] [title]').getAttribute("title")
  await field.press("Tab")
  assert.equal(await field.inputValue(), suggested)
  assert.ok(await field.evaluate(el => el === document.activeElement))
  await field.press("Enter")
  await page.getByRole("heading", {name: "RF-018",exact:true}).waitFor()
  await button("Go back").click()
  await activity.waitFor()
  assert.equal(await activity.getByRole("button", {name: /^Planned/}).getAttribute("aria-pressed"), "true")
  await button("Go forward").click()
  await page.getByRole("heading", {name: "RF-018",exact:true}).waitFor()
  await button("Go back").click()
  await activity.getByRole("button", {name: /^All/}).click()
  await page.setViewportSize({ width: 390, height: 800 })
  await button("Quick open").click()
  await field.fill("RF-018")
  await palette.getByRole("button", {name: "Experiments"}).click()
  assert.equal(await palette.getByRole("button", {name: "Experiments"}).getAttribute("aria-pressed"), "true")
  await palette.getByRole("option").first().waitFor()
  assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth))
  await shot("quick-open-narrow")
  await field.press("Escape")
  await page.locator('[role="dialog"]').waitFor({state:"detached"})
  await page.keyboard.press("Control+k")
  await palette.getByRole("button", {name:"Close quick open"}).click()
  await palette.waitFor({state:"hidden"})
  await page.setViewportSize({ width: 1250, height: 820 })
  await narrow("resume-narrow")
  await link("Verify change").click()
  const verification = page.getByRole("region", { name: "Verify change" })
  await verification.getByText(idea).waitFor()
  assert.equal(await group("Evidence").getAttribute("aria-expanded"), "true")
  await verification.getByText("Recorded comparison · Plan unverified", { exact: true }).waitFor()
  await shot("verified")
  await page.setViewportSize({ width: 390, height: 800 })
  await page.goto(new URL("/#/home", address).href)
  await button("Agent").click()
  await link("Verify change").waitFor()
  assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth))
  assert.deepEqual(errors, [])
  console.log("Home sample, private plan, saved shortcut and paired verification passed.")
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
