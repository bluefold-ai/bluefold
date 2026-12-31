// From ui after npm run build. The store and sample traces are real. No external program is called.
import assert from "node:assert/strict"
import { spawn } from "node:child_process"
import { mkdirSync, mkdtempSync, realpathSync, rmSync } from "node:fs"
import { tmpdir } from "node:os"
import { join } from "node:path"
import { fileURLToPath } from "node:url"
import { chromium } from "playwright"
import { checkNotifications } from "./notifications-check.mjs"

const root = fileURLToPath(new URL("../", import.meta.url))
const place = realpathSync(mkdtempSync(join(tmpdir(), "bluefold-settings-")))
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
  const context = await browser.newContext({ userAgent: "Mozilla/5.0 (Macintosh) BluefoldDesktop/test", viewport: { width: 1250, height: 820 } })
  page = await context.newPage()
  page.setDefaultTimeout(12000)
  page.on("pageerror", e => errors.push(e.message))
  await page.route("**/*", route => {
    const url = new URL(route.request().url())
    if (url.origin !== new URL(address).origin) {
      errors.push("Unexpected connection to " + url.pathname)
      return route.abort()
    }
    if (url.pathname === "/api/agents") return route.fulfill({ json: [] })
    return route.continue()
  })
  const button = name => page.getByRole("button", { name, exact: true })
  const shot = async name => {
    if (screens) await page.screenshot({ path: join(screens, name + ".png"), fullPage: true })
  }
  const panel = page.getByRole("dialog", { name: "Settings", exact: true })
  const palette = name => panel.getByRole("radiogroup", { name: "Color theme" }).getByRole("radio", { name, exact: true })
  const sidebarColor = () => page.locator("aside[data-slot=sidebar]").evaluate(el => getComputedStyle(el).backgroundColor)
  const tab = name => panel.getByRole("tab", { name, exact: true })
  const field = name => panel.getByRole("combobox", { name, exact: true })
  const toggle = name => panel.getByRole("switch", { name, exact: true })
  const dismiss = async () => {
    await page.keyboard.press("Escape")
    await panel.waitFor({ state: "detached" })
  }
  async function saved() {
    await panel.getByText("Saving…").waitFor({ state: "hidden" })
    return page.evaluate(async () => (await fetch("/api/client_preferences", {
      method: "POST", headers: { "Content-Type": "application/json" }, body: "{}"
    })).json())
  }
  const checkWidth = async name => {
    await page.waitForTimeout(220)
    const overflow = await panel.evaluate(root => [root, root.querySelector('[role="tabpanel"]:not([hidden])')].map(n => n.scrollWidth - n.clientWidth))
    assert.deepEqual(overflow, [0, 0], name + " overflows")
    await shot(name)
  }
  await page.goto(address)
  await page.getByRole("heading", { name: "Post-training", exact: true }).waitFor()
  await page.getByRole("complementary", { name: "Yoomi", exact: true }).waitFor()
  assert.equal(await page.title(), "Home · Yoomi")
  await page.keyboard.press("Meta+Comma")
  await panel.waitFor()
  await checkWidth("appearance")
  // Fit the standard appearance panel including its last action, without making a shorter window inaccessible.
  assert.ok(await panel.locator('[role="tabpanel"]:not([hidden])').evaluate(n => n.scrollHeight <= n.clientHeight + 1))
  assert.equal(await panel.locator(':focus-visible').count(), 1)
  await page.keyboard.press("ArrowDown")
  await field("Open on launch").waitFor()
  const find = field("Search settings")
  await page.keyboard.press("Meta+f")
  assert.ok(await find.evaluate(el => el === document.activeElement))
  await find.fill("font")
  await find.press("ArrowDown")
  await shot("settings-search")
  await find.press("Tab")
  assert.equal(await find.inputValue(), "Reading font")
  assert.ok(await find.evaluate(el => el === document.activeElement))
  await find.fill("log paths")
  await find.press("Enter")
  await toggle("Remember log paths").waitFor()
  await page.waitForFunction(() => document.activeElement?.getAttribute("role") === "switch")
  await find.fill("does not exist")
  await panel.getByText("No matching settings").waitFor()
  await find.press("Escape")
  await toggle("Remember log paths").waitFor()
  await dismiss()
  await checkNotifications({ page, env, root, shot })
  await page.locator("main").getByRole("button", { name: "Post-training", exact: true }).click()
  await page.locator("main").getByRole("region", { name: "Training tools" }).waitFor()
  await button("Settings").click()
  await tab("Appearance").click()
  assert.equal(await palette("Yoomi").getAttribute("aria-checked"), "true")
  const original = await sidebarColor()
  await page.emulateMedia({ colorScheme: "dark" })
  await page.waitForSelector("html.dark[data-color-theme=bluefold]")
  await checkWidth("bluefold-dark")
  const colors = await panel.evaluate(dialog => {
    const probe = document.createElement("span")
    dialog.append(probe)
    const token = name => {
      probe.style.color = "var(--" + name + ")"
      return getComputedStyle(probe).color
    }
    const select = getComputedStyle(dialog.querySelector(".settings-select"))
    const primary = getComputedStyle(document.querySelector('main [data-variant="default"]:not(:disabled)'))
    const preview = getComputedStyle(document.querySelector('main button[aria-label="Preview request"]:disabled'))
    const result = {
      page: getComputedStyle(document.querySelector(".workspace-pane")).backgroundColor,
      preview: getComputedStyle(dialog.querySelector('.theme-swatch[data-color-theme="bluefold"]')).backgroundColor,
      dialog: getComputedStyle(dialog).backgroundColor, field: select.backgroundColor, edge: select.borderTopColor,
      button: primary.backgroundColor, label: primary.color, arrow: preview.color, idle: preview.backgroundColor,
      text: token("foreground"), muted: token("muted-foreground"),
      focus: token("focus-color"), training: token("chart-primary"), practice: token("chart-practice"),
    }
    probe.remove()
    return result
  })
  // The pairs below are opaque sRGB colors. Test the rendered result, not a specific palette.
  function luminance(rgb) {
    assert.match(rgb, /^rgb\(/)
    const [r, g, b] = rgb.match(/\d+/g).map(s => Number(s) / 255).map(c => c <= .04045 ? c / 12.92 : ((c + .055) / 1.055) ** 2.4)
    return .2126 * r + .7152 * g + .0722 * b
  }
  function contrast(a, b, minimum) {
    const [light, dark] = [luminance(colors[a]), luminance(colors[b])].sort((x, y) => y - x)
    assert.ok((light + .05) / (dark + .05) >= minimum, a + " against " + b)
  }
  assert.equal(colors.page, colors.preview)
  assert.ok(luminance(colors.dialog) > luminance(colors.page))
  for (const role of ["text", "muted"]) contrast(role, "dialog", 4.5)
  contrast("label", "button", 4.5)
  contrast("arrow", "idle", 4.5)
  for (const role of ["edge", "focus", "training", "practice"]) contrast(role, "dialog", 3)
  contrast("edge", "field", 3)
  await page.emulateMedia({ colorScheme: "light" })
  await page.waitForSelector("html:not(.dark)[data-color-theme=bluefold]")
  assert.equal(await sidebarColor(), original)
  await palette("GitHub").click()
  const githubLight = await sidebarColor()
  assert.notEqual(githubLight, original)
  await checkWidth("github-light")
  await page.emulateMedia({ colorScheme: "dark" })
  await page.waitForSelector("html.dark[data-color-theme=github]")
  assert.notEqual(await sidebarColor(), githubLight)
  await checkWidth("github-dark")
  assert.equal(await palette("Yoomi").locator(".theme-swatch").evaluate(el => getComputedStyle(el).backgroundColor), colors.page)
  await page.emulateMedia({ colorScheme: "light" })
  await page.waitForSelector("html:not(.dark)[data-color-theme=github]")
  assert.equal(await sidebarColor(), githubLight)
  await palette("GitHub").focus()
  await page.keyboard.down("ArrowRight")
  await panel.getByRole("radio", { name: "VS Code", checked: true }).waitFor()
  await page.keyboard.up("ArrowRight")
  await panel.getByRole("radio", { name: "Dark" }).click()
  await page.waitForSelector("html.dark")
  await field("Interface font").selectOption("inter")
  await field("Code font").selectOption("courier")
  await field("Text size").selectOption("16")
  assert.equal(await field("Reading width").inputValue(), "wide")
  await field("Reading width").selectOption("compact")
  const customBackground = panel.getByLabel("Custom background color", { exact: true })
  await customBackground.fill("#e8e1d3")
  assert.equal(await field("Line spacing").inputValue(), "normal")
  await field("Line spacing").selectOption("relaxed")
  await toggle("Reduce motion").click()
  await checkWidth("dark")
  assert.equal(await page.locator("html").getAttribute("data-font"), "inter")
  assert.equal(await page.locator("html").getAttribute("data-font-size"), "16")
  assert.match(await page.locator("body").evaluate(el => getComputedStyle(el).fontFamily), /Inter/)
  assert.match(await panel.locator("code").evaluate(el => getComputedStyle(el).fontFamily), /Courier/)
  await tab("General").click()
  await field("Open on launch").selectOption("research")
  await field("Research starts in").selectOption("library")
  assert.equal(await toggle("Open assistant on selection").isChecked(), true)
  await toggle("Open assistant on selection").click()
  assert.equal(await field("Home workspace").inputValue(), "training")
  await field("Home workspace").selectOption("agent")
  await field("Default Home mode").selectOption("agent")
  await toggle("Compact sidebar").click()
  await checkWidth("general")
  await tab("Workflows").click()
  await field("Live trace refresh").selectOption("5")
  await field("Training log refresh").selectOption("10")
  assert.equal(await field("Training method").count(), 0)
  await field("Workflow attempts").selectOption("3")
  await checkWidth("workflows")
  await tab("Privacy").click()
  await page.evaluate(() => localStorage.setItem("bluefold-logs", '["/private/test"]'))
  await toggle("Remember log paths").click()
  await toggle("Show recent activity on Home").click()
  assert.equal(await page.evaluate(() => localStorage.getItem("bluefold-logs")), null)
  await checkWidth("privacy")
  await tab("Updates").click()
  await panel.getByText(/Yoomi → Check for Updates/).waitFor()
  const stored = await saved()
  assert.deepEqual(stored, {theme:"dark", colorTheme:"vscode", font:"inter", codeFont:"courier", fontSize:16, readingWidth:"compact", reduceMotion:true,
    readingSpacing:"relaxed", readingBackground:"#e8e1d3", openReadingAssistant:false, startPage:"research", researchTab:"library", workspace:"agent", homeMode:"agent", sidebarCollapsed:true,
    liveRefresh:5, logRefresh:10, workflowAttempts:3, rememberLogs:false, showRecent:false})
  await dismiss()
  // Launch from the root without the direct link to the open shortcut panel.
  await page.evaluate(() => localStorage.clear())
  await page.goto(address)
  await page.waitForSelector("html.dark[data-color-theme=vscode][data-reduce-motion][data-reading-width=compact][data-reading-spacing=relaxed]")
  await page.waitForSelector("aside[data-collapsed]")
  await page.getByRole("tab", { name: /Library/, selected: true }).waitFor()
  await page.goto(new URL("/#/home", address).href)
  await page.locator("main").getByRole("button", { name: "Agent", exact: true }).click()
  await page.getByRole("radio", { name: "Agent", checked: true, exact: true }).waitFor()
  await page.goto(new URL("/#/live", address).href)
  await page.getByText(/every 5 seconds/).waitFor()
  await page.getByLabel("Log file path").fill("/test/unsaved")
  await page.setViewportSize({ width: 320, height: 480 })
  await button("Open sidebar").waitFor()
  // The titlebar is reserved for navigation, including at the largest text size.
  await page.waitForFunction(() => {
    const name = document.querySelector('header button[title="Switch project"] > span')
    return name && name.clientWidth >= 48
  })
  assert.equal(await page.locator("header").getByRole("button", { name: /Switch agent|Appearance|Settings/ }).count(), 0)
  await button("Open sidebar").click()
  const footer = page.locator('[data-slot="sidebar-footer"]')
  await footer.getByRole("button", { name: "Usage" }).waitFor()
  await footer.getByRole("button", { name: "Settings" }).click()
  await panel.waitFor()
  await footer.waitFor({state: "detached"})
  await dismiss()
  await page.getByLabel("Log file path").focus()
  await page.keyboard.press("Meta+Comma")
  for (const name of ["Appearance", "General", "Workflows", "Notifications", "Privacy", "Updates"]) {
    await tab(name).click()
    await checkWidth(name.toLowerCase() + "-narrow")
  }
  await tab("Appearance").click()
  assert.equal(await customBackground.inputValue(), "#e8e1d3")
  await button("Restore defaults").click()
  await page.waitForSelector("html:not(.dark)[data-color-theme=bluefold][data-font=system][data-font-size='13'][data-reading-width=wide][data-reading-spacing=normal]")
  assert.equal((await saved()).colorTheme, "bluefold")
  assert.equal((await saved()).readingBackground, "auto")
  await find.fill("assistant on selection")
  await find.press("Enter")
  assert.equal(await toggle("Open assistant on selection").isChecked(), false)
  await button("Restore defaults").click()
  assert.equal((await saved()).openReadingAssistant, true)
  assert.equal((await saved()).workflowAttempts, 3)
  await dismiss()
  assert.equal(await page.getByLabel("Log file path").inputValue(), "/test/unsaved")
  assert.equal(await page.getByLabel("Log file path").evaluate(n => n === document.activeElement), true)
  await page.setViewportSize({ width: 1180, height: 760 })
  await button("Settings").click()
  await palette("Solarized").click()
  await page.waitForSelector("html:not(.dark)[data-color-theme=solarized]")
  await panel.getByRole("radio", {name:"Dark", exact:true}).click()
  await page.waitForSelector("html.dark[data-color-theme=solarized]")
  await saved()
  await dismiss()
  await button("Settings").click()
  await panel.getByRole("radio", { name: "Dark", checked: true }).waitFor()
  assert.equal(await palette("Solarized").getAttribute("aria-checked"), "true")
  await checkWidth("solarized-dark")
  await saved()
  await page.route("**/api/set_client_preferences", route => route.fulfill({ status: 400, json: { error: "Cannot save" } }), { times: 1 })
  await field("Text size").selectOption("15")
  await panel.getByRole("alert").waitFor()
  await button("Retry").click()
  assert.equal((await saved()).fontSize, 15)
  await dismiss()
  // Simulate the older preload, which is present before the app mounts.
  await page.addInitScript(() => {
    if (sessionStorage.getItem("inline-updates")) return
    let notify
    const state = { automatic: false, busy: false }
    window.bluefoldUpdates = {
      read: async () => ({ ...state }),
      subscribe: listener => { notify = listener; return () => { notify = null } },
      setAutomatic: async value => { state.automatic = value; return { ...state } },
      check: async () => { state.busy = true; notify({ ...state }) },
    }
    window.nativeToggle = () => notify({ automatic: false, busy: false })
  })
  await page.reload()
  await button("Settings").click()
  await tab("Updates").click()
  const automatic = toggle("Automatically check for updates")
  const downloads = toggle("Download app updates automatically")
  await panel.getByText(/Check GitHub daily/).waitFor()
  assert.equal(await downloads.count(), 0)
  await automatic.click()
  await panel.getByRole("switch", { checked: true }).waitFor()
  await button("Check for Updates…").click()
  await button("Checking…").waitFor()
  await page.evaluate(() => window.nativeToggle())
  await panel.getByRole("switch", { checked: false }).waitFor()
  await checkWidth("updates")
  await dismiss()
  // New shells report progress without blocking a draft or moving focus.
  await page.evaluate(() => sessionStorage.setItem("inline-updates", "yes"))
  await page.addInitScript(() => {
    let notify
    const state = { current: "0.1.5", automatic: true, busy: false, phase: "idle" }
    window.updateActions = []
    window.updatePhase = (phase, props = {}, reveal = false) => {
      Object.assign(state, { phase, busy: ["checking", "downloading", "applying"].includes(phase), percent: undefined }, props)
      notify({ ...state }, reveal)
    }
    window.bluefoldUpdates = {
      read: async () => ({ ...state }),
      subscribe: listener => { notify = listener; return () => { notify = null } },
      check: async () => window.updatePhase("checking"),
      download: async () => { window.updateActions.push("download"); window.updatePhase("downloading", { percent: 42 }) },
      cancel: async () => { window.updateActions.push("cancel"); window.updatePhase("available") },
      apply: async () => { window.updateActions.push("apply"); window.updatePhase("applying") },
      setAutomatic: async automatic => { state.automatic = automatic; return { ...state } },
      setAutoDownload: async autoDownload => { state.autoDownload = autoDownload; return { ...state } },
    }
  })
  await page.reload()
  const draft = page.getByLabel("Log file path")
  await draft.fill("/draft/keep-editing")
  const card = page.getByRole("dialog", { name: "Yoomi update", exact: true })
  await page.evaluate(() => window.updatePhase("available", { version: "0.1.6", kind: "dmg", size: 173330000 }))
  await button("Update available").waitFor()
  assert.equal(await card.count(), 0)
  assert.equal(await draft.evaluate(input => input === document.activeElement), true)
  await button("Update available").click()
  await card.getByText(/165.3 MB/).waitFor()
  assert.ok((await card.getByRole("link", { name: "Release notes" }).getAttribute("href")).endsWith("/tag/v0.1.6"))
  await button("Later").click()
  await card.waitFor({ state: "detached" })
  await button("Update available").click()
  await button("Download").click()
  await card.getByRole("progressbar", { name: "Update progress" }).waitFor()
  await button("Minimize update").click()
  await draft.fill("/draft/still-working")
  await button("Downloading 42%").click()
  await button("Cancel").click()
  await button("Download").click()
  await page.evaluate(() => window.updatePhase("ready"))
  await button("Open installer").waitFor()
  await shot("installer-dark")
  await button("Later").click()
  await page.setViewportSize({ width: 790, height: 560 })
  await button("Update ready").click()
  await page.evaluate(() => window.updatePhase("ready", { kind: "restart" }))
  await button("Restart to update").waitFor()
  if (screens) await page.waitForTimeout(240)
  await shot("restart-compact")
  await page.keyboard.press("Escape")
  await card.waitFor({ state: "detached" })
  assert.equal(await draft.inputValue(), "/draft/still-working")
  assert.deepEqual(await page.evaluate(() => window.updateActions), ["download", "cancel", "download"])
  await page.evaluate(() => window.updatePhase("checking", {}, true))
  await card.getByText("Checking for updates…").waitFor()
  await page.evaluate(() => window.updatePhase("error", { failed: "checking" }))
  await button("Try again").click()
  await page.evaluate(() => window.updatePhase("current"))
  await button("Done").click()
  await card.waitFor({ state: "detached" })
  await button("Open sidebar").click()
  await button("Settings").click()
  await tab("Updates").click()
  await panel.getByText(/every hour/).waitFor()
  await page.evaluate(() => window.updatePhase("idle", { checked: Date.now() - 3.5 * 3600000, unreachable: true, autoDownload: false }))
  await panel.getByText("Version 0.1.5 · Last checked 3 h ago · Couldn’t reach GitHub, will try again soon", { exact: true }).waitFor()
  await page.evaluate(() => window.updatePhase("idle", { checked: Date.now(), unreachable: undefined }))
  await panel.getByText("Version 0.1.5 · Last checked just now", { exact: true }).waitFor()
  await downloads.click()
  await panel.getByRole("switch", { name: "Download app updates automatically", checked: true }).waitFor()
  await checkWidth("updates-automatic")
  await automatic.click()
  assert.equal(await downloads.isDisabled(), true)
  assert.equal(await downloads.isChecked(), false)
  await automatic.click()
  await panel.getByRole("switch", { name: "Download app updates automatically", checked: true }).waitFor()
  await button("Check for Updates…").click()
  await page.evaluate(() => window.updatePhase("ready", { failed: undefined, kind: "restart" }))
  await checkWidth("updates-ready")
  await page.setViewportSize({ width: 320, height: 480 })
  await checkWidth("updates-ready-narrow")
  await page.setViewportSize({ width: 790, height: 560 })
  await page.route("**/api/local_training_active", route => route.fulfill({ json: true }), { times: 1 })
  await button("Restart to update").click()
  await panel.getByText(/Local training is running/).waitFor()
  await page.evaluate(() => addEventListener("beforeunload", e => e.preventDefault(), { once: true }))
  await button("Restart to update").click()
  await panel.getByText(/Save or discard/).waitFor()
  await button("Restart to update").click()
  await panel.getByText("Verifying update…").waitFor()
  assert.deepEqual(await page.evaluate(() => window.updateActions), ["download", "cancel", "download", "apply"])
  await dismiss()
  await page.setViewportSize({ width: 1180, height: 760 })
  // A study stays mounted behind other pages. A restart needs an explicit choice.
  await page.goto(new URL("/#/research", address).href)
  await page.getByRole("tab", { name: "Deep research", exact: true }).click()
  await page.getByLabel("Study question", { exact: true }).fill("How many retries help?")
  await page.goto(new URL("/#/home", address).href)
  await page.getByRole("heading", { name: "Post-training", exact: true }).waitFor()
  await page.evaluate(() => window.updatePhase("ready", { kind: "restart" }))
  await button("Update ready").click()
  await button("Restart to update").click()
  await card.getByText(/unsaved edits/).waitFor()
  await button("Cancel").click()
  await button("Later").click()
  assert.deepEqual(await page.evaluate(() => window.updateActions), ["download", "cancel", "download", "apply"])
  await page.goto(new URL("/#/research", address).href)
  assert.equal(await page.getByLabel("Study question", { exact: true }).inputValue(), "How many retries help?")
  // An unavailable preference store must neither show nor remove past log paths.
  await page.evaluate(() => localStorage.setItem("bluefold-logs", '["/private/hidden"]'))
  await page.route("**/api/client_preferences", route => route.fulfill({ status: 503, json: { error: "Unavailable" } }), { times: 1 })
  await page.goto(new URL("/#/watch", address).href)
  await page.reload()
  await page.getByRole("heading", { name: "Watch", exact: true }).waitFor()
  assert.equal(await page.getByText("/private/hidden").count(), 0)
  assert.equal(await page.evaluate(() => localStorage.getItem("bluefold-logs")), '["/private/hidden"]')
  await button("Settings").click()
  await tab("Privacy").click()
  await panel.getByRole("alert").waitFor()
  assert.equal(await toggle("Show recent activity on Home").isChecked(), false)
  assert.equal(await toggle("Remember log paths").isChecked(), false)
  await button("Retry").click()
  await panel.getByRole("alert").waitFor({ state: "detached" })
  await page.waitForFunction(() => localStorage.getItem("bluefold-logs") === null)
  assert.deepEqual(errors, [])
  console.log("Settings saved locally, applied across views, preserved drafts and synced the update menu.")
} catch (e) {
  if (page && screens) await page.screenshot({ path: join(screens, "error.png") })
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
