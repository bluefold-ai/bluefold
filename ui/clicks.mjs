// Uses the window like a person, with clicks only and the real tools: trains on the sample, asks the practice questions, plans
// better runs, uses the test questions, tries the model and makes one whole model. It fails when the page reports an error,
// when something does not appear, or when a page asks the program without end.
//
//   cd ui && npm install --no-save playwright && npx playwright install chromium-headless-shell
//   node clicks.mjs [folder for pictures]
//
// Projects go into a temporary folder. The tools and models of ~/.bluefold are used, and missing ones are installed there.

import { spawn } from "node:child_process"
import { mkdirSync, mkdtempSync, realpathSync, rmSync } from "node:fs"
import { homedir, tmpdir } from "node:os"
import { dirname, join } from "node:path"
import { fileURLToPath } from "node:url"
import { chromium } from "playwright"

const root = dirname(dirname(fileURLToPath(import.meta.url)))
const pictures = process.argv[2]
const place = realpathSync(mkdtempSync(join(tmpdir(), "bluefold-clicks-")))
if (pictures) mkdirSync(pictures, { recursive: true })

const env = { ...process.env, HOME: place, BLUEFOLD_HOME: process.env.BLUEFOLD_HOME ?? join(homedir(), ".bluefold"), HF_HOME: process.env.HF_HOME ?? join(homedir(), ".cache/huggingface") }
const program = spawn(join(root, ".venv/bin/loopomi"), ["open", "--no-browser", "--port", "0", "--project", join(place, "first")], { cwd: place, env })
const address = await new Promise((resolve, reject) => {
  let said = ""
  program.stdout.on("data", data => { said += data; const found = said.match(/open at (http:\S+)/); if (found) resolve(found[1]); else if (/already open/.test(said)) reject(new Error("A window is open already. Close it first")) })
  program.on("exit", () => reject(new Error(`The window did not open. ${said}`)))
})

const browser = await chromium.launch()
const page = await (await browser.newContext({ viewport: { width: 1180, height: 780 }, deviceScaleFactor: 2, colorScheme: "light" })).newPage()
const began = Date.now(), wrong = []
let asked = {}
page.on("console", m => { if (["error", "warning"].includes(m.type())) wrong.push(m.text()) })
page.on("pageerror", e => wrong.push(e.message))
page.on("request", r => { const name = new URL(r.url()).pathname; if (name.startsWith("/api/")) asked[name.slice(5)] = (asked[name.slice(5)] ?? 0) + 1 })
const watch = setInterval(() => { for (const [name, n] of Object.entries(asked)) if (n > 60) wrong.push(`The page asked for "${name}" ${n} times in two seconds`); asked = {} }, 2000)

let n = 0
async function step(what, work) {
  const result = await work()
  await page.waitForTimeout(1500)
  if (pictures) await page.screenshot({ path: join(pictures, `${String(++n).padStart(2, "0")}-${what.replaceAll(/\W+/g, "-").toLowerCase()}.png`) })
  if (wrong.length) throw new Error([...new Set(wrong)].slice(0, 5).join("\n"))
  console.log(`${String(Math.round((Date.now() - began) / 1000)).padStart(5)} s  ${what}${typeof result === "string" ? `: ${result}` : ""}`)
}
const button = name => page.getByRole("button", { name, exact: true })
const long = { timeout: 1_800_000 }
page.setDefaultTimeout(20_000)

const menu = name => page.getByRole("navigation").getByRole("link", { name, exact: false }).first()
let failed = false
try {
  const sample = page.getByRole("radio", { name: "Sample dataset" })
  await step("First page", async () => { await page.goto(address); await button("Switch workspace").click(); await page.getByRole("menuitemradio", { name: "Post-training", exact: true }).click(); await menu("Runs").click(); await sample.waitFor() })
  await step("New project", async () => {
    await button("first").click(); await page.getByRole("menuitem", { name: "New project" }).click()
    await page.getByLabel("Name").fill("Shop mail"); await button("Create").click(); await button("Shop mail").waitFor()
  })
  await step("Review the sample", async () => { await sample.click(); await button("Start training").waitFor() })
  await step("Train on the sample", async () => { await button("Start training").click(); await page.waitForURL(/runs\/run-0001/, long); await page.getByRole("heading", { name: "run-0001" }).waitFor() })
  await step("Finished", () => button("Ask the practice questions").waitFor(long))
  await step("Practice answers", async () => { await button("Ask the practice questions").click(); const right = page.getByRole("radio", { name: /^Right \d+/ }); await right.waitFor(long); return right.innerText() })
  await step("Improve", async () => { await page.getByRole("link", { name: "Plan better runs" }).click(); await page.getByLabel("Minutes at most").fill("47"); await button("Plan and train").click(); await page.waitForURL(/improve\/improve-/) })
  await step("Improved", async () => { const best = page.getByRole("link", { name: /^Open run-/ }); await best.waitFor(long); const name = (await best.innerText()).slice(5); await best.click(); await page.getByRole("heading", { name }).waitFor(); return name })
  await step("Before the last check", async () => { await button("Use the test questions").click(); await page.getByRole("alertdialog").waitFor() })
  await step("Last check", async () => { await button("Use them").click(); const verdict = page.getByText(/^(Better|Worse|Still uncertain)$/); await verdict.waitFor(long); return verdict.locator("xpath=following-sibling::p").innerText() })
  await step("Try it", async () => {
    await page.getByLabel("Your question").fill("Where is the parcel with the garden hose?"); await button("Ask").click()
    const said = page.locator("[aria-live=polite]").filter({ hasText: "Before training" }); await said.waitFor()
    await page.waitForFunction(() => { const box = [...document.querySelectorAll("[aria-live=polite]")].find(x => x.textContent.includes("Before training")); return box && !box.querySelector("[role=status]") }, null, long)
    const words = (await said.innerText()).replaceAll(/\s+/g, " ")
    if (!/After training SHIPPING/.test(words)) throw new Error(`It should have said SHIPPING. ${words}`)
    return words
  })
  await step("One whole model", async () => { await button("Make one model").click(); await page.getByLabel("Program that serves the model").waitFor(long) })
  await step("New run", async () => {
    await page.evaluate(() => { location.hash = "/new" }); await page.getByLabel("File with examples", { exact: true }).setInputFiles(join(root, "bluefold/engine/samples/train.jsonl"))
    await page.waitForFunction(() => Number(document.getElementById("epochs")?.placeholder) > 0)  // it depends on how many rows the file has
    return `${await page.getByLabel("Times through the rows").getAttribute("placeholder")} times through the rows`
  })
  await button("Improvement").click()
  await button("Resources").click()
  const pages = ["Runs", "Improve", "Compare", "Watch", "Tools", "Models", "Agents", "Computers"]
  for (const name of pages) await step(name, async () => { await menu(name).click(); await page.getByRole("heading", { level: 1 }).waitFor(); await page.waitForTimeout(1000) })
  await step("On a phone", async () => {
    await page.setViewportSize({ width: 390, height: 780 })
    for (const route of [...pages.map(name => name.toLowerCase()), "new", "runs/run-0001"]) {
      await page.evaluate(route => { location.hash = "/" + route }, route); await page.waitForTimeout(700)
      const over = await page.evaluate(() => document.documentElement.scrollWidth - innerWidth)
      if (over > 0) throw new Error(`The page "${route}" is ${over} pixels too wide for a phone`)
    }
  })
} catch (e) {
  failed = true
  console.error(e.message)
  if (pictures) await page.screenshot({ path: join(pictures, "failed.png"), fullPage: true })
}
clearInterval(watch)
for (const folder of [join(place, "first"), join(place, "Loopomi/Shop mail")]) await page.evaluate(folder => fetch("/api/forget_project", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ folder }) }), folder).catch(() => {})
await browser.close()
program.removeAllListeners("exit")
program.kill("SIGINT")
rmSync(place, { recursive: true, force: true })
process.exitCode = failed ? 1 : 0
