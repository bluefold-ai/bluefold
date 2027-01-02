// Real CLI and desktop checks share the same recorded inputs and isolated local profile.
import assert from "node:assert/strict"
import { spawn, spawnSync } from "node:child_process"
import { mkdirSync, mkdtempSync, readFileSync, realpathSync, rmSync, writeFileSync } from "node:fs"
import { tmpdir } from "node:os"
import { join } from "node:path"
import { fileURLToPath } from "node:url"
import { chromium } from "playwright"

const root = fileURLToPath(new URL("../", import.meta.url))
const yoomi = join(root, ".venv/bin/yoomi")
const example = name => join(root, "examples/regression-ci", name)
const screens = process.argv[2]
if (screens) mkdirSync(screens, { recursive: true })
const home = realpathSync(mkdtempSync(join(tmpdir(), "yoomi-versions-")))
const env = { PATH: "/usr/bin:/bin", HOME: home, BLUEFOLD_HOME: join(home, ".bluefold"), UV_OFFLINE: "1" }
const backend = spawn(yoomi, ["open", "--no-browser", "--port", "0"], { cwd: home, env })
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
  browser = await chromium.launch()
  page = await browser.newPage({ userAgent: "Mozilla/5.0 (Macintosh) BluefoldDesktop/test", viewport: { width: 1250, height: 820 } })
  page.setDefaultTimeout(13000)
  const errors = []
  let comparisons = 0
  page.on("pageerror", e => errors.push(e.message))
  await page.route("**/*", route => {
    const url = new URL(route.request().url())
    if (url.origin !== new URL(address).origin) {
      errors.push("Unexpected request to " + url.origin)
      return route.abort()
    }
    if (url.pathname === "/api/compare_versions") comparisons++
    return route.continue()
  })

  const role = (type, name) => page.getByRole(type, { name, exact: true })
  const click = name => role("button", name).click()
  const heading = name => role("heading", name).waitFor()
  const upload = (label, name) => page.getByLabel(label, { exact: true }).setInputFiles(example(name))
  const main = page.locator("main")
  const saved = role("link", "Saved in project")
  const policy = role("textbox", "Policy TOML")
  async function create(current, name) {
    await click(current)
    await role("menuitem", "New project").click()
    await page.getByLabel("Name", { exact: true }).fill(name)
    await click("Create")
    await role("button", name).waitFor()
  }
  async function shot(name) {
    await page.mouse.move(0, 0)
    await page.evaluate(() => document.fonts.ready)
    assert.ok(await main.evaluate(el => el.scrollWidth <= el.clientWidth + 1), name)
    if (screens) await page.screenshot({ path: join(screens, name + ".png"), fullPage: true, animations: "disabled" })
  }
  async function download(type) {
    const download = page.waitForEvent("download")
    await click("Export " + type)
    return readFileSync(await (await download).path(), "utf8")
  }
  async function compareToCLI(candidate, exit, ...rules) {
    const markdown = join(home, "review-" + exit + ".md")
    const cli = spawnSync(yoomi, ["regression", "--baseline", example("baseline.jsonl"), "--candidate",
      example(candidate), ...rules, "--markdown", markdown, "--json"], { cwd: home, env, encoding: "utf8" })
    assert.equal(cli.status, exit, cli.stderr)
    const json = await download("JSON")
    const md = await download("Markdown")
    assert.doesNotMatch(json + md, /T-0|renew my membership|router-output|one-of-refund/)
    assert.deepEqual(JSON.parse(json), JSON.parse(cli.stdout))
    assert.equal(md, readFileSync(markdown, "utf8"))
    return JSON.parse(json)
  }

  // No project is required to review two files. Missing duration never counts as zero.
  await page.goto(address)
  await click("Compare versions")
  await role("menuitem", "Compare two files").click()
  await heading("Compare versions")
  await role("radiogroup", "Comparison workspace").getByRole("radio", { name: "Inference" }).click()
  await upload("Baseline JSONL", "baseline.jsonl")
  await upload("Candidate JSONL", "fixed.jsonl")
  await click("Compare versions")
  await heading("Check passed")
  assert.equal(await role("button", "Save report").count(), 0)
  await compareToCLI("fixed.jsonl", 0)
  await click("Edit comparison")
  await main.locator("summary").filter({ hasText: "Regression policy" }).click()
  const latencyPolicy = join(home, "latency.toml")
  await policy.fill("max_p95_ms = 100")
  writeFileSync(latencyPolicy, await policy.inputValue())
  assert.equal(await role("button", "Export JSON").count(), 0)
  await click("Compare versions")
  await heading("Inconclusive")
  const unknown = await compareToCLI("fixed.jsonl", 3, "--policy", latencyPolicy)
  assert.equal(unknown.after.p95Ms, null)
  await shot("missing-duration")

  // The desktop receives file contents, so draw attention to accidental self-comparisons.
  await click("Edit comparison")
  const measured = (side, durationMs) => page.getByLabel(side + " JSONL", { exact: true }).setInputFiles({
    name: side + ".jsonl", mimeType: "application/json",
    buffer: Buffer.from(JSON.stringify({ id: "slow-request", prompt: "q", expected: "a", response: "a", durationMs }))
  })
  await measured("Baseline", 58)
  await measured("Candidate", 58)
  await click("Compare versions")
  await heading("Check passed")
  await main.getByText(/Both files have identical contents/).waitFor()
  await click("Edit comparison")
  await measured("Candidate", 131.3)
  await click("Compare versions")
  await heading("Check failed")
  assert.doesNotMatch(await main.innerText(), /identical contents/)
  assert.match(await main.innerText(), /slow-request/)
  assert.match(await main.innerText(), /Above P95 limit/)
  assert.doesNotMatch(await download("JSON"), /slow-request/)
  await shot("latency")

  // Passing the original text through to the backend preserves duplicate key errors.
  await click("Edit comparison")
  await page.getByLabel("Candidate JSONL", { exact: true }).setInputFiles({
    name: "duplicate.jsonl", mimeType: "application/json", buffer: Buffer.from('{"id":"PRIVATE","id":"T-01"}')
  })
  await click("Compare versions")
  await main.getByText(/Candidate line 1 .*unique keys/).waitFor()
  assert.doesNotMatch(await main.innerText(), /PRIVATE/)
  assert.equal(await role("button", "Export JSON").count(), 0)

  // The candidate passes the 90% floor but breaks T-03. Keep the case ID local.
  await create("Projects", "Router")
  await heading("Compare versions")
  await upload("Baseline JSONL", "baseline.jsonl")
  await upload("Candidate JSONL", "candidate.jsonl")
  await main.locator("summary").filter({ hasText: "Regression policy" }).click()
  await upload("Policy TOML file", "policy.toml")
  await main.getByText(/Custom TOML/).waitFor()
  assert.equal(await policy.inputValue(), readFileSync(example("policy.toml"), "utf8"))
  await shot("files")
  await click("Compare versions")
  await heading("Check failed")
  assert.match(await main.innerText(), /T-03/)
  await shot("regression")
  await click("Save report")
  await page.waitForURL(/#\/experiments\/versions\/[^/]+$/)
  await saved.waitFor()
  const checks = comparisons
  await saved.click()
  await role("link", "Open report").waitFor()
  await role("list", "Project experiments").getByRole("link", { name: /Version comparison/ }).waitFor()
  await role("link", "Open report").click()
  await saved.waitFor()
  await page.reload()
  await saved.waitFor()
  await heading("Check failed")
  const failed = await compareToCLI("candidate.jsonl", 1, "--policy", example("policy.toml"))
  assert.deepEqual([failed.before.pass, failed.after.pass, failed.fixed, failed.regressed], [8, 9, 2, 1])
  assert.equal(checks, comparisons, "Reviewing a saved report must not rerun checks")
  assert.match(await main.innerText(), /T-03/)
  await page.setViewportSize({ width: 390, height: 810 })
  await shot("saved-narrow")
  await page.setViewportSize({ width: 1250, height: 820 })

  // Retry with a corrected candidate under the recorded policy. Preserve the failed review.
  const url = page.url()
  await click("Compare again")
  await heading("Compare versions")
  assert.match(await policy.inputValue(), /min_pass_rate = 90/)
  assert.match(await policy.inputValue(), /require_checks = true/)
  await upload("Baseline JSONL", "baseline.jsonl")
  await upload("Candidate JSONL", "fixed.jsonl")
  await click("Compare versions")
  await heading("Check passed")
  assert.match(await main.innerText(), /Baseline unchanged · Candidate changed · Policy unchanged/)
  const corrected = await compareToCLI("fixed.jsonl", 0, "--policy", example("policy.toml"))
  assert.deepEqual([corrected.after.pass, corrected.regressed], [10, 0])
  await shot("corrected")
  await click("Back to saved report")
  await heading("Check failed")
  assert.deepEqual(JSON.parse(await download("JSON")), failed)
  assert.equal(page.url(), url)
  await create("Router", "Unrelated")
  await saved.waitFor({ state: "hidden" })
  await page.goto(url)
  await main.getByText(/unavailable in the selected project/).waitFor()
  assert.doesNotMatch(await main.innerText(), /T-03/)
  assert.equal(await role("button", "Export JSON").count(), 0)
  assert.deepEqual(errors, [])
  console.log("Version review, CLI parity, private exports, saved reports and project isolation passed.")
} catch (error) {
  if (page) console.error((await page.locator("body").innerText()).slice(-1600))
  throw error
} finally {
  await browser?.close()
  if (backend.exitCode === null && backend.pid) {
    const done = new Promise(resolve => backend.once("exit", resolve))
    backend.kill("SIGINT")
    await done
  }
  rmSync(home, { recursive: true, force: true })
}
