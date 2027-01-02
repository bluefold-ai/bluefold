// Run after npm run build. Only local previews reach Yoomi. Agent traffic is simulated in Chromium.
import assert from "node:assert/strict"
import { spawn } from "node:child_process"
import { mkdirSync, mkdtempSync, realpathSync, rmSync } from "node:fs"
import { tmpdir } from "node:os"
import { join } from "node:path"
import { fileURLToPath } from "node:url"
import { chromium } from "playwright"

const root = fileURLToPath(new URL("../", import.meta.url))
const home = realpathSync(mkdtempSync(join(tmpdir(), "bluefold-inference-agent-")))
const screens = process.argv[2]
if (screens) mkdirSync(screens, { recursive: true })
const env = { HOME: home, BLUEFOLD_HOME: join(home, ".bluefold"), PATH: "/usr/bin:/bin", UV_OFFLINE: "1" }
const backend = spawn(join(root, ".venv/bin/yoomi"), ["open", "--no-browser", "--port", "0"], { cwd: home, env })
const errors = [], reviews = []
let browser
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
  const agents = [["codex", "Codex"], ["claude", "Claude Code"]].map(([id, name]) => ({
    id, name, installed: true, signedIn: true, kind: "program", offline: false, models: null,
    profile: { id: "fixture-" + id, name: "Fixture", count: 1 },
  }))
  const goal = "Which operator should I optimize first?"
  const first = {
    observation: "The selected launch belongs to decode attention.",
    hypothesis: "Repeated attention launches may dominate GPU time.",
    alternative: "Other operators may cost more in aggregate.",
    experiment: "Compare two attention backends on the same inputs.",
    verification: "Compare decode time and output IDs.",
    reason: "Check total operator time before tuning one launch.",
    evidence: [1],
  }
  const second = {
    observation: "The ranking separates prefill and decode.",
    hypothesis: "The largest prefill operator may affect first-token latency.",
    alternative: "CPU scheduling can also delay the first token.",
    experiment: "Compare one alternative implementation of the top prefill operator.",
    verification: "Measure first-token latency and require identical output IDs.",
    reason: "Summed kernel time alone cannot establish end-to-end savings.",
    check: "done", evidence: [1],
  }
  const allowed = new Set(["platform", "version", "projects", "tasks", "agent_routing", "notification_inbox",
    "client_preferences", "set_client_preferences", "flow_agent_preview"])
  browser = await chromium.launch()
  const page = await browser.newPage({ viewport: { width: 1320, height: 860 }, serviceWorkers: "block" })
  page.setDefaultTimeout(12000)
  page.on("pageerror", error => errors.push(error.message))
  await page.route("**/*", route => {
    const request = route.request()
    const url = new URL(request.url())
    if (url.origin === new URL(address).origin) {
      if (!url.pathname.startsWith("/api/") && request.method() === "GET") return route.continue()
      const api = url.pathname.slice(5)
      if (allowed.has(api)) return route.continue()
      if (api === "agents") return route.fulfill({ json: agents })
      if (api === "agent_preference") return route.fulfill({ json: { agent: "codex", model: null, effort: null } })
      if (api === "agent_choices") return route.fulfill({ json: { agent: request.postDataJSON().agent, takesModel: false, models: [], usage: null } })
      if (api === "review_flow") {
        const args = request.postDataJSON()
        reviews.push(args)
        return route.fulfill({ json: reviews.length === 1 ? { ...first, check: args.checks[0]?.id } : second })
      }
    }
    errors.push("Unexpected request to " + url.pathname)
    return route.abort()
  })
  const role = (kind, name) => page.getByRole(kind, { name, exact: true })
  const button = name => role("button", name)
  const dialog = role("dialog", "Investigate inference")
  const approve = dialog.getByRole("checkbox")
  const ask = button("Ask agent")
  async function preview(action) {
    const [response] = await Promise.all([
      page.waitForResponse("**/api/flow_agent_preview"),
      button(action).click(),
    ])
    assert.ok(response.ok(), "Local preview failed")
    const packet = await response.json()
    await approve.waitFor()
    assert.equal(await approve.isChecked(), false)
    assert.equal(await ask.isDisabled(), true)
    const exact = dialog.getByText("Exact message", { exact: true })
    await exact.click()
    assert.equal(await dialog.locator("pre").textContent(), packet.message)
    await exact.click()
    return packet
  }
  function verifySend(index, packet) {
    const sent = reviews[index]
    assert.equal(sent.agent, agents[index].id)
    assert.equal(sent._account, agents[index].profile.id)
    assert.equal(sent.approved, true)
    assert.equal(sent.source, "recording")
    assert.equal(sent.stamp, packet.stamp)
    assert.equal(sent.preview, packet.message)
    for (const row of sent.rows) assert.deepEqual(Object.keys(row).sort(), ["label", "metrics"])
    for (const check of sent.checks) assert.deepEqual(Object.keys(check).sort(), ["id", "label"])
    assert.doesNotMatch(packet.message, /PRIVATE_|Qwen|fmha_cutlass|179700/)
    return sent
  }

  await page.goto(address + "#/inference/flow")
  await role("radio", "GPU trace").click()
  await button("Co-design").click()
  const lab = role("dialog", "Inference co-design")
  await lab.getByRole("slider", { name: "Profiled token" }).press("Home")
  await lab.getByRole("slider", { name: "Profiled layer" }).press("Home")
  await lab.getByRole("slider", { name: "Profiled layer" }).press("ArrowRight")
  await button("Investigate with agent").click()
  const heatmap = await preview("Review request")
  const cell = JSON.parse(heatmap.message.split("\n\n").at(-1)).rows.at(-1)
  assert.equal(cell.metrics.token, 2)
  assert.equal(cell.metrics.layer, 2)
  assert.ok(cell.metrics.attentionUs > 0)
  assert.doesNotMatch(heatmap.message, /Qwen|Tesla|PRIVATE_/)
  assert.equal(reviews.length, 0)
  await page.keyboard.press("Escape")
  await dialog.waitFor({ state: "hidden" })
  await lab.getByRole("button", { name: "Close", exact: true }).click()
  await lab.waitFor({ state: "hidden" })
  await button("Inspect token 12").click()
  await button("Inspect layer 9").click()
  await button("Investigate with agent").click()
  const trace = await preview("Review request")
  const selected = JSON.parse(trace.message.split("\n\n").at(-1)).rows.at(-1)
  assert.equal(selected.metrics.token, 12)
  assert.equal(selected.metrics.layer, 9)
  await page.keyboard.press("Escape")
  await dialog.waitFor({ state: "hidden" })
  await role("radio", "CUDA kernels").click()
  await page.getByText("Correlation 179700", { exact: true }).waitFor()
  await button("Investigate with agent").click()
  await role("textbox", "Investigation goal").fill(goal)
  const initial = await preview("Review request")
  assert.equal(reviews.length, 0)
  await approve.check()
  await ask.click()
  await button("Review with agent").waitFor()
  assert.equal(reviews.length, 1, "Selecting a local check must not auto-send its result")
  const request = verifySend(0, initial)
  assert.equal(request.question, goal)
  assert.equal(request.checked, 0)
  assert.match(request.rows[0].label, /Selected Decode self_attn/)
  assert.equal(request.rows[0].metrics.token, 12)
  assert.equal(request.rows[0].metrics.layer, 9)
  assert.equal(request.checks[0].id, "operator_mix")
  const local = role("region", "Local check")
  await local.getByText(first.reason, { exact: true }).waitFor()
  const localLabels = await local.locator("li strong").allTextContents()
  assert.ok(localLabels.some(label => label.startsWith("Prefill ")))
  assert.ok(localLabels.some(label => label.startsWith("Decode ")))
  await button("Locate check row 1").click()
  await dialog.waitFor({ state: "hidden" })
  await page.getByText("Token 1 · Prefill", { exact: true }).waitFor()
  await button("View investigation").click()
  await button("Ask a follow-up").click()
  await role("textbox", "Investigation goal").fill("What would disprove it?")
  const custom = await preview("Review request")
  assert.match(custom.message, /What would disprove it/)
  assert.ok(custom.message.includes(localLabels[0]))
  await button("Back to editing").click()
  await button("Back to findings").click()
  assert.equal(reviews.length, 1)

  const followUp = await preview("Review with agent")
  await approve.check()
  await button("Investigation agent").click()
  await role("combobox", "Investigation agent").click()
  await role("option", "Claude Code").click()
  await page.getByRole("listbox").waitFor({ state: "hidden" })
  await page.keyboard.press("Escape")
  await role("dialog", "Investigation options").waitFor({ state: "hidden" })
  assert.equal(await approve.isChecked(), false, "Changing agents must clear approval")
  assert.equal(await ask.isDisabled(), true)
  assert.equal(reviews.length, 1)
  await approve.check()
  await ask.click()
  await dialog.getByText(second.experiment, { exact: true }).waitFor()
  const review = verifySend(1, followUp)
  const { hypothesis, experiment, verification, reason } = first
  assert.deepEqual(review.prior, { hypothesis, experiment, verification, reason })
  assert.deepEqual(review.checks, [])
  assert.equal(review.checked, localLabels.length)
  assert.deepEqual(review.rows.slice(0, review.checked).map(row => row.label), localLabels)
  assert.deepEqual(review.rows.slice(review.checked), request.rows)
  const cited = review.rows[0]
  assert.match(cited.label, /^Prefill /)
  assert.equal(cited.metrics.peakToken, 1)
  if (screens) await page.screenshot({ path: join(screens, "kernel-agent.png"), animations: "disabled" })

  await button("Locate row 1").click()
  await dialog.waitFor({ state: "hidden" })
  await page.getByText("Token 1 · Prefill", { exact: true }).waitFor()
  const layer = cited.metrics.peakLayer
  assert.equal(await button(layer ? "Layer " + layer : "Outside blocks").getAttribute("aria-pressed"), "true")
  await button("View investigation").click()
  await button("Draft code change").click()
  const draft = await role("textbox", "Describe a change").inputValue()
  for (const text of [goal, cited.label, second.hypothesis, second.experiment, second.verification]) assert.ok(draft.includes(text), text)
  assert.equal(reviews.length, 2)
  assert.deepEqual(errors, [])
  console.log("Inference investigation passed. Two simulated agents, local operator ranking, citation navigation and editable Code draft.")
} catch (error) {
  throw Error([error.message, ...errors].join("\n").replace(/https?:\S+/g, "[address]"))
} finally {
  await browser?.close()
  if (backend.exitCode === null && backend.pid) {
    const end = new Promise(resolve => backend.once("exit", resolve))
    backend.kill("SIGINT")
    await end
  }
  rmSync(home, { recursive: true, force: true })
}
