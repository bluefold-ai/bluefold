// Run from ui after npm run build. Exercise the real API and local report store offline.
import assert from "node:assert/strict"
import { spawn } from "node:child_process"
import { mkdirSync, mkdtempSync, readFileSync, realpathSync, rmSync, writeFileSync } from "node:fs"
import { tmpdir } from "node:os"
import { join } from "node:path"
import { fileURLToPath } from "node:url"
import { chromium } from "playwright"
import { checkFindingReview } from "./finding-review-check.mjs"
import { checkStudyRetry, checkStudySources } from "./study-sources-check.mjs"

const root = fileURLToPath(new URL("../", import.meta.url))
const place = realpathSync(mkdtempSync(join(tmpdir(), "bluefold-deep-research-")))
const screens = process.argv[2]
if (screens) mkdirSync(screens, { recursive: true })
const home = join(place, ".bluefold")
mkdirSync(home)

// This provider rejects unreviewed records, search history, local references and links.
function reviewer() {
  const assert = require("node:assert/strict")
  const text = require("node:fs").readFileSync(0, "utf8")
  assert.doesNotMatch(text, /UNSELECTED|service outages|RF-018|Refund example|PRIVATE sample check|Reader assessment/i)
  const input = JSON.parse(text.split("\n").find(line => line.startsWith('{"topic"')))
  if (!input.sources) {
    assert.deepEqual(Object.keys(input), ["topic"])
    console.log(JSON.stringify({ steps: [
      { question: "Which retry policies work?", query: "agent reliability" },
      { question: "When do retries fail?", query: "service outages" },
    ] }))
    return
  }
  assert.deepEqual(Object.keys(input).sort(), ["sources", "topic"])
  const expected = ["2505.00001v1", "2505.00002"]
  if (input.topic === "Which cases regressed?") expected.push("2505.00004")
  assert.deepEqual(input.sources.map(s => s.id).sort(), expected)
  if (input.topic === "Is the evidence sufficient?") {
    console.log(JSON.stringify({ findings: [], experiment: null, limitations: ["The studies lack baselines."], followUp: "agent baseline" }))
    return
  }
  for (const row of input.sources) assert.deepEqual(Object.keys(row).sort(), ["id", "kind", "published", "text", "title"])
  const evidence = input.sources.map(s => ({ id: s.id, quote: s.text.split(". ")[1] ?? s.text }))
  console.log(JSON.stringify({
    findings: [{ claim: "Retries can recover tasks at a cost.", evidence }],
    limitations: ["The studies use different tasks."], followUp: "retry regressions",
    experiment: { kind: "tools", metric: "cost", sourceId: input.sources[0].id,
      note: "Compare one retry with the current policy on the same tasks.",
      target: "Reduce cost without introducing new failures." },
  }))
}
const command = join(place, "reviewer.cjs")
writeFileSync(command, "(" + reviewer.toString() + ")()")
writeFileSync(join(home, "agents.json"), JSON.stringify({
  planner: { name: "Test planner", command: [process.execPath, command] },
  reviewer: { name: "Test reviewer", command: [process.execPath, command] },
}))
const script = `import sys
sys.path.insert(0, sys.argv[1])
from bluefold import server, paper_sources
from bluefold.engine import Problem
def offline(event, args):
    if event in ("socket.connect", "urllib.Request"):
        raise OSError("Network access disabled")
sys.addaudithook(offline)
def row(id, title, abstract):
    return dict(id=id, title=title, abstract=abstract, published="2025-05-10", authors=["Example"],
                source="arXiv", url=f"https://arxiv.org/abs/{id}", pdf=f"https://arxiv.org/pdf/{id}")
def search(query):
    if query == "agent retries":
        return [row("2505.00001v1", "Retry policies", "A simulation. Some retries recovered failed tasks."),
                row("2505.00003", "Unrelated work", "UNSELECTED material should stay local.")]
    if query == "service outages":
        raise Problem("Test index unavailable", "paper_source")
    if query == "task cost":
        return [row("2505.00001v2", "Retry policies", "A revision. UNSELECTED later version."),
                row("2505.00002", "Cost of recovery", "An analysis. Repeated calls raised total cost.")]
    if query == "retry regressions":
        return [row("2505.00004", "Testing retries", "Some tasks failed after a policy change.")]
    raise AssertionError(query)
paper_sources.search = search
server.serve(None, 0, False)`
const env = { PATH: "/usr/bin:/bin", HOME: place, USERPROFILE: place, BLUEFOLD_HOME: home, HF_HOME: join(place, "hf"), UV_OFFLINE: "1" }
const server = spawn(join(root, ".venv/bin/python"), ["-c", script, root], { cwd: place, env })
server.stderr.pipe(process.stderr)
let browser, page
try {
  const address = await new Promise((resolve, reject) => {
    let text = ""
    server.stdout.on("data", chunk => {
      text += chunk
      const found = text.match(/open at (http:\S+)/)
      if (found) resolve(found[1])
    })
    server.on("error", reject)
    server.on("exit", () => reject(new Error("Test service exited")))
  })
  browser = await chromium.launch()
  page = await browser.newPage({ viewport: { width: 1250, height: 820 }, colorScheme: "light" })
  page.setDefaultTimeout(8000)
  const calls = [], errors = [], defaults = []
  let discoveries = 0, savingPlan = false, linked = ""
  page.on("pageerror", e => errors.push(e.message))
  page.on("response", response => {
    if (response.status() < 400) return
    const path = new URL(response.url()).pathname
    if (path === "/api/research_sources" && response.request().postDataJSON().query === "service outages") return
    if (path === "/api/research_brief" && response.request().postDataJSON().topic === "Is the evidence sufficient?") return
    errors.push(path)
  })
  await page.route("**/*", route => {
    const url = new URL(route.request().url())
    if (url.origin !== new URL(address).origin) { errors.push("external request"); return route.abort() }
    if (url.pathname === "/api/agents") discoveries++
    if (url.pathname === "/api/set_agent_preference") defaults.push(route.request().postDataJSON().agent)
    if (url.pathname === "/api/download_pdf") { errors.push("unexpected paper download"); return route.abort() }
    if (url.pathname === "/api/plan_trace_change") {
      if (!savingPlan || linked) { errors.push("unexpected plan write"); return route.abort() }
      linked = route.request().postDataJSON().report_id
    }
    if (/^\/api\/research_(plan|sources|brief)$/.test(url.pathname)) {
      calls.push({ name: url.pathname.slice(5), args: route.request().postDataJSON() })
    }
    return route.continue()
  })
  const button = name => page.getByRole("button", { name, exact: true })
  const tab = name => page.getByRole("tab", { name, exact: true }).click()
  const field = name => page.getByLabel(name, { exact: true })
  const choose = async (label, name, save = false) => {
    await button(label + " agent").click()
    const options = page.getByRole("dialog", { name: label + " options" })
    const agent = options.getByRole("combobox", { name: label + " agent", exact: true })
    await agent.click()
    await page.getByRole("option", { name }).click()
    await agent.filter({ hasText: name }).waitFor()
    if (save) {
      const written = page.waitForResponse(r => r.url().endsWith("/api/set_agent_preference"))
      await button("Set as default").click()
      assert.ok((await written).ok())
    }
    if (await options.isVisible()) await page.keyboard.press("Escape")
    await options.waitFor({ state: "detached" })
    await button(label + " agent").filter({ hasText: name }).waitFor()
  }
  const select = title => page.getByRole("checkbox", { name: "Select " + title, exact: true })
  const shot = async name => {
    if (screens) await page.screenshot({ path: join(screens, name + ".png"), animations: "disabled" })
    await page.setViewportSize({ width: 390, height: 820 })
    await page.waitForTimeout(120)
    assert.equal(await page.evaluate(() => document.documentElement.scrollWidth - innerWidth), 0, name + " overflow at 390px")
    if (screens) await page.screenshot({ path: join(screens, name + "-390.png"), animations: "disabled" })
    await page.setViewportSize({ width: 1250, height: 820 })
  }
  const topic = "Can fewer retries lower cost without losing successful tasks?"
  const queries = ["agent retries", "service outages", "task cost"]
  await page.goto(address)
  await button("Switch workspace").click()
  await page.getByRole("menuitemradio", { name: "Agent", exact: true }).click()
  await button("Agent").click()
  await button("Open sample project").click()
  await page.getByRole("heading", { name: "RF-018", exact: true }).waitFor()
  await page.locator("aside").getByRole("link", { name: "Research", exact: true }).click()
  await tab("Deep research")
  await field("Study question").fill(topic)
  assert.equal(await button("Plan searches").isDisabled(), true)
  assert.equal(discoveries, 0)
  await button("Choose an agent").click()
  await choose("Plan", "Test planner")
  assert.deepEqual(calls, [])
  await button("Plan searches").click()
  await field("Search terms 2").waitFor()
  assert.equal(await field("Search terms 1").inputValue(), "agent reliability")
  await field("Search terms 1").fill(queries[0])
  await button("Add search").click()
  await field("Search terms 3").fill(queries[2])
  await tab("Inbox")
  await tab("Deep research")
  assert.equal(await field("Study question").inputValue(), topic)
  for (const [i, query] of queries.entries()) assert.equal(await field("Search terms " + (i + 1)).inputValue(), query)
  await shot("deep-plan")
  assert.deepEqual(calls.map(c => c.name), ["research_plan"])
  assert.equal(calls[0].args.topic, topic)
  assert.equal(calls[0].args.agent, "planner")

  await button("Search papers").click()
  await select("Cost of recovery").waitFor()
  await page.getByRole("alert").filter({ hasText: "Test index unavailable" }).waitFor()
  assert.deepEqual(calls.slice(1), queries.map(query => ({ name: "research_sources", args: { scope: "public", query } })))
  assert.equal(await select("Retry policies").count(), 1)
  assert.equal(await select("Unrelated work").isChecked(), false)
  await select("Retry policies").check()
  assert.equal(await button("Review sources").isDisabled(), true)
  await select("Cost of recovery").check()
  await checkStudySources(page)

  await page.locator("summary").filter({ hasText: "Retry policies" }).click()
  await select("Retry policies").evaluate(e => e.scrollIntoView({ block: "center" }))
  await shot("deep-results")
  await button("Read paper").click()
  await page.getByRole("heading", { name: "Retry policies", exact: true }).waitFor()
  await button("Read PDF").waitFor()
  assert.equal(await page.getByRole("link", { name: "arXiv", exact: true }).getAttribute("href"), "https://arxiv.org/abs/2505.00001v1")
  await button("Back").click()
  assert.equal(await select("Retry policies").isChecked(), true)
  assert.equal(await select("Cost of recovery").isChecked(), true)
  await button("Save draft").click()
  await page.getByText("Saved drafts · 1").waitFor()
  await button("Review sources").click()
  await button("Create report").waitFor()
  assert.ok(await button("Create report").isDisabled(), "permission to plan does not select the recipient for sources")
  await choose("Report", "Test reviewer")
  assert.deepEqual(defaults, [])
  await button("Back to sources").click()
  await button("Plan agent").filter({ hasText: "Test planner" }).waitFor()
  await button("Review sources").click()
  assert.ok(await button("Create report").isDisabled(), "returning to source selection drops the temporary report recipient")
  await choose("Report", "Test reviewer", true)
  assert.deepEqual(defaults, ["reviewer"])
  assert.equal(await page.getByText("Unrelated work", { exact: true }).count(), 0)
  await page.locator("summary").filter({ hasText: "Retry policies" }).click()
  await page.getByText("A simulation. Some retries recovered failed tasks.", { exact: true }).waitFor()
  await shot("deep-review")
  assert.equal(calls.length, 4)

  await button("Create report").click()
  const report = page.getByRole("article", { name: "Research report" })
  await report.getByText("Retries can recover tasks at a cost.").waitFor()
  assert.equal(calls.length, 5)
  assert.equal(calls[4].name, "research_brief")
  assert.equal(calls[4].args.refs.length, 2)
  assert.equal(calls[4].args.topic, topic)
  assert.equal(calls[4].args.agent, "reviewer")
  assert.deepEqual(calls[4].args.trail, queries.map((query, i) => ({ query, scope: "public", count: i === 1 ? null : 2 })))
  for (const title of ["Retry policies", "Cost of recovery"]) await report.locator("summary").filter({ hasText: title }).click()
  const quotes = ["Some retries recovered failed tasks.", "Repeated calls raised total cost."]
  assert.deepEqual(await report.locator("mark").allTextContents(), quotes)
  await button("Hide all evidence").click()
  assert.equal(await report.locator("mark:visible").count(), 0)
  await button("Show all evidence").click()
  assert.equal(await report.locator("mark:visible").count(), 2)
  assert.equal(await report.locator(".reading-copy").first().evaluate(el => getComputedStyle(el).fontSize), "17px")
  const original = "https://arxiv.org/abs/2505.00001v1"
  assert.equal(await report.getByRole("link", { name: "Open original source 1" }).getAttribute("href"), original)
  await report.getByText("Search history", { exact: true }).click()
  await report.getByText("service outages · Search failed").waitFor()
  await checkFindingReview(page)
  await report.getByText("Findings", { exact: true }).evaluate(e => e.scrollIntoView({ block: "center" }))
  await page.mouse.move(100, 400)
  await shot("deep-report")
  const saving = page.waitForEvent("download")
  await button("Save Markdown").click()
  const exported = readFileSync(await (await saving).path(), "utf8")
  for (const text of [topic, ...quotes, original, "Search failed", "Proposed experiment"]) assert.ok(exported.includes(text), text)
  assert.doesNotMatch(exported, /UNSELECTED|Unrelated work|RF-018/)
  assert.ok(exported.includes("Reader assessment · Unclear"))

  // Review a draft for a real sample case without committing the proposed change.
  await button("Review change").click()
  const cases = field("Which case should test this change?")
  await page.getByText(/You questioned the evidence behind finding 1/).waitFor()
  const example = cases.locator("option").filter({ hasText: "RF-018 · 1.7" }).first()
  await example.waitFor({ state: "attached" })
  await cases.selectOption(await example.getAttribute("value"))
  const attach = page.getByRole("checkbox", { name: /Save the paper to Library and attach it/ })
  assert.equal(await attach.isChecked(), false)
  await attach.check()
  await button("Open change plan").click()
  const dialog = page.getByRole("dialog", { name: "Plan a change" })
  await dialog.waitFor()
  assert.equal(await field("What to change").innerText(), "Tools")
  assert.equal(await field("Metric").innerText(), "Cost")
  assert.equal(await field("Proposed change").inputValue(), "Compare one retry with the current policy on the same tasks.")
  assert.equal(await field("Target").inputValue(), "Reduce cost without introducing new failures.")
  await dialog.getByText("Retry policies", { exact: true }).waitFor()
  await shot("deep-change")
  await dialog.getByRole("button", { name: "Cancel", exact: true }).click()
  await dialog.waitFor({ state: "detached" })
  assert.equal(linked, "")

  // A review alone runs nothing. Explicitly approve a local sample plan, then
  // record the decision on a comparison that gained a pass but regressed a case.
  await button("Review change").click()
  await example.waitFor({ state: "attached" })
  await cases.selectOption(await example.getAttribute("value"))
  await button("Open change plan").click()
  await dialog.waitFor()
  assert.ok(await dialog.getByRole("checkbox", { name: /Link this plan/ }).isChecked())
  await field("Set a suite goal").check()
  await field("Minimum reduction in cost per pass (%)").fill("10")
  savingPlan = true
  await button("Save change").click()
  const reportLink = page.getByRole("link", { name: "Open research report", exact: true })
  await reportLink.waitFor()
  assert.match(linked, /^[a-f0-9]{32}$/)
  assert.equal(await reportLink.getAttribute("href"), "#/research/report/" + linked)
  await reportLink.click()
  const experiments = page.getByRole("region", { name: "Experiments in this project" })
  await experiments.getByText(/Planned · Reduce cost per pass by at least 10%/).waitFor()
  await experiments.getByRole("link", { name: "Verify change" }).click()
  const verification = page.getByRole("region", { name: "Verify change" })
  await verification.getByText("Blocked", { exact: true }).waitFor()
  await field("Candidate includes this change").check()
  await page.getByRole("radio", { name: "Revise", exact: true }).click()
  const reason = "PRIVATE sample check. Recovery improved but a prior pass failed."
  await field("Reason for decision").fill(reason)
  await button("Save decision").click()
  await page.getByText("Decision saved · Revise").waitFor()
  await page.getByRole("link", { name: "View history" }).click()
  await reportLink.click()
  await experiments.getByText(/Decision · Revise/).waitFor()
  await experiments.getByText("Blocked", { exact: true }).waitFor()
  assert.match(await experiments.innerText(), /6\/8 → 7\/8 passed/)
  assert.match(await experiments.innerText(), /1 regression/)
  assert.equal(await experiments.getByRole("link", { name: "Verify change" }).count(), 0)
  await experiments.getByRole("link", { name: "Investigate RF-012" }).waitFor()
  assert.doesNotMatch(await experiments.innerText(), /were removed/)
  await experiments.getByText("Change and decision notes").click()
  await experiments.getByText(reason).waitFor()
  await experiments.getByText("Change and decision notes").click()
  await experiments.evaluate(e => e.scrollIntoView({ block: "center" }))
  await shot("deep-decision")
  const again = page.waitForEvent("download")
  await button("Save Markdown").click()
  assert.doesNotMatch(readFileSync(await (await again).path(), "utf8"), /PRIVATE|RF-018|6\/8|Decision · Revise/)
  await button("New study").click()
  assert.equal(await field("Study question").inputValue(), "")
  // Questions hold only report IDs. Resolve decision details from the active project,
  // including after a reload, without copying private case data into the shared store.
  await button("Plan agent").filter({ hasText: "Test reviewer" }).waitFor()
  const beforeReload = discoveries
  const question = "How do retry limits affect cost per pass?"
  await tab("Questions")
  await button("New question").click()
  await page.getByRole("dialog", { name: "New question" }).getByLabel("Research question").fill(question)
  await button("Create question").click()
  await page.getByRole("heading", { name: question }).waitFor()
  await button("Link report").click()
  const picker = page.getByRole("dialog", { name: "Link report" })
  await picker.getByText(topic, { exact: true }).waitFor()
  const linking = page.waitForResponse("**/api/link_research_report")
  await picker.getByRole("button", { name: "Link", exact: true }).click()
  const association = await linking
  const savedQuestion = await association.json()
  assert.deepEqual(association.request().postDataJSON(), { id: savedQuestion.id, report_id: linked, linked: true })
  assert.deepEqual(savedQuestion.reportIds, [linked])
  assert.doesNotMatch(JSON.stringify(savedQuestion), /PRIVATE|RF-018|RF-012|Revise|Investigate/)
  const history = page.getByRole("region", { name: "Reports and experiments" })
  await history.getByText(/Decision · Revise/).waitFor()
  await history.getByRole("link", { name: "Investigate RF-012" }).waitFor()
  await history.getByRole("button", { name: "Open report" }).click()
  await report.getByText("Retries can recover tasks at a cost.").waitFor()
  await page.reload()
  await tab("Questions · 1")
  await page.getByRole("heading", { name: question }).waitFor()
  await history.getByText("Blocked", { exact: true }).waitFor()
  assert.match(await history.innerText(), /6\/8 → 7\/8 passed/)
  assert.match(await history.innerText(), /1 regression/)
  await shot("question-history")
  await history.getByText("Change and decision notes").click()
  await history.getByText(reason).waitFor()
  const unlinking = page.waitForResponse("**/api/link_research_report")
  await history.getByRole("button", { name: "Unlink report" }).click()
  const unlinked = await unlinking
  assert.deepEqual(unlinked.request().postDataJSON(), { id: savedQuestion.id, report_id: linked, linked: false })
  assert.deepEqual((await unlinked.json()).reportIds, [])
  await history.getByRole("button", { name: "Link report", exact: true }).waitFor()
  assert.equal(await experiments.count(), 0)
  assert.equal(discoveries, beforeReload)
  assert.equal(calls.length, 5, "linking local reports must not start searches or agent work")
  await tab("Deep research")
  await page.getByText("Saved drafts · 1").click()
  await button(topic).click()
  await select("Retry policies").waitFor()
  assert.equal(await field("Study question").inputValue(), topic)
  assert.equal(await field("Search terms 3").inputValue(), "task cost")
  assert.ok(await select("Retry policies").isChecked())
  assert.ok(await select("Cost of recovery").isChecked())
  assert.equal(await select("Unrelated work").count(), 0)
  await button("Delete draft " + topic).click()
  await button("Delete draft").click()
  await page.getByText("Saved drafts · 1").waitFor({ state: "detached" })
  await page.getByRole("button", { name: /Can fewer retries lower cost/ }).click()
  await report.getByText("The studies use different tasks.").waitFor()
  assert.equal(await report.getByRole("combobox", { name: "Your review of finding 1" }).inputValue(), "unclear")
  await experiments.getByText(/Decision · Revise/).waitFor()
  assert.deepEqual(await report.locator("mark").allTextContents(), quotes)
  assert.equal(calls.length, 5)
  await report.locator("summary").filter({ hasText: "Cost of recovery" }).click()
  await report.getByRole("button", { name: "Read paper", exact: true }).click()
  await page.getByRole("heading", { name: "Cost of recovery", exact: true }).waitFor()
  await button("Back").click()
  await button("Review follow-up").click()
  assert.equal(await field("Search terms 1").inputValue(), "retry regressions")
  assert.equal(await select("Retry policies").isChecked(), true)
  assert.equal(calls.length, 5)
  await button("Search papers").click()
  await select("Testing retries").waitFor()
  assert.deepEqual(calls.slice(5), [{ name: "research_sources", args: { scope: "public", query: "retry regressions" } }])
  await button("Review sources").click()
  await button("Choose an agent").waitFor()
  assert.equal(discoveries, beforeReload, "manual follow-up and source review must not probe providers")
  await button("Back to sources").click()
  await button("Use reviewer").click()
  await button("Plan agent").filter({ hasText: "Test reviewer" }).waitFor()
  assert.equal(discoveries, beforeReload + 1)
  assert.equal(calls.length, 6)

  await field("Study question").fill("Is the evidence sufficient?")
  await button("Review sources").click()
  await button("Create report").click()
  await button("Review suggested search").click()
  assert.equal(await field("Search terms 1").inputValue(), "agent baseline")
  assert.equal(calls.length, 7, "abstaining cannot trigger a search")
  assert.equal(calls[6].args.previous_id, linked)
  await field("Study question").fill("Which cases regressed?")
  await select("Testing retries").check()
  await button("Review sources").click()
  await button("Create report").click()
  await report.waitFor()
  assert.equal(calls[7].args.previous_id, linked)
  assert.equal(calls[7].args.trail.length, 1)
  assert.equal(await experiments.count(), 0)
  assert.equal(await report.getByRole("combobox", { name: "Your review of finding 1" }).inputValue(), "")
  await page.getByText("Compare with previous report").click()
  await page.getByText("Added · Testing retries").waitFor()
  await shot("deep-follow-up")
  await button("Open previous report").click()
  await experiments.getByText(/Decision · Revise/).waitFor()
  assert.equal(calls.length, 8)

  // A change of context must not reuse the last question or search terms.
  for (const [stage, query, goal] of [
    ["Evaluate", "agent evaluation", /compare task success/],
    ["Diagnose", "agent failure analysis", /isolate the cause/],
  ]) {
    await page.locator("aside").getByRole("link", { name: stage, exact: true }).click()
    await button("Research").click()
    await field("Paper search").waitFor()
    await tab("Deep research")
    assert.equal(await field("Search terms 1").inputValue(), query)
    assert.match(await field("Study question").inputValue(), goal)
    assert.equal(await select("Retry policies").count(), 0)
  }
  const savedReport = page.getByRole("button", { name: /Can fewer retries lower cost/ })
  await savedReport.click()
  await button("Delete report").click()
  await button("Cancel").click()
  await report.waitFor()
  await button("Delete report").click()
  await button("Delete").click()
  await savedReport.waitFor({ state: "detached" })
  await page.getByRole("button", { name: /Which cases regressed/ }).click()
  await page.getByText("The previous report is no longer available.").waitFor()
  await report.waitFor()
  await button("Back to research").click()
  await page.getByRole("radio", { name: "My library", exact: true }).click()
  await field("Search terms 1").fill("")
  await button("Search library").click()
  await select("Retry policies").waitFor()
  assert.equal(await select("Cost of recovery").count(), 0)
  assert.deepEqual(calls.slice(8), [{ name: "research_sources", args: { scope: "library", query: "" } }])
  // Hold the first response until Stop has been clicked. No second search should start.
  await field("Search terms 1").fill("retry")
  await button("Add search").click()
  await field("Search terms 2").fill("should be skipped")
  let resume
  const held = new Promise(resolve => { resume = resolve })
  await page.route("**/api/research_sources", async route => {
    await held
    await route.fallback()
  })
  await button("Search library").click()
  await button("Stop after this search").click()
  resume()
  await button("Stopping…").waitFor({ state: "detached" })
  await page.getByText("Search history · 2 of 24").waitFor()
  assert.deepEqual(calls.slice(9), [{ name: "research_sources", args: { scope: "library", query: "retry" } }])
  await checkStudyRetry(page)
  await button("New study").click()
  await tab("Library · 1")
  await button("Add to study · Retry policies").click()
  await select("Retry policies").waitFor()
  assert.ok(await select("Retry policies").isChecked())
  await tab("Library · 1")
  await button("Add to study · Retry policies").click()
  await select("Retry policies").waitFor()
  assert.equal(await select("Retry policies").count(), 1)
  assert.equal(calls.length, 11)

  // A study opened from the reader must keep the reader tab intact, ask before
  // replacing a draft, and resolve the source locally without searching or sending.
  await field("Study question").fill("Keep this draft")
  await page.locator("summary").filter({ hasText: "Retry policies" }).click()
  await button("Read paper").click()
  await button("Ask agent").click()
  const assistant = page.getByRole("complementary", { name: "Reading assistant" })
  await assistant.getByRole("button", { name: "Investigate" }).click()
  const investigation = assistant.getByRole("textbox", { name: "Research question", exact: true })
  assert.match(await investigation.inputValue(), /Retry policies/)
  const compare = "Which works confirm or contradict the retry policy?"
  await investigation.fill(compare)
  const searchTerms = assistant.getByRole("textbox", { name: "Search terms", exact: true })
  await searchTerms.fill("Retry pol")
  await searchTerms.press("Tab")
  assert.equal(await searchTerms.inputValue(), "Retry policies")
  await searchTerms.fill("retry rates")
  await button("Open Deep research").click()
  await button("Keep current study").click()
  assert.equal(await field("Study question").inputValue(), "Keep this draft")
  assert.ok(await select("Retry policies").isChecked())
  await tab("Retry policies")
  await investigation.waitFor()
  assert.equal(await investigation.inputValue(), compare)
  await button("Open Deep research").click()
  await button("Start new study").click()
  await page.locator("summary").filter({ hasText: "From reader" }).waitFor()
  assert.equal(await field("Study question").inputValue(), compare)
  assert.equal(await field("Search terms 1").inputValue(), "retry rates")
  assert.ok(await select("Retry policies").isChecked())
  assert.ok(await button("Search papers").isEnabled())
  // The same action is available in a library preview, with no draft to replace.
  await button("New study").click()
  await tab("Library · 1")
  const preview = page.getByRole("region", { name: "Source preview" })
  await preview.getByRole("button", { name: "Ask agent" }).click()
  await preview.getByRole("button", { name: "Investigate" }).click()
  await preview.getByRole("button", { name: "Open Deep research" }).click()
  await page.locator("summary").filter({ hasText: "From reader" }).waitFor()
  assert.ok(await select("Retry policies").isChecked())
  assert.equal(await field("Search terms 1").inputValue(), "Retry policies")
  assert.ok(calls.slice(11).every(({ name, args }) => name === "research_sources" && args.scope === "library" && !args.query))
  assert.deepEqual(errors, [])
  console.log("Deep research passed (offline): approval, partial search, revisions, reader, citations, drafts, reader verdicts, question history, comparison, regression, decision and follow-up")
} catch (e) {
  if (page) console.error((await page.locator("body").innerText()).slice(0, 1600))
  throw e
} finally {
  await browser?.close()
  if (server.exitCode === null && server.pid) {
    const end = new Promise(resolve => server.once("exit", resolve))
    server.kill("SIGINT")
    await end
  }
  rmSync(place, { recursive: true, force: true })
}
