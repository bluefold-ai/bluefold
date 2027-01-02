// Bundled window by default, or --preview after checks/preview.py. Only the model and papers are synthetic.
import assert from "node:assert/strict"
import { spawn } from "node:child_process"
import { existsSync, mkdirSync, mkdtempSync, readFileSync, realpathSync, renameSync, rmSync, writeFileSync } from "node:fs"
import { tmpdir } from "node:os"
import { join } from "node:path"
import { fileURLToPath } from "node:url"
import { chromium } from "playwright"

const root = fileURLToPath(new URL("../", import.meta.url))
const place = realpathSync(mkdtempSync(join(tmpdir(), "yoomi-research-investigation-")))
const env = { HOME: place, BLUEFOLD_HOME: join(place, ".bluefold"), PATH: "/usr/bin:/bin", UV_OFFLINE: "1" }
const python = join(root, ".venv/bin/python")
const program = join(place, "review.py")
const log = join(place, "turns.jsonl")
const turns = () => existsSync(log) ? readFileSync(log, "utf8").trim().split("\n").map(line => JSON.parse(line)) : []
mkdirSync(env.BLUEFOLD_HOME)
writeFileSync(join(env.BLUEFOLD_HOME, "agent-preference.json"), JSON.stringify({ agent: "reviewer" }))
writeFileSync(join(env.BLUEFOLD_HOME, "agents.json"), JSON.stringify({
  reviewer: { name: "Local reviewer", command: [python, "-I", program] },
}))
// A provider subprocess must see the result of each read before it can cite either passage.
writeFileSync(program, String.raw`import json, sys, time
from pathlib import Path
request = sys.stdin.read().split("\n\nReply with one JSON object")[0]
observation = json.loads(request.split("\n\n")[-1])
with Path(__file__).with_name("turns.jsonl").open("a") as f:
    print(json.dumps(observation), file=f)
assert not any(item in request for item in ("PRIVATE", "2601.", "arxiv.org"))
evidence = observation["evidence"]
if observation["question"].startswith("Stop") and evidence:
    Path(__file__).with_name("waiting").touch()
    time.sleep(30)
unread = [s["id"] for s in observation["sources"] if s["id"] not in evidence]
if unread:
    action = dict(action="read_passage", passage=unread[0], purpose="Check latency in " + unread[0] + ".",
                  findings=[], limitations=[])
else:
    citations = [dict(id=key, quote=evidence[key]["text"]) for key in sorted(evidence)]
    finding = dict(kind="conflict", claim="Latency changed in opposite directions.", evidence=citations)
    action = dict(action="finish", passage="", purpose="", findings=[finding], limitations=["Tool sets differ."])
print(json.dumps(action))
`)

const titles = ["Retry limits in tool calling", "Recovering from timeouts"]
const quotes = ["One extra retry raised median latency by 20 ms.", "One extra retry reduced median latency by 40 ms."]
const question = "How did another retry affect response time?"
const rows = titles.map((title, i) => [title, quotes[i]])
const fixture = String.raw`
import json, sys
from pathlib import Path
from bluefold import api, blogs, paper_reader, paper_sources, papers, server
target = dict(agent="reviewer", model=None, effort=None, account=None)
api.set_agent_routing([dict(target=target, tasks=["research"])], automatic=True)

def offline(*args, **kwargs):
    raise AssertionError("Unexpected network request")
blogs._get = paper_sources._read = paper_reader.fetch_pdf = offline
for i, (title, text) in enumerate(json.loads(sys.argv[1]), 1):
    ident = f"2601.0000{i}v1"
    paper = dict(id=ident, title=title, abstract="An empirical study of retries.", authors=["Test author"],
                 source="arXiv", published="2026-01-02", url="https://arxiv.org/abs/" + ident)
    api.save_papers([papers._preview(paper)["ref"]])
    paper_reader.fetch_text = lambda _: [dict(heading="Results", paragraphs=[text, "PRIVATE unselected text"])]
    api.download_paper(ident)
    api.update_paper(ident, api.paper_library()[0]["revision"], "PRIVATE vaultOnly", False)
paper_reader.fetch_text = offline
if sys.argv[2]:
    server.WEB = Path(sys.argv[2])
server.serve(None, 0, False)`
const windowPath = process.argv.includes("--preview") ? join(root, "dist/merge-cache/window") : ""
const backend = spawn(python, ["-c", fixture, JSON.stringify(rows), windowPath], { cwd: place, env })
backend.stderr.pipe(process.stderr)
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
  page = await browser.newPage({ viewport: { width: 1250, height: 850 }, reducedMotion: "reduce" })
  page.setDefaultTimeout(15000)
  const errors = [], starts = []
  page.on("pageerror", error => errors.push(error.message))
  page.on("response", response => { if (response.status() >= 400) errors.push(new URL(response.url()).pathname) })
  await page.route("**/*", route => {
    const request = route.request(), url = new URL(request.url()), method = url.pathname.slice(5)
    if (url.origin !== new URL(address).origin || [
      "ask_home_agent", "research_answer", "start_agent_run", "refresh_reading_list",
      "download_pdf", "download_paper", "lookup_paper", "search_papers",
    ].includes(method)) {
      errors.push("Unexpected request to " + url.pathname)
      return route.abort()
    }
    // Restrict discovery to this fixture so it cannot probe other programs or local servers.
    if (method === "agents") return route.continue({ postData: JSON.stringify({ agent: "reviewer" }) })
    if (method === "start_research_run") starts.push(request.postDataJSON())
    return route.continue()
  })
  const role = (kind, name) => page.getByRole(kind, { name, exact: true })
  const button = name => role("button", name)
  const compare = role("region", "Compare evidence")
  const dialog = role("dialog", "Research investigation")
  const history = role("dialog", "Research investigations")
  const consent = dialog.getByRole("checkbox")
  const start = button("Start investigation")
  const checks = dialog.getByRole("list", { name: "Investigation checks" }).getByRole("listitem")
  const answer = dialog.getByRole("article", { name: "Cited answer" })

  async function openSearch() {
    await page.locator("aside").getByRole("link", { name: "Research", exact: true }).click()
    await role("tab", "Library · 2").waitFor()
    await role("tab", "Search & compare").click()
    await compare.waitFor()
  }
  async function selectPassages(topic) {
    await page.getByLabel("Search full text", { exact: true }).fill("latency")
    await button("Search locally").click()
    for (const title of titles) await button("Compare · " + title).click()
    assert.deepEqual(await compare.locator("blockquote").allTextContents(), quotes)
    await page.getByLabel("Ask across sources").fill(topic)
    await button("Choose comparison agent").click()
    await button("Comparison agent").filter({ hasText: "Local reviewer" }).waitFor()
  }
  async function preview() {
    const [response] = await Promise.all([page.waitForResponse("**/api/preview_research_run"), button("Investigate").click()])
    assert.ok(response.ok())
    await consent.waitFor()
    assert.ok(!await consent.isChecked() && await start.isDisabled())
    assert.deepEqual(await dialog.locator("blockquote").allTextContents(), quotes)
    assert.match(await dialog.innerText(), /Up to 6 model requests · 5 passage reads/)
    assert.match(await dialog.innerText(), /Local reviewer · Agent program/)
    assert.match(await dialog.innerText(), /Total cost is unknown/)
    assert.doesNotMatch(await dialog.innerText(), /PRIVATE/)
    return response.json()
  }
  async function approve() {
    await consent.check()
    await start.click()
  }
  async function reopen() {
    await button("Investigations · 1").click()
    await history.getByText(question, { exact: true }).click()
    await dialog.getByText("Investigation complete", { exact: true }).waitFor()
    await answer.getByText("Conflicting evidence", { exact: true }).waitFor()
    assert.deepEqual(await answer.locator("blockquote").allTextContents(), quotes)
  }

  await page.goto(address)
  await openSearch()
  await selectPassages(question)
  // An ordinary one-shot preview and an abandoned investigation never authorize a run.
  await button("Preview question").click()
  await button("Send selected passages").waitFor()
  await button("Back").click()
  // The backend may resolve a different provider than the picker last saw.
  const settings = join(env.BLUEFOLD_HOME, "agents.json")
  const original = readFileSync(settings, "utf8")
  // Concurrent model discovery must see one complete configuration or the other.
  function replaceSettings(value) {
    writeFileSync(settings + ".new", value)
    renameSync(settings + ".new", settings)
  }
  replaceSettings(original.replace("Local reviewer", "Another reviewer"))
  await button("Investigate").click()
  await dialog.getByText(/The recipient changed/).waitFor()
  assert.equal(await consent.count(), 0)
  await dialog.getByRole("button", { name: "Close", exact: true }).click()
  replaceSettings(original)
  await preview()
  await consent.check()
  await button("Back to editing").click()
  const packet = await preview()
  assert.deepEqual(packet.snapshot.passages.map(p => p.text), quotes)
  assert.deepEqual([starts.length, turns().length], [0, 0])
  await approve()
  await dialog.getByText("Investigation complete", { exact: true }).waitFor()
  await answer.getByText("Latency changed in opposite directions.", { exact: true }).waitFor()
  await answer.getByText("Tool sets differ.", { exact: true }).waitFor()
  assert.deepEqual(await answer.locator("blockquote").allTextContents(), quotes)
  assert.equal(starts.length, 1)
  assert.equal(starts[0].id, packet.id)
  assert.equal(starts[0].stamp, packet.stamp)
  assert.equal(starts[0]._route, "research")
  assert.ok(starts[0].approved && starts[0].agent === "reviewer" && starts[0].topic === question)
  const observations = turns()
  assert.deepEqual(observations.map(t => Object.keys(t.evidence).sort()), [[], ["P1"], ["P1", "P2"]])
  assert.ok(observations.every(t => t.question === question))
  assert.deepEqual(observations[0].sources, titles.map((title, i) => ({ id: "P" + (i + 1), title, work: "W" + (i + 1) })))
  assert.equal(await checks.count(), 2)
  for (const [i, title] of titles.entries()) {
    const id = "P" + (i + 1), text = quotes[i], check = checks.nth(i)
    assert.ok(observations.slice(0, i + 1).every(t => !JSON.stringify(t).includes(text)))
    assert.deepEqual(observations[i + 1].evidence[id], { id, title, text })
    assert.ok((await check.innerText()).includes("Check latency in " + id + "."))
    await check.getByText("View evidence · " + id, { exact: true }).click()
    assert.equal(await check.locator("blockquote").innerText(), text)
  }
  await dialog.getByText("Run activity", { exact: true }).click()
  await dialog.getByText("Request 3 · done", { exact: true }).waitFor()

  // Open a verified quote in the local reader, then reload from persisted investigation history.
  await button("P2 · " + titles[1]).click()
  await dialog.waitFor({ state: "hidden" })
  await page.waitForFunction(text => [...(CSS.highlights.get("bluefold-evidence") ?? [])][0]?.toString().includes(text), quotes[1])
  await page.reload()
  await openSearch()
  await reopen()
  await page.setViewportSize({ width: 390, height: 844 })
  assert.ok(await dialog.evaluate(el => el.scrollWidth <= el.clientWidth && el.getBoundingClientRect().right <= innerWidth))
  await button("Done").click()
  assert.deepEqual([starts.length, turns().length], [1, 3])

  const secondQuestion = "Stop after one read."
  await selectPassages(secondQuestion)
  await preview()
  await approve()
  await checks.first().waitFor()
  // The checkpoint may appear before the next request is actually in flight.
  await page.exposeFunction("providerWaiting", () => existsSync(join(place, "waiting")))
  await page.waitForFunction(() => window.providerWaiting(), undefined, { polling: 100 })
  await dialog.getByRole("button", { name: "Close", exact: true }).click()
  await button("Investigations · 2").waitFor()
  assert.ok(await button("Investigate").isDisabled())
  await button("Investigations · 2").click()
  await history.getByText(secondQuestion, { exact: true }).click()
  await checks.first().waitFor()
  await button("Stop investigation").click()
  await dialog.getByText("Investigation stopped", { exact: true }).waitFor()
  assert.equal(await answer.count(), 0)
  await button("Delete investigation").click()
  await button("Delete").click()
  await dialog.waitFor({ state: "hidden" })
  await reopen()
  assert.equal(starts.length, 2)
  assert.deepEqual(turns().slice(3).map(t => Object.keys(t.evidence)), [[], ["P1"]])
  assert.deepEqual(errors, [])
  console.log("Research investigation consent, passage feedback, citations, history, stop and deletion passed.")
} catch (error) {
  if (page && !page.isClosed()) console.error((await page.locator("body").innerText()).slice(-1500))
  throw error
} finally {
  await browser?.close()
  if (backend.exitCode === null && backend.pid) {
    const end = new Promise(resolve => backend.once("exit", resolve))
    backend.kill("SIGINT")
    await end
  }
  rmSync(place, { recursive: true, force: true })
}
