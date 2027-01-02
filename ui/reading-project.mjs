// End-to-end checks with a local blog, regression cases, a loopback model and a synthetic completed job.
import assert from "node:assert/strict"
import { execFileSync, spawn } from "node:child_process"
import { mkdirSync, mkdtempSync, readFileSync, realpathSync, rmSync, writeFileSync } from "node:fs"
import { tmpdir } from "node:os"
import { join } from "node:path"
import { fileURLToPath } from "node:url"
import { chromium } from "playwright"
import { checkReadingRetry } from "./reading-retry-check.mjs"
import { checkReadingInference, inferenceSetup } from "./reading-inference-check.mjs"
import { checkReadingLoop } from "./reading-loop-check.mjs"
import { checkReadingReuse, reuseSetup } from "./reading-reuse-check.mjs"
import { checkReadingTraining, trainingSetup } from "./reading-training-check.mjs"

const root = fileURLToPath(new URL("../", import.meta.url))
const home = realpathSync(mkdtempSync(join(tmpdir(), "bluefold-reading-project-")))
const log = join(home, "reviews.jsonl")
writeFileSync(log, "")
const reviews = () => readFileSync(log, "utf8").split("\n").filter(Boolean).map(line => JSON.parse(line))
const screens = process.argv[2]
if (screens) mkdirSync(screens, { recursive: true })
const env = { PATH: "/usr/bin:/bin", HOME: home, BLUEFOLD_HOME: join(home, ".bluefold"), UV_OFFLINE: "1", PYTHONPATH: root }
const backend = spawn(join(root, ".venv/bin/python"), ["-B", "-c", `
from bluefold import agents, api, blogs, paper_sources, server
from pathlib import Path
import sys, json

# Keep discovery and opt-in reviews entirely inside this temporary server.
def ask(agent, prompt, schema, **options):
    with open(Path.home() / "reviews.jsonl", "a") as stream:
        print(json.dumps(dict(agent=agent, prompt=prompt)), file=stream)
    assert agent == "codex" and options["use"] == "research"
    if "recommend" in schema["properties"]:
        evidence = json.loads(prompt.split("\\n\\n", 1)[1])
        if evidence["lane"] == "training":
            assert "private input" not in prompt and "run-0001" not in prompt
            return {"answer": dict(recommend=False, value=evidence["value"], reason="Check the practice set first.",
                risk="A shorter budget could lose passes.", check="Preserve all previous passes.")}
        return {"answer": dict(recommend=True, value=0, reason="Test immediate fallback.",
            risk="A useful retry may be lost.", check="Replay every previously passing case.")}
    assert set(schema["properties"]) == {"interpretation", "nextTest"}
    return {"answer": dict(interpretation="Both loads preserved every pass.",
        nextTest="Repeat the pair and check tail latency.")}

agents.ask = ask
agents.look = lambda key: agents.shown(key, agents.known(key), "program", offline=False)
agents.listing = lambda: [agents.look("codex")]
api.agent_choices = lambda **kwargs: None
api.set_agent_preference("codex")
source = Path.home() / "source"
source.mkdir()
(source / "settings.py").write_text("MAX_RETRIES = 2\\n")
(source / "serving.toml").write_text("concurrency = 1\\n# private serving notes\\n")
${trainingSetup}
${reuseSetup}
${inferenceSetup}
project = api.make_project("Reading tests")["folder"]
script = Path(api.__file__).resolve().parent.parent / "examples/harness_workflow/refund.py"
workflows = Path.home() / ".bluefold" / "workflows.json"
workflows.parent.mkdir(exist_ok=True)
workflows.write_text(json.dumps({"test":dict(name="Refund",command=[sys.executable,"-I",str(script)],harness=True)}))
api.example_traces(project)
setup_reading_reuse(project)
setup_reading_training(project)
setup_inference(project)
paper_sources.daily = lambda: []
blogs.fetch = lambda: ([dict(title="Recovering from tool failures", url="https://lab.example/1", source="Systems",
    published="2026-01-01", summary="Test recovery in production.", topics=["agents"])], [])
blogs.page = lambda *args: """<html><body><article><h1>Recovering from tool failures</h1>
<p>When an agent calls an external service, a successful response may confirm only that the request arrived. It does not always mean the action has finished.</p>
<h2>Test each change separately</h2>
<p>Limit tool retries after a timeout.</p>
<p>Verify each answer against trusted evidence.</p>
<p>Measure throughput at higher request concurrency.</p>
<p>Reduce training steps to save compute.</p>
<p>Measure reliability on the same set of problems before and after the change. Keep track of failures alongside successful requests.</p>
</article></body></html>"""
post = api.refresh_reading_list()["posts"][0]
api.save_post(post["id"])
(Path.home() / "saved-post").write_text(post["id"])
api.save_research_question("How can we reduce failures?", excerpt=dict(kind="post", sourceId=post["id"], title=post["title"],
    url=post["url"], mode="summary", quote=post["summary"], context="Private surrounding text", section="Summary", page=None))
server.serve(port=0, browser=False)
`], { cwd: home, env, stdio: ["ignore", "pipe", "inherit"] })
let browser, page
try {
  const address = await new Promise((resolve, reject) => {
    let text = ""
    backend.stdout.on("data", data => {
      text += data
      const found = text.match(/open at (http:\S+)/)
      if (found) resolve(found[1])
    })
    backend.on("error", reject)
    backend.on("exit", () => reject(Error("Test server exited")))
  })
  const errors = []
  browser = await chromium.launch()
  page = await browser.newPage({ viewport: { width: 1250, height: 850 }, colorScheme: "dark" })
  page.setDefaultTimeout(10000)
  page.on("pageerror", error => errors.push(error.message))
  await page.route("**/*", route => {
    if (/\/api\/(start_team|team_refine)$/.test(route.request().url())) {
      errors.push("Planning called a provider without approval")
      return route.abort()
    }
    if (new URL(route.request().url()).origin === new URL(address).origin) return route.continue()
    errors.push("Unexpected request outside Yoomi")
    return route.abort()
  })
  const shot = async name => {
    assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), name)
    if (screens) await page.screenshot({ path: join(screens, name + ".png"), animations: "disabled" })
  }
  await page.goto(address + "#/research")
  await page.getByRole("tab", { name: "Inbox" }).click()
  await page.getByRole("button", { name: /^Recovering from tool failures/ }).click()
  await page.getByRole("button", { name: "Open reader", exact: true }).click()
  await checkReadingRetry(page, shot, reviews)
  await checkReadingInference(page, shot, reviews)
  await checkReadingLoop(page, shot)
  await checkReadingTraining(page, shot)
  await page.getByRole("button", { name: "Back", exact: true }).click()
  await page.getByRole("tab", { name: "Questions" }).click()
  const evidence = page.getByRole("region", { name: "Evidence", exact: true })
  await evidence.getByRole("button", { name: "Try in project" }).click()
  const dialog = page.getByRole("dialog", { name: "Try in project" })
  await dialog.getByText("Test recovery in production.").waitFor()
  await dialog.getByRole("radio", { name: "Post-training" }).click()
  // The summary has no training direction. Use the conservative baseline-only suggestion.
  await dialog.getByText("Training steps · 120 → 90").waitFor()
  await dialog.getByRole("radio", { name: "Inference" }).click()
  await dialog.getByText("Concurrent requests · 1 → 2").waitFor()
  await dialog.getByRole("radio", { name: "Agent" }).click()
  await dialog.getByLabel("Failed case", { exact: true }).waitFor()
  assert.doesNotMatch(await dialog.innerText(), /Private surrounding text|From this passage/)
  await page.keyboard.press("Escape")
  await dialog.waitFor({ state: "hidden" })
  await page.goto(address + "#/experiments")
  await checkReadingReuse(page, shot)
  await page.getByRole("button", { name: "Find research", exact: true }).click()
  const matches = page.getByRole("dialog", { name: "Find research" })
  const result = matches.getByRole("combobox", { name: "Project result" })
  await result.waitFor()
  const choices = await result.locator("option").evaluateAll(items => items.map(item => item.value))
  const failure = choices.find(value => value.startsWith("agent/"))
  assert.ok(failure)
  await result.selectOption(failure)
  await matches.getByText("Verify each answer against trusted evidence.").waitFor()
  await matches.getByRole("button", { name: "Try in project" }).click()
  await dialog.getByText("RF-014 · 1.7", { exact: true }).waitFor()
  await page.keyboard.press("Escape")
  await dialog.waitFor({ state: "hidden" })
  await page.getByRole("button", { name: "Find research", exact: true }).click()
  await result.waitFor()
  const benchmark = choices.filter(value => value.startsWith("inference/")).at(-1)
  assert.ok(benchmark)
  await result.selectOption(choices.find(value => value.startsWith("training/")))
  await matches.getByText("Reduce training steps to save compute.").waitFor()
  await result.selectOption(benchmark)
  await matches.getByText("Measure throughput at higher request concurrency.").waitFor()
  await shot("reading-recommendations")
  await page.setViewportSize({ width: 390, height: 800 })
  await shot("reading-recommendations-390")
  assert.ok(await matches.evaluate(el => el.scrollWidth <= el.clientWidth))
  await matches.getByRole("button", { name: "Try in project" }).click()
  assert.equal(await dialog.getByRole("combobox", { name: "Baseline benchmark" }).inputValue(), benchmark.split("/")[1])
  await page.setViewportSize({ width: 1250, height: 850 })
  await dialog.locator("summary").filter({ hasText: "Project fit and cost" }).click()
  await dialog.getByLabel("Source folder", { exact: true }).fill("~/source")
  await dialog.getByRole("button", { name: "List files" }).click()
  await dialog.getByRole("combobox", { name: "Source file" }).selectOption("serving.toml")
  await dialog.getByRole("button", { name: "Review in Code" }).click()
  assert.doesNotMatch(await dialog.innerText(), /private serving notes/)
  await dialog.getByRole("button", { name: "Open Code task" }).click()
  await dialog.waitFor({ state: "hidden" })
  await page.getByRole("button", { name: "Remove serving.toml" }).waitFor()
  const instruction = await page.getByRole("textbox", { name: "Describe a change" }).inputValue()
  assert.match(instruction, /concurrency is still 1/)
  assert.doesNotMatch(instruction, /private serving notes|Measure throughput|Recovering from tool failures/)
  await shot("reading-code-review")
  // Open a saved source by its local evidence route, then move the selected
  // passage into an editable team goal without a provider call or URL payload.
  const postId = readFileSync(join(home, "saved-post"), "utf8")
  await page.goto(address + "#/research/post/" + encodeURIComponent(postId))
  const passage = page.locator(".post").getByText("Measure throughput at higher request concurrency.", { exact: true })
  const full = page.getByRole("button", { name: "Read full post" })
  await full.or(passage).first().waitFor()
  if (await full.isVisible()) await full.click()
  const assistant = page.getByRole("complementary", { name: "Reading assistant" })
  const tool = name => assistant.getByRole("button", { name, exact: true })
  await page.getByRole("button", { name: "Ask agent", exact: true }).click()
  await assistant.getByRole("textbox", { name: "Ask a question" }).fill("Private draft")
  await tool("Apply to project").click()
  await assistant.getByRole("radio", { name: "Inference", exact: true }).click()
  await assistant.getByLabel("Project goal").fill("Compare request latency without a quality loss.")
  await shot("reading-apply")
  await tool("Compare request concurrency").click()
  await dialog.getByRole("radio", { name: "Inference", checked: true }).waitFor()
  await page.keyboard.press("Escape")
  await dialog.waitFor({ state: "hidden" })
  await tool("Reproduce").click()
  await assistant.getByRole("spinbutton").fill("12")
  await assistant.getByLabel("Result to reproduce").fill("Check the reported gain at matched load.")
  await shot("reading-reproduce")
  await tool("Plan with team").click()
  await page.waitForURL(/#\/team$/)
  const brief = await page.getByRole("textbox", { name: "Goal", exact: true }).inputValue()
  assert.match(brief, /reported gain at matched load/)
  assert.match(brief, /12 minutes/)
  assert.match(brief, /Recovering from tool failures/)
  assert.doesNotMatch(brief, /Private|lab\.example|Compare request latency/)
  await page.goto(address + "#/research/post/" + encodeURIComponent(postId))
  await full.or(passage).first().waitFor()
  if (await full.isVisible()) await full.click()
  if (!await assistant.isVisible()) await page.getByRole("button", { name: "Ask agent", exact: true }).click()
  await tool("Apply to project").click()
  await assistant.getByRole("radio", { name: "Inference", exact: true }).click()
  await tool("Open in Code").click()
  const codeDraft = page.getByRole("textbox", { name: "Describe a change" })
  await codeDraft.waitFor()
  assert.match(await codeDraft.inputValue(), /Draft a minimal diff/)
  assert.match(await codeDraft.inputValue(), /Recovering from tool failures/)
  assert.doesNotMatch(await codeDraft.inputValue(), /Private|lab\.example|reported gain at matched load/)
  await page.goto(address + "#/research/post/" + encodeURIComponent(postId))
  await page.reload()
  await full.or(passage).first().waitFor()
  if (await full.isVisible()) await full.click()
  await passage.selectText()
  await assistant.getByText("Measure throughput at higher request concurrency.", { exact: true }).waitFor()
  await assistant.getByRole("textbox").fill("Private draft")
  await assistant.getByRole("button", { name: "Plan with team" }).click()
  await page.waitForURL(/#\/team$/)
  await page.getByRole("radio", { name: "Inference", exact: true, checked: true }).waitFor()
  const teamGoal = await page.getByRole("textbox", { name: "Goal", exact: true }).inputValue()
  assert.match(teamGoal, /Measure throughput at higher request concurrency/)
  assert.doesNotMatch(teamGoal, /Private|lab\.example|Verify each answer/)
  await shot("reading-team-handoff")
  const repo = join(home, "serving-repo")
  mkdirSync(repo)
  const git = (...args) => execFileSync("git", args, { cwd: repo, env })
  git("init", "-q")
  writeFileSync(join(repo, "inference.py"), "CONCURRENCY = 1\n")
  git("add", "inference.py")
  git("-c", "user.email=test@example.org", "-c", "user.name=Test", "commit", "-qm", "Baseline")
  await page.getByRole("textbox", { name: "Source folder", exact: true }).fill(repo)
  await page.getByRole("button", { name: "Plan with Yoomi" }).click()
  const sources = page.locator("details").filter({ has: page.getByText(/Project evidence/) })
  await sources.getByRole("checkbox", { name: "Include evidence Recovering from tool failures", checked: true }).waitFor()
  assert.equal(await sources.getByRole("checkbox", { checked: true }).count(), 1)
  await sources.getByText("Preview context", { exact: true }).first().click()
  await sources.getByText(/Test recovery in production\./).waitFor()
  assert.doesNotMatch(await sources.innerText(), /Private|lab\.example|Verify each answer/)
  await shot("reading-team-evidence")
  assert.equal(reviews().length, 3, "Only the three approved reviews should reach the agent")
  assert.deepEqual(errors, [])
  console.log("Passed local recommendations, approved agent reviews, setting diffs, experiment budgets, reading links, history and method reuse.")
} catch (error) {
  if (page) console.error((await page.locator("body").innerText()).slice(-1500))
  throw error
} finally {
  await browser?.close()
  if (backend.exitCode === null && backend.pid) {
    const end = new Promise(resolve => backend.once("exit", resolve))
    backend.kill("SIGINT")
    await end
  }
  rmSync(home, { recursive:true, force:true })
}
