// Run after npm run build. Exercise the local service with synthetic saved answers. No model or trainer.
import assert from "node:assert/strict"
import { spawn, execFileSync } from "node:child_process"
import { appendFileSync, mkdirSync, mkdtempSync, realpathSync, rmSync, writeFileSync } from "node:fs"
import { tmpdir } from "node:os"
import { join } from "node:path"
import { fileURLToPath } from "node:url"
import { chromium } from "playwright"

const root = fileURLToPath(new URL("../", import.meta.url))
const place = realpathSync(mkdtempSync(join(tmpdir(), "bluefold-training-")))
const screens = process.argv[2]
if (screens) mkdirSync(screens, { recursive: true })
const env = { PATH: "/usr/bin:/bin", HOME: place, BLUEFOLD_HOME: join(place, ".bluefold"), UV_OFFLINE: "1" }
const python = join(root, ".venv/bin/python")
mkdirSync(env.BLUEFOLD_HOME)
const answersPath = execFileSync(python, ["-I", "-c", `
from pathlib import Path
from bluefold import api
from bluefold.engine import answers, job
from bluefold.engine.files import digest, write, write_json, lines
from bluefold.engine.project import Project
model = Path("models--test--receipt/snapshots") / ("a" * 40)
model.mkdir(parents=True)
(model / "config.json").write_text("{}")
(model / "model.safetensors").write_text("stub")
(model / "tokenizer_config.json").write_text('{"chat_template": "{{ messages }}"}')
for part in ("train", "practice", "test"):
    write(Path(part+".jsonl"), lines([dict(id=f"RF-{i:03}", prompt=f"Check {part} receipt {i}", response="pending" if i%2 else "settled") for i in range(40)]))
project = api.make_project("Receipt tuning")["folder"]
p = Project(project)
for n in (1, 2):
    if n == 1:
        run = api.create_run(project, "train.jsonl", "practice.jsonl", "test.jsonl", model_dir=str(model.resolve()),
                             device="cpu", settings={"maxSteps":10, "answersAtOnce":1})["run"]
    else:
        options = api.training_workflow(project, run)["trialOptions"]
        run = api.draft_training_trial(project, run, options["stamp"], True, {"learningRate":0.0001})["run"]
    made = p.made(run)
    folder = p.folder(run)
    (folder / "out").mkdir()
    (folder / "out/adapter_model.safetensors").write_text("mock adapter " + run)
    adapter = job.adapter_sha(folder)
    status = dict(state="finished", endedBy="done", adapter=adapter, step=10, totalSteps=10,
                  reason="Training complete", practiceLossBefore=2.0, practiceLossAfter=1.5-0.25*n)
    with p.lock():
        p.add("ended", run, **status)
    write_json(folder / "status.json", status)
    for base in (True, False):
        path = answers.file_of(p, run, "practice", base)
        identity = made["model"]+"@"+made["revision"][:12]+("" if base else "+"+adapter[:12])
        records = []
        for i, row in enumerate(p.part(run, "practice")):
            hit = i < 27 if base else i < 30 if n == 1 else i < 35 and i != 29
            meta = dict(model=identity, endpoint="local", temperature=0, maxTokens=made["settings"]["maxNewTokens"],
                        limitParameter="max_tokens", inputHash=digest(row.question), promptHash=digest(""))
            records.append(dict(id=row.id,response=row.right if hit else "unknown",meta=meta,inputTokens=10,capped=False,finishReason="stop"))
        write(path, lines(records))
        answers.keep(p,run,"practice",path,base)
print(path)
`], { cwd: place, env, encoding:"utf8" }).trim()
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
  const errors = [], calls = []
  browser = await chromium.launch()
  page = await browser.newPage({ viewport: { width: 1240, height: 880 } })
  page.setDefaultTimeout(13000)
  page.on("pageerror", e => errors.push(e.message))
  await page.route("**/*", route => {
    const url = new URL(route.request().url())
    if (url.origin !== new URL(address).origin || ["/api/start", "/api/improve", "/api/begin", "/api/answer", "/api/verdict", "/api/release", "/api/review_training"].includes(url.pathname)) {
      errors.push("Unexpected request to " + url.pathname)
      return route.abort()
    }
    if (url.pathname.startsWith("/api/")) calls.push(url.pathname.slice(5))
    if (url.pathname === "/api/search_models") return route.fulfill({json:["Qwen/Qwen3-0.6B"]})
    if (url.pathname === "/api/model_info" || url.pathname === "/api/download") {
      errors.push("Unexpected model action")
      return route.abort()
    }
    return route.continue()
  })
  const button = name => page.getByRole("button", { name, exact: typeof name === "string" })
  const heading = name => page.getByRole("heading", { name, exact: true })
  const link = name => page.getByRole("link", { name })
  const shot = async name => {
    await page.mouse.move(0, 0)
    await page.evaluate(() => document.fonts.ready)
    assert.ok(await page.locator("main").evaluate(el => el.scrollWidth <= el.clientWidth + 1), name)
    if (screens) await page.screenshot({ path: join(screens, name + ".png"), fullPage: name !== "draft", animations:"disabled" })
  }
  await page.goto(address)
  await button("Switch workspace").click()
  await page.getByRole("menuitemradio", { name: "Post-training", exact: true }).click()
  const radio = name => page.getByRole("radio", { name, exact:true })
  const main = page.locator("main")
  const upload = (name, file) => page.getByLabel(name, { exact:true }).setInputFiles(join(place, file))
  await main.getByRole("button", { name: "Recent experiments", exact: true }).click()
  await link("Compare runs").waitFor()
  const recent = main.getByRole("table", { name: "Recent runs" })
  await recent.getByRole("link", { name: "run-0002" }).waitFor()
  assert.deepEqual(await recent.locator("tbody tr td:last-child").allTextContents(), ["34 / 40", "30 / 40"])
  await main.locator("h1").click()
  await shot("home")
  await page.setViewportSize({ width: 390, height: 800 })
  await shot("home-narrow")
  assert.ok(await recent.evaluate(el => el.offsetWidth <= el.parentElement.clientWidth))
  await page.setViewportSize({ width: 1240, height: 880 })
  await main.getByRole("button", { name: "Post-training", exact: true }).click()
  await link(/^Analyze training/).click()
  await link("Explore example").click()
  const proposal = page.getByRole("region", { name: "Recommended trial" })
  await proposal.getByText(/Steps 120 → 60/).waitFor()
  await proposal.getByText(/60 fewer steps/).waitFor()
  await link("Compare example answers").click()
  await heading("Keep the baseline for now").waitFor()
  await main.getByText("Exact matches 30 → 34 of 40").waitFor()
  await main.getByRole("img", { name: /Paired answers · 1 regressed, 5 fixed/ }).waitFor()
  await button("Case RF-030 · Regressed").click()
  await main.getByText(/Receipt RF-030 shows/).waitFor()
  assert.equal(await button("Save review").count(), 0)
  assert.equal(calls.includes("training_comparison"), false)
  await shot("example")
  await button("Try 90 steps").click()
  await main.getByText("Exact matches 30 → 33 of 40").waitFor()
  await main.getByRole("img", { name: /Paired answers · 0 regressed, 3 fixed/ }).waitFor()
  await heading("Ready for independent checks").waitFor()
  await main.getByText("0 regressions", { exact: true }).waitFor()
  assert.equal(await button("Regressed").count(), 0)
  await button("Stayed correct").click()
  await button("Show more cases").click()
  await button("Case RF-030 · Stayed correct").click()
  await main.getByText(/Receipt RF-030 shows/).waitFor()
  await shot("follow-up")
  await button("Review 60 steps").click()
  await button("Case RF-030 · Regressed").waitFor()
  assert.equal(calls.includes("training_comparison"), false)
  assert.equal(calls.includes("draft_training_trial"), false)
  await page.getByRole("link", {name:"Home", exact:true}).click()
  await main.getByRole("button", { name: "Post-training", exact: true }).click()
  await link("New run").click()
  await main.getByRole("radiogroup", { name: "Training method" }).getByRole("radio", { name: "Auto-detect", checked: true }).waitFor()
  const base = page.locator("#base")
  await base.click()
  await page.getByRole("option", { name: "Another model from Hugging Face" }).click()
  const hub = page.getByRole("combobox", { name:"Name on Hugging Face" })
  await hub.fill("qwen30.6b")
  await page.getByRole("option", { name:"Qwen/Qwen3-0.6B" }).waitFor()
  await hub.press("Tab")
  assert.equal(await hub.inputValue(), "Qwen/Qwen3-0.6B")
  assert.ok(await hub.evaluate(el => el === document.activeElement))
  await base.click()
  await page.getByRole("option", { name:/test\/receipt/ }).click()
  await button("Use separate files").click()
  await upload("Training file", "train.jsonl")
  await main.getByText("train.jsonl", {exact:true}).waitFor()
  await upload("Practice file", "train.jsonl")
  await main.getByText(/A question appears in an earlier split/).waitFor()
  assert.ok(await button("Prepare for later").isDisabled())
  await shot("overlap")
  await upload("Practice file", "practice.jsonl")
  await main.getByText("Data ready", {exact:true}).waitFor()
  await main.getByText("Prompt and answer statistics").click()
  await main.getByText(/40 unique prompts/).first().waitFor()
  await shot("data")
  await radio("DPO").click()
  await main.getByText(/Provide both chosen and rejected/).first().waitFor()
  await page.getByRole("link", {name:"Home", exact:true}).click()
  await main.getByRole("button", { name: "Recent experiments", exact: true }).click()
  await link("Compare runs").click()
  await main.getByText("Exact matches 30 → 34 of 40").waitFor()
  await main.getByRole("img", { name: /Paired answers · 1 regressed, 5 fixed/ }).waitFor()
  await main.getByText("1 regression", {exact:true}).waitFor()
  assert.ok(await radio("Advance to held-out").isDisabled())
  assert.equal(calls.includes("training_comparison_case"), false)
  assert.ok(!(await main.innerText()).includes("Check practice receipt"))
  await main.getByText("1 difference between runs").click()
  await main.getByText("Learning rate", { exact: true }).waitFor()
  await button("Regressed").click()
  await button("Case RF-029 · Regressed").click()
  await main.getByText("Check practice receipt 29", {exact:true}).waitFor()
  await shot("regression")
  await page.setViewportSize({width:390, height:820})
  await shot("narrow")
  await page.setViewportSize({width:1240, height:880})
  await heading("Keep the baseline for now").waitFor()
  await button("Review follow-up").click()
  await page.getByRole("dialog").getByText(/Learning rate 2e-4 → 1.4e-4/).waitFor()
  assert.equal(calls.includes("draft_training_trial"), false)
  await button("Create draft").click()
  await heading("run-0003").waitFor()
  await button("Start training").waitFor()
  await link("Older run").click()
  await heading("run-0002").waitFor()
  await link("Review paired answers").click()
  await main.getByText("Exact matches 30 → 34 of 40").waitFor()
  await main.getByRole("img", { name: /Paired answers · 1 regressed, 5 fixed/ }).waitFor()
  await radio("Revise").click()
  await page.getByLabel("Note (optional)").fill("Check pending receipts before the next run.")
  await button("Save review").click()
  await heading("Training review").waitFor()
  await link("All experiments").click()
  const review = page.getByRole("list", { name:"Project experiments" }).getByRole("link", {name:/Training review/})
  await review.click()
  await link("View review").waitFor()
  assert.ok(!(await main.innerText()).includes("Check pending receipts"))
  await shot("experiments")
  await link("View review").click()
  await main.getByText("Check pending receipts before the next run.").waitFor()
  await button("Review follow-up").waitFor()
  await shot("review")
  await link("Compare again").click()
  await link("View saved review").waitFor()
  await page.getByRole("combobox", {name:"Baseline"}).click()
  await page.getByRole("option", {name:/Base model/}).click()
  await main.getByText("Exact matches 27 → 34 of 40").waitFor()
  await radio("Advance to held-out").click()
  await button("Save review").click()
  await heading("Training review").waitFor()
  await link("Open candidate").waitFor()
  appendFileSync(answersPath, " ")
  await page.reload()
  await main.getByText(/original evidence changed/).waitFor()
  assert.equal(await page.getByRole("region", {name:"Practice cases"}).count(),0)
  await link("Compare again").click()
  await link("Open candidate").click()
  await button("Plan a trial").click()
  const dialog = page.getByRole("dialog")
  await dialog.getByLabel("New value").fill("7")
  await dialog.getByText(/Steps 10 → 7/).waitFor()
  await shot("draft")
  await button("Create draft").click()
  await heading("run-0004").waitFor()
  await button("Start training").waitFor()
  assert.equal(calls.filter(name => name === "draft_training_trial").length, 2)
  assert.deepEqual(errors,[])
  console.log("Training workspace passed. Checked splits, linked runs, simulated and local follow-ups, regressions, saved reviews, stale evidence and a manual trial.")
} catch (e) {
  if (page) console.error((await page.locator("body").innerText()).slice(-1200))
  throw e
} finally {
  await browser?.close()
  if (backend.exitCode === null && backend.pid) {
    const end = new Promise(resolve => backend.once("exit", resolve))
    backend.kill("SIGINT")
    await end
  }
  rmSync(place, { recursive:true, force:true })
}
