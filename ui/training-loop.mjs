// Exercise the real detached loop and comparisons. The GPU worker and agent run as offline fixtures.
import assert from "node:assert/strict"
import { spawn } from "node:child_process"
import { mkdirSync, mkdtempSync, realpathSync, rmSync, writeFileSync } from "node:fs"
import { tmpdir } from "node:os"
import { join } from "node:path"
import { fileURLToPath } from "node:url"
import { chromium } from "playwright"

const root = fileURLToPath(new URL("../", import.meta.url))
const place = realpathSync(mkdtempSync(join(tmpdir(), "bluefold-loop-")))
const screens = process.argv[2]
if (screens) mkdirSync(screens, { recursive: true })
const home = join(place, ".bluefold")
const python = join(root, ".venv/bin/python")
const env = { HOME: place, BLUEFOLD_HOME: home, UV_OFFLINE: "1", PYTHONPATH: place, PATH: place + ":/usr/bin:/bin" }
mkdirSync(home)
mkdirSync(join(place, "fixture"))
writeFileSync(join(place, "ssh"), "#!/bin/sh\nexit 255\n", {mode:0o755})
const responder = join(place, "review.py")
writeFileSync(join(home, "agents.json"), JSON.stringify({ planner: { name: "Offline analyst", command: [python, "-I", responder] } }))
writeFileSync(join(home, "agent-preference.json"), JSON.stringify({agent:"planner", model:null}))
writeFileSync(responder, `import json, sys
prompt = sys.stdin.read()
assert all(s not in prompt for s in ("PRIVATE", "run-0001", "fixture.invalid"))
assert "candidates" in prompt and "referenceObjective" in prompt
print(json.dumps(dict(choice=1, observation="Peak sampled GPU memory reached 84%.",
    hypothesis="Two rows per step may reduce memory use.", check="Compare memory peaks at the same steps.",
    stop="Reject any practice regression.")))
`)
writeFileSync(join(place,"fixture/worker.py"), `from bluefold import computers, improve
from bluefold.engine import answers, job
from bluefold.engine.files import digest, lines, write, write_json

def finish(p, run, name=None, *, target=None, deadline=None):
    folder = p.folder(run)
    made = p.made(run)
    settings = made["settings"]
    if name:
        assert name == 'research' and target['index'] == '1' and made["device"] == "cuda" and deadline
        with p.lock():
            p.add("sent", run, to=name, target=target)
    smaller = settings["batch"] == 2
    write(folder / "out/adapter_model.safetensors", "trained " + run)
    adapter = job.adapter_sha(folder)
    status = dict(state="finished", endedBy="done", adapter=adapter, step=10,
                  practiceLossBefore=2.0, practiceLossAfter=1.1 if smaller else 1.3)
    write_json(folder / "status.json", status)
    write(folder / "metrics.jsonl", lines([dict(step=i, loss=2/i, gpu_memory_used_pct=(52 if smaller else 74) + i)
                                         for i in range(1, 11)]))
    with p.lock():
        p.add("ended", run, **status)
    file = answers.file_of(p, run, "practice", False)
    model = made["model"] + "@" + made["revision"][:12] + "+" + adapter[:12]
    rows = []
    for i, q in enumerate(p.part(run, "practice")):
        meta = dict(model=model, endpoint="local", temperature=0, maxTokens=settings["maxNewTokens"],
                    limitParameter="max_tokens", inputHash=digest(q.question), promptHash=digest(""))
        rows.append(dict(id=q.id, response=q.right if i < (35 if smaller else 32) else "unknown",
                         meta=meta, inputTokens=7, capped=False, finishReason="stop"))
    write(file, lines(rows))
    answers.keep(p, run, "practice", file, False)

def work(task, root, id):
    computers.start = finish
    return improve.work(task, root, id)
`)

const backend = spawn(python, ["-c", `
from pathlib import Path
from bluefold import api, computers, server
from bluefold.engine import tasks
from bluefold.engine.files import write, lines, write_json, now
from bluefold.engine.project import Project
from fixture.worker import finish
tasks.WORK["improve"] = "fixture.worker"
write_json(computers.file(), dict(research=dict(host="lab@fixture.invalid", system="Linux x86_64", trouble=None,
    uv="uv", seenAt=now(), cards=[dict(index="1", name="NVIDIA L4", memory=23034, used=12)])))
model = Path("models--test--receipt/snapshots") / ("a" * 40)
model.mkdir(parents=True)
(model / "config.json").write_text("{}")
(model / "model.safetensors").write_text("stub")
(model / "tokenizer_config.json").write_text('{"chat_template": "{{ messages }}"}')
for part in ("train", "practice", "test"):
    write(Path(part+".jsonl"), lines([dict(prompt=f"PRIVATE {part} receipt {i}", response="settled") for i in range(40)]))
project = api.make_project("Receipt tuning")["folder"]
run = api.create_run(project, "train.jsonl", "practice.jsonl", "test.jsonl", model_dir=str(model.resolve()),
                     device="cpu", settings=dict(maxSteps=10, batch=4, answersAtOnce=1))["run"]
finish(Project(project), run)
server.serve(None, 0, False)
`], { cwd: place, env })
let browser, page
try {
  const address = await new Promise((resolve, reject) => {
    let output = ""
    backend.stdout.on("data", data => {
      output += data
      const match = output.match(/open at (http:\S+)/)
      if (match) resolve(match[1])
    })
    backend.stderr.on("data", data => process.stderr.write(data))
    backend.on("error", reject)
    backend.once("exit", () => reject(Error("Test service exited")))
  })
  const desktop = {width:1240, height:900}
  const calls = [], errors = []
  browser = await chromium.launch()
  page = await browser.newPage({viewport:desktop})
  page.setDefaultTimeout(15000)
  page.on("pageerror", e => errors.push(e.message))
  await page.route("**/*", route => {
    const request = route.request()
    const url = new URL(request.url())
    if (url.origin !== new URL(address).origin || /^\/api\/(start|begin|answer|improve|code_preview|verdict)$/.test(url.pathname)) {
      errors.push("Unexpected request " + url.pathname)
      return route.abort()
    }
    if (url.pathname.startsWith("/api/")) calls.push([url.pathname.slice(5),request.postDataJSON()])
    return route.continue()
  })
  const starts = () => calls.filter(([name]) => name === "start_training_loop")
  const role = (kind, name) => page.getByRole(kind, {name, exact:true})
  const button = name => role("button", name)
  const link = name => role("link", name)
  const dialog = page.getByRole("dialog")
  async function select(label, name) {
    await role("combobox",label).click()
    await role("option",name).click()
  }
  async function shot(name, modal=false) {
    await page.mouse.move(0,0)
    await page.evaluate(() => { window.scrollTo(0,0); return document.fonts.ready })
    assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), name)
    if (modal) assert.ok(await dialog.evaluate(el => el.scrollWidth <= el.clientWidth+1), name)
    if (screens) await page.screenshot({path:join(screens, name+".png"), fullPage:!modal, animations:"disabled"})
  }
  await page.goto(address)
  await button("Switch workspace").click()
  await role("menuitemradio","Post-training").click()
  await page.locator("main").getByRole("button", { name: "Recent experiments", exact: true }).click()
  await page.getByRole("table",{name:"Recent runs"}).getByRole("link",{name:"run-0001"}).click()
  await link("Auto training").click()
  assert.equal(await button("Auto training").getAttribute("aria-pressed"), "true")
  await select("Training computer","research")
  await select("Optimization goal","GPU memory")
  await select("Trial parameter","Rows per step")
  await role("textbox","Trial values").fill("0.5")
  assert.ok(await button("Preview training loop").isDisabled())
  await role("textbox","Trial values").fill("2, 1")
  await button("Use agent").click()
  await button("Auto training agent").filter({hasText:"Offline analyst"}).waitFor()
  await shot("auto-setup")
  await button("Preview training loop").click()
  const approve = dialog.getByRole("checkbox",{name:/^I approve/})
  const launch = button("Start auto training")
  await dialog.getByText(/One additional reference run/).waitFor()
  await dialog.getByText(/GPU 1 · NVIDIA L4/).waitFor()
  assert.ok(await launch.isDisabled())
  await approve.check()
  await button("Back to settings").click()
  await dialog.waitFor({state:"hidden"})
  await role("spinbutton","Minutes at most").fill("45")
  await button("Preview training loop").click()
  await approve.waitFor()
  assert.ok(!await approve.isChecked() && await launch.isDisabled())
  await dialog.getByText("Preview agent summary").click()
  assert.doesNotMatch(await dialog.locator("pre").innerText(), /PRIVATE|fixture\.invalid/)
  await dialog.getByText("Preview agent summary").click()
  await shot("auto-preview",true)
  await page.setViewportSize({width:390,height:840})
  await shot("auto-mobile",true)
  await page.setViewportSize(desktop)
  await approve.check()
  assert.equal(starts().length,0)
  await launch.click()
  await page.getByText("Improved",{exact:true}).waitFor()
  assert.equal(starts().length,1)
  const [,request] = starts()[0]
  assert.deepEqual([request.approved, request.on, request.goal, request.agent, request.minutes, request.values],
                   [true, "research", "memory", "planner", 45, [2,1]])
  await page.getByText(/40 paired answers · 3 fixed · 0 regressed/).waitFor()
  await page.getByText(/84 → 62 %/).waitFor()
  await link("GPU reference · run-0002").waitFor()
  await role("group","Measured Peak sampled VRAM").getByText("62%",{exact:true}).waitFor()
  await page.getByText("Agent assessment").click()
  await page.getByText("Two rows per step may reduce memory use.").waitFor()
  await page.getByText("Training configuration diff", {exact:true}).click()
  const patch = await page.getByLabel("Changes to config.yaml").innerText()
  assert.match(patch, /^-per_device_train_batch_size: 4$/m)
  assert.match(patch, /^\+per_device_train_batch_size: 2$/m)
  assert.doesNotMatch(patch, /PRIVATE|fixture\.invalid/)
  await shot("auto-result")
  await page.setViewportSize({width:390,height:840})
  assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth))
  await page.setViewportSize(desktop)
  const compare = link("Compare practice answers")
  assert.equal(await compare.getAttribute("href"), "#/training-compare/run-0003/run-0002")
  const session = page.url()
  await compare.click()
  await role("heading","Compare runs").waitFor()
  await page.goto(session)
  await button("Review in Code").click()
  await role("heading","Auto training review").waitFor()
  const text = await role("textbox","Describe a change").inputValue()
  assert.match(text, /84 → 62 %/)
  assert.doesNotMatch(text, /PRIVATE|fixture\.invalid/)
  assert.deepEqual(errors,[])
  console.log("Auto training passed. Reviewed remote GPU, simulated training, agent selection, config diff, paired validation, comparison, Code and narrow layouts.")
} catch (error) {
  if (page) console.error((await page.locator("body").innerText()).slice(-1750))
  throw error
} finally {
  await browser?.close()
  if (backend.exitCode === null && backend.pid) {
    const closed = new Promise(resolve => backend.once("exit", resolve))
    backend.kill("SIGINT")
    await closed
  }
  rmSync(place, {recursive:true,force:true})
}
