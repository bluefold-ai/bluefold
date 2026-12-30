// Exercise advanced preparation, export, agent planning and draft creation without hardware.
import assert from "node:assert/strict"
import { spawn, execFileSync } from "node:child_process"
import { mkdirSync, mkdtempSync, realpathSync, rmSync, writeFileSync } from "node:fs"
import { tmpdir } from "node:os"
import { join } from "node:path"
import { fileURLToPath } from "node:url"
import { chromium } from "playwright"

const root = fileURLToPath(new URL("../", import.meta.url))
const place = realpathSync(mkdtempSync(join(tmpdir(), "bluefold-lab-")))
const screens = process.argv[2]
if (screens) mkdirSync(screens, { recursive: true })
const env = { PATH: "/usr/bin:/bin", HOME: place, BLUEFOLD_HOME: join(place, ".bluefold"), UV_OFFLINE: "1" }
const python = join(root, ".venv/bin/python")
mkdirSync(env.BLUEFOLD_HOME)

const responder = join(place, "review.py")
writeFileSync(join(env.BLUEFOLD_HOME, "agents.json"), JSON.stringify({ planner: { name: "Offline analyst", command: [python, "-I", responder] } }))
writeFileSync(join(env.BLUEFOLD_HOME, "agent-preference.json"), JSON.stringify({ agent: "planner", model: null }))
writeFileSync(responder, `import json, sys
prompt = sys.stdin.read()
assert "PRIVATE" not in prompt and "run-0001" not in prompt and "tickets.csv" not in prompt
if "Review training and practice data distributions" in prompt:
    assert '"rows"' not in prompt and "totalVariation" in prompt
    print(json.dumps(dict(observation="Some preference pairs have high overlap.", inspection="Review a few short rejected answers.",
        experiment="Compare a length-matched sample.", check="Keep the same practice set.")))
elif "candidates" in prompt:
    print(json.dumps(dict(choice=1, observation="The recorded batch is four rows.", hypothesis="A smaller batch may reduce peak memory.",
        check="Compare peak VRAM and matched practice accuracy.", stop="Memory stays flat or a practice case regresses.")))
else:
    blank = dict(prompt="", response="", chosen="", rejected="", a="", b="", pick="")
    print(json.dumps(dict(mappings=[
        dict(blank,source="S1",mode="sft",prompt="caseText",response="replyFinal"),
        dict(blank,source="S2",mode="vote",prompt="request_body",a="option_A",b="option_B",pick="reviewer_pick")])))
`)
execFileSync(python, ["-I", "-c", `
from pathlib import Path
from bluefold import api
from bluefold.engine.files import write, lines
model = Path("models--test--receipt/snapshots") / ("a" * 40)
model.mkdir(parents=True)
(model / "config.json").write_text("{}")
(model / "model.safetensors").write_text("stub")
(model / "tokenizer_config.json").write_text('{"chat_template": "{{ messages }}"}')
for part in ("train", "practice", "test"):
    write(Path(part+".jsonl"), lines([dict(id=f"RF-{i:03}", prompt=f"Check {part} receipt {i}", response="pending" if i%2 else "settled") for i in range(40)]))
project = api.make_project("Receipt tuning")["folder"]
api.create_run(project, "train.jsonl", "practice.jsonl", "test.jsonl", model_dir=str(model.resolve()), device="cpu", settings={"maxSteps":10, "batch":4})
from bluefold.engine.project import Project
p = Project(project)
with p.lock():
    p.add("ended", "run-0001", state="finished", endedBy="done", step=10)
write(p.folder("run-0001") / "metrics.jsonl", lines([dict(step=i, loss=2/i) for i in range(1,11)]))
write(Path("tickets.csv"), "caseText,replyFinal\\n" + "".join(f"PRIVATE refund {i},Route {i}\\n" for i in range(40)) +
      "PRIVATE refund 0,Route 0\\nPRIVATE refund 1,Other\\nCheck test receipt 2,hidden\\n")
pairs = []
for i in range(40):
    details = " Check the receipt number and refund date." * (0, 2, 8, 26, 3)[i % 5]
    other = "Please verify the receipt information." + details
    correct = (other.upper() if i % 5 == 4 else f"Route item {i} for manual review." + details * (i % 3))
    pairs.append(dict(request_body=f"PRIVATE request {i}", option_A=correct, option_B=other, reviewer_pick="A"))
write(Path("votes.jsonl"), lines(pairs + [dict(pairs[0], reviewer_pick="tie")]))
`], {cwd:place, env})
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
  page = await browser.newPage({ viewport: { width: 1240, height: 900 } })
  page.setDefaultTimeout(15000)
  page.on("pageerror", e => errors.push(e.message))
  await page.route("**/*", route => {
    const url = new URL(route.request().url())
    if (url.origin !== new URL(address).origin || ["/api/begin", "/api/start", "/api/improve", "/api/answer"].includes(url.pathname)) {
      errors.push("Unexpected request " + url.pathname)
      return route.abort()
    }
    if (url.pathname.startsWith("/api/")) calls.push(url.pathname.slice(5))
    return route.continue()
  })
  const dialog = page.getByRole("dialog")
  const button = name => page.getByRole("button", { name, exact: true })
  const link = name => page.getByRole("link", { name, exact:true })
  async function select(label, name) {
    await dialog.getByRole("combobox", {name:label,exact:true}).click()
    await page.getByRole("option", {name, exact:true}).click()
  }
  async function shot(name) {
    await page.mouse.move(0,0)
    await page.evaluate(() => document.fonts.ready)
    assert.ok(await dialog.evaluate(el => el.scrollWidth <= el.clientWidth + 1), name)
    if (screens) await page.screenshot({path:join(screens,name+".png"),animations:"disabled"})
  }
  await page.goto(address)
  await button("Switch workspace").click()
  await page.getByRole("menuitemradio", {name:"Post-training",exact:true}).click()
  await page.locator("main").getByRole("button", { name: "Post-training", exact: true }).click()
  await button("Build recipe").click()
  await select("Training objective", "SimPO")
  await select("Fine-tuning strategy", "QLoRA · 4-bit NF4")
  await dialog.getByLabel("Target margin").waitFor()
  await shot("recipe")
  await button("Generate recipe").click()
  await button("Download ZIP").waitFor()
  await shot("recipe-export")
  const download = page.waitForEvent("download")
  await button("Download ZIP").click()
  const file = await download
  assert.match(file.suggestedFilename(), /simpo-qlora\.zip$/)
  execFileSync(python, ["-I","-c",`import json, sys, zipfile
with zipfile.ZipFile(sys.argv[1]) as archive:
    assert archive.testzip() is None
    recipe = json.loads(archive.read("train.json"))
    assert recipe["pref_loss"] == "simpo" and recipe["quantization_bit"] == 4
    assert "PRIVATE" not in str([archive.read(n) for n in archive.namelist()])
`, await file.path()], {cwd:place, env})
  await page.setViewportSize({ width: 390, height: 810 })
  await shot("recipe-mobile")
  await page.keyboard.press("Escape")
  await dialog.waitFor({state:"hidden"})
  await page.setViewportSize({ width: 1240, height: 900 })
  await link("New run").click()
  await button("Prepare data").click()
  await dialog.getByLabel("Source paths").fill([join(place,"tickets.csv"),join(place,"votes.jsonl")].join("\n"))
  await dialog.getByLabel("Exclude questions").fill(join(place,"test.jsonl"))
  await button("Inspect files").click()
  await button("Ask my agent").click()
  assert.equal(calls.includes("suggest_training_mapping"), false)
  await dialog.getByRole("checkbox").check()
  await button("Suggest mappings").click()
  await dialog.getByText(/Agent suggestions loaded/).waitFor()
  await shot("mapping")
  await button("Preview cleanup").click()
  await dialog.getByText("5 rows held for review").waitFor()
  await dialog.getByRole("radio", {name:/DPO/}).check()
  await shot("cleanup")
  assert.equal(calls.includes("prepare_training_data"),false)
  await button("Use prepared data").click()
  await page.getByText("DPO recommended", {exact:true}).waitFor()
  await page.getByText(/^Data ready/).waitFor()
  await button("Compare data distributions").click()
  await dialog.getByRole("radio", {name:"Rejected", exact:true}).click()
  await shot("distribution")
  await page.setViewportSize({ width: 390, height: 810 })
  await shot("distribution-mobile")
  await page.setViewportSize({ width: 1240, height: 900 })
  await button("Ask about data").click()
  assert.equal(calls.includes("review_training_data"),false)
  await dialog.getByRole("checkbox",{name:/Send these statistics/}).check()
  await button("Review distributions").click()
  await dialog.getByText("Keep the same practice set.").waitFor()
  await page.keyboard.press("Escape")
  await dialog.waitFor({state:"hidden"})
  await link("Home").click()
  await page.locator("main").getByRole("button", { name: "Recent experiments", exact: true }).click()
  await page.getByRole("table",{name:"Recent runs"}).getByRole("link",{name:"run-0001"}).click()
  await button("Plan sweep").click()
  await select("Optimization goal","GPU memory")
  await select("Sweep parameter","Rows per step")
  await dialog.getByLabel("Sweep values").fill("2,4,8")
  await button("Preview sweep").click()
  await button("Ask agent to choose").click()
  assert.equal(calls.includes("recommend_training_trial"),false)
  await dialog.getByRole("checkbox",{name:/Send this experiment summary/}).check()
  await button("Recommend one trial").click()
  await button("Select agent pick").click()
  await shot("sweep")
  await page.setViewportSize({ width: 390, height: 810 })
  await shot("sweep-mobile")
  await page.setViewportSize({ width: 1240, height: 900 })
  assert.ok(await dialog.getByRole("checkbox",{name:/Include .*4 → 2/}).isChecked())
  await dialog.getByRole("checkbox",{name:/Include .*4 → 8/}).check()
  assert.equal(calls.includes("draft_training_sweep"),false)
  await button("Create selected drafts").click()
  await dialog.getByText("2 drafts ready for review").waitFor()
  await dialog.getByRole("link",{name:/run-0002/}).click()
  await button("Start training").waitFor()
  assert.equal(calls.filter(c=>c==="draft_training_sweep").length,1)
  assert.deepEqual(errors,[])
  console.log("Training lab passed. Checked mixed file cleanup, three reviewed agent actions, SimPO ZIP, mobile and two unstarted drafts.")
} catch (e) {
  if (page) console.error((await page.locator("body").innerText()).slice(-1500))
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
