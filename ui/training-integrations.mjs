// Run against the built app. Use generated local fixtures and no active tracker or trainer.
import assert from "node:assert/strict"
import { execFileSync, spawn } from "node:child_process"
import { mkdirSync, mkdtempSync, realpathSync, rmSync, writeFileSync } from "node:fs"
import { tmpdir } from "node:os"
import { join } from "node:path"
import { fileURLToPath } from "node:url"
import { chromium } from "playwright"

const root = fileURLToPath(new URL("../", import.meta.url))
const place = realpathSync(mkdtempSync(join(tmpdir(), "bluefold-history-")))
const env = { PATH: "/usr/bin:/bin", HOME: place, BLUEFOLD_HOME: join(place, ".bluefold"), UV_OFFLINE: "1", PYTHONPATH: process.env.PYTHONPATH || "" }
const screens = process.argv[2]
if (screens) mkdirSync(screens, {recursive: true})
const python = join(root, ".venv/bin/python")
const backend = spawn(join(root, ".venv/bin/loopomi"), ["open", "--no-browser", "--port", "0"], {cwd: place, env})
let browser, page
try {
  const address = await new Promise((resolve, reject) => {
    let log = ""
    backend.stdout.on("data", chunk => {
      log += chunk
      const found = log.match(/open at (http:\S+)/)
      if (found) resolve(found[1])
    })
    backend.on("error", reject)
    backend.on("exit", () => reject(Error("Test service exited")))
  })
  const fixtures = [
    "import json,sqlite3,struct",
    "from pathlib import Path",
    "db=sqlite3.connect('history.db')",
    "db.execute('CREATE TABLE runs(run_uuid TEXT, name TEXT, lifecycle_stage TEXT)')",
    "db.executemany('INSERT INTO runs VALUES(?,?,?)', [('a','Training','active'), ('b','Tuning','active')])",
    "db.execute('CREATE TABLE metrics(run_uuid TEXT, key TEXT, step INTEGER, timestamp INTEGER, value REAL, is_nan INTEGER)')",
    "db.executemany('INSERT INTO metrics VALUES(?,?,?,?,?,0)', [('a','train/loss',1,1,1.4), ('b','train/loss',1,1,1.1), ('b','train/loss',2,2,0.9)])",
    "db.execute('CREATE TABLE logged_model_metrics(run_id TEXT, model_id TEXT, metric_name TEXT, metric_step INTEGER, metric_timestamp_ms INTEGER, metric_value REAL, dataset_name TEXT, dataset_digest TEXT)')",
    "db.execute(\"INSERT INTO logged_model_metrics VALUES('b','PRIVATE_CHECKPOINT','eval_loss',2,0,0.91,'PRIVATE_DATA','PRIVATE_DIGEST')\")",
    "db.commit()",
    "Path('adapter_config.json').write_text(json.dumps(dict(peft_type='LORA',r=2,base_model_name_or_path='PRIVATE_BASE')))",
    "header=json.dumps({'PRIVATE_LAYER.lora_'+key+'.weight':dict(dtype='F16',shape=[2,2],data_offsets=[i*8,i*8+8]) for i,key in enumerate('AB')}).encode()",
    "Path('adapter_model.safetensors').write_bytes(struct.pack('<Q',len(header))+header+bytes(16))",
    "try: import pyarrow as pa, pyarrow.parquet as pq",
    "except ImportError: raise SystemExit",
    "pq.write_table(pa.table(dict(step=[1]*5,prompt=['PRIVATE_PROMPT']*5,completion=['a','b','c','PRIVATE_SKIPPED','PRIVATE_SKIPPED'],accuracy=[1.,0.,1.,None,1.],style=[0.,1.,1.,1.,float('nan')])), 'rollouts.parquet')",
    "print('arrow')"
  ]
  const parquet = execFileSync(python, ["-c",fixtures.join("\n")], {cwd: place, env, encoding:"utf8"}).includes("arrow")
  writeFileSync(join(place,"wandb.csv"), "Step,trial - loss,trial - loss__MIN,trial - PRIVATE_TAG\n1,1.2,1.1,3\n2,0.7,0.6,2\n")
  browser = await chromium.launch()
  page = await browser.newPage({viewport:{width:1152, height:864}})
  const errors = []
  page.setDefaultTimeout(10000)
  page.on("pageerror", e => errors.push(e.message))
  await page.route("**/*", route => {
    const url = new URL(route.request().url())
    if (url.origin !== new URL(address).origin) {
      errors.push("Unexpected external request")
      return route.abort()
    }
    return route.continue()
  })
  const button = name => page.getByRole("button", {name, exact:true})
  const check = async name => {
    assert.ok(!(await page.locator("main").innerText()).includes("PRIVATE_"))
    if (screens) await page.screenshot({path: join(screens, name + ".png"), animations:"disabled"})
    await page.setViewportSize({width:390,height:840})
    assert.ok(await page.locator("main").evaluate(el => el.scrollWidth <= el.clientWidth + 2))
    await page.setViewportSize({width:1152,height:864})
  }
  await page.goto(address + "#/tools/trackers/training")
  await page.getByLabel("Baseline file").fill(join(place,"history.db"))
  await button("Open history").first().click()
  await page.getByLabel("Baseline run",{exact:true}).selectOption("b")
  await page.getByText("1 model-linked reading").click()
  await page.getByLabel("Candidate file").fill(join(place,"wandb.csv"))
  await button("Open history").last().click()
  await page.getByText("Candidate minus baseline at step 2 · -0.2").waitFor()
  await check("tracker-comparison")
  await page.getByLabel("Candidate source").selectOption("local")
  await page.getByText(/Confirm this is your MLflow server/).waitFor()
  assert.equal(await page.getByText(/Candidate minus baseline/).count(),0)
  await page.goto(address + "#/tools/adapter/training")
  await page.getByLabel("PEFT adapter folder").fill(place)
  await button("Check adapter").click()
  await page.getByRole("heading",{name:"LoRA matrix dimensions match"}).waitFor()
  await check("lora-adapter")
  if (parquet) {
    await page.goto(address + "#/watch/inspect/rollouts")
    await page.getByLabel("Training rollouts").fill(join(place,"rollouts.parquet"))
    await button("Read columns").click()
    await page.getByRole("combobox", {name:/Reward A/}).selectOption("accuracy")
    await page.getByRole("combobox", {name:/Reward B/}).selectOption("style")
    await button("Analyze file").click()
    await page.getByText("3 of 5 answers retained. 2 skipped for missing scores.", {exact:true}).waitFor()
    await page.getByText("Reward A scored 4/5 · Reward B scored 4/5", {exact:true}).waitFor()
    await button("Opposite rankings · 1").click()
    await button("Any ties · 1").waitFor()
    await check("trl-rewards")
    await button("Inspect group 1").click()
    await page.getByText("PRIVATE_PROMPT",{exact:true}).waitFor()
    assert.equal(await page.getByText("PRIVATE_SKIPPED").count(),0)
  }
  assert.deepEqual(errors,[])
  console.log("Training integrations passed. MLflow, W&B, PEFT, narrow layouts." + (parquet ? " TRL Parquet checked." : " PyArrow absent, skipping Parquet."))
} catch (error) {
  if (page) console.error((await page.locator("body").innerText()).slice(-1200))
  throw error
} finally {
  await browser?.close()
  if (backend.exitCode === null && backend.pid) {
    const end = new Promise(resolve => backend.once("exit", resolve))
    backend.kill("SIGINT")
    await end
  }
  rmSync(place, {recursive:true, force:true})
}
