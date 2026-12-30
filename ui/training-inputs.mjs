// A real project, data converters and audits. No trainer, downloads or SSH connections.
import assert from "node:assert/strict"
import { spawn, execFileSync } from "node:child_process"
import { mkdirSync, mkdtempSync, realpathSync, rmSync } from "node:fs"
import { tmpdir } from "node:os"
import { join } from "node:path"
import { fileURLToPath } from "node:url"
import { chromium } from "playwright"

const root = fileURLToPath(new URL("../", import.meta.url))
const place = realpathSync(mkdtempSync(join(tmpdir(), "bluefold-inputs-")))
const screens = process.argv[2]
if (screens) mkdirSync(screens, { recursive: true })
const env = { PATH: "/usr/bin:/bin", HOME: place, BLUEFOLD_HOME: join(place, ".bluefold"), UV_OFFLINE: "1" }
const python = join(root, ".venv/bin/python")
mkdirSync(env.BLUEFOLD_HOME)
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
api.create_run(project, "train.jsonl", "practice.jsonl", "test.jsonl", model_dir=str(model.resolve()), device="cpu")
folder = Path("corpus")
folder.mkdir()
for part in ("train", "practice", "test"):
    source = Path(part + ".jsonl")
    (folder / ("validation.jsonl" if part == "practice" else source.name)).write_bytes(source.read_bytes())
pairs = [dict(prompt=f"Refund request {i}", chosen=f"Review receipt {i}", rejected="No") for i in range(120)]
write(Path("pairs.jsonl"), lines(pairs))
write(Path("mixed.jsonl"), lines(pairs + [dict(prompt="Why?", response="Because.")]))
`], { cwd: place, env })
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
  const errors = [], copies = [], listings = [], starts = []
  const revision = "f".repeat(40)
  browser = await chromium.launch()
  page = await browser.newPage({ viewport: { width: 1240, height: 880 } })
  page.setDefaultTimeout(13000)
  page.on("pageerror", e => errors.push(e.message))
  await page.route("**/*", route => {
    const req = route.request()
    const url = new URL(req.url())
    if (url.origin !== new URL(address).origin) {
      errors.push("Unexpected network request")
      return route.abort()
    }
    if (url.pathname === "/api/computers") return route.fulfill({json: [{ name: "lab", host: "lab.test", system: "Linux", cards: [{ index: "0", name: "Test GPU", memory: 24576 }] }]})
    if (url.pathname === "/api/training_hub_files") {
      listings.push(req.postDataJSON())
      return route.fulfill({ json: { revision, files: ["data/pairs.jsonl"], truncated: false } })
    }
    if (url.pathname === "/api/training_fetch") {
      const body = req.postDataJSON()
      copies.push(body)
      const name = body.source.path.split("/").at(-1)
      return route.fulfill({ json: { name, size: 15000, path: join(place, name), revision: body.source.kind === "hub" ? revision : undefined } })
    }
    if (url.pathname === "/api/begin") {
      starts.push(req.postDataJSON())
      return route.fulfill({ status: 400, json: { error: "Stopped before job creation", code: "bad_input" } })
    }
    return route.continue()
  })
  const button = name => page.getByRole("button", { name, exact: true })
  const main = page.locator("main")
  const radio = name => main.getByRole("radio", { name, exact: true })
  const fill = (name, value) => main.getByLabel(name, { exact: true }).fill(value)
  const select = async (label, name) => {
    await main.getByRole("combobox", { name: label, exact: true }).click()
    await page.getByRole("option", { name, exact: typeof name === "string" }).click()
  }
  const choose = name => select("Data source", name)
  const ready = async method => {
    await main.getByText(method + " recommended", { exact: true }).waitFor()
    await main.getByRole("status").filter({ hasText: /^Data ready/ }).waitFor()
  }
  const shot = async name => {
    await page.evaluate(() => window.scrollTo(0, 0))
    await page.mouse.move(0, 0)
    await page.evaluate(() => document.fonts.ready)
    assert.ok(await page.locator("main").evaluate(el => el.scrollWidth <= el.clientWidth + 1), name)
    if (screens) await page.screenshot({ path: join(screens, name + ".png"), fullPage: true, animations:"disabled" })
  }
  await page.goto(address)
  await button("Switch workspace").click()
  await page.getByRole("menuitemradio", { name: "Post-training", exact: true }).click()
  await main.getByRole("button", { name: "Post-training", exact: true }).click()
  await page.getByRole("link", { name: "New run", exact: true }).click()
  await radio("Auto-detect").waitFor()
  assert.ok(await radio("Auto-detect").isChecked())
  await main.getByRole("combobox", { name: "Data source" }).click()
  await page.getByRole("option", { name: "Dataset folder" }).waitFor()
  await shot("data-sources")
  await page.keyboard.press("Escape")
  await button("Use separate files").click()
  for (const [role, file] of [["Training", "train"], ["Practice", "validation"]]) {
    await main.getByLabel(role + " file", { exact: true }).setInputFiles({
      name: file + ".json", mimeType: "application/json", buffer: Buffer.from(JSON.stringify([{prompt: role, response: "Yes"}])),
    })
    await main.getByText(file + ".json", { exact: true }).waitFor()
  }
  await ready("SFT")
  await choose("File path")
  await fill("Local or mounted file", join(place, "pairs.jsonl"))
  await button("Read file").click()
  await ready("DPO")
  await main.getByText(/defaults for 60 training rows/).waitFor()
  await shot("preferences")
  const settings = main.locator("summary").filter({ hasText: "Training settings" })
  await settings.click()
  await fill("Times through the rows", "7")
  await settings.click()
  await radio("SFT").click()
  await main.getByText(/SFT uses the chosen answers/).waitFor()
  await settings.click()
  assert.equal(await main.getByLabel("Times through the rows").inputValue(), "")
  await settings.click()
  await radio("Auto-detect").click()
  await ready("DPO")
  await settings.click()
  assert.equal(await main.getByLabel("Times through the rows").inputValue(), "7")
  await settings.click()
  await button("Change").click()
  await fill("Local or mounted file", join(place, "mixed.jsonl"))
  await button("Read file").click()
  await main.getByText(/mixes single answers and preference pairs/).waitFor()
  assert.ok(await button("Prepare for later").isDisabled())
  await choose("Dataset folder")
  await fill("Local or mounted folder", join(place, "corpus"))
  await button("Read folder").click()
  await ready("SFT")
  await main.getByText("40 training rows", { exact: true }).waitFor()
  await shot("folder")
  await choose("Previous run")
  assert.ok(await button("Prepare for later").isDisabled())
  await select("Source run", /run-0001/)
  await button("Reuse splits").click()
  await ready("SFT")
  await main.getByText("40 training rows", { exact: true }).waitFor()
  await choose("Hugging Face")
  await fill("Public dataset", "org/receipts")
  assert.equal(listings.length + copies.length, 0)
  await button("List public files").click()
  await main.getByText(/1 supported file at/).waitFor()
  assert.deepEqual(listings, [{ repo: "org/receipts", revision: "main", approved: true }])
  await select("File in dataset", "data/pairs.jsonl")
  await shot("hub")
  assert.equal(copies.length, 0)
  await button("Copy to project").click()
  await ready("DPO")
  assert.equal(copies[0].approved, true)
  assert.deepEqual(copies[0].source, { kind: "hub", repo: "org/receipts", revision, path: "data/pairs.jsonl" })
  await radio("SFT").click()
  await main.getByText(/SFT uses the chosen answers/).waitFor()
  await radio("Auto-detect").click()
  await ready("DPO")
  assert.equal(copies.length, 1)
  await choose("SSH computer")
  await button("Use separate files").click()
  await select("Source computer", /lab.test/)
  await fill("Remote file path", "/data/train.jsonl")
  assert.equal(copies.length, 1)
  await button("Copy over SSH").click()
  await radio("Practice").and(page.locator('[aria-checked="true"]')).waitFor()
  assert.deepEqual(copies[1].source, { kind: "ssh", computer: "lab", host: "lab.test", path: "/data/train.jsonl" })
  assert.equal(copies[1].approved, true)
  assert.ok(await button("Prepare for later").isDisabled())
  assert.equal(await main.getByLabel("Remote file path").inputValue(), "")
  await fill("Remote file path", "/data/practice.jsonl")
  await button("Copy over SSH").click()
  await ready("SFT")
  await select("Computer", /Test GPU/)
  await main.getByText(/total GPU memory/).waitFor()
  await shot("ssh")
  await page.setViewportSize({ width: 390, height: 810 })
  await shot("ssh-narrow")
  await page.setViewportSize({ width: 1240, height: 880 })
  assert.equal(starts.length, 0)
  await button("Prepare for later").click()
  await main.getByText("Stopped before job creation").waitFor()
  assert.equal(starts[0].method, "sft")
  assert.equal(starts[0].on, "lab")
  assert.equal(starts[0].go, false)
  assert.match(starts[0].audit_stamp, /^[0-9a-f]{64}$/)
  assert.deepEqual(Object.keys(starts[0].files).sort(), ["practice", "train"])
  assert.equal(copies.length, 3)
  assert.deepEqual(errors, [])
  console.log("Training inputs passed. Checked automatic methods, mixed data, paths, saved splits, pinned Hub files, SSH copies and the reviewed job request.")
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
