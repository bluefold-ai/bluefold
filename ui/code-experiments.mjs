// Run after npm run build. Only the provider and measurement files are fixtures.
import assert from "node:assert/strict"
import { spawn } from "node:child_process"
import { once } from "node:events"
import { mkdirSync, mkdtempSync, readFileSync, realpathSync, rmSync, writeFileSync } from "node:fs"
import { tmpdir } from "node:os"
import { join } from "node:path"
import { fileURLToPath } from "node:url"
import { chromium } from "playwright"

const root = fileURLToPath(new URL("../", import.meta.url))
const screens = process.argv[2]
if (screens) mkdirSync(screens, { recursive: true })
const home = realpathSync(mkdtempSync(join(tmpdir(), "bluefold-code-experiments-")))
const files = join(home, "model-lab")
mkdirSync(files)
const kernel = "__global__ void reduce_tile(float *out, const float *x) {\n  const int i = blockIdx.x * blockDim.x + threadIdx.x;\n  out[i] = x[i] + x[i];\n}\n"
const recipe = "from trl import SFTConfig\n\nconfig = SFTConfig(per_device_train_batch_size=4, max_steps=12)\n"
const read = path => readFileSync(join(files, path), "utf8")
writeFileSync(join(files, "reduce.cu"), kernel)
writeFileSync(join(files, "ops.cuh"), "// PRIVATE-header\n")
writeFileSync(join(files, "train.py"), recipe)
writeFileSync(join(files, "config.yaml"), "batch: 4\n")
writeFileSync(join(files, "launch.sh"), "python train.py\n")
function logs(path, batch, n) {
  mkdirSync(join(home, path))
  writeFileSync(join(home, path, "train.py"), recipe.replace("size=4", "size=" + batch))
  const rows = Array.from({ length: n }, (_, i) => JSON.stringify({
    step: i + 1, loss: 2 - i / 10, eval_mean_token_accuracy: 0.83, "gpu/memory_total_gib": 24, "gpu/memory_gib": batch === 2 ? 15 : i < 6 ? 14 : 23,
    tokens_per_second: batch === 2 ? 2800 : i < 6 ? 3100 : 2300, test_loss: 654321, prompt: "PRIVATE-training"
  }))
  writeFileSync(join(home, path, "metrics.jsonl"), rows.join("\n") + "\n")
}
logs("baseline", 4, 12)
logs("candidate", 2, 12)
logs("earlier", 2, 8)
logs("diverged", 2, 12)
writeFileSync(join(home, "diverged", "metrics.jsonl"), '{"step":13,"loss":"NaN"}\n', {flag:"a"})
const log = join(home, "requests.jsonl")
writeFileSync(log, "")
const requests = () => readFileSync(log, "utf8").split("\n").filter(Boolean).map(line => JSON.parse(line))
const env = { HOME: home, BLUEFOLD_HOME: join(home, ".bluefold"), PATH: "/usr/bin:/bin", UV_OFFLINE: "1" }
const server = spawn(join(root, ".venv/bin/python"), ["-I", "-c", String.raw`
from bluefold import agents, api, server
import json
def ask(id, prompt, *args, **kwargs):
    with open("requests.jsonl", "a") as log:
        print(prompt.replace("\n", " "), file=log)
    if "reduce.cu" in json.loads(prompt)["files"]:
        edit = dict(path="reduce.cu", old="out[i] = x[i] + x[i];", new="const float v = x[i];\n  out[i] = v + v;")
        summary = "Reuse one input value. Check generated loads and compare against the reference."
    else:
        edit = dict(path="train.py", old="batch_size=4", new="batch_size=2")
        summary = "Reduce the per-device training batch to two examples."
    return {"answer": dict(summary=summary, edits=[edit])}
agents.ask = ask
agents.listing = lambda: [agents.shown("codex", agents.known("codex"), "program", offline=False)]
api.agent_choices = lambda **kwargs: None
api.set_agent_preference("codex")
server.serve(port=0, browser=False)
`], { cwd: home, env, stdio: ["ignore", "pipe", "inherit"] })
let browser, page
try {
  const address = await new Promise((resolve, reject) => {
    let output = ""
    server.stdout.on("data", chunk => {
      output += chunk
      const found = output.match(/open at (http:\S+)/)
      if (found) resolve(found[1])
    })
    server.on("error", reject)
    server.once("exit", () => reject(Error("Test server stopped")))
  })
  browser = await chromium.launch()
  page = await browser.newPage({ viewport: { width: 1280, height: 880 } })
  page.setDefaultTimeout(9000)
  const errors = []
  page.on("pageerror", e => errors.push(e.message))
  await page.route("**/*", route => {
    const request = route.request(), url = new URL(request.url())
    if (url.origin !== new URL(address).origin || /PRIVATE|reduce_tile<float>/.test(request.postData() ?? "") ||
        /^\/api\/(start|begin|review_training|draft_training_trial|start_inference_live|run_code_tests)$/.test(url.pathname)) {
      errors.push("Unexpected request " + url.pathname)
      return route.abort()
    }
    return route.continue()
  })
  const role = (type, name) => page.getByRole(type, { name, exact: true })
  const button = name => role("button", name)
  const side = name => page.locator("aside").getByRole("link", { name, exact: true }).click()
  const composer = role("textbox", "Describe a change")
  const switchTo = async name => {
    await button("Switch workspace").click()
    await role("menuitemradio", name).click()
  }
  const shot = async (name, width = 1280) => {
    await page.setViewportSize({ width, height: 880 })
    await page.evaluate(() => document.fonts.ready)
    assert.ok(await page.locator("main").evaluate(el => el.scrollWidth <= el.clientWidth + 1), name)
    if (screens) await page.screenshot({ path: join(screens, name + ".png"), animations: "disabled" })
  }
  const open = async () => {
    await role("textbox", "Source folder").fill("~/model-lab")
    await button("Open folder").click()
    await role("radiogroup", "File type").waitFor()
  }
  const apply = async (path, original, name) => {
    const before = requests().length, instruction = await composer.inputValue()
    await role("checkbox", "Attach " + path).check()
    await button("Preview request").click()
    const consent = page.getByRole("checkbox", { name: /^Send .*Codex/ })
    await consent.waitFor()
    assert.equal(requests().length, before)
    assert.ok(await button("Send to agent").isDisabled())
    await consent.check()
    await button("Send to agent").click()
    await button("Apply changes").waitFor()
    assert.equal(read(path), original)
    assert.equal(requests().length, before + 1)
    assert.deepEqual(requests().at(-1), { requests: [instruction], files: { [path]: original } })
    assert.doesNotMatch(instruction, /PRIVATE|654321|metrics.jsonl|model-lab|reduce_tile<float>/)
    await button("Check draft").click()
    await page.getByText(path.endsWith(".cu") ? "Unsupported" : "Syntax OK", {exact:true}).first().waitFor()
    await shot(name + "-review")
    await button("Apply changes").click()
    await button("Undo changes").waitFor()
    assert.notEqual(read(path), original)
    assert.equal(await role("link", "Verify change").count(), 0)
  }

  await page.goto(address + "#/home/agent")
  await side("Code")
  await composer.fill("Keep my agent task")
  await switchTo("Inference")
  await side("Code")
  await page.waitForURL("**/#/code/inference")
  await button("Benchmark").click()
  await button("CUDA / Triton").click()
  assert.doesNotMatch(await composer.inputValue(), /warmup/)
  assert.match(await composer.inputValue(), /uneven shapes/)
  await shot("inference-code")
  await role("link", "Start from a CUDA profile").click()
  const csv = "Kernel Name,gpu__time_duration.sum,sm__warps_active.avg.pct_of_peak_sustained_active,dram__bytes.sum,lts__t_sectors.sum\n,nsecond,%,byte,sector\n"
  const capture = (label, rows) => page.getByLabel(label, {exact:true}).setInputFiles({
    name: "PRIVATE.csv", mimeType: "text/csv", buffer: Buffer.from(csv + rows)
  })
  await capture("Nsight profile CSV", "reduce_tile<float>,200000,43,240000000,12000000\n")
  await button("L2 traffic").click()
  await button("Edit kernel").click()
  await page.waitForURL("**/#/code/inference")
  await role("heading", "Kernel experiment").waitFor()
  assert.match(await composer.inputValue(), /L2 traffic/)
  assert.match(await composer.inputValue(), /200 µs/)
  await open()
  await role("radio", "GPU sources").click()
  assert.equal(await button("View train.py").count(), 0)
  await button("View ops.cuh").waitFor()
  await role("searchbox", "Find a file").fill("reduce")
  assert.equal(await button("View ops.cuh").count(), 0)
  await button("View reduce.cu").click()
  await page.getByText(/^CUDA · /).waitFor()
  await shot("kernel-source")
  await button("Back to files").click()
  await apply("reduce.cu", kernel, "kernel")
  await role("link", "Benchmark endpoints").waitFor()
  const candidate = "reduce_tile<float>,150000,52,210000000,11000000\n"
  await capture("Candidate Nsight CSV", "other,1,45,1,1\n")
  await page.getByText(/No matching kernel/).waitFor()
  await capture("Candidate Nsight CSV", candidate.repeat(2))
  await page.getByText(/Multiple matching launches/).waitFor()
  await capture("Candidate Nsight CSV", candidate)
  await page.getByText(/Duration change -25%/).waitFor()
  assert.match(await role("table", "Kernel measurements").innerText(), /210,000,000/)
  assert.match(await role("table", "Kernel measurements").innerText(), /352,000,000/)
  await shot("kernel-result")
  await shot("kernel-mobile", 390)
  await page.setViewportSize({ width: 1280, height: 880 })

  await switchTo("Post-training")
  await side("Code")
  await page.waitForURL("**/#/code/training")
  await button("Loss / reward").click()
  assert.match(await composer.inputValue(), /padding/)
  await shot("training-code")
  await role("link", "Start from training logs").click()
  await page.getByLabel("Folder or file with logs").fill(join(home, "baseline"))
  await button("Open").click()
  await role("region", "Recommended trial").getByRole("button", { name: "Edit training code" }).click()
  await page.waitForURL("**/#/code/training")
  await role("heading", "Limited GPU memory headroom").waitFor()
  assert.match(await composer.inputValue(), /batch from 4 to 2/)
  await open()
  await role("radio", "Launch scripts").click()
  await button("View launch.sh").waitFor()
  assert.equal(await button("View reduce.cu").count(), 0)
  await role("radio", "Configs").click()
  await button("View config.yaml").click()
  await page.getByText(/^YAML · /).waitFor()
  await button("Back to files").click()
  await role("radio", "Python").click()
  await shot("training-files")
  await apply("train.py", recipe, "training")
  await role("link", "Compare runs").waitFor()
  const compare = async path => {
    await role("textbox", "Candidate log file or folder").fill("~/" + path)
    await button("Compare logs").click()
  }
  await compare("earlier")
  await page.getByText("No matching metrics at the same step.").waitFor()
  await compare("diverged")
  await page.getByText(/Candidate · A metric is not finite/).waitFor()
  await compare("candidate")
  const table = role("table", "Training log comparison")
  await table.waitFor()
  assert.match(await table.innerText(), /2,?800/)
  assert.match(await table.innerText(), /Validation · Mean token accuracy \(%\)/)
  assert.doesNotMatch(await table.innerText(), /654321|PRIVATE/)
  await page.getByText(/Recipe differences/).waitFor()
  assert.equal(await page.getByText(/Candidate · A metric is not finite/).count(), 0)
  await shot("training-result")
  await shot("training-mobile", 390)
  await page.setViewportSize({ width: 1280, height: 880 })
  await button("Undo changes").click()
  await button("Undo changes").waitFor({ state: "hidden" })
  assert.equal(read("train.py"), recipe)
  await side("Watch")
  await role("link", "Inspect rollouts").click()
  await button("Try example").click()
  await page.getByRole("button", { name: /^Inspect group/ }).click()
  await button("Edit reward code").click()
  await page.waitForURL("**/#/code/training")
  await role("heading", "Reward check").waitFor()
  assert.match(await composer.inputValue(), /Simulated rollout review/)
  assert.match(await composer.inputValue(), /synthetic inputs/)
  await button("Quick open").click()
  await role("combobox", "Search Yoomi").fill("Triton")
  await page.keyboard.press("Enter")
  await page.waitForURL("**/#/code/inference")
  await page.getByText(/Duration change -25%/).waitFor()
  await button("Undo changes").click()
  await button("Undo changes").waitFor({ state: "hidden" })
  assert.equal(read("reduce.cu"), kernel)
  await button("Resources").click()
  await side("Tools")
  const serve = (input, latency) => page.getByLabel(input, { exact: true }).setInputFiles({
    name: "PRIVATE.json", mimeType: "application/json", buffer: Buffer.from(JSON.stringify({
      duration: 5, completed: 20, failed: 0, total_input_tokens: 1280, total_output_tokens: 640, request_throughput: 4,
      output_throughput: 128, p95_ttft_ms: latency, model_id: "PRIVATE_MODEL", generated_texts: ["PRIVATE_output"],
    })),
  })
  await serve("Detect report type", 120)
  await button("Edit serving code").click()
  await role("heading", "Serving experiment").waitFor()
  assert.match(await composer.inputValue(), /P95 TTFT \(ms\) = 120/)
  // The preceding kernel task already opened the same inference source folder.
  await role("radiogroup", "File type").waitFor()
  await apply("reduce.cu", kernel, "serving")
  await serve("Candidate serving results", 90)
  await role("table", "Serving measurements").getByText("-25%", { exact: true }).waitFor()
  await shot("serving-verified")
  await button("Undo changes").click()
  await button("Undo changes").waitFor({ state: "hidden" })
  assert.equal(read("reduce.cu"), kernel)
  await switchTo("Agent")
  await side("Code")
  await page.waitForURL("**/#/code")
  assert.equal(await composer.inputValue(), "Keep my agent task")
  assert.equal(requests().length, 3)
  assert.deepEqual(errors, [])
  console.log("Code experiments passed. Private context, independent tasks, consent, edits, comparisons and undo.")
} catch (error) {
  if (page) console.error((await page.locator("body").innerText()).slice(-1600))
  throw error
} finally {
  await browser?.close()
  if (server.exitCode === null && server.pid) {
    const end = once(server, "exit")
    server.kill("SIGINT")
    await end
  }
  rmSync(home, {recursive:true, force:true})
}
