// Run after npm run build. Only the two loopback fixtures and the local test service are used.
import assert from "node:assert/strict"
import { spawn } from "node:child_process"
import { once } from "node:events"
import { existsSync, mkdirSync, mkdtempSync, readFileSync, realpathSync, rmSync, writeFileSync } from "node:fs"
import { createServer } from "node:http"
import { tmpdir } from "node:os"
import { join } from "node:path"
import { setTimeout as delay } from "node:timers/promises"
import { fileURLToPath } from "node:url"
import { chromium } from "playwright"

const root = fileURLToPath(new URL("../", import.meta.url))
const screens = process.argv[2]
if (screens) mkdirSync(screens, { recursive: true })
const home = realpathSync(mkdtempSync(join(tmpdir(), "bluefold-inference-live-")))
const env = { HOME: home, BLUEFOLD_HOME: join(home, ".bluefold"), PATH: home + ":/usr/bin:/bin", UV_OFFLINE: "1" }
const uuids = ["GPU-34319582-d595-d1c7-d1d2-179bcfa61660", "GPU-d0291ea8-41ac-4123-f96a-f88a790a62c4"]
const gpuLog = join(home, "gpu-queries")
writeFileSync(join(home, "nvidia-smi"), [
  "#!/bin/sh",
  'echo "$*" >> "$HOME/gpu-queries"',
  'echo "0, ' + uuids[0] + ', NVIDIA H100, 570.86.10, 54912, 81559, 86, 57, 390, 71, 1830, 2619"',
  'echo "1, ' + uuids[1] + ', NVIDIA A100, 570.86.10, 26880, 40536, 38, 22, 150, 62, 1335, 1215"',
  "",
].join("\n"), { mode: 0o700 })

const errors = [], calls = [], requests = []
let single = false, approvedRequests = 0, completions = 0
const answers = ["settled", "pending", "unknown", "settled", "unknown", "pending", "settled", "unknown"]
async function completion(req, res) {
  let body = ""
  for await (const part of req) body += part
  const args = JSON.parse(body)
  const index = Number(args.messages[0].content.match(/^Refund (\d+)/)?.[1]) - 1
  if (!args.stream || args.model !== "tiny" || !answers[index] || req.headers.authorization ||
      /gpuReference|gpuHypothesis|gpuSignals|PRIVATE_|GPU-34319582/.test(body) || completions >= approvedRequests) {
    errors.push("Unexpected inference request")
    return res.writeHead(403).end()
  }
  // Each level replays eight prompts plus a warmup on both arms. Simulate queue delay at higher loads.
  const queue = [5, 75, 240][Math.floor((completions++ % 54) / 18)]
  res.writeHead(200, { "Content-Type": "text/event-stream" })
  const send = message => res.write("data: " + JSON.stringify(message) + "\n\n")
  send({ choices: [{ delta: { role: "assistant" } }] })
  await delay(queue + 95)
  send({ choices: [{ delta: { content: answers[index] } }] })
  send({ choices: [{ delta: {}, finish_reason: "stop" }] })
  send({ choices: [], usage: { prompt_tokens: 20, completion_tokens: 2 },
    metrics: { queue_time_ms: queue, time_to_first_token_ms: 90 } })
  res.end("data: [DONE]\n\n")
}
let tick = 0, phase = 0, unavailable = false, fast = 0, medium = 0
const waiting = [0, 2, 3, 1, 4, 7, 5, 12, 6, 3, 2, 4]
function fixture(source, routes) {
  return createServer((req, res) => {
    requests.push([source, req.url])
    if (source === "engine" && req.method === "POST" && req.url === "/v1/chat/completions") return completion(req, res)
    if (req.method !== "GET" || req.headers.authorization || !Object.hasOwn(routes, req.url)) {
      errors.push("Unexpected " + source + " request to " + req.url)
      return res.writeHead(403).end()
    }
    const value = routes[req.url]()
    if (!value) return res.writeHead(404).end()
    if (value === 503) return res.writeHead(503).end("PRIVATE_failure")
    if (typeof value === "string") return res.writeHead(200, { "Content-Type": "text/plain" }).end(value)
    res.writeHead(200, { "Content-Type": "application/json" }).end(JSON.stringify(value))
  })
}
let maxSequences = 128
const engine = fixture("engine", {
  "/version": () => ({ version: "0.11.1", secret: "PRIVATE_version" }),
  "/v1/models": () => ({ data: [{ id: "tiny", max_model_len: 8192, root: "PRIVATE_path" }] }),
  "/server_info?config_format=json": () => ({
    vllm_config: {
      model_config: { dtype: "bfloat16", max_model_len: 8192, hf_config: {
        num_hidden_layers: 32, num_attention_heads: 32, num_key_value_heads: 8, hidden_size: 4096, path: "PRIVATE_model",
      } },
      scheduler_config: { max_num_seqs: maxSequences, max_num_batched_tokens: 4096 },
      parallel_config: { tensor_parallel_size: single ? 1 : 2, pipeline_parallel_size: 1 },
      cache_config: { enable_prefix_caching: true, block_size: 16 },
    },
    vllm_env: { token: "PRIVATE_config" },
  }),
  "/get_server_info": () => null,
  "/metrics": () => {
    if (unavailable) return 503
    const poll = tick++ - phase
    const queue = single ? (poll < 4 ? 2 : 10) : waiting[poll % waiting.length]
    fast += 12 - Math.min(10, queue)
    medium += 20 - Math.floor(queue / 2)
    return [
      'vllm:num_requests_running{model_name="tiny"} 7',
      'vllm:num_requests_waiting{model_name="tiny"} ' + queue,
      'vllm:kv_cache_usage_perc{model_name="tiny"} 0.43',
      'vllm:prompt_tokens_total{model_name="tiny"} ' + 1200 * tick,
      'vllm:generation_tokens_total{model_name="tiny"} ' + 480 * tick,
      'vllm:request_success_total{model_name="tiny",finished_reason="stop"} ' + 20 * tick,
      'vllm:iteration_tokens_total_sum{model_name="tiny"} ' + 1600 * tick,
      'vllm:iteration_tokens_total_count{model_name="tiny"} ' + 40 * tick,
      'vllm:time_to_first_token_seconds_bucket{model_name="tiny",le="0.05"} ' + fast,
      'vllm:time_to_first_token_seconds_bucket{model_name="tiny",le="0.10"} ' + medium,
      'vllm:time_to_first_token_seconds_bucket{model_name="tiny",le="0.25"} ' + 20 * tick,
      'vllm:time_to_first_token_seconds_bucket{model_name="tiny",le="+Inf"} ' + 20 * tick,
      'vllm:time_to_first_token_seconds_count{model_name="tiny"} ' + 20 * tick,
      'vllm:time_to_first_token_seconds_sum{model_name="tiny"} ' + 1.3 * tick,
      'unrelated_metric{label="PRIVATE_metric"} 12',
      "",
    ].join("\n")
  },
})
// Exporter index order differs from nvidia-smi. Only the UUID identifies the right card.
const dcgm = fixture("exporter", {
  "/metrics": () => [
    'DCGM_FI_PROF_SM_OCCUPANCY{gpu="0",UUID="' + uuids[1] + '"} 0.25',
    'DCGM_FI_PROF_SM_OCCUPANCY{gpu="1",UUID="' + uuids[0] + '"} ' + (tick <= 2 ? .62 : .62 - waiting[tick % waiting.length] / 50),
    'DCGM_FI_PROF_SM_ACTIVE{gpu="1",UUID="' + uuids[0] + '"} 0.8',
    'DCGM_FI_PROF_DRAM_ACTIVE{gpu="1",UUID="' + uuids[0] + '"} 0.55',
    'DCGM_FI_PROF_PIPE_TENSOR_ACTIVE{gpu="1",UUID="' + uuids[0] + '"} 0.35',
    "",
  ].join("\n"),
})

let backend, browser, page
try {
  for (const server of [engine, dcgm]) {
    server.listen(0, "127.0.0.1")
    await once(server, "listening")
  }
  // No project yet. The saved profile is used only for the diagnosis-to-sweep handoff.
  backend = spawn(join(root, ".venv/bin/python"), ["-I", "-c", `
from pathlib import Path
import sys
from bluefold import api, server
server.WEB = Path(sys.argv[1])
api.add_model_server("Observed", "http://127.0.0.1:${engine.address().port}/v1", "tiny")
server.serve(None, 0, False)
`, process.env.YOOMI_TEST_WINDOW || join(root, "bluefold/web")], { cwd: home, env })
  const address = await new Promise((resolve, reject) => {
    let text = ""
    const timeout = setTimeout(() => reject(Error("Test service did not start")), 15000)
    backend.stdout.on("data", chunk => {
      text += chunk
      const found = text.match(/open at (http:\S+)/)
      if (found) { clearTimeout(timeout); resolve(found[1]) }
    })
    backend.on("error", error => { clearTimeout(timeout); reject(error) })
    backend.once("exit", () => { clearTimeout(timeout); reject(Error("Test service exited")) })
  })
  const allowed = new Set(["platform", "version", "projects", "tasks", "agent_preference", "agent_routing", "notification_inbox",
    "client_preferences", "set_client_preferences", "gpu_architectures", "inference_live_options", "inference_live_preview",
    "start_inference_live", "inference_live_sample", "stop_inference_live", "verification_plan", "observation_history", "inference_sources_for_capture"])
  browser = await chromium.launch()
  page = await browser.newPage({ viewport: { width: 1250, height: 850 } })
  page.setDefaultTimeout(13000)
  page.on("pageerror", error => errors.push(error.message))
  await page.route("**/*", route => {
    const request = route.request()
    const url = new URL(request.url())
    const api = url.pathname.startsWith("/api/") && url.pathname.slice(5)
    if (url.origin !== new URL(address).origin || (api ? !allowed.has(api) : request.method() !== "GET") ||
        request.postData()?.includes("PRIVATE_")) {
      errors.push("Unexpected request to " + url.pathname)
      return route.abort()
    }
    if (api) calls.push(api)
    return route.continue()
  })
  const role = (kind, name) => page.getByRole(kind, { name, exact: true })
  const button = name => role("button", name)
  const main = page.locator("main")
  const shot = async (name, width = 1250) => {
    await page.setViewportSize({ width, height: 850 })
    await page.mouse.move(0, 0)
    await page.evaluate(() => document.fonts.ready)
    assert.ok(await main.evaluate(el => el.scrollWidth <= el.clientWidth + 1), name)
    assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth + 1), name)
    if (screens) await page.screenshot({ path: join(screens, name + ".png"), fullPage: true, animations: "disabled" })
  }
  const response = name => page.waitForResponse(r => r.url().endsWith("/api/" + name))
  const diagnosis = role("region", "Metric diagnosis")
  const relationship = diagnosis.getByRole("heading", { name: /First token P95 and waiting requests/i })
  const projects = response("projects")
  await page.goto(address)
  assert.deepEqual(await (await projects).json(), [])
  await button("Switch workspace").click()
  await role("menuitemradio", "Inference").click()
  await role("link", "Live monitor").waitFor()
  await main.getByRole("button", { name: "Inference", exact: true }).click()
  await role("link", "Open live monitor").click()
  await role("heading", "Live monitor").waitFor()
  await shot("live-setup")
  await button("Explore GPU architectures").click()
  const catalog = role("combobox", "Reference GPU")
  await catalog.waitFor()
  const component = role("region", "Component details")
  const blocks = role("group", "GPU components")
  await component.getByText("3,350 GB/s", { exact: true }).waitFor()
  await blocks.getByRole("button", { name: /132 SMs/ }).click()
  await component.getByText("16,896", { exact: true }).waitFor()
  await shot("gpu-catalog")
  await catalog.click()
  await role("option", "NVIDIA GeForce RTX 4090").click()
  await component.getByText("1,008 GB/s", { exact: true }).waitFor()
  await blocks.getByRole("button", { name: /L2 cache/ }).click()
  await component.getByText("72 MB", { exact: true }).waitFor()
  await shot("gpu-catalog-narrow", 390)
  await button("Explore GPU architectures").click()
  await page.setViewportSize({width:1250,height:850})
  assert.deepEqual(requests, [])
  assert.ok(!existsSync(gpuLog))
  await role("spinbutton", "Server port").fill(String(engine.address().port))
  for (const name of ["GPU metrics", "DCGM profiling"]) {
    const choice = role("checkbox", name)
    assert.equal(await choice.isChecked(), false)
    await choice.check()
  }
  await role("spinbutton", "Exporter port").fill(String(dcgm.address().port))
  await button("Review connection").click()
  await button("Start monitoring").waitFor()
  await shot("live-review")
  assert.ok(calls.includes("inference_live_preview"))
  assert.ok(!calls.includes("start_inference_live") && !calls.includes("inference_live_sample"))
  assert.deepEqual(requests, [])
  assert.ok(!existsSync(gpuLog))

  const first = response("inference_live_sample")
  await button("Start monitoring").click()
  const initial = await (await first).json()
  assert.doesNotMatch(JSON.stringify(initial), /PRIVATE_/)
  assert.equal(initial.engine.framework, "vLLM")
  assert.equal(initial.host.devices[0].architecture.status, "unknown")
  assert.equal(initial.analysis.bottleneck, undefined)
  assert.equal(initial.engine.version, "0.11.1")
  assert.equal(initial.engine.settings.maxModelLen, 8192)
  assert.equal(initial.engine.settings.tensorParallel, 2)
  assert.equal(initial.engine.settings.dtype, "bfloat16")
  assert.equal(initial.engine.settings.maxBatchedTokens, 4096)
  assert.equal(initial.engine.metrics.kvCachePct, 43)
  assert.equal(initial.engine.metrics.inputTokensPerSecond, null)
  assert.equal(initial.engine.metrics.ttftP95Ms, null)
  assert.deepEqual(initial.host.devices.map(d => d.smOccupancy), [62, 25])
  const next = response("inference_live_sample")
  for (const value of [/vLLM/, /0\.11\.1/, /NVIDIA H100/, /NVIDIA A100/, /62\s*%/]) {
    await main.getByText(value).first().waitFor()
  }
  const second = await (await next).json()
  assert.ok(tick >= 2)
  assert.equal(second.engine.metrics.ttftP95Ms, 100)
  assert.ok(second.engine.metrics.inputTokensPerSecond > 0)
  assert.ok(second.engine.metrics.outputTokensPerSecond > 0)
  assert.ok(second.engine.metrics.requestsPerSecond > 0)
  assert.doesNotMatch(JSON.stringify(second), /PRIVATE_/)
  await main.getByText("100 ms", { exact: true }).first().waitFor()
  if (screens) {
    while (tick < waiting.length) await response("inference_live_sample")
    await main.getByText("12 samples", { exact: true }).first().waitFor()
    await relationship.waitFor()
  }
  await shot("live-readings")
  const lab = role("dialog", "Inference co-design")
  await button("Co-design").click()
  await lab.getByRole("button", { name: /^Scheduling/ }).click()
  await lab.getByText(/Pinned /).first().waitFor()
  await button("Set reference").click()
  const pinned = await lab.locator('[data-slot="dialog-description"]').innerText()
  const following = response("inference_live_sample")
  await lab.getByRole("combobox", { name: "Hardware counter" }).click()
  await role("option", "SM occupancy").click()
  await following
  assert.equal(await lab.locator('[data-slot="dialog-description"]').innerText(), pinned)
  await button("Follow latest").click()
  await lab.getByText(/Reference .* → Latest/).first().waitFor()
  await role("slider", "Inspect aligned sample").press("Home")
  assert.match(await lab.innerText(), /Pinned /)
  assert.match(await lab.innerText(), /62%/)
  assert.doesNotMatch(await lab.innerText(), /PRIVATE_|GPU-34319582|GPU-d0291ea8/)
  await role("radio", "Capacity").click()
  assert.equal(await role("spinbutton", "KV heads").inputValue(), "8")
  assert.equal(await role("spinbutton", "Active sequences").inputValue(), "")
  assert.equal(await role("spinbutton", "Resident tokens / sequence").inputValue(), "")
  await page.keyboard.press("Escape")
  await lab.waitFor({ state: "hidden" })
  assert.ok(!calls.includes("stop_inference_live"))
  // The first poll warms counters. Pin only after three full intervals.
  while (tick < 4) await response("inference_live_sample")
  await role("combobox", "Active GPU").click()
  await role("option", "GPU 1").click()
  await role("heading", "GPU 1 · Hardware").waitFor()
  await button("Co-design").click()
  await lab.getByRole("button", { name: /^Scheduling/ }).click()
  assert.match(await lab.innerText(), /GPU 1 · NVIDIA A100/)
  assert.match(await lab.innerText(), /25%/)
  assert.doesNotMatch(await lab.innerText(), /H100/)
  await role("radio", "Verify").click()
  await button("Start verification").click()
  const savedWindow = page.waitForResponse(r => r.url().endsWith("/api/observation_history") && !!r.request().postDataJSON()?.record)
  await role("radio", "Diagnosis").click()
  await page.keyboard.press("Escape")
  await lab.waitFor({ state: "hidden" })
  const history = await (await savedWindow).json()
  assert.equal(history[0].action, "queue")
  assert.equal(history[0].metric, "ttftP95Ms")
  assert.doesNotMatch(JSON.stringify(history), /GPU-34319582|PRIVATE_|127\.0\.0\.1/)
  await page.getByRole("button", { name: /^Verify ·/ }).click()
  await lab.getByText(/Observation history · 1/).waitFor()
  await lab.getByText("Readings and checks").click()
  await lab.getByText("Input tokens/request").waitFor()
  await page.keyboard.press("Escape")
  await lab.waitFor({ state: "hidden" })
  await button("Previous sample").click()
  await button("Latest").click()
  await button("GPU 0 · NVIDIA H100").click()
  await role("heading", "GPU 0 · Hardware").waitFor()
  await button("Co-design").click()
  await lab.getByRole("button", { name: /^Prefill/ }).click()
  await role("radio", "Verify").click()
  await lab.getByText("Wait for a deployment setting").click()
  await role("combobox", "Deployment setting").click()
  await role("option", "Max sequences · 128").click()
  await role("spinbutton", "Target setting value").fill("64")
  await role("spinbutton", "Minimum improvement (%)").fill("10")
  await button("Watch for change").click()
  await lab.getByText("Waiting for deployment", { exact: true }).waitFor()
  if (screens) await page.screenshot({ path: join(screens, "live-deployment.png"), animations: "disabled" })
  await page.keyboard.press("Escape")
  await lab.waitFor({ state: "hidden" })
  await button("Verify · Waiting for deployment").waitFor()
  await shot("live-narrow", 390)
  unavailable = true
  await main.getByText(/HTTP 503/).first().waitFor()
  await main.getByText(/NVIDIA H100/).first().waitFor()
  assert.doesNotMatch(await main.textContent(), /PRIVATE_/)
  await shot("live-unavailable")
  maxSequences = 64
  unavailable = false
  const recovery = await (await response("inference_live_sample")).json()
  assert.equal(recovery.engine.metrics.inputTokensPerSecond, null)
  assert.equal(recovery.engine.metrics.ttftP95Ms, null)
  assert.equal(recovery.analysis.reset, true)
  await main.getByText(/Charts restarted/).waitFor()
  await relationship.waitFor({ state: "detached" })
  await main.getByText(/HTTP 503/).waitFor({ state: "detached" })
  assert.equal(recovery.engine.settings.maxSequences, 64)
  const deployed = await page.waitForResponse(r => r.url().endsWith("/api/observation_history") && !!r.request().postDataJSON()?.record,
    { timeout: 19000 })
  const [change] = await deployed.json()
  assert.equal(change.setting, "maxSequences")
  assert.equal(change.goal, 10)
  assert.deepEqual(change.values, [128, 64])
  assert.ok(change.times[3] > recovery.at)
  maxSequences = 128
  const stopped = response("stop_inference_live")
  await button("Stop monitoring").click()
  assert.ok((await stopped).ok())
  const before = requests.length
  const queries = readFileSync(gpuLog, "utf8")
  assert.match(queries, /--query-gpu=index,uuid,name,/)
  const samples = () => calls.filter(name => name === "inference_live_sample").length
  const count = samples()

  const profile = page.getByLabel("Nsight profile CSV", { exact: true })
  const load = csv => profile.setInputFiles({ name: "PRIVATE_profile.csv", mimeType: "text/csv", buffer: Buffer.from(csv) })
  await load([
    "ID,Process Name,Kernel Name,gpu__time_duration.sum,sm__warps_active.avg.pct_of_peak_sustained_active,sm__throughput.avg.pct_of_peak_sustained_elapsed,dram__throughput.avg.pct_of_peak_sustained_elapsed",
    ",,,nsecond,%,%,%",
    "2,PRIVATE_process,reduce_kernel,1200000,25,33,16",
    '1,PRIVATE_process,"gemm<int, float>",1800000,56.25,65,42',
  ].join("\n"))
  const table = role("table", "Profiled CUDA kernels")
  await table.getByText("56.25%").waitFor()
  assert.match(await table.getByRole("row").nth(1).innerText(), /gemm<int, float>.*1\.8 ms/)
  const byOccupancy = table.getByRole("button", { name: "Achieved occupancy" })
  await byOccupancy.click()
  await byOccupancy.click()
  assert.match(await table.getByRole("row").nth(1).innerText(), /reduce_kernel/)
  await shot("live-profile")
  await shot("live-profile-narrow", 390)
  await button("Clear profile").click()
  await table.waitFor({ state: "detached" })
  await load("Time (%),Total Time (ns),Instances,Avg (ns),Med (ns),Min (ns),Max (ns),StdDev (ns),Name\n100,2400000,2,1200000,1200000,1200000,1200000,0,summary_kernel")
  await table.getByText("2.4 ms").waitFor()
  assert.equal(await byOccupancy.count(), 0)
  await load("PRIVATE_invalid")
  await main.getByText(/Choose a complete Nsight/).waitFor()
  assert.doesNotMatch(await main.textContent(), /PRIVATE_|gemm<int, float>|summary_kernel/)
  // Watch a full default polling interval after the stop acknowledgement.
  await delay(2300)
  assert.equal(samples(), count)
  assert.equal(requests.length, before)
  assert.equal(readFileSync(gpuLog, "utf8"), queries)
  await button("New connection").click()
  // The inline flow uses the monitor's selected sample and GPU. Only switching
  // to the standalone snapshot should stop the connection.
  await role("spinbutton", "Server port").fill(String(engine.address().port))
  await role("checkbox", "GPU metrics").check()
  await button("Review connection").click()
  await button("Start monitoring").click()
  const inline = role("region", "Live inference flow")
  const stops = () => calls.filter(name => name === "stop_inference_live").length
  const beforeFlow = stops()
  await button("View flow").click()
  await inline.getByText(/GPU 0 across all processes/).first().waitFor()
  assert.equal(new URL(page.url()).hash, "#/inference/live")
  await role("combobox", "Active GPU").click()
  await role("option", "GPU 1").click()
  await role("heading", "GPU 1 · Hardware").waitFor()
  await inline.getByText(/GPU 1 across all processes/).first().waitFor()
  await response("inference_live_sample")
  await button("Previous sample").click()
  await inline.getByText(/Selected sample ·/).waitFor()
  await button("Latest").click()
  await inline.getByText(/Following latest ·/).waitFor()
  // A new poll must not replace the evidence or dismiss an active investigation.
  await button("Investigate with agent").click()
  const investigation = role("dialog", "Investigate inference")
  await investigation.getByRole("textbox").fill("Why did this GPU stall?")
  await response("inference_live_sample")
  assert.equal(await investigation.getByRole("textbox").inputValue(), "Why did this GPU stall?")
  await page.keyboard.press("Escape")
  await investigation.waitFor({ state: "hidden" })
  await inline.getByText(/Selected sample ·/).waitFor()
  await button("Latest").click()
  await inline.getByText(/Following latest ·/).waitFor()
  await shot("live-inline-flow")
  await shot("live-inline-flow-narrow", 390)
  await button("Hide flow").click()
  await inline.waitFor({ state: "detached" })
  await button("View flow").click()
  await inline.getByText("Monitoring continues while you inspect a snapshot.").waitFor()
  assert.equal(stops(), beforeFlow)
  await button("Open snapshot").click()
  await lab.getByText(/GPU 1 across all processes/).first().waitFor()
  await response("inference_live_sample")
  assert.equal(stops(), beforeFlow)
  assert.equal(new URL(page.url()).hash, "#/inference/live")
  assert.match(await lab.innerText(), /vLLM/)
  assert.doesNotMatch(await lab.innerText(), /PRIVATE_|GPU-d0291ea8|GPU-34319582|127\.0\.0\.1/)
  await shot("live-flow")
  await shot("live-flow-narrow", 390)
  await page.setViewportSize({ width: 1250, height: 850 })
  await page.keyboard.press("Escape")
  await lab.waitFor({ state: "hidden" })
  const [flowStop] = await Promise.all([response("stop_inference_live"), role("link", "Home").click()])
  assert.ok(flowStop.ok())
  await page.locator('a[href="#/inference/live"]').first().click()
  const beforeGpuOnly = requests.length
  const beforeGpuQueries = readFileSync(gpuLog, "utf8")
  await role("checkbox", "GPU metrics").check()
  await role("checkbox", "GPU only").check()
  await button("Review connection").click()
  const gpuRead = response("inference_live_sample")
  await button("Start monitoring").click()
  assert.equal((await (await gpuRead).json()).engine, null)
  await role("heading", "Device activity").waitFor()
  assert.equal(requests.length, beforeGpuOnly)
  const [leave] = await Promise.all([response("stop_inference_live"), role("link", "Home").click()])
  assert.ok(leave.ok())
  const afterGpuOnly = readFileSync(gpuLog, "utf8")
  assert.ok(afterGpuOnly.length > beforeGpuQueries.length)
  // Reconnect after the 503 and GPU-only session. Only readings from this window
  // may support the finding. Keep the original fixture counters monotone.
  await main.getByRole("button", { name: "Inference", exact: true }).click()
  await role("link", "Open live monitor").click()
  await role("combobox", "Connection").click()
  await role("option", "Observed · Saved server").click()
  await button("Review connection").click()
  phase = tick
  await button("Start monitoring").click()
  while (tick - phase < 8) await response("inference_live_sample")
  await relationship.waitFor()
  assert.match(await diagnosis.innerText(), /Pearson/)
  assert.doesNotMatch(await diagnosis.innerText(), /PRIVATE_/)
  await diagnosis.getByRole("button", { name: "Compare metrics", exact: true }).click()
  for (const [name, label] of [["First metric", "Output rate"], ["Second metric", "Input rate"]]) {
    const field = diagnosis.getByRole("combobox", { name, exact: true })
    await field.click()
    await role("option", label).click()
    assert.match(await field.innerText(), new RegExp(label))
  }
  await diagnosis.getByRole("button", { name: "Show readings", exact: true }).click()
  const readings = diagnosis.getByRole("table", { name: "Diagnosis readings" })
  await readings.getByRole("columnheader", { name: "Output rate" }).waitFor()
  await readings.getByRole("columnheader", { name: "Input rate" }).waitFor()
  assert.ok(await readings.getByRole("row").count() >= 7)
  await shot("live-metric-pair")
  await diagnosis.getByRole("button", { name: "Automatic findings", exact: true }).click()
  await relationship.waitFor()
  const [end] = await Promise.all([
    response("stop_inference_live"),
    diagnosis.getByRole("button", { name: "Plan concurrency test", exact: true }).click(),
  ])
  assert.ok(end.ok())
  await role("heading", "Inference optimization").waitFor()
  const plan = role("region", "Experiment from Live monitor")
  await plan.getByText(/First token P95 and waiting requests/i).waitFor()
  assert.equal(new URL(page.url()).hash, "#/benchmark/optimize")
  assert.ok(!calls.includes("benchmark_options"))
  assert.equal(readFileSync(gpuLog, "utf8"), afterGpuOnly)
  const beforePreview = requests.length
  for (const api of ["make_project", "runs", "benchmark_options", "benchmark_preview", "project_overview"]) allowed.add(api)
  await button("New project").click()
  await role("textbox", "Name").fill("Monitor experiments")
  await button("Create").click()
  await role("combobox", "Shared endpoint").waitFor()
  assert.match(await role("combobox", "Shared endpoint").innerText(), /Observed/)
  assert.equal(await role("checkbox", "Sample NVIDIA GPUs").isChecked(), false)
  await role("spinbutton", "Shared output limit").fill("128")
  await shot("live-concurrency-plan")
  const [preview] = await Promise.all([response("benchmark_preview"), button("Preview requests").click()])
  assert.ok(preview.ok())
  const { config } = preview.request().postDataJSON()
  assert.deepEqual(config.before, config.after)
  assert.equal(config.after.maxTokens, 128)
  assert.match(config.after.servingNote, /First token P95 and waiting requests.*r = .*samples.*Test client concurrency/)
  assert.ok(!config.after.servingNote.includes("127.0.0.1"))
  assert.deepEqual(config.optimization.levels, [1, 4, 7])
  assert.equal(config.optimization.gpu, false)
  await role("heading", "Review requests").waitFor()
  assert.ok(await button("Run optimization").isDisabled())
  assert.equal(requests.length, beforePreview)
  assert.ok(!calls.includes("run_benchmark"))
  // A fresh single-device engine with a known SKU. Simulate a sustained queue change.
  single = true
  phase = tick
  writeFileSync(join(home, "nvidia-smi"), [
    "#!/bin/sh",
    'echo "0, ' + uuids[0] + ', NVIDIA H100 80GB HBM3, 570.86.10, 54912, 81559, 86, 57, 390, 71, 1830, 2619"',
    "",
  ].join("\n"))
  allowed.add("team_list")
  await page.goto(address + "#/team")
  const question = "Why is my model slow on this GPU?"
  await role("textbox", "Goal").fill(question)
  assert.equal(await role("radio", "Inference").getAttribute("aria-checked"), "true")
  await button("Measure on GPU").click()
  assert.ok(!page.url().includes(encodeURIComponent(question)))
  await role("combobox", "Connection").click()
  await role("option", "Observed · Saved server").click()
  await role("checkbox", "GPU metrics").check()
  await role("checkbox", "DCGM profiling").check()
  await role("spinbutton", "Exporter port").fill(String(dcgm.address().port))
  await button("Review connection").click()
  const start = response("inference_live_sample")
  await button("Start monitoring").click()
  const one = await (await start).json()
  assert.equal(one.host.devices[0].architecture.profile.units,132)
  assert.match(one.analysis.gpuReference,/^[a-f0-9]{64}$/)
  const map = role("region", "GPU architecture")
  await map.getByText("No clear bottleneck").waitFor()
  await blocks.getByRole("button", {name:/Tensor Cores/}).click()
  await component.getByText("35%",{exact:true}).waitFor()
  await component.getByText("528",{exact:true}).waitFor()
  let monitored
  while (tick-phase<7) monitored=await (await response("inference_live_sample")).json()
  assert.equal(monitored.analysis.bottleneck.code, "queue")
  const liveSignals = monitored.analysis.bottleneck.signals.map(s => s.key)
  assert.deepEqual(liveSignals, ["ttftP95Ms", "waiting"])
  assert.match(monitored.analysis.packet.message,/gpuScreen/)
  assert.doesNotMatch(monitored.analysis.packet.message,/PRIVATE_|NVIDIA|GPU-34319582|127\.0\.0\.1/)
  await map.getByText("Possible queue pressure").waitFor()
  await map.getByText(/Try client concurrency levels 1 → 4 → 7/).waitFor()
  assert.equal(await map.count(), 1)
  assert.equal(await blocks.getByRole("button", { name: /Tensor Cores/ }).getAttribute("aria-pressed"), "true")
  await button("Show suspected bottleneck").click()
  await component.getByText("First token P95",{exact:true}).waitFor()
  await button("Co-design").click()
  await lab.getByText(/Window medians/).waitFor()
  await role("radio", "Experiment").click()
  await lab.getByText(/Try client concurrency levels 1 → 4 → 7/).waitFor()
  await button("Review concurrency sweep").waitFor()
  await page.keyboard.press("Escape")
  await lab.waitFor({ state: "hidden" })
  await button("Open team workspace").click()
  const workspace = role("dialog", "Team workspace")
  const captured = workspace.getByRole("textbox", { name: "Goal", exact: true })
  await captured.waitFor()
  const task = await captured.inputValue()
  assert.ok(task.startsWith(question))
  assert.match(task, /TTFT P95 \(ms\) \d+/)
  assert.match(task, /GPU busy \(%\) 86/)
  assert.match(task, /Unreported .*Kernel duration/)
  assert.match(task, /Possible queue pressure/)
  assert.doesNotMatch(task, /127\.0\.0\.1|PRIVATE_|GPU-34319582/)
  await response("inference_live_sample")
  assert.equal(await captured.inputValue(), task)
  if (screens) await page.screenshot({ path: join(screens, "gpu-team.png"), animations: "disabled" })
  await page.keyboard.press("Escape")
  await workspace.waitFor({ state: "hidden" })
  await shot("gpu-diagnosis")
  if(screens) await map.screenshot({path:join(screens, "gpu-architecture.png"),animations:"disabled"})
  await shot("gpu-diagnosis-narrow",390)
  await page.setViewportSize({width:1250,height:850})
  await Promise.all([response("stop_inference_live"),button("Test GPU hypothesis").click()])
  await plan.getByText(/Possible queue pressure/).waitFor()
  await role("checkbox", "Sample NVIDIA GPUs").check()
  const [gpuPreview] = await Promise.all([response("benchmark_preview"), button("Preview requests").click()])
  const review = gpuPreview.request().postDataJSON().config
  assert.equal(review.gpuReference, one.analysis.gpuReference)
  assert.equal(review.gpuHypothesis, "queue")
  assert.deepEqual(review.gpuSignals, liveSignals)
  assert.equal(review.optimization.gpu, true)
  assert.deepEqual(review.before,review.after)
  assert.doesNotMatch(JSON.stringify(review),/GPU-34319582|PRIVATE_/)
  await main.getByText(/saves only a local fingerprint/).waitFor()
  await shot("gpu-review")
  assert.ok(await button("Run optimization").isDisabled())
  assert.ok(!calls.includes("run_benchmark"))
  assert.equal(completions, 0)
  for (const api of ["run_benchmark", "benchmark_result", "benchmark_case"]) allowed.add(api)
  // Only local test servers are reachable. Exercise both approvals and the real worker.
  writeFileSync(join(home, "nvidia-smi"), [
    "#!/bin/sh",
    'echo "0, NVIDIA H100 80GB HBM3, 54912, 81559, 86, 57, 390, 71, 1830, ' + uuids[0] + '"',
    "",
  ].join("\n"))
  const approval = page.getByRole("checkbox", { name: /I approve/ })
  await approval.check()
  approvedRequests = 54
  await button("Run optimization").click()
  await role("heading", "Optimization results").waitFor({ timeout: 30000 })
  assert.equal(completions, 54)
  await button("Verify recommendation").click()
  await role("heading", "Review verification").waitFor()
  assert.ok(await button("Run verification").isDisabled())
  assert.equal(completions, 54)
  await approval.check()
  approvedRequests += 54
  await button("Run verification").click()
  await role("heading", "Recommendation check").waitFor({ timeout: 30000 })
  assert.equal(completions, 108)
  await role("heading", "Host GPU · matched").waitFor()
  // Live monitor observed waiting request counts. A rising queue duration during
  // replay is useful context, but cannot confirm that the count also rose.
  await role("heading", "Bottleneck pattern · Inconclusive").waitFor()
  await main.getByText(/First token P95, Waiting requests\. Any rows shown are proxies/).waitFor()
  const proxies = await role("table", "Bottleneck measurements").innerText()
  assert.match(proxies, /First text P95/)
  assert.match(proxies, /Server queue P95\s+5 ms\s+240 ms/)
  assert.doesNotMatch(proxies, /Waiting requests/)
  await main.getByText(/Confirmed · Baseline concurrency ranked first in both sweeps/).waitFor()
  await shot("gpu-verification")
  if (screens) await role("heading", "Recommendation check").locator("xpath=ancestor::section[1]").screenshot({
    path: join(screens, "gpu-verdict.png"), animations: "disabled",
  })
  await shot("gpu-verification-narrow", 390)

  // Import a source project, then compare the runtime to declarations without executing the script.
  const folder = join(home, "Serving")
  mkdirSync(folder)
  writeFileSync(join(folder, "serve.sh"), [
    "# local fixture", "vllm serve tiny --max-num-seqs 256 --dtype bf16 --api-key PRIVATE_setting",
  ].join("\n"))
  const imported = await page.request.post(new URL("/api/import_project", address).href, {
    data: { source: { kind: "local", path: folder } },
  })
  assert.equal((await imported.json()).name, "Serving")
  allowed.add("project_file")
  await page.setViewportSize({ width: 1360, height: 930 })
  await page.goto(address + "#/inference/live")
  await page.reload()
  await role("spinbutton", "Server port").fill(String(engine.address().port))
  await role("checkbox", "GPU metrics").check()
  await role("checkbox", "DCGM profiling").check()
  await role("spinbutton", "Exporter port").fill(String(dcgm.address().port))
  await button("Review connection").click()
  await button("Start monitoring").click()
  await button("Co-design").click()
  await role("radio", "Source").click()
  await lab.getByText("Different", { exact: true }).waitFor()
  await lab.getByText("Match", { exact: true }).waitFor()
  await role("combobox", "Source project").click()
  await role("option", "Serving").click()
  await lab.getByText("Different", { exact: true }).waitFor()
  assert.doesNotMatch(await lab.innerText(), /PRIVATE_setting/)
  await button("Max sequences in serve.sh:2").click()
  const reader = role("region", "Source reader")
  await reader.locator('[data-evidence-line="2"]').waitFor()
  const stopCount = stops()
  await response("inference_live_sample")
  assert.equal(stops(), stopCount)
  await page.keyboard.press("Control+f")
  const search = reader.getByRole("textbox", { name: "Find in file" })
  await search.fill("max-num-seqs")
  await search.press("Escape")
  await search.waitFor({ state: "hidden" })
  assert.equal(await reader.isVisible(), true)
  await page.keyboard.press("Escape")
  await reader.waitFor({ state: "hidden" })
  await page.route(new URL("/api/agents", address).href, route => route.fulfill({ json: [] }))
  await page.route(new URL("/api/agent_choices", address).href, route => route.fulfill({ json: null }))
  allowed.add("code_project")
  allowed.add("code_file")
  allowed.add("project_run_status")
  // A second experiment on the same file must not silently reopen the first instruction.
  for (const name of ["Scheduling", "Decode"]) {
    if (name === "Decode") {
      await page.goBack()
      await role("spinbutton", "Server port").fill(String(engine.address().port))
      await button("Review connection").click()
      await button("Start monitoring").click()
      await button("Co-design").click()
    }
    await lab.getByRole("button", { name: new RegExp("^" + name) }).click()
    await role("radio", "Experiment").click()
    await Promise.all([response("stop_inference_live"), button("Draft in project").click()])
    await button("Attach").waitFor()
    const instruction = await role("textbox", "Describe a change").inputValue()
    assert.match(instruction, name === "Scheduling" ? /Sweep client concurrency/ : /alternative attention implementation/)
    assert.doesNotMatch(instruction, /PRIVATE_|serve\.sh/)
    assert.ok(!page.url().includes("serve.sh"))
  }

  assert.deepEqual(errors, [])
  console.log("GPU architecture, live overlays, suspected pressure, controlled GPU handoff and two approved sweeps passed.")
  console.log("Live inference passed. Checked approval, vLLM, two GPUs, DCGM, partial failure, stop, Nsight import, metric diagnosis and a reviewed concurrency draft.")
} catch (error) {
  if (page && !page.isClosed()) console.error((await page.locator("body").innerText()).slice(0,3200))
  if (errors.length) console.error(errors)
  throw error
} finally {
  await browser?.close()
  for (const server of [engine, dcgm]) server.close()
  if (backend?.exitCode === null && backend.pid) {
    const end = once(backend, "exit")
    backend.kill("SIGINT")
    await end
  }
  rmSync(home, { recursive: true, force: true })
}
