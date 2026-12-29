// Only fake profiler executables run. The Python backend and all file analyses are real.
import { gzipSync } from "node:zlib"
import assert from "node:assert/strict"
import { spawn } from "node:child_process"
import { once } from "node:events"
import { readFileSync, mkdirSync, mkdtempSync, realpathSync, rmSync, writeFileSync } from "node:fs"
import { tmpdir } from "node:os"
import { join } from "node:path"
import { fileURLToPath } from "node:url"
import { chromium } from "playwright"

const root = fileURLToPath(new URL("../", import.meta.url))
const screens = process.argv[2]
if (screens) mkdirSync(screens, { recursive: true })
const home = realpathSync(mkdtempSync(join(tmpdir(), "bluefold-tools-")))
const env = { PYTHONPATH: process.env.PYTHONPATH, HOME: home, BLUEFOLD_HOME: join(home, ".bluefold"), PATH: join(home, "bin") + ":/usr/bin:/bin", UV_OFFLINE: "1" }
const backend = spawn(join(root, ".venv/bin/loopomi"), ["open", "--no-browser", "--port", "0"], { cwd: home, env })
let browser, page
try {
  const address = await new Promise((resolve, reject) => {
    let text = ""
    backend.stdout.on("data", part => {
      text += part
      const found = text.match(/open at (http:\S+)/)
      if (found) resolve(found[1])
    })
    backend.on("error", reject)
    backend.once("exit", () => reject(Error("Test service exited")))
  })
  const bin = join(home, "bin")
  mkdirSync(bin)
  const capture = join(home, "capture.pftrace")
  writeFileSync(capture, "fake")
  writeFileSync(join(home,"example.nsys-rep"), "fake")
  writeFileSync(join(bin, "trace_processor_shell"), "#!/bin/sh\nprintf 'symbol,calls,total_ns,max_ns\\n67656D6D,2,10000,5000\\n'\n", { mode: 0o700 })
  writeFileSync(join(bin, "nsys"), "#!/bin/sh\nprintf 'Progress\\nTime (%%),Total Time (ns),Instances,Name\\n100,20000,3,example_kernel\\n'\n", { mode: 0o700 })
  browser = await chromium.launch()
  page = await browser.newPage({ viewport: { width: 1240, height: 860 }, reducedMotion: "reduce" })
  page.setDefaultTimeout(12000)
  const errors = []
  page.on("pageerror", error => errors.push(error.message))
  await page.route("**/*", route => {
    const request = route.request()
    const url = new URL(request.url())
    if (url.origin !== new URL(address).origin || request.postData()?.includes("PRIVATE_")) {
      errors.push("Unexpected call to " + url.pathname)
      return route.abort()
    }
    return route.continue()
  })
  const main = page.getByRole("main")
  const button = name => page.getByRole("button", { name, exact: true })
  const label = name => main.getByLabel(name, { exact:true })
  const send = (selector, name, data) => label(selector).setInputFiles({
    name, mimeType: "application/octet-stream", buffer: Buffer.isBuffer(data) ? data : Buffer.from(data),
  })
  const detect = (name, data) => send("Detect report type", name, data)
  const more = value => label("More tools").selectOption(value)
  const catalog = () => main.getByRole("link", { name:"Catalog", exact:true }).click()
  async function shot(name, width = 1240) {
    await page.setViewportSize({width, height:860})
    await page.evaluate(() => document.fonts.ready)
    assert.ok(await page.locator("main").evaluate(el => el.scrollWidth <= el.clientWidth + 1 && document.documentElement.scrollWidth <= innerWidth + 1), name)
    if (screens) await page.screenshot({path: join(screens,name+".png"), animations:"disabled"})
  }
  await page.goto(address + "#/tools")
  await main.getByRole("heading", {name:"Optuna", exact:true}).waitFor()
  const suite = cases => '<testsuites><testsuite name="unit">' + cases.map(([name, result]) =>
    '<testcase classname="decode" name="' + name + '">' + (result ? '<' + result + '>PRIVATE_failure</' + result + '>' : '') + '</testcase>').join("") + '</testsuite></testsuites>'
  await detect("pytest.xml", suite([["reference"], ["precision", "failure"], ["cache"], ["batch"], ["batch"], ["ordering"]]))
  await send("Candidate JUnit XML","after.xml",suite([["reference","failure"], ["precision"], ["cache","skipped"], ["batch"], ["shape"]]))
  for (const outcome of ["Regressed", "Fixed", "Missing", "Added", "Skipped", "Duplicate"]) {
    await button(outcome + " · 1").waitFor()
  }
  assert.doesNotMatch(await main.innerText(), /PRIVATE_/)
  await shot("junit")
  await shot("junit-mobile",390)
  await send("Candidate JUnit XML","bad.xml","<!DOCTYPE testsuite><testsuite/>")
  await main.getByText(/without a DTD/).waitFor()
  assert.equal(await main.getByRole("table",{name:"Test outcomes"}).count(), 0)
  await catalog()
  const rank = (name, sequence) => JSON.stringify({entries:[{pg_id:0, collective_seq_id:4, profiling_name:name, state:"started"},
    {pg_id:0, collective_seq_id:sequence, profiling_name:"nccl:all_reduce", state:"completed", frames:["PRIVATE_stack"]}]})
  await detect("rank1.json",rank("nccl:all_reduce", 5))
  await send("Second rank JSON","rank2.json",rank("nccl:broadcast", 6))
  await button("Different operations · 1").waitFor()
  await button("One rank only · 2").waitFor()
  await shot("flight")
  await catalog()
  await detect("trials.json",JSON.stringify([
    {number:0,params:{batch:2},value:0.12,state:"COMPLETE",user_attrs:{prompt:"PRIVATE_data"}},
    {number:1,params:{batch:4},value:0.09,state:"COMPLETE"},
    {number:2,params:{batch:8},value:null,state:"FAIL"}]))
  await label("Objective direction").selectOption("minimize")
  await main.getByText(/Best recorded · Trial 1/).waitFor()
  assert.ok(await button("Suggest next trial").isDisabled())
  await label("Allowed settings").fill("2, 4, 8, 16")
  await button("Suggest next trial").click()
  await main.getByText(/Try 16 ·|optional loopomi\[search\]/).waitFor()
  if (process.env.BLUEFOLD_TEST_SEARCH) await button("Plan trial in Code").waitFor()
  await shot("optuna")
  await more("mcp")
  await label("Project folder").fill('/tmp/a "demo" folder')
  const config = JSON.parse(await label("MCP configuration").textContent())
  assert.deepEqual(config.mcpServers.loopomi, {
    command: "python", args: ["-I", "-m", "loopomi.mcp_server", "--project", '/tmp/a "demo" folder']
  })
  await shot("mcp-narrow",390)
  await more("perfetto")
  await label("Capture path").fill(capture)
  await button("Review reader").click()
  await main.getByText(/SELECT hex/).waitFor()
  assert.equal(await main.getByRole("table",{name:"Perfetto slices"}).count(), 0)
  await button("Run reader").click()
  await button("gemm").waitFor()
  await shot("perfetto")
  await main.getByRole("link",{name:"Nsight",exact:true}).click()
  await main.getByText(/Open an original/).click()
  await label("Capture path").fill(join(home,"example.nsys-rep"))
  await button("Review reader").click()
  await button("Run reader").click()
  await main.getByText("example_kernel", {exact:true}).first().waitFor()
  await catalog()
  await detect("run.json.gz",gzipSync(JSON.stringify({traceEvents:[
    {name:"my_gemm",ph:"X",cat:"kernel",ts:0,dur:10,args:{secret:"PRIVATE_tensor"}}]})))
  await main.getByText("my_gemm",{exact:true}).first().waitFor()
  await catalog()
  await detect("profile_export_aiperf.json",JSON.stringify({
    request_throughput:{unit:"requests/sec",avg:4},request_count:{unit:"requests",avg:16},
    benchmark_duration:{unit:"sec",avg:4},total_isl:{unit:"tokens",avg:1600},total_osl:{unit:"tokens",avg:400},
    output_token_throughput:{unit:"tokens/sec",avg:100},input_config:{loadgen:{concurrency:4},endpoint:{model_names:["PRIVATE_name"]}}
  }))
  await button("Export evidence").click()
  await page.getByLabel("Baseline commit").fill("not-a-commit")
  assert.ok(await button("Download JSON").isDisabled())
  await page.getByLabel("Baseline commit").fill("abcdef1")
  const preview = await page.getByLabel("Evidence JSON").textContent()
  assert.doesNotMatch(preview, /PRIVATE_/)
  assert.equal(JSON.parse(preview).verification,"unverified")
  assert.equal(JSON.parse(preview).baseline.source,"AIPerf")
  const download = page.waitForEvent("download")
  await button("Download JSON").click()
  assert.equal(readFileSync(await (await download).path(), "utf8"),preview)
  await shot("export")
  assert.deepEqual(errors, [])
  console.log("JUnit, Flight Recorder, Optuna, MCP setup, Perfetto, Nsight, gzip, AIPerf and evidence download passed.")
} catch (error) {
  if (page && !page.isClosed()) console.error((await page.locator("body").innerText()).slice(-2000))
  throw error
} finally {
  await browser?.close()
  if (backend.exitCode === null && backend.pid) {
    const end = once(backend, "exit")
    backend.kill("SIGINT")
    await end
  }
  rmSync(home, { recursive: true, force: true })
}
