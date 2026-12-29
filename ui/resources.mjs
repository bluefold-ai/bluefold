// Run node resources.mjs after npm run build. Synthetic inventory, isolated home, no provider or SSH calls.
import assert from "node:assert/strict"
import { spawn } from "node:child_process"
import { mkdirSync, mkdtempSync, realpathSync, rmSync } from "node:fs"
import { tmpdir } from "node:os"
import { join } from "node:path"
import { fileURLToPath } from "node:url"
import { chromium } from "playwright"

const root = fileURLToPath(new URL("../", import.meta.url))
const place = realpathSync(mkdtempSync(join(tmpdir(), "bluefold-resources-")))
const screens = process.argv[2]
if (screens) mkdirSync(screens, { recursive: true })
const env = { PATH: "/usr/bin:/bin", HOME: place, BLUEFOLD_HOME: join(place, ".bluefold"), UV_OFFLINE: "1" }
const backend = spawn(join(root, ".venv/bin/loopomi"), ["open", "--no-browser", "--port", "0"], { cwd: place, env })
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
  const errors = []
  browser = await chromium.launch()
  page = await browser.newPage({ userAgent: "Mozilla/5.0 (Macintosh) BluefoldDesktop/test", viewport: { width: 1250, height: 820 } })
  page.setDefaultTimeout(12000)
  page.on("pageerror", e => errors.push(e.message))
  const model = (name, size) => ({ name, revision:"0000000011111111", size, trainingMemory:size * 2, chatTemplate:true, folder:"/models/" + name, from:"folder" })
  const computer = (name, trouble) => ({ name, host:name + ".test", cards:[{name:"A100", memory:81920}], free:100000, system:"Linux", seenAt:new Date().toISOString(), trouble })
  const api = {
    models:[model("alpha", 1300000000), model("beta", 6700000000)],
    computers:[computer("east", null), computer("west", "Unavailable")],
    agents:[
      {id:"codex", name:"Codex", kind:"program", installed:true, signedIn:true},
      {id:"lmstudio", name:"LM Studio", models:[], kind:"server", installed:false, offline:true},
    ],
    agent_choices:null,
  }
  const effects = [], searches = [], previews = []
  const models = ["Qwen/Qwen3-0.6B", "Qwen/Qwen3-4B", "Qwen/Qwen3-8B"]
  let finishSlow
  await page.route("**/*", route => {
    const url = new URL(route.request().url())
    if (url.origin !== new URL(address).origin) {
      errors.push("Unexpected connection to " + url.pathname)
      return route.abort()
    }
    const name = url.pathname.slice(5)
    if (Object.hasOwn(api, name)) return route.fulfill({json:api[name]})
    if (name === "search_models") {
      const { query } = route.request().postDataJSON()
      searches.push(query)
      if (query === "slow") return new Promise(resolve => { finishSlow = () => resolve(route.fulfill({json:["old/stale"]})) })
      if (query === "offline") return route.fulfill({ status:400, json:{ error:"Model search is offline.", code:"no_internet" } })
      return route.fulfill({json:query.toLowerCase().startsWith("qwen") ? models : []})
    }
    if (name === "model_info") {
      const { name:id } = route.request().postDataJSON()
      previews.push(id)
      return route.fulfill({json:{ ...model(id, 1300000000), left:1300000000, license:"Apache 2.0", ready:false }})
    }
    if (["forget_computer", "test_agent", "add_model", "download", "install", "remove"].includes(name)) {
      effects.push(name)
      if (name === "forget_computer") api.computers.pop()
      return route.fulfill({json:{}})
    }
    return route.continue()
  })
  await page.addInitScript(() => { window.bluefoldChooseAgentFolder = async () => "/models/third" })
  const button = name => page.getByRole("button", { name, exact:true })
  const radio = name => page.getByRole("radio", { name, exact:true })
  const input = name => page.getByRole("textbox", { name })
  const visit = async name => {
    await page.goto(new URL("/#/" + name.toLowerCase(), address).href)
    await page.getByRole("heading", { name, exact:true }).waitFor()
  }
  const fits = async name => {
    for (const width of [390, 1250]) {
      await page.setViewportSize({ width, height:840 })
      await page.emulateMedia({colorScheme:width === 390 ? "light" : "dark"})
      assert.equal(await page.evaluate(() => document.documentElement.scrollWidth - innerWidth), 0, name)
      if (screens) await page.screenshot({path:join(screens, name + "-" + width + ".png"), animations:"disabled"})
    }
  }
  await page.goto(address)
  await visit("Tools")
  await page.getByRole("heading", {name:"TRL", exact:true}).waitFor()
  await input(/Find tools/).fill("not-listed-here")
  await button("Clear filters").click()
  await input(/Find tools/).fill("trl")
  await page.getByRole("heading", {name:"TRL", exact:true}).waitFor()
  await input(/Find tools/).press("Escape")
  await radio("Train").click()
  await fits("tools")
  await visit("Models")
  await page.getByLabel("Sort models").selectOption("size")
  assert.match(await page.locator("main summary").first().innerText(), /beta/)
  const local = input(/Find models/)
  await local.fill("al")
  await local.press("Escape")
  assert.equal(await local.inputValue(), "")
  await local.fill("alp")
  await local.press("Shift+Tab")
  assert.equal(await local.inputValue(), "alp")
  await local.focus()
  await local.evaluate(el => {
    el.dispatchEvent(new KeyboardEvent("keydown", { key:"Tab", isComposing:true, bubbles:true, cancelable:true }))
  })
  assert.equal(await local.inputValue(), "alp")
  await local.press("Tab")
  assert.equal(await local.inputValue(), "alpha")
  assert.ok(await local.evaluate(el => el === document.activeElement))
  await local.press("Tab")
  assert.ok(!await local.evaluate(el => el === document.activeElement))
  await button("Copy folder for alpha").waitFor()
  assert.equal(await button("Copy folder for beta").count(),0)
  await input(/Find models/).press("Escape")
  await button("Choose model folder").click()
  await page.waitForFunction(() => document.querySelector("main #folder")?.value === "/models/third")
  await fits("models")
  assert.deepEqual(searches, [])
  const hub = page.getByRole("combobox", { name:"Hugging Face model" })
  const options = page.getByRole("listbox", { name:"Matching models" })
  const pending = page.waitForRequest("**/api/search_models")
  await hub.fill("slow")
  await pending
  await hub.fill("Qwen")
  await button("Search").click()
  await options.getByRole("option", { name:models[0] }).waitFor()
  const stale = page.waitForResponse("**/api/search_models")
  finishSlow()
  await stale
  await hub.press("ArrowDown")
  await fits("hub-search")
  await hub.press("Tab")
  assert.equal(await hub.inputValue(), models[1])
  assert.ok(await hub.evaluate(el => el === document.activeElement))
  assert.equal(await options.count(), 0)
  assert.deepEqual(searches, ["slow", "Qwen"])
  assert.deepEqual(previews, [])
  await hub.press("Enter")
  await button("Download").waitFor()
  await hub.fill("Qwen 3")
  await options.getByRole("option", { name:models[2] }).click()
  await button("Download").waitFor()
  await hub.fill("missing")
  await page.getByText(/No matching models/).waitFor()
  assert.equal(await button("Download").count(), 0)
  await hub.press("Tab")
  assert.ok(!await hub.evaluate(el => el === document.activeElement))
  await hub.fill("offline")
  await page.getByText(/Model search is offline/).waitFor()
  await hub.fill("private/custom")
  await hub.press("Enter")
  await button("Download").waitFor()
  assert.deepEqual(previews, [models[1], models[2], "private/custom"])
  await visit("Computers")
  await radio("Not ready").click()
  await button("Forget west").click()
  await button("Cancel").click()
  await radio("All").click()
  await fits("computers")
  assert.deepEqual(effects, [])
  await button("Forget west").click()
  await page.getByRole("alertdialog").getByRole("button", { name:"Forget", exact:true }).click()
  await button("Forget west").waitFor({ state:"detached" })
  await visit("Agents")
  await radio("Available").click()
  await button("Set Codex as default").waitFor()
  await radio("Needs setup").click()
  assert.equal(await button("Set Codex as default").count(), 0)
  await input(/Find agents/).fill("local")
  await button("LM Studio details").waitFor()
  await fits("agents")
  assert.deepEqual(effects, ["forget_computer"])
  assert.deepEqual(errors, [])
  console.log("Resource search, local model sorting, folder selection, explicit removal and narrow layouts passed.")
} catch (e) {
  if (page && screens) await page.screenshot({ path: join(screens, "error.png") })
  if (page) console.error((await page.locator("body").innerText()).slice(-1100))
  throw e
} finally {
  await browser?.close()
  if (backend.exitCode === null && backend.pid) {
    const end = new Promise(resolve => backend.once("exit", resolve))
    backend.kill("SIGINT")
    await end
  }
  rmSync(place, { recursive: true, force: true })
}
