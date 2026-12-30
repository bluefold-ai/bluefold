// After npm run build, run node code.mjs [screenshots]. Only the provider is a stand-in.
import assert from "node:assert/strict"
import { spawn } from "node:child_process"
import { mkdirSync, mkdtempSync, readFileSync, realpathSync, rmSync, writeFileSync } from "node:fs"
import { tmpdir } from "node:os"
import { join } from "node:path"
import { fileURLToPath } from "node:url"
import { chromium } from "playwright"

const root = fileURLToPath(new URL("../", import.meta.url))
const screens = process.argv[2]
if (screens) mkdirSync(screens, { recursive: true })
const place = realpathSync(mkdtempSync(join(tmpdir(), "bluefold-code-")))
const folder = join(place, "refund-agent"), source = join(folder, "agent.py")
const original = `def refund_status(receipt):
    if receipt is None:
        return "settled"
    return receipt["status"]
`
const edit = { path: "agent.py", old: '        return "settled"', new: '        return "unknown"' }
const answer = { summary: "Report an unknown refund status when the receipt is missing.", edits: [edit] }
const followup = "Also handle an empty receipt."
const revision = {
  summary: "Handle both missing and empty receipts.",
  edits: [{ path: "agent.py", old: "if receipt is None:", new: "if not receipt:" }]
}
const updated = original.replace(edit.old, edit.new)
const read = () => readFileSync(source, "utf8")
const log = join(place, "requests.jsonl")
const steers = join(place, "steers.jsonl")
const entries = file => readFileSync(file, "utf8").split("\n").filter(Boolean).map(line => JSON.parse(line))
const requests = () => entries(log)
mkdirSync(folder)
writeFileSync(source, original)
writeFileSync(join(folder, "notes.py"), '# Not selected\nexample = "unselected-marker"\n')
mkdirSync(join(folder, "tests"))
writeFileSync(join(folder, "tests", "test_refund.py"), '# sample test file')
writeFileSync(log, "")
writeFileSync(steers, "")

// Exercise the real loopback server, approval checks and filesystem in a temporary home.
const env = { PATH: "/usr/bin:/bin", HOME: place, BLUEFOLD_HOME: join(place, ".bluefold"), UV_OFFLINE: "1", PYTHONPATH: root }
const backend = spawn(join(root, ".venv/bin/python"), ["-B", "-c", `
import json, time
from pathlib import Path
from bluefold import agents, api, server

live = {}
def status(request_id):
    if request_id not in live:
        return dict(state="closed", canSteer=False, mode=None)
    ready = Path("ready").exists()
    return dict(state="running" if ready else "starting", canSteer=ready, mode="steer")

def steer(request_id, text):
    assert status(request_id)["canSteer"]
    if text == "Decline this instruction.":
        raise api.Problem("Agent declined the instruction.", "not_ready")
    live[request_id].append(text)
    with open("steers.jsonl", "a") as log:
        print(json.dumps([request_id, text]), file=log)
    return dict(mode="steer")

def ask(id, prompt, *args, **kwargs):
    turn = kwargs.get("request_id")
    with open("requests.jsonl", "a") as log:
        print(json.dumps([id, prompt, turn]), file=log)
    if json.loads(prompt)["requests"] in (["Wait for stop"], ["Wait for steer"]):
        assert turn and turn not in live
        live[turn] = []
        try:
            for _ in range(1000):
                kwargs["check"]()
                if Path("finish").exists():
                    return {"answer": ${JSON.stringify(answer)}, "steers": live[turn]}
                time.sleep(0.02)
            raise AssertionError("Stop or finish did not reach the agent")
        finally:
            del live[turn]
    if len(json.loads(prompt)["requests"]) == 2:
        return {"answer": ${JSON.stringify(revision)}}
    return {"answer": ${JSON.stringify(answer)}}

agents.ask = ask
agents.listing = lambda: [agents.shown("codex", agents.known("codex"), "program", offline=False)]
api.agent_choices = lambda **kwargs: None
api.steering_status = status
api.steer_agent = steer
api.set_agent_preference("codex")
server.serve(port=0, browser=False)
`], { cwd: place, env, stdio: ["ignore", "pipe", "inherit"] })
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
  page = await browser.newPage({ viewport: { width: 1250, height: 850 }, colorScheme: "dark" })
  page.setDefaultTimeout(7000)
  page.on("pageerror", e => errors.push(e.message))
  await page.route("**/*", route => {
    const url = new URL(route.request().url())
    if (url.origin === new URL(address).origin) return route.continue()
    errors.push("Unexpected request to " + url.origin)
    return route.abort()
  })
  const button = name => page.getByRole("button", { name, exact: true })
  const sidebar = name => page.locator("aside").getByRole("link", { name, exact: true }).click()
  const apply = button("Apply changes"), undo = button("Undo changes")
  const verify = page.getByRole("link", { name: "Verify change", exact: true })
  const diff = page.getByLabel("Changes in agent.py", { exact: true })
  const consent = page.getByRole("checkbox", { name: /^Send .*Codex/ })
  const connect = page.getByRole("link", { name: /^Connect an agent/ })
  const goal = "Leave the refund status unknown when a lookup returns no receipt."
  const preview = async () => {
    const before = requests().length
    await page.getByRole("checkbox", { name: /agent\.py/ }).check()
    await composer.fill(goal)
    if (screens && !before) await page.screenshot({ path: join(screens, "code-request.png"), fullPage: true, animations: "disabled" })
    await button("Preview request").click()
    await consent.waitFor()
    const send = button("Send to agent")
    assert.equal(await consent.isChecked(), false)
    assert.equal(await send.isDisabled(), true)
    assert.equal(requests().length, before, "Preview must not contact an agent")
    if (screens && !before) await page.screenshot({ path: join(screens, "code-approval.png"), fullPage: true, animations: "disabled" })
    assert.equal(read(), original)
    await consent.check()
    await send.click()
    await apply.waitFor()
    const sent = requests()
    assert.equal(sent.length, before + 1)
    const [agent, prompt] = sent.at(-1)
    assert.equal(agent, "codex")
    assert.deepEqual(JSON.parse(prompt), { requests: [goal], files: { "agent.py": original } }, "Only the selected file and request may go to the agent")
    await page.getByText(answer.summary, { exact: true }).waitFor()
    const lines = await diff.innerText()
    for (const part of [edit.old.trim(), edit.new.trim()]) assert.ok(lines.includes(part), "Missing in diff: " + part)
    assert.equal(read(), original, "Reviewing the diff must not write the file")
  }
  await page.goto(address + "#/home/agent")
  await page.evaluate(() => { window.bluefoldChooseAgentFolder = async () => null })
  await sidebar("Code")
  const shot = async name => {
    if (screens) await page.screenshot({ path: join(screens, "code-" + name + ".png"), fullPage: true, animations: "disabled" })
  }
  const composer = page.getByRole("textbox", {name: "Describe a change"})
  const attached = path => page.getByRole("checkbox", { name: "Attach " + path, exact: true })
  await page.getByLabel("Source folder", { exact: true }).fill("~/refund-agent")
  await composer.fill(goal)
  await button("Choose folder").click()
  assert.equal(await page.getByLabel("Source folder", { exact: true }).inputValue(), "~/refund-agent")
  await shot("start")
  await button("Open folder").click()
  await attached("agent.py").waitFor()
  assert.equal(await composer.inputValue(), goal)
  const splitter = page.getByRole("separator", { name: "Panel width" })
  const width = Number(await splitter.getAttribute("aria-valuenow"))
  await splitter.press("ArrowLeft")
  assert.equal(Number(await splitter.getAttribute("aria-valuenow")), width + 3)
  await splitter.dblclick()
  assert.equal(Number(await splitter.getAttribute("aria-valuenow")), width)
  await button("Collapse folders").click()
  assert.equal(await attached("tests/test_refund.py").isVisible(), false)
  await page.getByLabel("Find a file").fill("refund")
  await attached("tests/test_refund.py").waitFor()
  await page.getByLabel("Find a file").press("Tab")
  assert.equal(await page.getByLabel("Find a file").inputValue(), "tests/test_refund.py")
  await page.getByLabel("Find a file").press("Escape")
  assert.equal(await attached("tests/test_refund.py").isVisible(), false)
  await button("Expand folders").click()
  await button("View notes.py").click()
  const sourceView = page.getByRole("region", { name: "Source of notes.py" })
  assert.ok((await sourceView.innerText()).includes("unselected-marker"))
  await sourceView.press("Control+f")
  const inFile = page.getByRole("textbox", { name: "Find in file" })
  await inFile.fill("unsel")
  await inFile.press("Tab")
  assert.match(await inFile.inputValue(), /^unselected/)
  await page.getByRole("textbox", { name: "Find in file" }).fill("selected")
  await button("Next match").click()
  await page.getByText("2 of 2", {exact:true}).waitFor()
  await button("Close search").click()
  await button("Wrap lines").click()
  await button("Back to files").click()
  assert.equal(await attached("notes.py").isChecked(), false)
  assert.equal(await button("Preview request").isDisabled(), true)
  await composer.fill(goal + " @age")
  await page.getByRole("option", { name: "agent.py" }).waitFor()
  await composer.press("Enter")
  assert.equal(await attached("agent.py").isChecked(), true)
  assert.equal(await composer.inputValue(), goal + " @agent.py ")
  await button("View source agent.py").click()
  await page.getByRole("region", { name: "Source of agent.py" }).waitFor()
  await shot("source")
  await button("Detach").click()
  await button("Attach").click()
  await button("Back to files").click()
  await button("Toggle code panel").click()
  assert.equal(await attached("agent.py").isVisible(), false)
  await button("Toggle code panel").click()
  await composer.press("Control+Enter")
  await consent.waitFor()
  await button("Back to editing").click()
  assert.equal(requests().length, 0)
  assert.equal(read(), original)
  await preview()
  await sidebar("Home")
  await button("Agent").click()
  await connect.waitFor()
  await diff.waitFor({ state: "hidden" })
  await sidebar("Code")
  await diff.waitFor()
  assert.equal(requests().length, 1, "Returning to a draft should not request another edit")
  await page.setViewportSize({ width: 390, height: 815 })
  await diff.waitFor()
  assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), "The diff should scroll within its panel")
  if (screens) await page.screenshot({ path: join(screens, "code-diff-narrow.png"), fullPage: true, animations: "disabled" })
  await page.setViewportSize({ width: 1250, height: 850 })
  if (screens) {
    for (const colorScheme of ["dark", "light"]) {
      await page.emulateMedia({ colorScheme })
      await page.waitForSelector(colorScheme === "dark" ? "html.dark" : "html:not(.dark)")
      await page.mouse.move(420, 20)
      await page.screenshot({ path: join(screens, "code-diff-" + colorScheme + ".png"), fullPage: true, animations: "disabled" })
    }
  }
  // A new task gets a clean selection and its own composer. Switching and closing retain the first draft.
  await button("New task").click()
  await attached("agent.py").waitFor()
  assert.equal(await attached("agent.py").isChecked(), false)
  assert.equal(await composer.inputValue(), "")
  await composer.fill("A separate unsent request")
  await page.getByRole("button", { name: /^Leave the refund status/ }).click()
  await diff.waitFor()
  await button("Task 2").click()
  assert.equal(await composer.inputValue(), "A separate unsent request")
  await button("Close task").click()
  await button("Cancel").click()
  assert.equal(await composer.inputValue(), "A separate unsent request")
  await button("Close task").click()
  await page.getByRole("dialog").getByRole("button", {name: "Close task"}).click()
  await diff.waitFor()
  await button("Change folder").click()
  await page.getByRole("menuitem", {name:"Open another folder"}).click()
  await page.getByRole("textbox", {name:"Source folder"}).waitFor()
  await button("Close task").click()
  await diff.waitFor()
  await button("Files").click()
  assert.equal(await attached("notes.py").isDisabled(), true)
  await button("Changes · 1").click()
  await page.getByLabel("Side by side diff").click()
  assert.equal(await diff.getAttribute("data-split"), "true")
  await button("Comment on original line 3").click()
  await page.getByLabel("Line comment").fill("Context for review")
  await button("Add to request").click()
  await button("Remove comment on agent.py:3 (original)").click()
  await button("Comment on new line 3").click()
  await page.getByLabel("Line comment").fill("Keep this fallback for missing receipts.")
  await shot("comment")
  await page.getByLabel("Line comment").press("Control+Enter")
  await button("Remove comment on agent.py:3 (draft)").waitFor()
  assert.equal(await button("Preview request").isEnabled(), true)
  await button("New task").click()
  await attached("agent.py").waitFor()
  await button("Close task").click()
  await page.getByLabel("Feedback on agent.py:3 (draft)").fill("Keep the unknown status.")
  const combined = followup + "\n\nagent.py:3 (draft) — Keep the unknown status."
  // Revising previews the proposed file contents. Going back should retain the unmodified draft.
  await page.getByLabel("Refine this draft").fill(followup)
  await button("Preview request").click()
  await consent.waitFor()
  assert.equal(await consent.isChecked(), false)
  assert.ok((await page.locator("main").innerText()).includes(edit.new.trim()))
  await button("Back to editing").click()
  await diff.waitFor()
  assert.equal(requests().length, 1)
  assert.equal(read(), original)
  await button("Preview request").click()
  await consent.check()
  await button("Send to agent").click()
  await page.getByText(revision.summary, { exact: true }).waitFor()
  assert.deepEqual(JSON.parse(requests().at(-1)[1]), { requests: [goal, combined], files: { "agent.py": updated } })
  assert.equal(read(), original)
  for (const part of [edit.new, revision.edits[0].new]) assert.ok((await diff.innerText()).includes(part.trim()))
  await apply.click()
  await undo.waitFor()
  assert.equal(await button("Comment on new line 3").isVisible(), false)
  await button("New request").click()
  await attached("agent.py").waitFor()
  await page.getByRole("button", { name: /^Leave the refund status/ }).click()
  await undo.waitFor()
  assert.equal(read(), updated.replace(revision.edits[0].old, revision.edits[0].new))
  if (screens) await page.screenshot({ path: join(screens, "code-applied.png"), fullPage: true, animations: "disabled" })
  // A trip to verification must not lose the undo action.
  await verify.click()
  await page.waitForURL("**/#/cycle/verify")
  await sidebar("Code")
  await undo.click()
  await undo.waitFor({ state: "hidden" })
  assert.equal(read(), original, "Undo should restore the original bytes")

  // Start from a detected app this time, without running it or putting its folder in the URL.
  await sidebar("Home")
  await button("Agent").click()
  await connect.click()
  await page.getByLabel("Source folder or Python script").fill("~/refund-agent")
  await button("Detect").click()
  await button("Edit code").click()
  await page.waitForURL("**/#/code")
  await preview()
  // An edit made outside Yoomi between review and apply must survive both apply and discard.
  const external = original + "\n# Edited in another window\n"
  writeFileSync(source, external)
  await apply.click()
  await page.getByText(/file changed/i).first().waitFor()
  assert.equal(read(), external)
  await button("Discard").click()
  await apply.waitFor({ state: "hidden" })
  assert.equal(read(), external)

  assert.equal(requests().length, 3)
  const follow = page.getByRole("textbox", { name: "Follow-up message", exact: true })
  const steer = async action => {
    const [response] = await Promise.all([page.waitForResponse(r => r.url().endsWith("/api/steer_agent")), action()])
    assert.ok(response.ok(), "The running turn should accept the instruction")
  }
  await composer.fill("Wait for stop")
  await button("Preview request").click()
  await consent.check()
  await button("Send to agent").click()
  await button("Stop").waitFor()
  for (let i = 0; i < 100 && requests().length < 4; i++) await page.waitForTimeout(25)
  assert.equal(requests().length, 4)
  assert.equal(await button("Close task").isDisabled(), true)
  const stopped = requests().at(-1)[2]
  assert.ok(stopped, "Approved requests carry a turn ID")
  await follow.fill("Remove this draft")
  assert.equal(await button("Steer").isDisabled(), true, "Steer waits for the provider to accept input")
  await follow.press("Enter")
  assert.equal(await button("Steer queued message").isDisabled(), true)
  await button("Edit queued message").click()
  assert.equal(await follow.inputValue(), "Remove this draft")
  await button("Queue").click()
  await button("Remove queued message").click()
  assert.deepEqual(entries(steers), [], "Editing a queued draft stays local")
  writeFileSync(join(place, "ready"), "")
  await follow.fill("Decline this instruction.")
  await button("Steer").click()
  await page.getByText("Agent declined the instruction.").waitFor()
  assert.equal(await follow.inputValue(), "Decline this instruction.", "Keep unacknowledged instructions editable")
  const first = "Keep the public function name."
  await follow.fill(first)
  await follow.press("Enter")
  await shot("steering")
  await steer(() => button("Steer queued message").click())
  await button("Steer queued message").waitFor({ state: "hidden" })
  const second = "Keep the function signature."
  await follow.fill(second)
  await steer(() => follow.press("Control+Enter"))
  const third = "Keep the original indentation."
  await follow.fill(third)
  await follow.press("Enter")
  await steer(() => follow.press("Control+Enter"))
  await button("Steer queued message").waitFor({ state: "hidden" })
  const later = "Check the empty receipt next."
  const unsent = "Explain the return value."
  await follow.fill(later)
  await button("Queue").click()
  await follow.fill(unsent)
  await button("Stop").click()
  await page.getByText(/Code request stopped/).waitFor()
  assert.equal(await composer.inputValue(), ["Wait for stop", first, second, third, later, unsent].join("\n\n"), "Keep stopped work in one editable draft")
  assert.deepEqual(entries(steers), [[stopped, first], [stopped, second], [stopped, third]])
  assert.equal(requests().length, 4, "Steering must not start another request")
  assert.equal(read(), external)

  // An accepted instruction belongs to this turn. A queued draft still needs a reviewed follow-up.
  await composer.fill("Wait for steer")
  await button("Preview request").click()
  await consent.check()
  await button("Send to agent").click()
  await follow.fill(later)
  await follow.press("Enter")
  await follow.fill(first)
  await steer(() => button("Steer").click())
  const completed = requests().at(-1)[2]
  assert.notEqual(completed, stopped)
  writeFileSync(join(place, "finish"), "")
  await apply.waitFor()
  assert.equal(await page.getByLabel("Refine this draft").inputValue(), later)
  assert.deepEqual(entries(steers), [[stopped, first], [stopped, second], [stopped, third], [completed, first]])
  await button("Preview request").click()
  await consent.waitFor()
  assert.equal(await consent.isChecked(), false)
  assert.equal(requests().length, 5, "A queued draft needs explicit approval")
  assert.equal(read(), external)
  assert.deepEqual(errors, [])
  console.log("Code passed. Local source, attachments, task switching, line feedback, request approval, steering, queued drafts, stop, diff, apply, undo, external changes, discard and verification.")
} catch (e) {
  if (page) console.error((await page.locator("body").innerText()).slice(-1600))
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
