// Browser exercise for the local server, detached team workers and real Git worktrees.
// The provider adapter is stubbed in this temporary home, including in child processes.
import assert from "node:assert/strict"
import { execFileSync, spawn } from "node:child_process"
import { mkdirSync, mkdtempSync, readFileSync, realpathSync, rmSync, writeFileSync } from "node:fs"
import { tmpdir } from "node:os"
import { join, resolve } from "node:path"
import { fileURLToPath } from "node:url"
import { chromium } from "playwright"
import { checkMemory } from "./team-memory-check.mjs"

const root = fileURLToPath(new URL("../", import.meta.url))
const home = realpathSync(mkdtempSync(join(tmpdir(), "bluefold-team-")))
const screens = process.argv[2]
if (screens) mkdirSync(screens, { recursive: true })
const env = { HOME: home, PATH: "/usr/bin:/bin", BLUEFOLD_HOME: join(home, ".bluefold"), UV_OFFLINE: "1",
  PYTHONDONTWRITEBYTECODE: "1", PYTHONPATH: home + ":" + root, TEST_WEB: resolve(process.env.BLUEFOLD_TEST_WEB || join(root, "bluefold/web")) }
const repo = join(home, "serving")
mkdirSync(repo)
const git = (...args) => execFileSync("git", args, { cwd: repo, env })
git("init", "-q")
const file = join(repo, "inference.py")
writeFileSync(file, "PREFILL_BATCH = 8\n")
writeFileSync(join(repo, "notes.md"), "private notes\n")
git("add", ".")
git("-c", "user.email=test@example.org", "-c", "user.name=Test", "commit", "-qm", "Baseline")
const log = join(home, "requests.jsonl")
writeFileSync(log, "")
const requests = () => readFileSync(log, "utf8").split("\n").filter(Boolean).map(line => JSON.parse(line))

writeFileSync(join(home, "sitecustomize.py"), `
import json, time
from pathlib import Path
from bluefold import team_runtime

def respond(profile, prompt, schema, role, model=None, effort=None, **options):
    home = Path.home()
    data = json.loads(prompt)
    with (home / "requests.jsonl").open("a") as stream:
        print(json.dumps(dict(provider=profile.agent, account=profile.name, prompt=data)), file=stream)
    assert list(data["files"]) == ["inference.py"]
    if "workers" in data:
        return {"answer": {"workers": [
            dict(role=w["role"], instruction="Tune prefill batching in inference.py." if i == 0 else w["instruction"])
            for i, w in enumerate(data["workers"])
        ]}}
    emit = options["emit"]
    if data["role"] == "Inference engineer" and data["request"].startswith("Tune prefill"):
        emit(dict(type="status", text="Starting Codex", canSteer=False))
        emit(dict(type="status", text="Waiting for a response", canSteer=True))
        emit(dict(type="status", text="Analyzing request", canSteer=True))
        emit(dict(type="status", text="Receiving structured reply", canSteer=True))
        emit(dict(type="delta", text="The prefill batch is set to 8. I’ll compare a smaller batch against the same workload."))
        emit(dict(type="usage", usage=dict(scope="message", inputTokens=1200, outputTokens=26)))
        end = time.monotonic() + 70
        while time.monotonic() < end:
            options["check"]()
            steer = options["pending"]()
            if steer:
                emit(dict(type="sent", id=steer["id"]))
                while not (home / "confirm").exists() and time.monotonic() < end:
                    options["check"]()
                    time.sleep(.05)
                emit(dict(type="steer", id=steer["id"], accepted=True))
                assert steer["text"] == "Try a prefill batch of four."
                return {"inputTokens": 1400, "outputTokens": 63, "answer": dict(message="Reduced the prefill batch from 8 to 4. Check P95 under identical load.",
                    edits=[dict(path="inference.py", old="PREFILL_BATCH = 8", new="PREFILL_BATCH = 4")])}
            time.sleep(.05)
        raise AssertionError("Missing steering instruction")
    if data["role"] == "Output reviewer" and not (home / "review.started").exists():
        (home / "review.started").touch()
        emit(dict(type="status", text="Comparing outputs", canSteer=False))
        for _ in range(800):
            options["check"]()
            time.sleep(.05)
    if data["request"] == "Try another batch.":
        assert "PREFILL_BATCH = 4  # local trial" in data["files"]["inference.py"]
        emit(dict(type="status", text="Inspecting local changes", canSteer=True))
        sent = False
        for _ in range(800):
            options["check"]()
            if not sent and (steer := options["pending"]()):
                emit(dict(type="sent", id=steer["id"]))
                sent = True
            time.sleep(.05)
    message = "Compare P95 at the same concurrency."
    if data.get("handoff"):
        assert "+PREFILL_BATCH = 4" in data["handoff"]
        message = "Reviewed the proposed batch change."
    elif data["request"] == "What should we measure next?":
        assert "PREFILL_BATCH = 4" in data["files"]["inference.py"]
        message = "Compare throughput and pass rate."
    return {"answer": dict(message=message, edits=[])}

team_runtime.invoke = respond
`)

const backend = spawn(join(root, ".venv/bin/python"), ["-c", `
from pathlib import Path
import os
from bluefold import agent_accounts, agents, api, server
agents.listing = lambda: []
server.WEB = Path(os.environ["TEST_WEB"])
agent_accounts.add("codex", "Engineering")
project = api.make_project("Team tests")["folder"]
api.example_traces(project)
preview = api.inference_preview(project, "1.7", "1.8")
api.save_inference_comparison(project, "1.7", "1.8", preview["stamp"])
server.serve(port=0, browser=False)
`], { cwd: home, env, stdio: ["ignore", "pipe", "inherit"] })

let browser, page
try {
  const address = await new Promise((resolve, reject) => {
    let text = ""
    backend.stdout.on("data", data => {
      text += data
      const found = text.match(/open at (http:\S+)/)
      if (found) resolve(found[1])
    })
    backend.on("error", reject)
    backend.on("exit", () => reject(Error("Test server exited")))
  })
  const errors = []
  browser = await chromium.launch()
  page = await browser.newPage({ viewport: { width: 1320, height: 840 }, colorScheme: "dark" })
  page.setDefaultTimeout(12000)
  page.on("pageerror", error => errors.push(error.message))
  let disconnect = false
  await page.route("**/*", route => {
    if (disconnect && new URL(route.request().url()).pathname === "/api/team_status") return route.abort()
    if (new URL(route.request().url()).origin === new URL(address).origin) return route.continue()
    errors.push("Unexpected request outside Yoomi")
    return route.abort()
  })
  const button = name => page.getByRole("button", { name, exact: true })
  const field = name => page.getByLabel(name, { exact: true }).filter({ visible: true })
  const click = name => button(name).click()
  const shown = text => page.getByText(text, { exact: true }).filter({ visible: true }).first().waitFor()
  async function shot(name) {
    assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), name)
    if (screens) await page.screenshot({ path: join(screens, name + ".png"), animations: "disabled" })
  }
  const goal = "Lower P95 latency without losing correct answers."
  await page.goto(address + "#/team")
  await page.getByRole("radio", { name: "Inference", exact: true }).click()
  await field("Goal").fill(goal)
  await field("Source folder").fill(repo)
  await shot("team-goal")
  await click("Plan with Yoomi")
  assert.ok(await field("Select inference.py").isChecked())
  assert.ok(!await field("Select notes.md").isChecked())
  await page.locator("summary").filter({hasText: "Project evidence"}).first().click()
  await page.getByRole("checkbox", { name: /^Include evidence Inference comparison/ }).first().check()
  await click("Add agent")
  await field("Role 3").fill("Output reviewer")
  await field("Instructions 3").fill("Check that output quality stays the same.")
  await field("Agent 3").selectOption("codex")
  await field("Account 3").selectOption({ label: "Engineering" })
  assert.equal(requests().length, 0)
  await click("Refine with Codex")
  await click("Refine plan")
  await page.getByRole("dialog").waitFor({ state: "hidden" })
  assert.match(await field("Instructions 1").inputValue(), /Tune prefill/)
  await shot("team-plan")
  await click("Review plan")
  assert.ok(await button("Start team").isDisabled())
  assert.equal(requests().length, 1)
  assert.match(requests()[0].prompt.briefing[0].context, /1 regressed/)
  await page.getByRole("checkbox", { name: /^I approve/ }).check()
  await click("Start team")
  await shown("Receiving structured reply")
  const logView = page.getByRole("log", { name: "Task activity" })
  await logView.getByText("Local worker responding").waitFor()
  await logView.getByText(/First text in .*Message tokens 1,200 in \/ 26 out/).waitFor()
  await logView.getByText("Checked 1 selected file").click()
  await logView.getByText("inference.py", { exact: true }).waitFor()
  assert.equal(await button("Current turn activity").getAttribute("aria-expanded"), "true")
  await click("Current turn activity")
  assert.equal(await button("Current turn activity").getAttribute("aria-expanded"), "false")
  await click("Current turn activity")
  await button("Output reviewer").filter({ hasText: "Comparing outputs" }).waitFor()
  await shot("team")
  await click("Output reviewer")
  await shown("Comparing outputs")
  await click("Pause")
  await click("Resume")
  await click("Resume task")
  await shown("Compare P95 at the same concurrency.")
  await click("Inference engineer")
  const next = "What should we measure next?"
  const draft = "Check memory use as well."
  const queue = page.getByRole("list", { name: "Queued follow-ups" })
  await field("Follow-up").fill(next)
  disconnect = true
  await button("Retry now").waitFor()
  assert.equal(await field("Follow-up").inputValue(), next)
  assert.equal(await button("Queue").isDisabled(), true)
  await field("Follow-up").fill(draft)
  await shot("team-reconnect")
  disconnect = false
  await click("Retry now")
  await button("Retry now").waitFor({state:"hidden"})
  assert.equal(await field("Follow-up").inputValue(), draft)
  await field("Follow-up").fill(next)
  await click("Queue")
  await shown("Queued for the next turn")
  await field("Follow-up").fill("Try a prefill batch of two.")
  await click("Queue")
  await queue.getByText("Try a prefill batch of two.").waitFor()
  await field("Follow-up").fill("Remove this message.")
  await click("Queue")
  await queue.getByText("Remove this message.").waitFor()
  await click("Remove queued message 3")
  await queue.getByText("Remove this message.").waitFor({ state: "detached" })
  await field("Follow-up").fill(draft)
  await click("Edit queued message 2")
  await field("Queued message").fill("Try a prefill batch of four.")
  disconnect = true
  await button("Retry now").waitFor()
  assert.equal(await button("Save").isDisabled(), true)
  disconnect = false
  await button("Retry now").waitFor({ state: "hidden" })
  assert.equal(await field("Queued message").inputValue(), "Try a prefill batch of four.")
  assert.equal(await field("Follow-up").inputValue(), draft)
  await click("Save")
  await queue.getByText("Try a prefill batch of four.").waitFor()
  await click("Move queued message 2 earlier")
  await queue.locator("li").first().getByText("Try a prefill batch of four.").waitFor()
  assert.equal(await field("Follow-up").inputValue(), draft)
  await shot("team-queue")
  await page.setViewportSize({ width: 390, height: 844 })
  await shot("team-queue-mobile")
  await page.setViewportSize({ width: 1320, height: 840 })
  await click("Steer now with queued message 1")
  await shown("Waiting for Codex to confirm")
  assert.equal(await queue.locator("li").count(), 1)
  assert.equal(await field("Follow-up").inputValue(), draft)
  await button("Inference engineer").filter({ hasText: "Receiving structured reply" }).waitFor()
  await logView.getByText("Try a prefill batch of four.").waitFor()
  assert.equal(await logView.getByText(/Confirmed/).count(), 0)
  assert.equal(await button("Steer").isDisabled(), true)
  await shown("Queued for the next turn")
  await shot("team-sent")
  await page.clock.setFixedTime(new Date(Date.now() + 120000))
  await shown("The current turn is still open. Wait for confirmation before sending again.")
  await logView.getByText(/No new activity for/).waitFor()
  await logView.getByText(/Local worker last seen/).waitFor()
  await shot("team-steer")
  await page.setViewportSize({ width: 390, height: 844 })
  await shot("team-steer-mobile")
  await page.setViewportSize({ width: 390, height: 644 })
  await logView.evaluate(el => { el.scrollTop = el.scrollHeight })
  await button("Show current activity").waitFor()
  await shot("team-pinned")
  await click("Show current activity")
  await button("Show current activity").waitFor({ state: "hidden" })
  await click("Jump to latest")
  await page.setViewportSize({ width: 1320, height: 840 })
  await page.clock.setFixedTime(new Date())
  await click("Output reviewer")
  await shown("Compare P95 at the same concurrency.")
  await click("Inference engineer")
  await shown("Waiting for Codex to confirm")
  await click("Edit queued message 1")
  await field("Queued message").fill("Unsaved change.")
  writeFileSync(join(home, "confirm"), "yes")
  await shown("Compare throughput and pass rate.")
  await shown("The queue changed. Copy your edit before closing.")
  assert.equal(await button("Save").isDisabled(), true)
  assert.equal(await field("Queued message").inputValue(), "Unsaved change.")
  assert.equal(await field("Follow-up").inputValue(), draft)
  await click("Cancel")
  await logView.getByText(/Turn tokens 1,400 in \/ 63 out/).waitFor()
  assert.equal(requests().filter(r => r.prompt.request === next).length, 1)
  assert.doesNotMatch(JSON.stringify(requests()), /Remove this message|Unsaved change|batch of two|Check memory use/)
  await field("Follow-up").fill("")
  await logView.getByText(/Confirmed in/).waitFor()
  assert.equal(await logView.getByRole("button", { name: "Past turn activity" }).count(), 2)
  await logView.getByRole("button", { name: "Past turn activity" }).first().click()
  await shown("Updated 1 file in the worktree")
  await shot("team-receipt")
  await logView.evaluate(el => { el.scrollTop = 0 })
  await click("Jump to latest")
  await button("Jump to latest").waitFor({ state: "hidden" })
  await shown("Try a prefill batch of four.")
  await click("Review changes · 1 file")
  await shown("+PREFILL_BATCH = 4")
  await shot("team-changes")
  assert.equal(readFileSync(file, "utf8"), "PREFILL_BATCH = 8\n")
  await click("Benchmark reviewer")
  await click("Conversation")
  await field("Include teammate results").selectOption({ label: "Inference engineer · Codex" })
  await field("Follow-up").fill("Review the proposed patch.")
  await click("Send")
  await shown("Teammate report and changes")
  await click("Send follow-up")
  await shown("Reviewed the proposed batch change.")
  await click("Inference engineer")
  await click("Files")
  await field("File contents").fill("PREFILL_BATCH = 4  # local trial\n")
  await click("Save file")
  await shown("Saved inference.py")
  await click("Terminal")
  await field("Command").fill("grep 'local trial' inference.py && echo local-only")
  await click("Run")
  await click("Run command")
  await shown("Exit 0")
  await field("Compare command").fill("grep -q 'local trial' inference.py")
  await click("Compare versions")
  await click("Run both checks")
  const result = "Baseline failed · Candidate passed"
  await shown(result)
  await shot("team-terminal")
  await click("Changes")
  await page.getByText(result, { exact: false }).filter({ visible: true }).waitFor()
  await shot("team-verification")
  await shown("+PREFILL_BATCH = 4  # local trial")
  await click("Apply changes")
  await click("Confirm apply")
  await button("Undo changes").waitFor()
  assert.equal(readFileSync(file, "utf8"), "PREFILL_BATCH = 4  # local trial\n")
  await click("Undo changes")
  await click("Confirm undo")
  await button("Apply changes").waitFor()
  assert.equal(readFileSync(file, "utf8"), "PREFILL_BATCH = 8\n")
  await click("Conversation")
  await field("Follow-up").fill("Try another batch.")
  await click("Send")
  await click("Send follow-up")
  await shown("Inspecting local changes")
  const correction = "Keep the same input length."
  await field("Follow-up").fill(correction)
  await click("Steer")
  await shown("Waiting for Codex to confirm")
  await field("Follow-up").fill(draft)
  await click("Stop")
  await shown("Stopped")
  await button("Restore to draft").waitFor()
  assert.equal(await button("Restore to draft").isDisabled(), true)
  assert.equal(await field("Follow-up").inputValue(), draft)
  await field("Follow-up").fill("")
  const beforeRestore = requests().length
  await click("Restore to draft")
  assert.equal(await field("Follow-up").inputValue(), correction)
  assert.equal(requests().length, beforeRestore)
  await shot("team-restore")
  await field("Follow-up").fill("")
  await click("Optimize")
  await page.waitForFunction(() => document.querySelector('[aria-label="Candidate values"]')?.value === "2, 8, 16")
  await field("Candidate values").fill("2, 8")
  await field("Check command").fill(String.raw`n=$(awk '{print $3}' inference.py)
echo "{\"p95_ms\":$n,\"cases\":{\"first\":true,\"second\":true}}"`)
  await click("Review experiment")
  await page.getByRole("checkbox", { name: /^I approve/ }).check()
  const beforeRuns = requests().length
  await click("Start experiment")
  await page.getByText("Verified on repeat", { exact: true }).waitFor({ timeout: 45000 })
  assert.equal(requests().length, beforeRuns)
  await shot("team-lab")
  await checkMemory(page)
  await shot("team-memory")
  await click("New goal")
  await field("Goal").waitFor()
  await page.getByRole("radio", { name: "Inference", exact: true }).click()
  await field("Goal").fill("Check a later change in inference.py")
  await field("Source folder").fill(repo)
  await click("Plan with Yoomi")
  await page.getByText("Project memory", { exact: true }).first().click()
  await page.getByLabel("Search memory", { exact: true }).filter({ visible: true }).fill("Review warmup")
  await page.getByRole("checkbox", { name: /^Include Lower P95/ }).first().check()
  await click("Review plan")
  await page.getByRole("dialog").getByText(/Review warmup before the next run/).waitFor()
  await page.getByRole("checkbox", { name: /^I approve/ }).check()
  await click("Start team")
  await shown("Compare P95 at the same concurrency.")
  assert.ok(requests().some(r => r.prompt.briefing?.some(b => b.kind === "memory" && b.context.includes("Review warmup"))))
  await click("Terminal")
  await page.getByText("Previous checks", { exact: true }).click()
  await click("Use command")
  assert.equal(await field("Compare command").inputValue(), "grep -q 'local trial' inference.py")
  assert.doesNotMatch(await field("Terminal output").innerText(), /local trial/)
  await click("Delete team")
  await page.getByRole("dialog").getByRole("button", { name: "Delete team" }).click()
  await field("Goal").waitFor()
  await click("Saved goals")
  await page.getByRole("menuitemradio", { name: /Lower P95 latency/ }).click()
  await shown("Stopped")
  await page.goto(address + "#/home")
  await page.getByRole("link", { name: "Agent team", exact: true }).click()
  await page.getByRole("heading", { name: goal }).waitFor()
  await page.reload()
  await page.getByRole("heading", { name: goal }).waitFor()
  await shown("Compare throughput and pass rate.")
  await page.setViewportSize({ width: 840, height: 660 })
  await click("Files")
  assert.equal(await field("File contents").inputValue(), "PREFILL_BATCH = 4  # local trial\n")
  await shot("team-small")
  await click("Delete team")
  await page.getByRole("dialog").getByRole("button", { name: "Delete team" }).click()
  await field("Goal").waitFor()
  const sent = requests()
  assert.ok(sent.some(r => r.account === "Engineering" && r.provider === "codex"))
  assert.ok(sent.some(r => r.provider === "claude" && r.prompt.handoff))
  assert.doesNotMatch(JSON.stringify(sent), /private notes|local-only|Receiving structured reply|Checked 1 selected file/)
  assert.deepEqual(errors, [])
  console.log("Passed local planning, approved refinement, three workers, reconnection, activity and counts, pause/resume/stop, queue editing and live promotion, handoff, file editing, terminal, paired checks, apply/undo, optimization, protected memory and recovery.")
} catch (error) {
  if (page) console.error((await page.locator("body").innerText()).slice(-2000))
  throw error
} finally {
  await browser?.close()
  if (backend.exitCode === null && backend.pid) {
    const end = new Promise(resolve => backend.once("exit", resolve))
    backend.kill("SIGINT")
    await end
  }
  rmSync(home, { recursive: true, force: true })
}
