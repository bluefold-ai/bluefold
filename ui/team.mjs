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
writeFileSync(join(home, "nvidia-smi"), [
  "#!/bin/sh",
  'echo "0, GPU-34319582-d595-d1c7-d1d2-179bcfa61660, NVIDIA H100 80GB HBM3, 570.86.10, 54912, 81559, 86, 57, 390, 71, 1830, 2619"',
  "",
].join("\n"), { mode: 0o755 })
const env = { HOME: home, PATH: home + ":/usr/bin:/bin", BLUEFOLD_HOME: join(home, ".bluefold"), UV_OFFLINE: "1",
  PYTHONDONTWRITEBYTECODE: "1", PYTHONPATH: home + ":" + root, TEST_WEB: resolve(process.env.BLUEFOLD_TEST_WEB || join(root, "bluefold/web")) }
const repo = join(home, "serving")
mkdirSync(repo)
const git = (...args) => execFileSync("git", args, { cwd: repo, env })
git("init", "-q")
const file = join(repo, "inference.py")
writeFileSync(file, "PREFILL_BATCH = 8\n")
writeFileSync(join(repo, "package.json"), JSON.stringify({ scripts: { "dev-all": "node backend/server.js" } }))
writeFileSync(join(repo, "start.sh"), `python3 -u - <<'SERVER'
import socket, time
with socket.socket() as listener:
    listener.bind(("127.0.0.1", 0))
    listener.listen()
    print("Fixture is listening", listener.getsockname()[1])
    time.sleep(50)
SERVER
`)
writeFileSync(join(repo, "notes.md"), "private notes\n")
writeFileSync(join(repo, "replay"), [
  "if grep -q 'PREFILL_BATCH = 8' inference.py; then",
  `  echo '{"workload":"fixed-load-1","cases":{"short":true,"long":true},"p95_ms":182,"ttft_ms":55,"throughput":32,"accuracy":1}'`,
  "else",
  `  echo '{"workload":"fixed-load-1","cases":{"short":true,"long":false},"p95_ms":153,"ttft_ms":40,"throughput":38,"accuracy":0.5}'`,
  "fi",
].join("\n"))
git("add", ".")
git("-c", "user.email=test@example.org", "-c", "user.name=Test", "commit", "-qm", "Baseline")
const log = join(home, "requests.jsonl")
writeFileSync(log, "")
const roleChecks = () => readFileSync(join(home, "role-checks.jsonl"), "utf8").trim().split("\n").length
const requests = () => readFileSync(log, "utf8").split("\n").filter(Boolean).map(line => JSON.parse(line))

writeFileSync(join(home, "sitecustomize.py"), `
import json, time
from pathlib import Path
from bluefold import team_runtime

def respond(profile, prompt, schema, role, model=None, effort=None, **options):
    home = Path.home()
    data = json.loads(prompt)
    if "roleCheck" in data:
        from tests.role_answers import solve
        assert set(data) == {"roleCheck"}
        with (home / "role-checks.jsonl").open("a") as stream:
            print(json.dumps(data), file=stream)
        return {"answer": solve(data["roleCheck"])}
    with (home / "requests.jsonl").open("a") as stream:
        print(json.dumps(dict(provider=profile.agent, account=profile.name, model=model, effort=effort, prompt=data)), file=stream)
    if data.get("goal") == "Reduce inference latency with managed review.":
        if "reports" in data:
            assert len(data["reports"]) == 2
            assert "files" not in data
            if data["request"] == "Which case should we check?":
                options["emit"](dict(type="delta", text="Checking the review evidence"))
                time.sleep(1.6)
                return {"answer": dict(message="Check the long prompt first.")}
            if data["request"] == "Revisit the trade-off.":
                assert "+PREFILL_BATCH = 6" in data["reports"][0]["diff"]
                assert "fits six prompts" in data["reports"][1]["message"]
                return {"answer": dict(message="The revised batch fits six prompts. Verify it under the same load.")}
            assert "Keep the same workload" in data["reports"][1]["message"]
            return {"answer": dict(message="Test the smaller prefill batch before applying it. Compare P95 and correctness on the same prompts.")}
        if data["allowEdits"]:
            if data["request"] == "Revisit the trade-off.":
                assert "PREFILL_BATCH = 4" in data["files"]["inference.py"]
                if data.get("handoff"):
                    assert "Submit six concurrent prompts." in data["handoff"]
                    return {"answer": dict(message="Raised the batch to six.",
                        edits=[dict(path="inference.py", old="PREFILL_BATCH = 4", new="PREFILL_BATCH = 6")])}
                return {"answer": dict(message="The smaller batch is still a candidate.", edits=[])}
            return {"answer": dict(message="Proposed a smaller batch.", compareCommand="sh replay",
                edits=[dict(path="inference.py", old="PREFILL_BATCH = 8", new="PREFILL_BATCH = 4")])}
        candidate, = json.loads(data["handoff"])
        assert set(candidate) == {"candidate", "diff"} and data["history"] == []
        assert "PREFILL_BATCH = 8" in data["files"]["inference.py"]
        if "+PREFILL_BATCH = 6" in candidate["diff"]:
            assert "Submit six concurrent prompts." not in prompt
            return {"answer": dict(message="The revised batch fits six prompts.", edits=[], findings=[])}
        assert "+PREFILL_BATCH = 4" in candidate["diff"]
        if data["request"] == "Revisit the trade-off.":
            finding = dict(candidate=candidate["candidate"], path="inference.py", case="Submit six concurrent prompts.",
                           expected="Six prompts fit in a single batch.", observed="Only four prompts fit in the current batch.")
            return {"answer": dict(message="The batch cannot hold six prompts.", edits=[], findings=[finding])}
        return {"answer": dict(message="Keep the same workload and check long prompts.", edits=[], findings=[])}
    if "question" in data:
        assert list(data["files"]) == ["inference.py"]
        return {"answer": dict(answer="The entry file configures a prefill batch of eight.",
            references=[dict(path="inference.py", line=1)])}
    if data.get("request") == "How do I run this project?":
        assert set(data["startupFiles"]) == {"package.json", "start.sh"}
        assert "startupFiles" in role and not data.get("allowEdits")
        return {"answer": dict(message="Found dev-all. Check the scheduler before starting.", edits=[])}
    assert "startupFiles" not in data
    if "toolsRemaining" in data:
        assert data["availableFiles"] == ["inference.py"]
        def tool(message, name, argument=""):
            return {"answer": dict(message=message, edits=[], tool=dict(name=name, argument=argument))}
        results = data["toolResults"]
        if data["request"] == "Check the working copy again.":
            if not results:
                return tool("Check that the module imports.", "run_command", "python3 -c 'import inference'")
            assert results[-1]["state"] == "declined" and data["toolsRemaining"] == 0
            return {"answer": dict(message="Skipped the import check.", edits=[])}
        if not results:
            assert not data["files"]
            return tool("Locate the batch setting in the selected source.", "search", "PREFILL_BATCH")
        if len(results) == 1:
            assert results[0]["hits"][0]["line"] == 1
            return tool("Read the configuration before checking its value.", "read_file", "inference.py")
        if len(results) == 2:
            assert "PREFILL_BATCH = 4" in data["files"]["inference.py"]
            return tool("Check that the proposed batch size is four.", "run_command",
                        "grep PREFILL_BATCH inference.py && sleep 3 && grep -q 'PREFILL_BATCH = 4' inference.py")
        assert results[-1]["runs"]["candidate"]["code"] == 0 and "output" not in results[-1]
        assert "stamp" not in results[-1] and "diffStamp" not in results[-1]
        return tool("Batch size verified. The local check passed.", "finish")
    assert list(data["files"]) == ["inference.py"]
    if "workers" in data:
        return {"answer": {"workers": [
            dict(role=w["role"], instruction="Tune prefill batching in inference.py." if i == 0 else w["instruction"])
            for i, w in enumerate(data["workers"])
        ]}}
    if data["goal"].startswith("Why is my model slow on this GPU?"):
        assert data["area"] == "inference" and "GPU busy (%) 86" in data["goal"]
        assert "GPU-34319582" not in data["goal"]
        return {"answer": dict(message="Test a smaller prefill batch under fixed load.",
            compareCommand="sh replay", edits=[dict(path="inference.py", old="PREFILL_BATCH = 8", new="PREFILL_BATCH = 4")])}
    emit = options["emit"]
    if data["role"] == "Inference engineer" and data["request"].startswith("Tune prefill"):
        emit(dict(type="status", text="Starting Codex", canSteer=False))
        emit(dict(type="status", text="Waiting for a response", canSteer=True))
        emit(dict(type="status", text="Analyzing request", canSteer=True))
        emit(dict(type="status", text="Receiving structured reply", canSteer=True))
        emit(dict(type="delta", text="The prefill batch is set to 8. I’ll compare a smaller batch against the same workload."))
        emit(dict(type="usage", usage=dict(scope="message", inputTokens=1200, outputTokens=26)))
        end = time.monotonic() + 100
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
                    compareCommand="sh replay", edits=[dict(path="inference.py", old="PREFILL_BATCH = 8", new="PREFILL_BATCH = 4")])}
            time.sleep(.05)
        raise AssertionError("Missing steering instruction")
    if data["role"] == "Test engineer":
        return {"answer": dict(message="Try a batch size of six.",
            edits=[dict(path="inference.py", old="PREFILL_BATCH = 8", new="PREFILL_BATCH = 6")])}
    if data["role"] == "Output reviewer" and not (home / "review.started").exists():
        (home / "review.started").touch()
        emit(dict(type="status", text="Comparing outputs", canSteer=False))
        retry = False
        for _ in range(1200):
            options["check"]()
            if not retry and (home / "retry").exists():
                emit(dict(type="status", text="Rate limited · Retrying · Attempt 2 of 4", canSteer=False,
                          retryAtMs=round(time.time() * 1000) + 12000))
                retry = True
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
        assert "+PREFILL_BATCH = 4" in data["handoff"] and "+PREFILL_BATCH = 6" in data["handoff"]
        assert "Output reviewer" not in data["handoff"]
        message = "Reviewed the proposed batch change."
    elif data["request"] == "What should we measure next?":
        assert "PREFILL_BATCH = 4" in data["files"]["inference.py"]
        message = "Compare throughput and pass rate.\\n\\n**Check the batch size**\\n\\n\x60\x60\x60python\\nprint(PREFILL_BATCH)\\n\x60\x60\x60"
    return {"answer": dict(message=message, edits=[])}

team_runtime.invoke = respond
`)

const backend = spawn(join(root, ".venv/bin/python"), ["-c", `
from pathlib import Path
import os
from bluefold import agent_accounts, agents, api, choices, server
agents.listing = lambda: []
def catalog(agent, refresh=None):
    account = agents.active_profile(agent).id
    if account != "default" and not refresh:
        return None
    name = "Sonnet" if agent == "claude" else "GPT" if account == "default" else "Engineering"
    rows = [choices.model((name + "-" + variant).lower(), name + " " + variant, default=i == 0,
                          levels=["low", "high"], level="low") for i, variant in enumerate(["Standard", "Fast"])]
    return dict(choices.NOTHING, agent=agent, models=rows, usual=rows[0]["name"])
choices.look = catalog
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
  const discoveries = []
  await page.route("**/*", route => {
    if (new URL(route.request().url()).pathname === "/api/team_models") {
      const { agent, account, refresh } = route.request().postDataJSON()
      if (refresh) discoveries.push({ agent, account })
    }
    if (disconnect && new URL(route.request().url()).pathname === "/api/team_status") return route.abort()
    if (new URL(route.request().url()).origin === new URL(address).origin) return route.continue()
    errors.push("Unexpected request outside Yoomi")
    return route.abort()
  })
  const button = name => page.getByRole("button", { name, exact: true })
  const field = name => page.getByLabel(name, { exact: true }).filter({ visible: true })
  const click = name => button(name).click()
  const shown = text => page.getByText(text, { exact: true }).filter({ visible: true }).first().waitFor()
  async function checkTranscriptBounds() {
    assert.ok(await page.evaluate(() => document.documentElement.scrollHeight <= innerHeight),
      "Task history must not add blank space below the workspace")
  }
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
  await field("Yoomi Manager").uncheck()
  const toggle = n => button(new RegExp("^Edit task " + n + " · ")).click()
  const add = async role => {
    await click("Add member")
    await page.getByRole("menuitem", { name: "Add " + role }).click()
  }
  const modelPicker = n => button("Agent and model " + n)
  const sharedFiles = page.locator("summary").filter({ hasText: "Shared files" })
  const planEvidence = page.locator("summary").filter({ hasText: "Project evidence" }).first()
  await modelPicker(1).getByText("GPT Standard").waitFor()
  assert.equal(await field("Role 1").count(), 0)
  assert.deepEqual(discoveries, [])
  await shot("team-plan-default")
  await sharedFiles.click()
  assert.ok(await field("Select inference.py").isChecked())
  assert.ok(!await field("Select notes.md").isChecked())
  await sharedFiles.click()
  await planEvidence.click()
  await page.getByRole("checkbox", { name: /^Include evidence Inference comparison/ }).first().check()
  await planEvidence.click()
  await modelPicker(1).click()
  await shot("team-choose-model")
  await page.getByRole("radio", { name: "Claude Code", exact: true }).click()
  await page.getByRole("option", { name: "Sonnet Fast" }).waitFor()
  await page.keyboard.press("Escape")
  assert.match(await modelPicker(1).innerText(), /Codex/)
  await modelPicker(1).click()
  await field("Find a model of Codex").fill("fast")
  await page.keyboard.press("Enter")
  await modelPicker(1).getByText("GPT Fast").waitFor()
  await toggle(1)
  assert.deepEqual(await field("Effort 1").locator("option").evaluateAll(options => options.map(o => o.value)), ["", "low", "high"])
  await field("Effort 1").selectOption("high")
  await add("engineer")
  await click("Remove task 3")
  await add("reviewer")
  assert.equal(await field("Allow edits 3").isChecked(), false)
  assert.equal(await field("Role 3").inputValue(), "Correctness reviewer")
  await field("Role 3").fill("Output reviewer")
  await field("Instructions 3").fill("Check that output quality stays the same.")
  assert.equal(await field("Role 3").inputValue(), "Output reviewer")
  assert.equal(await field("Instructions 3").inputValue(), "Check that output quality stays the same.")
  await modelPicker(3).click()
  await page.getByRole("radio", { name: "Codex", exact: true }).click()
  await page.getByRole("option", { name: /^Default/ }).click()
  await field("Account 3").selectOption({ label: "Engineering" })
  await modelPicker(3).getByText("Default", { exact: true }).waitFor()
  await modelPicker(3).click()
  await page.getByRole("option", { name: "Engineering Fast" }).waitFor()
  assert.equal(await page.getByRole("option", { name: "GPT Fast" }).count(), 0)
  await field("Find a model of Codex").fill("test-private-id")
  await page.keyboard.press("Enter")
  await modelPicker(3).getByText("test-private-id").waitFor()
  await add("engineer")
  assert.equal(await field("Role 4").inputValue(), "Test engineer")
  assert.ok(await field("Role 4").evaluate(el => document.activeElement === el))
  assert.ok(await field("Allow edits 4").isChecked())
  assert.ok(await button("Add member").isDisabled())
  await shot("team-assignments")
  assert.equal(requests().length, 0)
  await toggle(1)
  await field("Use tools 1").check()
  await click("Refine with Codex")
  await click("Refine plan")
  await page.getByRole("dialog").waitFor({ state: "hidden" })
  assert.match(await field("Instructions 1").inputValue(), /Tune prefill/)
  assert.ok(await field("Use tools 1").isChecked())
  await field("Use tools 1").uncheck()
  await toggle(1)
  await shot("team-plan")
  await page.emulateMedia({ colorScheme: "light" })
  await page.waitForSelector("html:not(.dark)")
  await shot("team-plan-light")
  await page.emulateMedia({ colorScheme: "dark" })
  await page.waitForSelector("html.dark")
  await page.setViewportSize({ width: 420, height: 850 })
  await shot("team-plan-narrow")
  await modelPicker(2).click()
  await shot("team-model-narrow")
  await page.keyboard.press("Escape")
  await page.setViewportSize({ width: 1320, height: 840 })
  await click("Review plan")
  assert.ok(await button("Start team").isEnabled())
  assert.equal(requests().length, 1)
  assert.match(requests()[0].prompt.briefing[0].context, /1 regressed/)
  await click("Start team")
  await shown("Receiving structured reply")
  const logView = page.getByRole("log", { name: "Task activity" })
  assert.equal(await button("Current turn activity").getAttribute("aria-expanded"), "false")
  assert.equal(await logView.getByText(/Message tokens/).count(), 0)
  await click("Current turn activity")
  await logView.getByText("Local worker responding").waitFor()
  await logView.getByText(/First text in .*Message tokens 1,200 in \/ 26 out/).waitFor()
  await logView.getByText("Checked 1 selected file").click()
  await logView.getByText("inference.py", { exact: true }).waitFor()
  assert.equal(await button("Current turn activity").getAttribute("aria-expanded"), "true")
  await click("Current turn activity")
  assert.equal(await button("Current turn activity").getAttribute("aria-expanded"), "false")
  const agents = page.getByRole("navigation", { name: "Parallel tasks" })
  await agents.locator('button[aria-description*="Comparing outputs"]').waitFor()
  assert.equal(await button("Inference engineer").getAttribute("aria-pressed"), "true")
  assert.equal(await agents.getByRole("button").count(), 4)
  // The first icon identifies the role, including a custom one, independently of task status.
  const roleIcons = rows => rows.evaluateAll(items => items.map(item => item.querySelector(":scope > svg").innerHTML))
  const runningIcons = await roleIcons(agents.getByRole("button"))
  assert.equal(new Set(runningIcons).size, 4)
  await button("Output reviewer").hover()
  await page.getByRole("tooltip").getByText(/Comparing outputs · Codex · Engineering/).waitFor()
  await page.mouse.move(780, 490)
  await page.keyboard.press("Escape")
  await page.getByRole("tooltip").first().waitFor({ state: "detached" })
  await shot("team")
  await field("Follow-up").fill("What does inference.py configure?")
  await click("Ask")
  const ask = page.getByRole("dialog", { name: "Ask project" })
  await ask.getByText("inference.py:1", { exact: true }).waitFor()
  const queuedBeforeAsk = requests().length
  await ask.getByRole("button", { name: "Send to Codex" }).click()
  await ask.getByText("The entry file configures a prefill batch of eight.").waitFor()
  assert.equal(requests().length, queuedBeforeAsk + 1)
  await ask.getByRole("button", { name: "inference.py:1" }).click()
  await shot("team-project-answer")
  await page.keyboard.press("Escape")
  await ask.waitFor({state:"hidden"})
  assert.equal(await field("Follow-up").inputValue(), "What does inference.py configure?")
  await field("Follow-up").fill("")
  await button("Pause").waitFor()
  await click("Current turn activity")
  await logView.getByText("Checked 1 selected file").click()
  await click("Open inference.py in Files")
  assert.equal(await field("File contents").inputValue(), "PREFILL_BATCH = 8\n")
  assert.equal(await field("File contents").isEditable(), false)
  await click("Conversation")
  await click("Output reviewer")
  await shown("Comparing outputs")
  writeFileSync(join(home, "retry"), "yes")
  await logView.getByText("Rate limited · Retrying · Attempt 2 of 4").waitFor()
  await click("Current turn activity")
  await logView.getByText(/Next attempt in/).waitFor()
  await shot("team-retry")
  await page.clock.setFixedTime(new Date(Date.now() + 15000))
  await logView.getByText("Waiting for a provider update").waitFor()
  await page.clock.setFixedTime(new Date())
  await click("Pause")
  await click("Resume")
  assert.equal(await button("Resume task").count(), 0)
  await shown("Compare P95 at the same concurrency.")
  await click("Inference engineer")
  const original = "What should we check?"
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
  await field("Follow-up").fill(original)
  await page.route("**/api/team_control", route => route.abort(), { times: 1 })
  await click("Queue")
  await button("Check status").waitFor()
  assert.ok(await button("Queue").isDisabled())
  assert.equal(await field("Follow-up").inputValue(), original)
  await click("Dismiss")
  // Forward the command once, but drop the response after the worker saved it.
  await page.route("**/api/team_control", async route => {
    assert.match(route.request().postDataJSON().submissionId, /^[0-9a-f]{32}$/)
    assert.ok((await route.fetch()).ok())
    await route.abort()
  }, { times: 1 })
  await field("Follow-up").press("Control+Enter")
  await shown("Queued for the next turn")
  await page.waitForFunction(() => document.querySelector('[aria-label="Follow-up"]')?.value === "")
  assert.equal(await queue.locator("li").count(), 1)
  assert.equal(await button("Check status").count(), 0)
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
  await shown("Queue paused")
  await click("Resume queue")
  await shown("Queued for the next turn")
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
  assert.match(await button("Inference engineer").getAttribute("aria-description"), /Receiving structured reply/)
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
  await field("Queued message").fill(next)
  writeFileSync(join(home, "confirm"), "yes")
  await shown("Reduced the prefill batch from 8 to 4. Check P95 under identical load.")
  assert.equal(await field("Queued message").inputValue(), next)
  assert.equal(await field("Follow-up").inputValue(), draft)
  await click("Save")
  await queue.getByText(next).waitFor()
  await shown("Queue paused")
  assert.equal(requests().filter(r => [original, next].includes(r.prompt.request)).length, 0)
  await shot("team-held")
  await click("Review next")
  await page.getByRole("dialog").getByText(next, { exact: true }).waitFor()
  await click("Send next")
  await shown("Compare throughput and pass rate.")
  assert.equal(await field("Follow-up").inputValue(), draft)
  assert.equal(requests().some(r => r.prompt.request === original), false)
  const activity = logView.getByRole("button", { name: "Past turn activity" }).first()
  await activity.click()
  await logView.getByText(/Turn tokens 1,400 in \/ 63 out/).waitFor()
  await activity.click()
  assert.equal(requests().filter(r => r.prompt.request === next).length, 1)
  assert.doesNotMatch(JSON.stringify(requests()), /Remove this message|Unsaved change|batch of two|Check memory use/)
  await button("Copy code").waitFor()
  await logView.getByText("Compare throughput and pass rate.").evaluate(el => {
    const range = document.createRange()
    range.selectNodeContents(el)
    const selection = window.getSelection()
    selection.removeAllRanges()
    selection.addRange(range)
  })
  await button("Reply").last().click()
  assert.equal(await button("Jump to quoted reply").innerText(), "Compare throughput and pass rate.")
  assert.equal(await field("Follow-up").inputValue(), draft)
  await shot("team-quote")
  await page.setViewportSize({ width: 390, height: 780 })
  await shot("team-quote-mobile")
  await click("Jump to quoted reply")
  await page.setViewportSize({ width: 1320, height: 840 })
  await click("Preview message and files")
  await page.getByRole("dialog").getByText("> Compare throughput and pass rate. " + draft).waitFor()
  await click("Cancel")
  await field("Follow-up").press("Escape")
  assert.equal(await field("Follow-up").inputValue(), draft)
  assert.equal(await button("Remove quote").count(), 0)
  await field("Follow-up").fill("")
  await logView.getByText(/Confirmed in/).waitFor()
  assert.equal(await logView.getByRole("button", { name: "Past turn activity" }).count(), 2)
  await logView.getByRole("button", { name: "Past turn activity" }).first().click()
  await shown("Updated 1 file in the worktree")
  await shot("team-receipt")
  // Expanded history and copy-button live regions must scroll with the transcript only.
  await logView.evaluate(el => { el.scrollTop = el.scrollHeight })
  assert.ok(await logView.evaluate(el => el.scrollTop > 0))
  await checkTranscriptBounds()
  await logView.evaluate(el => { el.scrollTop = 0 })
  await click("Jump to latest")
  await button("Jump to latest").waitFor({ state: "hidden" })
  await shown("Try a prefill batch of four.")
  await click("Open current version of inference.py")
  await page.waitForFunction(() => document.querySelector('[aria-label="File contents"]')?.value === "PREFILL_BATCH = 4\n")
  await shot("team-file-link")
  await click("notes.md")
  await page.waitForFunction(() => document.querySelector('[aria-label="File contents"]')?.value === "private notes\n")
  await field("File contents").fill("Unsaved local-only note")
  await click("Open current version of inference.py")
  await shown("Save or discard your edits to open inference.py.")
  assert.equal(await field("File contents").inputValue(), "Unsaved local-only note")
  await click("Discard edits")
  await page.waitForFunction(() => document.querySelector('[aria-label="File contents"]')?.value === "PREFILL_BATCH = 4\n")
  await click("Conversation")
  await click("Review changes · 1 file")
  await shown("+PREFILL_BATCH = 4")
  await shot("team-changes")
  if (screens) await agents.screenshot({ path: join(screens, "agent-tabs.png"), animations: "disabled" })
  await click("Terminal")
  await click("Use suggested check")
  assert.equal(await field("Compare command").inputValue(), "sh replay")
  await click("Compare versions")
  assert.ok(await button("Run both checks").isDisabled())
  await page.getByRole("checkbox", { name: /^I trust this agent-suggested command/ }).check()
  await click("Run both checks")
  await shown("Regression detected")
  await click("Changes")
  const evidence = page.getByRole("region", { name: "Matched evidence" }).filter({ visible: true }).first()
  await evidence.getByText(/previously passing case failed/).waitFor()
  assert.match(await evidence.innerText(), /182 → 153/)
  await button("Inference engineer").getByText("Regression", { exact: true }).waitFor()
  await shot("team-regression")
  await click("Apply changes")
  assert.ok(await button("Confirm apply").isDisabled())
  await click("Cancel")
  assert.equal(readFileSync(file, "utf8"), "PREFILL_BATCH = 8\n")
  await click("Benchmark reviewer")
  await click("Conversation")
  const beforeReview = requests().length
  await field("Follow-up").fill("Compare both proposed batch sizes.")
  const include = button("Include teammate results")
  await include.click()
  const sources = page.getByRole("menuitemcheckbox")
  assert.equal(await sources.count(), 3)
  await sources.filter({ hasText: "Inference engineer" }).click()
  await page.keyboard.press("Escape")
  await click("Review")
  await shown("Teammate report and changes")
  assert.doesNotMatch(await page.getByRole("dialog").innerText(), /Try a batch size of six/)
  await click("Cancel")
  await include.click()
  await sources.filter({ hasText: "Test engineer" }).click()
  assert.equal(await page.getByRole("menuitemcheckbox", { checked: true }).count(), 2)
  await shot("team-select-results")
  await page.keyboard.press("Escape")
  await click("Review")
  await shown("2 teammate reports and changes")
  const reviewParts = page.getByRole("dialog")
  const shared = await reviewParts.innerText()
  assert.match(shared, /Inference engineer/)
  assert.match(shared, /Test engineer/)
  assert.doesNotMatch(shared, /Output reviewer|Try a batch size of six/)
  await shot("team-results-review")
  await reviewParts.getByText("Test engineer", { exact: true }).click()
  assert.match(await reviewParts.innerText(), /Try a batch size of six/)
  assert.doesNotMatch(await reviewParts.innerText(), /\+PREFILL_BATCH = 4/)
  await reviewParts.getByText("Inference engineer", { exact: true }).click()
  assert.match(await reviewParts.innerText(), /\+PREFILL_BATCH = 4/)
  assert.equal(requests().length, beforeReview)
  await click("Send to Claude Code")
  await shown("Reviewed the proposed batch change.")
  assert.equal(requests().length, beforeReview + 1)
  assert.equal(await include.innerText(), "Results")
  const sentBeforeRun = requests().length
  await field("Follow-up").fill("Keep this draft")
  await button("Benchmark reviewer").press("ArrowRight")
  assert.equal(await button("Output reviewer").getAttribute("aria-pressed"), "true")
  await button("Output reviewer").press("ArrowRight")
  assert.equal(await button("Test engineer").getAttribute("aria-pressed"), "true")
  await button("Test engineer").press("ArrowRight")
  assert.equal(await button("Inference engineer").getAttribute("aria-pressed"), "true")
  await field("Follow-up").focus()
  await page.getByRole("tooltip").first().waitFor({ state: "detached" })
  assert.deepEqual(await roleIcons(agents.getByRole("button")), runningIcons)
  await shot("team-agents")
  await page.setViewportSize({ width: 390, height: 844 })
  await click("Switch agent, Inference engineer")
  const menu = page.getByRole("menuitemradio")
  await menu.filter({ hasText: "Engineering" }).waitFor()
  assert.deepEqual(await roleIcons(menu), runningIcons)
  await shot("team-agents-menu")
  await menu.filter({ hasText: "Benchmark reviewer" }).click()
  await button("Switch agent, Benchmark reviewer").waitFor()
  assert.deepEqual(await roleIcons(button("Switch agent, Benchmark reviewer")), [runningIcons[1]])
  assert.equal(await field("Follow-up").inputValue(), "Keep this draft")
  assert.equal(requests().length, sentBeforeRun)
  await page.setViewportSize({ width: 1320, height: 840 })
  await field("Follow-up").fill("Run it")
  await button("Start project").waitFor()
  await click("Run options")
  const openRun = page.getByRole("dialog", { name: "Run project" })
  await openRun.getByText("node backend/server.js", { exact: true }).waitFor()
  await click("Cancel")
  assert.equal(await field("Follow-up").inputValue(), "Run it")
  await field("Follow-up").press("Control+Enter")
  await openRun.getByLabel("Startup command").selectOption({ label: "bash start.sh" })
  await shot("team-run-confirm")
  await click("Run & remember")
  const listening = page.getByRole("button", { name: /Listening on/ })
  await listening.waitFor()
  assert.equal(await page.getByRole("dialog").count(), 0)
  await listening.click()
  await page.getByRole("log", { name: "Project output" }).filter({ hasText: /Fixture is listening/ }).waitFor()
  await page.getByText(/^localhost:\d+$/).waitFor()
  await shot("team-running")
  await click("Run in background")
  assert.equal(await field("Follow-up").inputValue(), "")
  await page.getByRole("button", { name: /Listening on/ }).click()
  await click("Stop project")
  await page.getByRole("dialog", { name: "Project stopped" }).waitFor()
  await page.getByRole("dialog").getByRole("button", { name: "Close", exact: true }).last().click()
  await field("Follow-up").fill("Run it")
  await field("Follow-up").press("Control+Enter")
  await listening.waitFor()
  assert.equal(await page.getByRole("dialog").count(), 0)
  await click("Stop project")
  await click("Saved run options")
  await click("Forget saved command")
  await click("Cancel")
  // No separate review screen when the user clicks the displayed local command.
  const manifest = join(repo, "package.json")
  const previous = readFileSync(manifest)
  try {
    writeFileSync(manifest, "{}")
    await field("Follow-up").fill("Run it")
    await page.getByText("$ bash start.sh", { exact: true }).waitFor()
    await shot("team-run-inline")
    await click("Start project")
    await listening.waitFor()
    assert.equal(await page.getByRole("dialog").count(), 0)
    await shot("team-run-background")
    await click("Stop project")
    await button("Run project").waitFor()
  } finally {
    writeFileSync(manifest, previous)
  }
  assert.equal(requests().length, sentBeforeRun)
  await field("Follow-up").fill("How do I run this project?")
  await click("Send")
  const startup = page.getByRole("dialog", { name: "Share startup files?" })
  await startup.getByText("package.json", {exact:true}).click()
  await startup.getByText(/node backend\/server\.js/).waitFor()
  await shot("team-startup")
  await click("Cancel")
  assert.equal(await field("Follow-up").inputValue(), "How do I run this project?")
  assert.ok(!requests().some(r => r.prompt.startupFiles))
  await field("Follow-up").press("Control+Enter")
  await click("Share and send")
  await shown("Found dev-all. Check the scheduler before starting.")
  assert.equal(requests().filter(r => r.prompt.startupFiles).length, 1)
  await click("Inference engineer")
  await click("Files")
  await field("File contents").fill("PREFILL_BATCH = 4  # local trial\n")
  await click("Save file")
  await shown("Saved inference.py")
  await click("Terminal")
  assert.equal(await button("Use suggested check").count(), 0)
  await field("Command").fill("grep 'local trial' inference.py && echo local-only")
  await click("Run")
  await click("Run command")
  await page.getByRole("dialog").waitFor({state:"detached"})
  await shown("Command exited with code 0")
  await shown("Exit 0")
  assert.match(await field("Terminal output").innerText(), /local-only/)
  const nextCheck = "grep -q 'local trial' inference.py"
  await field("Compare command").fill(nextCheck)
  assert.equal(await field("Compare command").inputValue(), nextCheck)
  await click("Compare versions")
  await page.getByRole("dialog").getByText(nextCheck, { exact: true }).waitFor()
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
  await page.clock.setSystemTime(new Date())
  await field("Use tools for follow-ups").check()
  await field("Follow-up").fill("Inspect the prefill setting and verify the new batch size.")
  await click("Review")
  await page.getByRole("dialog").getByText(/Up to 5 provider requests/).waitFor()
  await click("Send to Codex")
  await shown("Needs approval")
  assert.match(await button("Inference engineer").getAttribute("aria-description"), /Waiting for command approval/)
  await click("Benchmark reviewer")
  await page.setViewportSize({ width: 390, height: 844 })
  await shot("team-review-shortcut")
  await click("Review command for Inference engineer")
  await button("Run once").waitFor()
  await button("Switch agent, Inference engineer").waitFor()
  await page.setViewportSize({ width: 1320, height: 840 })
  await page.goto(address + "#/home")
  await page.getByTitle("Switch project").click()
  await page.getByRole("menuitem", { name: "Ask project" }).click()
  await ask.getByLabel("Source folder", { exact: true }).fill(repo)
  await ask.getByLabel("Project question").fill("What does inference.py configure?")
  await ask.getByRole("button", { name: "Find sources" }).click()
  await ask.getByText("inference.py:1", {exact:true}).waitFor()
  await page.keyboard.press("Escape")
  await ask.waitFor({state:"hidden"})
  const tasks = button("Task center")
  await tasks.and(page.getByTitle("Task center · 1 awaiting approval")).waitFor()
  await tasks.getByText("1", { exact: true }).waitFor()
  await tasks.click()
  const center = page.getByRole("dialog", { name: "Background tasks" })
  const approval = center.getByRole("button").filter({hasText:"Command approval"})
  await approval.waitFor()
  assert.equal(await page.locator('[data-slot="sidebar-footer"]').getByRole("progressbar").count(), 0)
  await shot("team-task-center")
  await approval.click()
  await button("Run once").waitFor()
  await click("Timeline")
  await button("Go to approval").waitFor()
  await shot("team-timeline")
  await click("Go to approval")
  await click("Search details")
  await shown("inference.py:1")
  await click("inference.py:1")
  await shown("Line 1 ·")
  assert.equal(await field("File contents").evaluate(el => el.value.slice(el.selectionStart, el.selectionEnd)), "PREFILL_BATCH")
  await logView.evaluate(el => { el.scrollTop = el.scrollHeight })
  await shot("team-tool-source")
  await click("Conversation")
  await button("Run once").scrollIntoViewIfNeeded()
  await shot("team-tool-pending")
  await page.setViewportSize({ width: 390, height: 844 })
  await button("Run once").scrollIntoViewIfNeeded()
  await button("Jump to command").waitFor({ state: "hidden" })
  assert.ok(await logView.evaluate(el => el.scrollWidth <= el.clientWidth), "The approval must fit inside the conversation")
  await shot("team-tool-narrow")
  await page.setViewportSize({ width: 1320, height: 840 })
  await page.locator("summary").filter({ hasText: "Review patch" }).click()
  await logView.getByText(/local trial/).first().waitFor()
  assert.equal(await page.getByRole("dialog").count(), 0)
  await shot("team-tool-approval")
  await click("Benchmark reviewer")
  await click("Inference engineer")
  await click("Allow for task")
  await logView.getByText("Live output · Local only").waitFor()
  await field("Tool output").filter({ hasText: "PREFILL_BATCH = 4" }).waitFor()
  await field("Tool output").scrollIntoViewIfNeeded()
  await logView.getByText(/Running · [1-9]s/).waitFor()
  await checkTranscriptBounds()
  await shot("team-tool-live")
  await shown("Batch size verified. The local check passed.")
  await click("Run command details")
  await logView.getByText("Output · Local only").waitFor()
  await logView.evaluate(el => { el.scrollTop = el.scrollHeight })
  await checkTranscriptBounds()
  await shot("team-tool-result")
  assert.ok(await field("Use tools for follow-ups").isChecked())
  await field("Follow-up").fill("Check the working copy again.")
  await shot("team-follow-up")
  await page.route("**/api/team_control", async route => {
    assert.equal(route.request().postDataJSON().action, "send")
    assert.ok((await route.fetch()).ok())
    await route.abort()
  }, { times: 1 })
  await field("Follow-up").press("Enter")
  await click("Decline")
  assert.equal(await field("Follow-up").inputValue(), "")
  assert.equal(requests().filter(r => r.prompt.request === "Check the working copy again." && !r.prompt.toolResults.length).length, 1)
  await shown("Skipped the import check.")
  await shown("Command declined")
  await field("Use tools for follow-ups").uncheck()
  await field("Follow-up").fill("Try another batch.")
  await click("Review")
  await click("Send to Codex")
  await page.getByRole("dialog").waitFor({ state: "hidden" })
  await shown("Inspecting local changes")
  const correction = "Keep the same input length."
  const composer = field("Follow-up")
  await composer.click()
  await composer.fill(correction)
  // A provider status can appear before the composer accepts a live steer.
  await page.getByRole("button", { name: "Steer", exact: true, disabled: false }).waitFor()
  const [steer] = await Promise.all([
    page.waitForRequest(req => req.url().endsWith("/api/team_control") && req.postDataJSON()?.action === "steer"),
    composer.press("Control+Shift+Enter"),
  ])
  assert.equal(steer.postDataJSON().text, correction)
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
  await field("Yoomi Manager").uncheck()
  await page.getByText("Project memory", { exact: true }).first().click()
  await page.getByLabel("Search memory", { exact: true }).filter({ visible: true }).fill("Review warmup")
  await page.getByRole("checkbox", { name: /^Include Lower P95/ }).first().check()
  await click("Review plan")
  await page.getByRole("dialog").getByText(/Review warmup before the next run/).waitFor()
  await click("Start team")
  await shown("Compare P95 at the same concurrency.")
  assert.ok(requests().some(r => r.prompt.briefing?.some(b => b.kind === "memory" && b.context.includes("Review warmup"))))
  await click("Terminal")
  await page.getByText("Previous checks", { exact: true }).click()
  await button("Use command").first().click()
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
  await page.setViewportSize({ width: 1320, height: 840 })
  await page.getByRole("radio", { name: "Inference", exact: true }).click()
  await field("Goal").fill("Reduce inference latency with managed review.")
  await field("Source folder").fill(repo)
  const beforeManaged = requests().length
  const checksBeforeManaged = roleChecks()
  await click("Plan with Yoomi")
  assert.ok(await field("Yoomi Manager").isChecked())
  await shot("team-managed-plan")
  await click("Review plan")
  const reviewTeam = page.getByRole("dialog")
  await reviewTeam.getByText(/one extra read-only request/).waitFor()
  await reviewTeam.getByText(/Up to 8 provider requests including 3 role checks/).waitFor()
  await reviewTeam.getByText("Role preparation", { exact: true }).click()
  await reviewTeam.locator("summary").filter({ hasText: "optimize-inference" }).click()
  const engineerRole = reviewTeam.locator("details[open]").filter({ has: page.locator("summary", { hasText: "optimize-inference" }) }).last()
  await engineerRole.getByText(/experiment_summary · MCP · read-only/).waitFor()
  await engineerRole.getByText("site/assets/runs/vllm.json").waitFor()
  await engineerRole.getByText("View exercise").click()
  await engineerRole.getByText("No predictions changed", { exact: true }).waitFor()
  await engineerRole.getByText("View exercise").click()
  await shot("team-expertise")
  assert.equal(roleChecks(), checksBeforeManaged)
  await click("Start team")
  await shown("Test the smaller prefill batch before applying it. Compare P95 and correctness on the same prompts.")
  assert.equal(requests().length, beforeManaged + 3)
  await shown("3 / 5 requests")
  assert.equal(roleChecks(), checksBeforeManaged + 3)
  await click("Plan")
  await page.getByRole("dialog").getByText(/3 passed/).waitFor()
  await page.keyboard.press("Escape")
  assert.equal(await button("Manager").getAttribute("aria-pressed"), "true")
  await click("Benchmark reviewer")
  await shown("Keep the same workload and check long prompts.")
  await click("Manager")
  assert.deepEqual(await roleIcons(agents.getByRole("button")), runningIcons.slice(0, 2))
  assert.equal(await agents.locator("button > svg.lucide-check").count(), 2)
  await shot("team-manager")
  if (screens) await button("Manager").locator("../..").screenshot({ path: join(screens, "team-roles.png"), animations: "disabled" })
  const managerInput = field("Message Yoomi Manager")
  await managerInput.fill("Which case should we check?")
  await managerInput.press("Enter")
  await shown("Checking the review evidence")
  await shown("Check the long prompt first.")
  assert.equal(requests().length, beforeManaged + 4)
  const verification = page.getByRole("region", { name: "Verification", exact: true })
  await verification.getByRole("button", { name: "Verify", exact: true }).click()
  await click("Use suggested check")
  await click("Compare versions")
  await page.getByRole("checkbox", { name: /^I trust this agent-suggested command/ }).check()
  await click("Run both checks")
  await shown("1 case regressed")
  await shown("Saved to memory")
  await checkTranscriptBounds()
  await shot("team-manager-verified")
  await click("Use results")
  assert.match(await managerInput.inputValue(), /p95_ms 182 → 153/)
  assert.equal(requests().length, beforeManaged + 4)
  await managerInput.fill("Revisit the trade-off.")
  await click("Run team")
  await shown("The revised batch fits six prompts. Verify it under the same load.")
  await shown("5 / 5 requests")
  assert.equal(roleChecks(), checksBeforeManaged + 3)
  await shown("1 revision")
  assert.equal(requests().length, beforeManaged + 9)
  await click("Benchmark reviewer")
  await shown("The revised batch fits six prompts.")
  await click("Manager")
  await page.setViewportSize({ width: 780, height: 650 })
  await shot("team-manager-compact")
  await checkTranscriptBounds()
  assert.equal(readFileSync(file, "utf8"), "PREFILL_BATCH = 8\n")
  await click("Delete team")
  await page.getByRole("dialog").getByRole("button", { name: "Delete team" }).click()
  await field("Goal").waitFor()
  // From the home question, keep the live monitor mounted through a real worktree and a local paired replay.
  await page.setViewportSize({ width: 1320, height: 840 })
  await page.goto(address + "#/home")
  const beforeMeasure = requests().length
  const slow = "Why is my model slow on this GPU?"
  await field("Message for Yoomi").fill(slow)
  await click("Measure on GPU")
  await page.waitForURL(/#\/inference\/live$/)
  await field("GPU metrics").check()
  await field("GPU only").check()
  await click("Review connection")
  await click("Start monitoring")
  await click("Open team workspace")
  const workspace = page.getByRole("dialog", { name: "Team workspace", exact: true })
  const goalText = await workspace.getByLabel("Goal", {exact:true}).inputValue()
  assert.ok(goalText.startsWith(slow))
  assert.match(goalText, /GPU busy \(%\) 86/)
  await workspace.getByLabel("Source folder", {exact:true}).fill(repo)
  await click("Plan with Yoomi")
  await field("Yoomi Manager").uncheck()
  await toggle(2)
  await click("Remove task 2")
  await click("Review plan")
  assert.equal(requests().length, beforeMeasure)
  await click("Start team")
  await click("Test both versions")
  await click("Use suggested check")
  await click("Compare versions")
  await page.getByRole("checkbox", { name: /^I trust this agent-suggested command/ }).check()
  await click("Run both checks")
  await shown("Regression detected")
  await click("Changes")
  await workspace.getByRole("region", { name: "Matched evidence" }).getByText(/previously passing case failed/).waitFor()
  await shot("gpu-team-verified")
  await click("Memory")
  const saved = workspace.getByRole("article").filter({ hasText: slow }).first()
  await saved.waitFor()
  assert.match(await saved.innerText(), /182 → 153/)
  assert.match(await saved.innerText(), /Lost 1 previous pass/)
  assert.equal(readFileSync(file, "utf8"), "PREFILL_BATCH = 8\n")
  await page.keyboard.press("Escape")
  await workspace.waitFor({ state: "hidden" })
  await page.getByRole("heading", {name:"Device activity"}).waitFor()
  const sent = requests()
  assert.ok(sent.some(r => r.account === "Engineering" && r.provider === "codex" && r.model === "test-private-id"))
  assert.ok(sent.some(r => r.provider === "codex" && r.model === "gpt-fast" && r.effort === "high"))
  assert.ok(discoveries.some(d => d.agent === "codex" && d.account !== "default"))
  assert.ok(sent.some(r => r.provider === "claude" && r.prompt.handoff))
  assert.doesNotMatch(JSON.stringify(sent), /private notes|local-only|Receiving structured reply|Checked 1 selected file/)
  assert.deepEqual(errors, [])
  console.log("Passed managed review, report streaming, follow-ups, verification, reruns, local planning, approved refinement, two engineers and two reviewers, reconnection, activity and counts, pause/resume/stop, queue holds, safe editing, live promotion, tool requests, local approval, live output, decline, provider retries, lost receipts, quotes, unsaved edits, linked files, multi-agent handoff, file editing, terminal, paired checks, apply/undo, optimization, protected memory and recovery.")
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
  rmSync(home, { recursive: true, force: true, maxRetries: 3 })
}
