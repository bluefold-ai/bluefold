// Run from ui after npm run build. Real API, disposable profiles and local CLI stand-ins only.
import assert from "node:assert/strict"
import { spawn } from "node:child_process"
import { existsSync, mkdirSync, mkdtempSync, readFileSync, readdirSync, realpathSync, rmSync, writeFileSync } from "node:fs"
import { tmpdir } from "node:os"
import { join } from "node:path"
import { fileURLToPath } from "node:url"
import { chromium } from "playwright"

const root = fileURLToPath(new URL("../", import.meta.url))
const place = realpathSync(mkdtempSync(join(tmpdir(), "bluefold-accounts-")))
const screens = process.argv[2]
if (screens) mkdirSync(screens, { recursive: true })
const env = { HOME: place, BLUEFOLD_HOME: join(place, ".bluefold"), PATH: place + ":/usr/bin:/bin", UV_OFFLINE: "1" }
const external = join(place, "Codex Team")
mkdirSync(external)
writeFileSync(join(external, "signed-in"), "fixture")
for (const name of ["claude", "codex"]) {
  writeFileSync(join(place, name), "#!" + join(root, ".venv/bin/python") + "\n" + String.raw`import json, os, pathlib, sys
home = pathlib.Path.home()
program, args = pathlib.Path(sys.argv[0]).name, sys.argv[1:]
key = "CLAUDE_CONFIG_DIR" if program == "claude" else "CODEX_HOME"
profile = pathlib.Path(os.environ.get(key, home))
if args[:1] == ["--config"]:
    assert program == "codex" and "cli_auth_credentials_store" in args[1]
    args = args[2:]
if args == ["--version"]:
    print("2.1.358" if program == "claude" else "0.180.0")
elif args == ["auth", "login"]:
    import time
    assert program == "claude" and profile != home
    (profile / "authorizing").touch()
    while not (profile / "approved").exists():
        time.sleep(0.05)
    (profile / "signed-in").touch()
elif args[:2] in (["auth", "status"], ["login", "status"]):
    signed = profile == home or (profile / "signed-in").exists()
    if program == "claude":
        print(json.dumps(dict(loggedIn=signed, authMethod="claude.ai" if signed else "none", subscriptionType="pro" if profile == home else "max")))
    else:
        print("Logged in using ChatGPT" if signed else "Not logged in")
    sys.exit(int(not signed))
elif "--input-format" in args or args == ["app-server"]:
    for line in sys.stdin:
        msg = json.loads(line)
        if "request_id" in msg:
            print(json.dumps(dict(type="control_response",response=dict(request_id=msg["request_id"],subtype="error"))), flush=True)
        elif "id" in msg:
            print(json.dumps(dict(id=msg["id"],result={})), flush=True)
else:
    with (home / "questions").open("a") as file:
        print(profile.name, file=file)
    print("You've hit your usage limit", file=sys.stderr)
    sys.exit(1)
`, {mode: 0o700})
}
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
  browser = await chromium.launch()
  page = await browser.newPage({ viewport: { width: 1110, height: 830 }, colorScheme: "dark" })
  page.setDefaultTimeout(10_000)
  const errors = []
  page.on("pageerror", e => errors.push(e.message))
  await page.route("**/*", route => {
    const url = new URL(route.request().url())
    if (url.origin === new URL(address).origin) return route.continue()
    errors.push(url.origin)
    return route.abort()
  })
  const button = (inPage, name) => inPage.getByRole("button", { name, exact: true })
  const accounts = agent => page.getByRole("region", { name: agent + " accounts" })
  const row = (panel, name) => panel.getByRole("listitem").filter({ has: page.getByText(name, { exact: true }) })
  const active = (panel, name) => row(panel, name).getByText("Active", { exact: true }).waitFor()
  const shot = async name => {
    if (screens) await page.screenshot({ path: join(screens, name + ".png"), animations: "disabled" })
  }
  await page.goto(address)
  await page.getByRole("heading", { name: "Post-training", exact: true }).waitFor()
  await page.goto(new URL("/#/agents", address).href)
  const claude = accounts("Claude Code"), codex = accounts("Codex")
  await button(page, "Claude Code details").click()
  await button(claude, "Add account").click()
  await claude.getByLabel("Account name").fill("default")
  await button(claude, "Add and sign in").click()
  await claude.getByText(/already has an account with that name/).waitFor()
  await claude.getByLabel("Account name").fill("Work")
  await button(claude, "Add and sign in").click()
  await active(claude, "Default")
  const work = row(claude, "Work")
  await button(work, "Cancel sign-in").waitFor()
  assert.ok(await button(work, "Switch to Work").isDisabled())
  assert.equal(await work.locator("code").count(), 0)
  const profiles = join(place, ".bluefold-accounts")
  const folder = readdirSync(profiles).find(entry => entry.startsWith("claude-"))
  assert.ok(folder)
  await button(work, "Cancel sign-in").click()
  await button(work, "Sign in to Work").waitFor()
  await work.getByText("Use Terminal instead").click()
  await button(work, "Copy sign-in command for Work").waitFor()
  assert.match(await work.locator("code").innerText(), /CLAUDE_CONFIG_DIR=.*claude auth login/)
  const auto = claude.getByRole("switch", { name: "Switch accounts automatically" })
  assert.equal(await auto.isChecked(), false)
  await page.setViewportSize({ width: 375, height: 720 })
  await work.scrollIntoViewIfNeeded()
  assert.ok(await claude.evaluate(el => el.scrollWidth <= el.clientWidth), "Long sign-in commands fit a narrow panel")
  await button(work, "Sign in to Work").click()
  await work.getByText(/Finish signing in/).waitFor()
  await shot("browser")
  await page.setViewportSize({ width: 1110, height: 830 })
  // Simulate approval in a different app. No focus event or manual refresh is needed.
  writeFileSync(join(profiles, folder, "approved"), "fixture")
  await work.getByText("Claude Max plan").waitFor()
  assert.ok(existsSync(join(profiles, folder, "authorizing")))
  assert.equal(await button(work, "Cancel sign-in").count(), 0)
  await active(claude, "Default")
  await button(work, "Switch to Work").click()
  await active(claude, "Work")
  await button(page, "Claude Code details").getByText("Work · Claude Max plan").waitFor()
  assert.equal(await button(work, "Forget Work").isDisabled(), true)
  await auto.click()
  await claude.locator('[role=switch][aria-checked=true]').waitFor()
  assert.equal(existsSync(join(place, "questions")), false, "Managing accounts never sends a model request")
  await shot("accounts")
  // A genuine limit rotates the account for the next request without resending this one.
  await button(page, "Test connection").click()
  await active(claude, "Default")
  await button(page, "Claude Code details").getByText("Default · Claude Pro plan").waitFor()
  await work.getByText(/Auto-switch skips/).waitFor()
  assert.deepEqual(readFileSync(join(place, "questions"), "utf8").trim().split("\n"), [folder])
  await shot("switched")

  // Selecting the limited account manually still allows recovery on a verified
  // sign-out. No extra model request is sent.
  await button(work, "Switch to Work").click()
  await active(claude, "Work")
  await button(page, "Claude Code details").getByText("Work · Claude Max plan").waitFor()
  rmSync(join(profiles, folder, "signed-in"))
  await button(claude, "Check accounts").click()
  await active(claude, "Default")
  await page.getByText("Claude Code switched from Work to Default for new requests.").waitFor()
  await button(work, "Sign in to Work").waitFor()
  assert.deepEqual(readFileSync(join(place, "questions"), "utf8").trim().split("\n"), [folder])
  writeFileSync(join(profiles, folder, "signed-in"), "fixture")

  await page.reload()
  await button(page, "Claude Code details").click()
  await active(claude, "Default")
  assert.equal(await auto.isChecked(), true)
  await auto.click()
  await claude.locator('[role=switch][aria-checked=false]').waitFor()
  await button(page, "Set Claude Code as default").click()
  await button(page, "Settings").click()
  const settings = page.getByRole("dialog", { name: "Settings", exact: true })
  await settings.getByRole("tab", { name: "Agents" }).click()
  const account = settings.getByRole("combobox", { name: "Claude Code account for new requests" })
  for (const name of ["Work", "Default"]) {
    await account.click()
    await page.getByRole("option", { name, exact: true }).click()
    await account.filter({ hasText: name }).waitFor()
  }
  await button(settings, "Close").click()
  await active(claude, "Default")
  assert.deepEqual(readFileSync(join(place, "questions"), "utf8").trim().split("\n"), [folder], "Switching from the picker never starts a prompt")
  await button(work, "Forget Work").click()
  await button(page.getByRole("alertdialog"), "Forget").click()
  await work.waitFor({ state: "detached" })
  assert.ok(existsSync(join(profiles, folder, "signed-in")), "Forgetting an account keeps the CLI login")
  await button(page, "Codex details").click()
  await button(codex, "Add account").click()
  await codex.getByRole("radio", { name: "Existing folder" }).click()
  await codex.getByLabel("Account name").fill("Team")
  await codex.getByLabel("CLI configuration folder").fill("~/Codex Team")
  await button(codex, "Add").click()
  await active(codex, "Default")
  assert.equal(await button(row(codex, "Team"), "Sign in to Team").count(), 0, "Existing profiles may already be signed in")
  await button(codex, "Check accounts").click()
  await row(codex, "Team").getByText("ChatGPT plan").waitFor()
  await button(codex, "Switch to Team").click()
  await active(codex, "Team")
  await button(codex, "Switch to Default").click()
  await active(codex, "Default")
  await button(codex, "Forget Team").click()
  await button(page.getByRole("alertdialog"), "Forget").click()
  await row(codex, "Team").waitFor({ state: "detached" })
  assert.ok(existsSync(join(external, "signed-in")))
  assert.deepEqual(errors, [])
  console.log("Isolated and existing accounts, sign-in recheck, switching, limit recovery without replay, persistence and removal passed.")
} catch (error) {
  if (page) console.error((await page.locator("body").innerText()).slice(0, 1450))
  throw error
} finally {
  await browser?.close()
  if (backend.exitCode === null && backend.pid) {
    const done = new Promise(resolve => backend.once("exit", resolve))
    backend.kill("SIGINT")
    await done
  }
  rmSync(place, { recursive: true, force: true })
}
