// The local command will not finish until the window shows real partial output.
// Every agent request goes through the authenticated app, with no external model.
import assert from "node:assert/strict"
import { mkdirSync, writeFileSync } from "node:fs"
import { join } from "node:path"

export async function checkHomeSessions({ browser, root, address, env }) {
  const page = await browser.newPage({ viewport: { width: 1216, height: 830 }, reducedMotion: "reduce" })
  const calls = [], errors = [], accepts = []
  const program = join(env.HOME, "session-agent.py")
  const gate = join(env.HOME, "finish-chat")
  mkdirSync(env.BLUEFOLD_HOME, { recursive: true })
  writeFileSync(join(env.BLUEFOLD_HOME, "agents.json"), JSON.stringify({
    session_test: { name: "Local agent", command: [join(root, ".venv/bin/python"), "-I", program] },
  }))
  writeFileSync(program, `import json, sys, time
from pathlib import Path
request = sys.stdin.read()
gate = Path(__file__).with_name("finish-chat")
answer = "先看验证损失。"
result = dict(answer=answer + "再核对新出现的错误。", experiment="Compare the same requests.", verification="Check prior passes.",
              action={"name": "compare_practice" if "validation_rise" in request else "none"})
response = json.dumps(result, ensure_ascii=False)
split = response.index(answer) + len(answer)
print(response[:split], end="", flush=True)
until = time.monotonic() + 25
while not gate.exists():
    if time.monotonic() > until:
        raise RuntimeError("The window never received a partial reply.")
    time.sleep(.05)
print(response[split:])
`)
  page.setDefaultTimeout(12000)
  page.on("pageerror", error => errors.push(error.message))
  await page.route("**/*", async route => {
    const request = route.request()
    const url = new URL(request.url())
    const method = url.pathname.slice(5)
    if (url.origin !== new URL(address).origin || request.postData()?.includes("Unsent example")) {
      errors.push("Unexpected request: " + method)
      return route.abort()
    }
    if (method === "agents") return route.fulfill({ json: [
      { name: "Local agent", id: "session_test", installed: true, signedIn: true, kind: "program", models: null },
    ] })
    if (method === "agent_preference") return route.fulfill({ json: { agent: "session_test", model: null, effort: null } })
    if (method === "agent_choices") return route.fulfill({ json: null })
    if (method === "ask_home_agent") {
      calls.push(request.postDataJSON())
      accepts.push(request.headers().accept)
      if (calls.at(-1).question === "Test compatibility" && accepts.at(-1) === "application/x-ndjson") {
        return route.fulfill({ contentType: "application/x-ndjson", body: JSON.stringify({
          type: "error", value: { error: "Streaming unsupported", code: "agent_failed", detail: null, link: null },
        }) + "\n" })
      }
    }
    return route.continue()
  })
  const home = page.getByRole("region", { name: "Ask Yoomi" })
  const input = home.getByRole("textbox", { name: "Message for Yoomi" })
  const button = name => home.getByRole("button", { name, exact: true })
  const dialog = page.getByRole("dialog")
  const consent = home.getByRole("checkbox")
  const preview = async text => {
    await input.fill(text)
    await button("Preview request").click()
    await consent.waitFor()
    assert.equal(await consent.isChecked(), false)
  }
  const send = async () => {
    await consent.check()
    await button("Send to agent").click()
  }
  const navigate = async path => page.goto(new URL("/#/" + path, address).href)
  const title = "Compare LoRA checkpoints"
  const name = "Checkpoint selection"
  try {
    await page.goto(address)
    await input.fill("/lora")
    await page.getByRole("option", { name: /Compare LoRA runs/ }).waitFor()
    await input.press("Enter")
    await preview(title)
    await send()
    await home.getByText("先看验证损失。", { exact: true }).waitFor()
    assert.equal(await button("Copy response").count(), 0)
    assert.equal(await home.getByRole("region", { name: "Local tool result" }).count(), 0)
    assert.equal(calls.length, 1)
    assert.ok(calls[0].chat.id && !calls[0].chat.previous)
    await input.fill("Unsent example")
    await navigate("experiments")
    await home.waitFor({ state: "hidden" })
    writeFileSync(gate, "finish")
    await navigate("home")
    await home.getByText(/Simulated RF-030/).waitFor()
    assert.equal(await input.inputValue(), "Unsent example")
    await preview("Can I use 60 steps?")
    await consent.check()
    await navigate("experiments")
    await home.waitFor({ state: "hidden" })
    await navigate("home")
    assert.equal(await input.inputValue(), "Can I use 60 steps?")
    assert.equal(await consent.count(), 0)
    await page.reload()
    await button("Chat history").click()
    await dialog.getByRole("button", { name: "Rename " + title }).click()
    await dialog.getByRole("textbox", { name: "Chat name" }).fill(name)
    await dialog.getByRole("button", { name: "Save name" }).click()
    await dialog.getByRole("button", { name, exact: true }).waitFor()
    const search = dialog.getByRole("searchbox")
    await search.fill("nonmatching title")
    await dialog.getByText("No matching chats.").waitFor()
    await search.fill("checkpoint")
    await dialog.getByRole("button", { name, exact: true }).click()
    await home.getByText(/Simulated RF-030/).waitFor()
    assert.equal(await input.inputValue(), "")
    assert.equal(calls.length, 1)
    await preview("What changed in this example?")
    await send()
    await button("Copy response").nth(1).waitFor()
    assert.equal(calls[1].chat.id, calls[0].chat.id)
    assert.equal(calls[1].chat.previous, calls[0].request_id)
    assert.equal(calls[1].history.length, 1)
    assert.match(calls[1].history[0].result, /RF-030/)
    await button("New chat").click()
    await preview("A temporary experiment")
    await consent.check()
    await home.getByRole("switch", { name: "Save chat on this device" }).click()
    assert.equal(await consent.isChecked(), false)
    assert.ok(await button("Send to agent").isDisabled())
    await send()
    await button("Copy response").waitFor()
    assert.equal(calls[2].chat, undefined)
    assert.deepEqual(calls[2].history, [])
    await button("Chat history").click()
    await dialog.getByRole("button", { name, exact: true }).waitFor()
    assert.equal(await dialog.getByText("A temporary experiment").count(), 0)
    await dialog.getByRole("button", { name, exact: true }).click()
    await page.getByRole("alertdialog").getByRole("button", { name: "Open chat" }).click()
    await button("Copy response").nth(1).waitFor()
    await page.setViewportSize({ width: 320, height: 700 })
    const heading = home.getByRole("heading", { name: "Ask Yoomi" })
    assert.ok(await heading.evaluate(el => el.clientHeight <= parseFloat(getComputedStyle(el).lineHeight) + 1))
    assert.equal(await page.evaluate(() => document.documentElement.scrollWidth), 320)
    await page.setViewportSize({ width: 390, height: 844 })
    await button("Chat history").click()
    await dialog.getByRole("button", { name: "Delete " + name }).click()
    await dialog.getByRole("button", { name: "Cancel" }).click()
    await dialog.getByRole("button", { name: "Delete " + name }).click()
    await dialog.getByRole("button", { name: "Delete chat", exact: true }).click()
    await dialog.getByText(name, { exact: true }).waitFor({ state: "detached" })
    await dialog.getByRole("button", { name: "Close" }).click()
    await home.getByRole("log").waitFor({ state: "detached" })
    await button("Chat history").click()
    await dialog.getByRole("searchbox").fill(name)
    await dialog.getByText(/No matching chats|Your first saved reply/).waitFor()
    assert.equal(await page.evaluate(() => document.documentElement.scrollWidth), 390)
    assert.equal(calls.length, 3)
    await dialog.getByRole("button", { name: "Close" }).click()
    await preview("Test compatibility")
    await send()
    await button("Retry request").click()
    await consent.check()
    await home.getByRole("switch", { name: "Stream replies" }).click()
    assert.equal(await consent.isChecked(), false)
    assert.equal(calls.length, 4)
    await send()
    await button("Copy response").waitFor()
    assert.equal(calls.length, 5)
    assert.notEqual(calls[3].request_id, calls[4].request_id)
    assert.equal(accepts[3], "application/x-ndjson")
    assert.notEqual(accepts[4], "application/x-ndjson")
    assert.deepEqual(errors, [])
  } finally {
    writeFileSync(gate, "finish")
    await page.close()
  }
}
