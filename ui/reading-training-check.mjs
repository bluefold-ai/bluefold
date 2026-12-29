import assert from "node:assert/strict"

// The harness supplies a sample project in a temporary home. No training process runs.
export const trainingSetup = `
def setup_reading_training(project):
    from bluefold import api
    from bluefold.engine import tools
    from bluefold.engine.files import home, lines, sha, write, write_json
    from bluefold.engine.project import Project
    write_json(tools.folder("trl") / "installed.json", {"lock": sha(tools.lock("trl"))})
    model = home() / "models/models--test--receipt/snapshots" / ("b" * 40)
    model.mkdir(parents=True, exist_ok=True)
    write_json(model / "config.json", {})
    write(model / "model.safetensors", "synthetic")
    write_json(model / "tokenizer_config.json", {"chat_template": "{{ messages }}"})
    for part in ("train", "practice"):
        write(home() / part, lines([dict(prompt=f"{part} private input {i}", response="yes") for i in range(40)]))
    run = api.create_run(project, home() / "train", home() / "practice",
                         model_dir=str(model), device="cpu", settings={"maxSteps": 120})["run"]
    p = Project(project)
    status = dict(state="finished", endedBy="done", step=120, practiceLossAfter=1.26)
    with p.lock():
        p.add("ended", run, **status)
    write_json(p.folder(run) / "status.json", status)
`

export async function checkReadingTraining(page, shot) {
  const quote = "Reduce training steps to save compute."
  const paragraph = page.locator(".post").getByText(quote, { exact: true })
  const assistant = page.getByRole("complementary", { name: "Reading assistant" })
  const dialog = page.getByRole("dialog")
  const ask = assistant.getByRole("button", { name: "Try in project", exact: true })
  await paragraph.selectText()
  await ask.click()
  const limit = dialog.getByRole("spinbutton", { name: "New step limit" })
  const save = dialog.getByRole("button", { name: "Save training draft" })
  await dialog.getByText("Training steps · 120 → 60").waitFor()
  assert.equal(await limit.inputValue(), "60")
  const suggestion = dialog.getByRole("region", { name: "Bluefold suggestion" })
  await suggestion.getByRole("button", { name: "Review with agent" }).click()
  await suggestion.getByRole("button", { name: "Send for review" }).click()
  await suggestion.getByText(/Hold off/).waitFor()
  await suggestion.getByText("Check the practice set first.").waitFor()
  assert.equal(await suggestion.getByRole("button", { name: /^Apply / }).count(), 0)
  assert.equal(await limit.inputValue(), "60")
  await limit.fill("120")
  assert.ok(await save.isDisabled())
  await limit.fill("80")
  await dialog.getByText("Training steps · 120 → 80").waitFor()
  assert.doesNotMatch(await dialog.innerText(), /private input/)
  await shot("reading-training")
  const response = page.waitForResponse("**/api/draft_reading_training")
  await save.click()
  const { run, created } = await (await response).json()
  assert.ok(created)
  const opened = page.waitForResponse(r => r.url().endsWith("/api/run") && r.request().postDataJSON().run === run)
  await dialog.getByRole("link", { name: "Open " + run }).click()
  const draft = await (await opened).json()
  assert.equal(draft.state, "ready")
  assert.equal(draft.settings.maxSteps, 80)
  assert.ok(!JSON.stringify(draft).includes(quote))
  const source = page.getByRole("region", { name: "Research method" })
  await source.locator("summary").filter({ hasText: "Reading method" }).click()
  await source.getByText(quote, { exact: true }).waitFor()
  await shot("reading-training-draft")
  await source.getByText("Auto training with a budget").click()
  const preview = page.waitForResponse("**/api/training_loop_preview")
  await source.getByRole("button", { name: "Preview training loop" }).click()
  const request = (await preview).request().postDataJSON()
  assert.equal(request.reading_draft, run)
  assert.deepEqual(request.values, [80])
  const start = dialog.getByRole("button", { name: "Start auto training" })
  await start.waitFor()
  assert.ok(await start.isDisabled())
  await dialog.getByRole("checkbox").check()
  assert.ok(await start.isEnabled())
  await shot("reading-training-budget")
  await dialog.getByRole("button", { name: "Back to settings" }).click()
  await dialog.waitFor({ state: "hidden" })
  await source.getByRole("button", { name: "Open in reader", exact: true }).click()
  await paragraph.waitFor()
  await page.waitForFunction(value => [...(CSS.highlights.get("bluefold-evidence") ?? [])]
    .some(range => range.toString() === value), quote)
  if (await assistant.isVisible()) await assistant.getByRole("button", { name: "Close assistant" }).click()
  await assistant.waitFor({ state: "hidden" })
}
