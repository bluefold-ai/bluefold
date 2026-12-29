import assert from "node:assert/strict"

// A measured pair in the isolated test home. No trainer, user data or model requests.
export const reuseSetup = `
def setup_reading_reuse(project):
    from bluefold import api, papers
    from bluefold.engine import answers, job
    from bluefold.engine.files import digest, home, lines, write, write_json
    from bluefold.engine.project import Project

    p = Project(project)
    model = home() / "models/models--test--quality/snapshots" / ("c" * 40)
    model.mkdir(parents=True)
    write_json(model / "config.json", {})
    write(model / "model.safetensors", "synthetic")
    write_json(model / "tokenizer_config.json", {"chat_template": "{{ messages }}"})
    for part in ("train", "practice"):
        write(home() / part, lines([dict(prompt=f"PRIVATE {part} source {i}", response="yes") for i in range(30)]))
    source = dict(id="2401.12345", title="PRIVATE paper", abstract="PRIVATE training excerpt",
                  url="https://arxiv.org/abs/2401.12345", authors=["Author"], source="arXiv",
                  published="2024-01-01", pdf="https://arxiv.org/pdf/2401.12345")
    papers._preview(source)
    excerpt = dict(kind="paper", sourceId=source["id"], title=source["title"], url=source["url"],
                   mode="abstract", quote=source["abstract"], context="", section="", page=None)
    for steps in (100, 70):
        if steps == 100:
            run = api.create_run(project, home() / "train", home() / "practice",
                model_dir=str(model), device="cpu", settings={"maxSteps": steps, "answersAtOnce": 1})["run"]
        else:
            plan = api.preview_reading_training(project, run, steps, excerpt)
            run = api.draft_reading_training(project, run, steps, excerpt, plan["stamp"], True)["run"]
        folder = p.folder(run)
        (folder / "out").mkdir()
        write(folder / "out/adapter_model.safetensors", "synthetic " + run)
        adapter = job.adapter_sha(folder)
        status = dict(state="finished", endedBy="done", step=steps, adapter=adapter)
        with p.lock():
            p.add("ended", run, **status)
        write_json(folder / "status.json", status)
        rows = []
        for i, row in enumerate(p.part(run, "practice")):
            meta = dict(model="test/quality@" + "c" * 12 + "+" + adapter[:12], endpoint="local", temperature=0,
                        maxTokens=p.made(run)["settings"]["maxNewTokens"], limitParameter="max_tokens",
                        inputHash=digest(row.question), promptHash=digest(""))
            rows.append(dict(id=row.id, response="yes" if steps == 70 or i < 22 else "no",
                             meta=meta, inputTokens=7, capped=False, finishReason="stop"))
        path = answers.file_of(p, run, "practice")
        write(path, lines(rows))
        answers.keep(p, run, "practice", path, False)
`

export async function checkReadingReuse(page, shot) {
  const dialog = page.getByRole("dialog")
  const button = (name, root = dialog) => root.getByRole("button", { name, exact: true })
  await button("Reusable methods", page).click()
  await button("Share setting").click()
  await dialog.getByText("Share this setting?").waitFor()
  await button("Share setting").click()
  await button("Try here").waitFor()
  assert.doesNotMatch(await dialog.innerText(), /PRIVATE/)
  await shot("reading-reuse")
  await button("Try here").click()
  await dialog.getByText("Training steps · 120 → 70").waitFor()
  assert.ok(await dialog.getByRole("spinbutton", { name: "New step limit" }).isDisabled())
  await button("All methods").click()
  await button("Remove Post-training · 70 training steps").click()
  await button("Remove setting").click()
  await button("Share setting").waitFor()
  await page.keyboard.press("Escape")
  await dialog.waitFor({ state: "hidden" })
}
