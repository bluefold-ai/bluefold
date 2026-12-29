import assert from "node:assert/strict"

// The caller has just completed a verified trial in its isolated test project.
export async function checkMemory(page) {
  const button = (scope, name) => scope.getByRole("button", { name, exact: true })
  const dialog = page.getByRole("dialog")
  await button(page, "Memory").click()
  const lesson = page.getByRole("article").filter({ hasText: "Confirmed improvement" }).first()
  await lesson.waitFor()
  assert.match(await lesson.innerText(), /matched cases?/)
  assert.doesNotMatch(await lesson.innerText(), /private notes|local-only/)
  const note = "Review warmup before the next run."
  await button(lesson, "Edit note").click()
  await dialog.getByLabel("Project note", { exact: true }).fill(note)
  await button(dialog, "Save note").click()
  await lesson.getByText(note, { exact: true }).waitFor()
  const search = page.getByLabel("Search memory", { exact: true }).filter({ visible: true })
  await search.fill("Review warmup")
  await lesson.getByText(note, { exact: true }).waitFor()
  await button(lesson, "Share method").click()
  await dialog.getByText(/fresh baseline/).waitFor()
  assert.doesNotMatch(await dialog.innerText(), /Review warmup|private notes|local-only|PREFILL_BATCH|\.py\b/)
  await button(dialog, "Share method").click()
  await button(lesson, "Revoke").click()
  await button(dialog, "Revoke").click()
  await button(lesson, "Share method").waitFor()
  await search.fill("")
  await lesson.getByText(note, { exact: true }).waitFor()
}
