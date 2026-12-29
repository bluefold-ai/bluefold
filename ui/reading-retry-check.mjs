import assert from "node:assert/strict"

// The shared fixture opens a real blog in the sample project with an unplanned RF-018.
export async function checkReadingRetry(page, shot) {
  const quote = "Limit tool retries after a timeout."
  const method = page.locator(".post").getByText(quote, { exact: true })
  const assistant = page.getByRole("complementary", { name: "Reading assistant" })
  const dialog = page.getByRole("dialog")
  const button = (root, name) => root.getByRole("button", { name, exact: true })
  const preview = dialog.getByRole("region", { name: "Retry experiment" })
  const returnToReading = async () => {
    const source = page.locator("summary").filter({ hasText: "Reading method · Recovering from tool failures" })
    await source.click()
    await source.locator("..").getByText(quote, { exact: true }).waitFor()
    await button(source.locator(".."), "Open in reader").click()
    await method.waitFor()
    await page.waitForFunction(value => [...(CSS.highlights.get("bluefold-evidence") ?? [])]
      .some(range => range.toString() === value), quote)
    if (await assistant.isVisible()) await button(assistant, "Close assistant").click()
    await assistant.waitFor({ state: "hidden" })
  }

  await method.selectText()
  await button(assistant, "Try in project").click()
  await preview.getByText(/1 successful retry in this baseline · RF-016/).waitFor()
  assert.ok(await dialog.getByRole("radio", { name: "Agent", exact: true }).isChecked())
  assert.equal(await dialog.getByLabel("Experiment", { exact: true }).inputValue(), "retry")
  assert.match(await preview.getByLabel("Failed baseline case").innerText(), /RF-018 · 1\.7 · Sample/)
  const limit = preview.getByLabel("Max retries")
  assert.equal(await limit.inputValue(), "1")
  await limit.selectOption("0")
  await preview.getByText(/Disabling retries may break these cases/).waitFor()
  await preview.getByText(/Require at least 7 of 8 passes/).waitFor()
  await shot("reading-retry")
  const originalSize = page.viewportSize()
  await page.setViewportSize({ width: 390, height: 800 })
  await shot("reading-retry-390")
  assert.ok(await dialog.evaluate(el => el.scrollWidth <= el.clientWidth))
  await page.setViewportSize(originalSize)
  const saving = page.waitForResponse("**/api/save_reading_retry")
  await button(preview, "Save retry experiment").click()
  const response = await saving
  const trace = await response.json()
  assert.ok(response.ok(), JSON.stringify(trace))
  assert.deepEqual(trace.changeHarness.patch, { schema: 1, op: "limit_retries", value: 0 })
  assert.equal(trace.changeReading.excerpt.quote, quote)
  assert.equal(trace.changeReading.excerpt.context, "")
  assert.equal(trace.changeThreshold, 87.5)
  await dialog.getByRole("link", { name: "Review workflow" }).click()
  await page.waitForURL(/cycle\/workflow\//)
  await returnToReading()

  await method.selectText()
  await button(assistant, "Try in project").click()
  await dialog.getByText("From this passage · 1").click()
  await preview.getByText(/No unplanned regression failures/).waitFor()
  await dialog.getByRole("link", { name: /RF-018/ }).click()
  await page.waitForURL(/cycle\/verify\//)
  await page.getByText(/Maximum additional attempts per eligible failed call · 0/).waitFor()
  await returnToReading()
}
