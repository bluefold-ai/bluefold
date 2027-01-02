// Shared home, real local writes and two windows. Intercept all official checks.
import assert from "node:assert/strict"
import { execFileSync } from "node:child_process"
import { join } from "node:path"

export async function checkNotifications({ page, env, root, shot }) {
  const calls = []
  const path = "**/api/check_announcements"
  const run = (name, ...args) => execFileSync(join(root, ".venv/bin", name), args, { env, cwd: root })
  const fixture = route => {
    calls.push(route.request().postDataJSON())
    run("python", "-c", `
from bluefold import notification_center as center
from datetime import UTC, datetime, timedelta
stamp = datetime.now(UTC)
news = dict(id="test", title="Maintenance window", body="No action is needed.", level="warning",
            createdAt=stamp.strftime("%Y-%m-%dT%H:%M:%SZ"), expiresAt=(stamp+timedelta(days=1)).strftime("%Y-%m-%dT%H:%M:%SZ"))
center._fetch = lambda: [news]
center.check_announcements()
`)
    return route.fulfill({ json: true })
  }
  await page.route(path, fixture)
  // Start with no live announcements even when the installed snapshot includes one.
  run("python", "-c", "from bluefold import notification_center as c; c._fetch = lambda: []; c.check_announcements()")
  await page.reload()
  const button = name => page.getByRole("button", { name, exact: true })
  const center = page.getByRole("dialog", { name: "Notifications", exact: true })
  const filter = name => center.getByRole("radio", { name, exact: true }).click()
  const other = await page.context().newPage()
  try {
    await other.goto(new URL("/#/experiments", page.url()).href)
    await other.getByRole("button", { name: "Notifications", exact: true }).waitFor()
    await page.bringToFront()
    const inbox = button("Notifications")
    await inbox.getByText("Notifications", { exact: true }).waitFor()
    const resting = await inbox.boundingBox()
    await inbox.click()
    await center.getByText("No notifications yet").waitFor()
    await button("New local message").click()
    await center.getByLabel("Message title").fill("Benchmark complete")
    await center.getByLabel("Message body").fill("Compare response times before choosing a model.")
    await button("Send locally").click()
    await center.getByText("Benchmark complete").waitFor()
    const bell = other.getByRole("button", { name: "Notifications, 1 unread" })
    await bell.waitFor({ timeout: 12000 })
    await bell.getByText("1", { exact: true }).waitFor()
    assert.equal(await bell.getAttribute("title"), "Notifications, 1 unread")
    await center.getByText("1 unread", { exact: true }).waitFor()
    assert.deepEqual(calls, [])
    await button("Check for announcements").click()
    await center.getByText("Maintenance window").waitFor()
    await shot("notifications")
    await filter("Official")
    assert.equal(await center.getByText("Benchmark complete").count(), 0)
    await center.getByText("Maintenance window").click()
    const unread = button("Notifications, 1 unread")
    await unread.getByText("1", { exact: true }).waitFor()
    assert.deepEqual(await unread.boundingBox(), resting, "Unread count keeps the toolbar in place")
    await button("Dismiss").click()
    await center.getByText("No active announcements").waitFor()
    await filter("All")
    await button("Mark all read").click()
    await inbox.getByText("Notifications", { exact: true }).waitFor()
    assert.equal(await inbox.innerText(), "Notifications")
    await filter("Unread")
    await center.getByText("You're all caught up").waitFor()
    await button("Close notifications").click()
  } finally {
    await other.close()
  }
  await page.reload()
  await button("Notifications").click()
  await center.getByText("Benchmark complete").waitFor()
  await page.setViewportSize({ width: 320, height: 480 })
  await center.evaluate(el => Promise.all(el.getAnimations().map(a => a.finished)))
  await shot("inbox-narrow")
  assert.ok(await center.evaluate(el => el.scrollWidth <= el.clientWidth && el.getBoundingClientRect().right <= innerWidth))
  await button("Notification settings").click()
  const auto = center.getByRole("switch", { name: "Official announcements" })
  assert.equal(await auto.isChecked(), false)
  await Promise.all([page.waitForResponse(response => response.url().endsWith("/api/check_announcements")), auto.click()])
  assert.deepEqual(calls, [{}, { automatic: true }])
  await button("Back to notifications").click()
  await filter("Official")
  assert.equal(await auto.isChecked(), true)
  await shot("official-narrow")
  await center.getByText("No active announcements").waitFor()
  await page.keyboard.press("Escape")
  await page.setViewportSize({ width: 1250, height: 820 })
  await button("Settings").click()
  await page.getByRole("tab", { name: "Notifications", exact: true }).click()
  await page.getByRole("switch", { name: "Official announcements", checked: true }).waitFor()
  await button("Restore defaults").click()
  await page.getByRole("switch", { name: "Official announcements", checked: false }).waitFor()
  await page.keyboard.press("Escape")
  const reset = await page.request.post(new URL("/api/set_client_preferences", page.url()).href, {
    data: { changes: { automaticAnnouncements: null, taskNotifications: null, notificationBanners: null } },
  })
  assert.equal(reset.ok(), true)
  await Promise.all([page.waitForResponse(response => response.url().endsWith("/api/notification_inbox")), page.reload()])
  await button("Notifications").waitFor()
  run("yoomi", "notify", "Run finished", "Compare <b>results</b>.")
  await button("Open inbox").click()
  await center.getByText("Compare <b>results</b>.").waitFor()
  assert.equal(await center.locator("b").count(), 0)
  await page.route(path, route => route.fulfill({ status: 503, json: { error: "Check your connection." } }), { times: 1 })
  await button("Check for announcements").click()
  await center.getByText("Check your connection.").waitFor()
  await center.getByText("Run finished").waitFor()
  await button("Close notifications").click()
  await center.waitFor({ state: "hidden" })
  await page.unroute(path, fixture)
  // A previous pointer click can change the browser's :focus-visible heuristic.
  // The shortcut must still take focus and allow keyboard navigation.
  await page.keyboard.press("Meta+Comma")
  const settings = page.getByRole("dialog", { name: "Settings", exact: true })
  await settings.locator('[role="tab"]:focus').waitFor()
  await page.keyboard.press("ArrowDown")
  await settings.getByLabel("Open on launch", { exact: true }).waitFor()
  await page.keyboard.press("Escape")
  await settings.waitFor({ state: "hidden" })
}
