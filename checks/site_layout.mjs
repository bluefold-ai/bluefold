// Run from the repo root with node checks/site_layout.mjs [--webkit].
import assert from "node:assert/strict"
import { fileURLToPath } from "node:url"
import { chromium, webkit } from "playwright"

const site = new URL("../site/", import.meta.url)
const origin = "http://site.test"

async function checkCalculator(page, width) {
  await page.setViewportSize({ width, height: 920 })
  for (const count of [1, 6, 24]) {
    const valid = await page.locator("#requests").evaluate((slider, n) => {
      slider.value = n
      slider.dispatchEvent(new Event("input"))
      // The inference plot's 12-column layout must never apply to this calculator.
      const box = slider.parentElement.getBoundingClientRect()
      const rows = [...slider.parentElement.children].map(child => child.getBoundingClientRect())
      return slider.getBoundingClientRect().width >= box.width * 0.98 &&
        rows.every((row, i) => row.bottom <= box.bottom + 1 &&
          row.top >= (i ? rows[i - 1].bottom : box.top) - 1)
    }, count)
    assert(valid, `Calculator rows overlap or overflow at ${width}px, count ${count}`)
    const estimate = await page.locator("#estimate").innerText()
    assert.match(estimate, count === 1 ? /adds/ : /saves/)
    if (count === 6) assert.match(estimate, /632\.8 ms/)
  }
  assert(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), `Overflow at ${width}px`)
}

async function checkCudaTrace(page, width) {
  await page.locator('a.tour-link[href="#cuda-profile"]').click()
  await page.waitForURL("**/#cuda-profile")
  const study = page.locator("#cuda-profile")
  const stages = study.locator(".gpu-path button")
  const order = ["gpu-stack", "gpu-placement", "gpu-phases", "gpu-ops", "gpu-kernel", "gpu-result"]
  assert.deepEqual(await stages.evaluateAll(buttons => buttons.map(b => b.getAttribute("aria-controls"))), order)
  const next = study.locator(".trace-next")
  async function checkStage(id) {
    assert.equal(await study.locator('[aria-current="step"]').getAttribute("aria-controls"), id)
    assert.equal(await study.locator(".gpu-inspector > section:visible").getAttribute("id"), id)
    assert(await study.evaluate(el => el.scrollWidth <= el.clientWidth + 1 &&
      document.documentElement.scrollWidth <= innerWidth), `Trace overflow at ${width}px in ${id}`)
  }
  for (const [i, id] of order.entries()) {
    await checkStage(id)
    if (id === "gpu-ops") {
      const slowest = study.locator(".slowest")
      await slowest.locator("summary").click()
      assert(await slowest.locator("code").isVisible())
      assert.equal(await slowest.locator("code").textContent(), "[4, 2, 6, 4097, 128]")
      await slowest.locator("summary").click()
    }
    if (id === "gpu-kernel") {
      const slider = study.getByRole("slider", { name: "Decode token at layer 9" })
      async function checkToken(token, times) {
        assert.equal(await slider.inputValue(), String(token))
        assert.equal(await study.locator("#token-value").innerText(), String(token))
        assert.equal(await study.locator("#kv-shape").innerText(), `[4, 2, 6, ${4095 + token}, 128]`)
        assert.deepEqual(await study.locator("#copy-one, #copy-two, #attn-us").allTextContents(), times)
      }
      if (width === 320) await checkToken(12, ["274.556 µs", "274.365 µs", "416.058 µs"])
      await slider.press("Home")
      await checkToken(2, ["435.643 µs", "435.162 µs", "500.025 µs"])
      await slider.press("ArrowRight")
      await checkToken(3, ["291.100 µs", "290.684 µs", "417.786 µs"])
      await slider.press("End")
      await checkToken(24, ["275.068 µs", "274.748 µs", "417.178 µs"])
    }
    const following = (i + 1) % order.length
    assert.equal(await next.textContent(), following ? "Next · " + await stages.nth(following).textContent() : "Back to framework")
    await next.click()
    assert(await study.locator("#" + order[following] + " h3").evaluate(el => el === document.activeElement))
  }
  await checkStage(order[0])
  // Jump directly to a stage and back, bypassing the sequential control.
  await stages.nth(1).click()
  await checkStage(order[1])
  await stages.first().click()
  await checkStage(order[0])
}

async function checkBatchReplay(page, width) {
  await page.locator('#vllm a[href="#batch-check"]').click()
  await page.waitForURL("**/#batch-check")
  const panel = page.locator("#batch-check")
  const decision = panel.locator("#batch-verdict")
  assert.equal(await decision.innerText(), "Keep batch 1")
  for (const [id, accepted, reason] of [
    ["p95-150", false, /fell short of 1.5×.*below the 150 ms limit/],
    ["rate-14", true, /reached 1.4×.*below the 150 ms limit/],
    ["p95-100", false, /reached 1.4×.*above the 100 ms limit/],
    ["rate-15", false, /fell short of 1.5×.*above the 100 ms limit/],
  ]) {
    await panel.locator('label[for="' + id + '"]').click()
    assert.equal(await decision.innerText(), accepted ? "Batch 4 meets these targets" : "Keep batch 1")
    assert.match(await panel.locator("#batch-reason").innerText(), reason)
    assert(await panel.evaluate(el => el.scrollWidth <= el.clientWidth), 'Replay overflow at ' + width)
  }
}

async function checkGallery(gallery) {
  const links = await gallery.locator(".tour-steps a").all()
  assert(links.length > 1)
  async function checkSlide(i) {
    const frame = gallery.locator(`.slide[data-step="${i + 1}"]`)
    const img = frame.locator("img")
    await img.waitFor()
    assert.equal(await frame.getAttribute("href"), await links[i].evaluate(link => link.href))
    assert.equal(await gallery.locator('[aria-current="step"]').innerText(), await links[i].innerText())
    assert(await img.evaluate(el => el.naturalWidth > 0 && el.getBoundingClientRect().right <= innerWidth + 1))
    assert(await gallery.evaluate(el => el.scrollWidth <= el.clientWidth + 1), `Overflow in ${await gallery.getAttribute("id")}`)
  }
  for (const [i, link] of links.entries()) {
    await link.click()
    await checkSlide(i)
  }
  await links.at(-1).press("ArrowRight")
  await checkSlide(0)
  await gallery.locator(".previous").click()
  await checkSlide(links.length - 1)
  await gallery.locator(".next").click()
  await checkSlide(0)
}

// The captures contain close buttons of their own, so a click on the image must close it too.
async function checkViewer(page, link) {
  const viewer = page.locator("#viewer")
  const img = viewer.locator("img")
  const url = page.url()
  for (const close of [
    () => viewer.getByRole("button", { name: "Close screenshot" }).click(),
    () => img.click({ position: { x: 200, y: 200 } }),
    () => page.mouse.click(3, 3),
    () => page.keyboard.press("Escape"),
  ]) {
    await link.click()
    await img.waitFor()
    await img.evaluate(el => el.decode())
    assert.equal(await img.evaluate(el => el.src), await link.evaluate(el => el.href))
    const shown = await link.locator("img").evaluate(el => el.clientWidth)
    assert(await img.evaluate(el => el.clientWidth) >= shown, "Enlarged screenshot is smaller than its preview")
    await close()
    await viewer.waitFor({ state: "hidden" })
  }
  assert.equal(page.url(), url)
  assert.equal(page.context().pages().length, 1, "A screenshot opened in a new tab")
}

async function checkAgentTour(page) {
  await page.locator('#inside [data-demo="#stability"]').click()
  const testFix = page.locator('#inside figcaption a[href="#stability"]')
  await testFix.click()
  await page.locator("#stability[open] > summary").click()
  await testFix.click()
  await page.locator('[data-policy="retry"]').click()
  assert.match(await page.locator("#evidence").innerText(), /22 of 24/)
  await page.locator('[data-policy="unknown"]').click()
  assert.match(await page.locator("#evidence").innerText(), /24 checks passed/)
  assert.equal(await page.locator("#verdict").innerText(), "Incomplete evidence")
  await page.locator('#stability a[href="#example"]').click()
  const tour = page.locator("#example")
  await tour.locator('.slide[data-step="1"] img').waitFor()
  assert.equal(await page.locator('.paths [aria-current="location"]').getAttribute("href"), "#example")
  assert(await page.locator(".paths").evaluate(el => el.scrollWidth <= el.clientWidth + 1))
  for (const step of [1, 2, 3, 4]) {
    if (step > 1) await tour.locator(".next").click()
    const suffix = page.viewportSize().width <= 700 ? "-mobile" : ""
    // After resizing an offscreen tour the old image remains until the new one decodes.
    const img = tour.locator(`.slide[data-step="${step}"] img[src$="/agents-${step}${suffix}.webp"]`)
    await img.waitFor()
    assert(await img.evaluate(el => el.naturalWidth > 0))
  }
  await tour.locator(".next").click()
  await tour.locator('.slide[data-step="1"] img').waitFor()
  await page.locator('.paths a[href="#post-training"]').click()
  assert(await tour.isHidden())
  await page.locator('.paths a[href="#example"]').click()
  assert(await tour.isVisible())
}

const engine = process.argv.includes("--webkit") ? webkit : chromium
const browser = await engine.launch()
try {
  const page = await browser.newPage({ reducedMotion: "reduce" })
  page.setDefaultTimeout(5000)
  const errors = []
  page.on("pageerror", error => errors.push(error.message))
  await page.route("**/*", route => {
    const url = new URL(route.request().url())
    if (url.origin !== origin) return route.abort()
    const file = new URL(url.pathname.slice(1) || "index.html", site)
    if (!file.href.startsWith(site.href)) return route.abort()
    return route.fulfill({ path: fileURLToPath(file) })
  })
  await page.goto(origin)
  await page.evaluate(() => document.fonts.ready)
  for (const [id, count] of [["routing", 80], ["latency", 12]]) {
    await page.locator(`details:has(#${id}) > summary`).click()
    const panel = page.locator("#" + id)
    const title = panel.locator(".inspection strong")
    const before = await title.innerText()
    assert.equal(await panel.locator("i").count(), count)
    await panel.locator(".inspection button").last().click()
    assert.notEqual(await title.innerText(), before)
  }
  const galleries = await page.locator(".product-shots").all()
  assert(galleries.length)
  for (const width of [320, 390, 700, 701, 960, 1024, 1204, 1440]) {
    await checkCalculator(page, width)
    await checkCudaTrace(page, width)
    await checkBatchReplay(page, width)
    for (const limit of [3, 9, 6]) {
      await page.locator(`label[for="limit-${limit}"]`).click()
      const visible = page.locator(".router-verdict [data-limit]:visible")
      assert.equal(await visible.getAttribute("data-limit"), String(limit))
      assert(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth))
    }
    if ([320, 1204].includes(width)) {
      for (const gallery of galleries) {
        await checkGallery(gallery)
        await checkViewer(page, gallery.locator(".slide"))
      }
      await checkViewer(page, page.locator(".path-image:visible").first())
      await checkAgentTour(page)
    }
  }
  for (const guide of ["ai-agent-evaluation", "llm-fine-tuning", "llm-inference-benchmark"]) {
    await page.goto(`${origin}/${guide}/index.html`)
    for (const width of [320, 1204]) {
      await page.setViewportSize({ width, height: 920 })
      await checkViewer(page, page.locator("figure a"))
    }
  }
  assert.deepEqual(errors, [])
  console.log(`${engine.name()} website layout and interactions passed`)
} finally {
  await browser.close()
}
