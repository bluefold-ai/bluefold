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
    if ([320, 1204].includes(width)) {
      for (const gallery of galleries) await checkGallery(gallery)
    }
  }
  assert.deepEqual(errors, [])
  console.log(`${engine.name()} homepage layout and interactions passed`)
} finally {
  await browser.close()
}
