// Run from ui after npm run build. Optional --live uses public metadata, public feeds and one arXiv PDF only.
import assert from "node:assert/strict"
import { spawn } from "node:child_process"
import { mkdirSync, mkdtempSync, realpathSync, rmSync, writeFileSync } from "node:fs"
import { tmpdir } from "node:os"
import { join } from "node:path"
import { fileURLToPath } from "node:url"
import { chromium } from "playwright"
import { checkAnnotations } from "./annotations-check.mjs"
import { checkBilingual } from "./bilingual-check.mjs"
import { checkReaderTabs } from "./reader-tabs-check.mjs"

const place = realpathSync(mkdtempSync(join(tmpdir(), "bluefold-research-")))
const root = fileURLToPath(new URL("../", import.meta.url))
const live = process.argv.includes("--live")
const screens = process.argv[2] === "--live" ? null : process.argv[2]
if (screens) mkdirSync(screens, { recursive: true })
const home = join(place, ".bluefold")
mkdirSync(home)
const passage = "Agents are measured on the same tasks before and after a change."
const explanation = "Keeping the tasks fixed makes the two runs comparable. Look at which individual answers changed, even when the total score improves."
const followUp = "A regression is a task that passed before the change and now fails."
const pdfAnswer = "This passage names the results but gives no measurements."
const reviewer = join(place, "review.cjs")
writeFileSync(reviewer, `const text = require("node:fs").readFileSync(0, "utf8")
if (text.includes("PRIVATE")) process.exit(1)
const input = JSON.parse(text.split("\\n").find(line => line.startsWith('{"topic"') || line.startsWith('{"quote"') || line.startsWith('{"history"') || line.startsWith('{"document"')))
if (input.document) {
  if (/Beside the paper|Unsaved draft|lab.example|Try the same tasks/.test(text)) process.exit(5)
  const doc = input.document
  console.log(JSON.stringify({ answer: doc.title + " — " + (doc.passages[0]?.text ?? doc.summary) }))
  process.exit(0)
}
if (input.history && !input.quote) {
  if (Object.keys(input).sort().join() !== "history,question" || /Speculative decoding|Notes from our agent evaluation/.test(text)) process.exit(4)
  console.log(JSON.stringify({ answer: input.history.length ? "Compare both versions on the same cases." : "A baseline is a reference result." }))
  process.exit(0)
}
if (input.quote) {
  if (/Beside the paper|Try the same tasks|The judge|lab.example/.test(text)) process.exit(3)
  console.log(JSON.stringify({ answer: input.quote === "Reliability results." ? ${JSON.stringify(pdfAnswer)}
    : input.history.length ? ${JSON.stringify(followUp)} : ${JSON.stringify(explanation)} }))
  process.exit(0)
}
const recommendations = input.papers?.slice(0, 2).map(p => ({
  id:p.id, why:"Example reading suggestion for a reliability study.", experiment:"Measure success before and after a tool change on the same tasks.",
  limitation:"Verify the evaluation split.", evidence:p.abstract.slice(0, 100).trim()
}))
if (input.sources) {
  if (/The judge|We measure success|Beside the paper|Reliability results/.test(text)) process.exit(2)
  console.log(JSON.stringify({
    findings: [{ claim: "The sources discuss reliability.", evidence: input.sources.map(s => ({id:s.id, quote:s.text})) }],
    limitations: ["The tasks vary."], followUp: "",
    experiment: { kind:"tools", metric:"cost", sourceId:input.sources[0].id, note:"Check retrieval on the same tasks.", target:"Reduce cost per pass." }
  }))
} else console.log(JSON.stringify(recommendations ? {recommendations} : {query:"agent evaluation"}))`)
writeFileSync(join(home, "agents.json"), JSON.stringify({ reviewer: { name: "Test reviewer", command: [process.execPath, reviewer] } }))
const fixture = `
import base64
import struct
import zlib
from bluefold import blogs, paper_sources, paper_reader, papers
from bluefold.engine import Problem
def row(id,title):
    return dict(id=id,title=title,abstract="A paper about evaluation and reliability in agent systems.",published="2025-05-10",authors=["Test author"],source="arXiv",url="",pdf="")
def post(n, topic, title):
    return dict(url=f"https://lab.example/{n}",title=title,source="Example lab",published=f"2026-12-{n:02d}",summary="Notes from our agent evaluation.",topics=[topic])
def pdf():
    # Three pages (the second is landscape), two entries in the contents and a citation from the first to the last.
    # The last page has a red square, which is an image in a fax format, and a symbol whose font is not in the file.
    def stream(text): return b"<</Length %d>>stream\\n%s\\nendstream" % (len(text), text)
    def words(line): return stream(b"BT /F 18 Tf 72 700 Td (%s) Tj ET" % line)
    def page(n, more=b"", width=612): return b"<</Type/Page/Parent 2 0 R/MediaBox[0 0 %d 792]/Resources<</Font<</F 3 0 R/S 14 0 R>>/XObject<</I 13 0 R>>>>/Contents %d 0 R%s>>" % (width, n, more)
    objects = [b"<</Type/Catalog/Pages 2 0 R/Outlines 4 0 R>>", b"<</Type/Pages/Count 3/Kids[7 0 R 9 0 R 11 0 R]>>", b"<</Type/Font/Subtype/Type1/BaseFont/Helvetica>>",
        b"<</Count 2/First 5 0 R/Last 6 0 R>>", b"<</Title(Introduction)/Parent 4 0 R/Next 6 0 R/Dest[7 0 R/XYZ 0 792 0]>>", b"<</Title(Results)/Parent 4 0 R/Prev 5 0 R/Dest[9 0 R/XYZ 0 792 0]>>",
        page(8, b"/Annots[<</Type/Annot/Subtype/Link/Rect[72 690 300 720]/Border[0 0 0]/Dest[11 0 R/XYZ 0 792 0]>>]"), words(b"Example reliability, see [1]."),
        page(10, width=1200), words(b"Reliability results."), page(12), stream(b"BT /F 18 Tf 72 700 Td ([1] Example reference.) Tj /S 18 Tf 0 -40 Td (l) Tj ET q 1 0 0 rg 100 0 0 100 72 500 cm /I Do Q"),
        b"<</Type/XObject/Subtype/Image/Width 16/Height 16/ImageMask true/Decode[1 0]/BitsPerComponent 1/Filter[/ASCIIHexDecode/CCITTFaxDecode]/DecodeParms[null<</K -1/Columns 16/Rows 16>>]/Length 11>>stream\\nFFFF001001>\\nendstream",
        b"<</Type/Font/Subtype/Type1/BaseFont/ZapfDingbats>>"]
    data, places = b"%PDF-1.7\\n", []
    for n, body in enumerate(objects, 1):
        places.append(len(data))
        data += b"%d 0 obj%s endobj\\n" % (n, body)
    start = len(data)
    return data + b"xref\\n0 %d\\n0000000000 65535 f \\n" % (len(objects) + 1) + b"".join(b"%010d 00000 n \\n" % at for at in places) + b"trailer<</Size %d/Root 1 0 R>>\\nstartxref\\n%d\\n%%%%EOF" % (len(objects) + 1, start)
paper_sources.search = lambda query: [row("2505.00001","Agent performance"),row("2505.00002","Evaluation reports")]
paper_sources.lookup = lambda identifier: row("2402.03300v3", "DeepSeekMath")
paper_sources.daily = lambda: [(dict(row("2612.00001","Faster serving benchmark"),published="2026-12-24",source="Hugging Face Papers"), 12)]
blogs.fetch = lambda: ([post(3,"evaluation","How we measure agents"),post(2,"evaluation","Measuring agents twice"),post(26,"inference","Speculative decoding"),dict(post(1,"","Measuring agents again"),topics=[])], ["Quiet lab"])
# A page that tries to do more than to be read. It can be downloaded once.
page = """<html><head><title>How we measure agents</title><script>MathJax = {tex: {inlineMath: [['$', '$']]}}; window.active = 1</script><style>body { display: none }</style></head><body>
<nav><a href="/">Example lab</a></nav><article class="fixed inset-0 z-50"><h1>How we measure agents</h1>
<p style="position:fixed;inset:0" onclick="window.active = 1">Agents are measured on the same tasks before and after a change. A score $x$ belongs to one task, and \\\\(\\\\theta_t\\\\) names the model at step $t$.<sup><a href="#note">1</a></sup></p>
<script type="math/tex; mode=display">\\\\bar{x} = \\\\frac{1}{N} \\\\sum_i x_i</script>
<p>Read <a href="/other">the other post</a>, <a href="http://paper.example/a">the paper</a>, <a href="https://lab.example/3#note">the note</a> or <a href="javascript:window.active = 1">this one</a>. The words go on for a while, as an article has to be longer than a menu to be found in a page.</p>
<ul><li>Every task is run at least three times for all agents that took part in it.<sup><a href="#note">1</a></sup></li><li>The judge does not know which agent gave an answer.<sup><a href="#note">1</a></sup></li><li>Answers that were cut off do not count.<sup><a href="#note">1</a></sup></li></ul>
<h2 id="root">Results</h2><div class="surface-loading" id="fig-1"><figure><img src="/chart.png" srcset="/chart-large.png 2x" loading="lazy" onload="window.active = 1" alt="Scores"><figcaption>Scores of $N$ runs.</figcaption></figure></div>
<p>Scores rise in Figure <a class="xref" href="#fig-1">1</a> and stay in Table <a class="xref" href="#tab-2">2</a>.</p><div><h3>Social tasks shared by two agents</h3></div>
<figure><img src="/wide.png" alt="Accuracy comparison"><figcaption>Accuracy by task.</figcaption></figure>
<p>Run <img src="/badge.png" alt="Status"> complete.</p>
<p><img src="/detail.png" width="95" height="80" alt="Breakdown"></p>
<p><img src="/long.png" alt="Full run log"></p>
<svg viewBox="0 0 960 400" role="img" aria-label="Score by step">""" + '<line class="grid" x2="960"></line>' * 6 + """</svg><svg viewBox="0 0 16 16"><path d="M0 0h9"></path></svg>
<p><img src="/gone.png" alt="Costs"></p><form action="https://evil.example/"><input name="key" placeholder="Your key"></form><iframe src="https://video.example/1"></iframe>
<table id="tab-2"><tr>""" + "".join(f"<th>A long column {n}</th>" for n in range(12)) + "</tr><tr>" + "".join(f"<td>{n}</td>" for n in range(12)) + """</tr></table><pre><code>""" + "a_long_line_of_code " * 12 + """</code></pre>
""" + "<p>Each run starts from the same state, and each answer is kept with the version of the agent that gave it.</p>" * 12 + """<h2>Notes</h2><p id="note">The first note.</p></article></body></html>"""
read = []
def once(url, source):
    if url == "https://lab.example/2":
        return """<article><figure><a href="/full.PNG?size=large"><img src="/detail.png" alt="Accuracy by version"></a>
            <figcaption>Compare versions on the same tasks.</figcaption></figure>
            <p><a href="/report?file=graph.png"><img src="/wide.png" alt="Read report"></a></p></article>"""
    assert not read, "A page is downloaded once"
    read.append(url)
    return page
def picture(url):
    # Real bitmaps with intrinsic sizes independent of the publisher's HTML.
    sizes = {"wide.png": (1600, 800), "badge.png": (16, 16), "detail.png": (420, 210), "long.png": (640, 3600)}
    if url.removeprefix("https://lab.example/") in sizes:
        w, h = sizes[url.rsplit("/", 1)[1]]
        def chunk(tag, data):
            return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data))
        def row(y):
            n = w * (2 + 7 * y // h) // 10 if y * 6 % h < h * .75 else 0
            return bytes([0]) + bytes([60, 118, 202]) * n + bytes([245, 247, 250]) * (w - n)
        header = chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
        data = chunk(b"IDAT", zlib.compress(b"".join(row(y) for y in range(h))))
        return b"\\x89PNG\\r\\n\\x1a\\n" + header + data + chunk(b"IEND", b""), ".png"
    if url != "https://lab.example/chart.png": raise TimeoutError
    return base64.b64decode("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=="), ".png"
blogs.page, blogs.picture = once, picture
tried = set()
def figure(id, path):
    if path == id + "/scores.svg":
        return b'<svg xmlns="http://www.w3.org/2000/svg" width="700" height="180"><rect width="700" height="180" fill="white"/><script>window.active=1</script><path d="M50 140 L205 75 L310 100 L675 20" stroke="#376bc6" stroke-width="5" fill="none"/></svg>'
    if path == id + "/older.png" and path in tried:
        return picture("https://lab.example/chart.png")[0]
    tried.add(path)
    raise Problem("Not available")
paper_reader.fetch_figure = figure
def article(id):
    if id != "2402.03300v3":
        if any(row["id"] == id and row["hasText"] for row in papers.library()):
            return paper_reader._parse(b'<article><h2>Introduction</h2><p>Example article body.</p><img src="older.png" alt="Old chart" width="48" height="48"></article>', id)
        return [dict(heading="Introduction",paragraphs=["Example article body."])]
    paragraph = "<p>We measure success on the same tasks to see which problems were fixed and which answers regressed.</p>"
    return paper_reader._parse(('<article><h2>Introduction</h2><p>As reported by <cite><a href="#bib.bib1">[1]</a></cite>.</p>' +
        '<figure><object type="image/svg+xml" data="' + id + '/scores.svg" width="700" height="180"></object><figcaption>Figure 1. Scores over time.</figcaption></figure>' + paragraph * 25 +
        '<h2>Evaluation method</h2><p>Check the paired observations and consider <math alttext="x^2">x</math>.</p>' +
        paragraph * 30 + "<h2>Limitations</h2><p>Check the paired observations.</p>" +
        '<h2>References</h2><ul><li id="bib.bib1" class="ltx_bibitem">[1] Agent performance. <a href="https://arxiv.org/abs/2505.00001">arXiv</a></li></ul></article>').encode(), id)
paper_reader.fetch_text = article
paper_reader.fetch_pdf = lambda id: pdf()
`
const script = `import sys
sys.path.insert(0, sys.argv[1])
from bluefold import server
${live ? "" : fixture}
server.serve(None, 0, False)`
// A wrapper whose advertised options differ from its underlying CLI. Its help
// contains misleading login and quota terms, none of which should reach the reader.
if (!live) writeFileSync(join(place, "gemini"), `#!/bin/sh
case "$1" in
  --version) echo 0.16.0 ;;
  --help) echo '--approval-mode --output-format --skip-trust' ;;
  *) echo 'Unknown arguments: skip-trust, skipTrust
Usage: gemini [options]
  --resume    Resume a previous session
  --help      Help with authentication and quota' >&2
     exit 1 ;;
esac
`, { mode: 0o700 })
const env = { PATH: place + ":/usr/bin:/bin", HOME: place, USERPROFILE: place, BLUEFOLD_HOME: home, HF_HOME: join(place, "hf"), UV_OFFLINE: "1" }
let browser, page, server
function startServer() {
  server = spawn(join(root, ".venv/bin/python"), ["-c", script, root], { cwd: place, env })
  server.stderr.pipe(process.stderr)
  return new Promise((resolve, reject) => {
    let text = ""
    server.stdout.on("data", chunk => {
      text += chunk
      const found = text.match(/open at (http:\S+)/)
      if (found) resolve(found[1])
    })
    server.on("error", reject)
    server.on("exit", () => reject(new Error("Test service exited")))
  })
}
async function stopServer() {
  if (server?.exitCode === null && server.pid) {
    const end = new Promise(resolve => server.once("exit", resolve))
    server.kill("SIGINT")
    await end
  }
}
try {
  let address = await startServer()
  browser = await chromium.launch()
  page = await browser.newPage({ viewport: { width: 1250, height: 820 }, colorScheme: "light" })
  const calls = [], errors = [], questions = [], chats = [], documents = []
  const expectedFailures = new Set()
  let missingPicture
  async function checkMissingPicture() {
    await page.getByText("[Picture not loaded: Costs]").waitFor()
    // The post fixture includes one deliberately missing picture. Each open retries it once.
    missingPicture ??= errors[0]
    assert.match(missingPicture, /^\/posts\//)
    assert.deepEqual(errors.splice(0), [missingPicture, missingPicture])
  }
  page.setDefaultTimeout(live ? 38000 : 8000)
  page.on("pageerror", e => errors.push(e.message))
  page.on("response", response => {
    if (response.status() === 400 && expectedFailures.delete(response.request())) return
    if (response.status() >= 400) errors.push(new URL(response.url()).pathname)
  })
  await page.route("**/*", route => {
    const url = new URL(route.request().url())
    if (url.origin !== new URL(address).origin) { errors.push("external request"); return route.abort() }
    calls.push(url.pathname)
    if (url.pathname === "/api/ask_reading_passage") {
      const body = route.request().postDataJSON()
      if (body.document) documents.push(body)
      else if (body.quote === null) chats.push(body)
      else questions.push(body)
    }
    return route.continue()
  })
  const button = name => page.getByRole("button", { name, exact: true })
  const go = name => page.locator("aside").getByRole("link", { name, exact: true }).click()
  const see = name => page.getByText(name, { exact: true }).first().waitFor()
  const tab = name => page.getByRole("tab", { name }).click()
  const field = name => page.getByLabel(name, { exact: true })
  const background = name => page.getByRole("radiogroup", { name: "Reading background" }).getByRole("radio", { name, exact: true })
  const paperColor = item => item.evaluate(el => getComputedStyle(el).backgroundColor)
  const assistant = page.getByRole("complementary", { name: "Reading assistant" })
  const chat = assistant.getByRole("textbox", { name: "Ask a question" })
  const clearChat = async () => {
    await button("Assistant options").click()
    await page.getByRole("menuitem", { name: "Clear conversation" }).click()
    await assistant.locator("[data-exchange]").first().waitFor({ state: "hidden" })
  }
  const composer = assistant.getByRole("textbox", { name: "Ask about this passage" })
  const send = assistant.getByRole("button", { name: "Send question" })
  const closeAssistant = async () => {
    await button("Close assistant").click()
    await assistant.waitFor({ state: "hidden" })
  }
  const readerShot = async name => {
    const input = await assistant.locator(".assistant-compose").boundingBox()
    for (const toast of await page.locator("[data-sonner-toast]").all()) {
      const bounds = await toast.boundingBox()
      if (bounds && input) assert.ok(bounds.x + bounds.width <= input.x || bounds.y + bounds.height <= input.y, name + " toast covers composer")
    }
    if (screens) {
      await page.waitForFunction(() => !document.querySelector("[data-sonner-toast]"))
      await page.screenshot({ path: join(screens, name + ".png"), animations: "disabled" })
    }
    assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), name)
    assert.ok(await assistant.evaluate(el => el.clientWidth >= el.scrollWidth && el.getBoundingClientRect().bottom <= innerHeight + 1), name)
  }
  const chooseReviewer = async (label, name = "Test reviewer") => {
    await button(label + " agent").click()
    const options = page.getByRole("dialog", { name: label + " options" })
    const agent = options.getByRole("combobox", { name: label + " agent", exact: true })
    await agent.click()
    await page.getByRole("option", { name: name }).click()
    await agent.filter({ hasText: name }).waitFor()
    await page.keyboard.press("Escape")
    await options.waitFor({ state: "detached" })
    await button(label + " agent").filter({ hasText: name }).waitFor()
  }
  const shot = async name => {
    if (screens) await page.screenshot({ path: join(screens, name + ".png") })
    for (const width of [390, 1024, 1250]) {
      await page.setViewportSize({ width, height: 820 })
      await page.waitForTimeout(120)
      assert.equal(await page.evaluate(() => document.documentElement.scrollWidth - innerWidth), 0, name + " overflow " + width)
      if (!live && width === 390 && name === "pdf") {
        // A selection adds another action beside Notes. It must not cover the view switcher.
        await page.locator(".pdfViewer .textLayer span").first().selectText()
        const quote = button("Add to notes")
        await quote.waitFor()
        await assistant.waitFor()
        await readerShot("pdf-assistant-390")
        const modes = await page.getByRole("group", { name: "Paper view" }).boundingBox()
        assert.ok(modes.x + modes.width <= (await quote.boundingBox()).x, "PDF toolbar overlap at 390px")
        if (screens) await page.screenshot({ path: join(screens, "pdf-selected-390.png") })
        await closeAssistant()
        await page.evaluate(() => document.getSelection().removeAllRanges())
      }
      if (screens && width === 390 && name === "pdf-notes") await page.screenshot({ path: join(screens, "pdf-notes-390.png") })
    }
  }
  const topic = "Can we improve reliability on the same tasks?"
  const evidence = page.getByRole("region", { name: "Evidence", exact: true })
  const capture = async (locator, first = false) => {
    await locator.selectText()
    await button("Add as evidence").click()
    const dialog = page.getByRole("dialog")
    if (first) await dialog.getByLabel("Research question").fill(topic)
    else assert.equal(await dialog.locator("option:checked").innerText(), topic)
    await button("Save evidence").click()
    await dialog.waitFor({ state: "hidden" })
  }
  const reopen = async (label, part) => {
    await evidence.locator("li").filter({ hasText: label }).getByRole("button", { name: "Open passage" }).click()
    await page.waitForFunction(part => {
      const mark = CSS.highlights.get("bluefold-evidence")
      return mark && [...mark][0]?.toString().includes(part)
    }, part)
  }
  const preview = page.getByRole("region", { name: "Source preview" })
  await page.goto(address)
  await button("Switch workspace").click()
  await page.getByRole("menuitemradio", { name: "Agent", exact: true }).click()
  await go("Research")
  await see("Starting points")
  await page.mouse.move(400, 50)
  await shot("discover")
  assert.ok(!calls.some(path => /agents|search_papers|lookup_paper|paper_query|refresh_reading_list|download/.test(path)))

  // The latest papers and posts, by topic and by kind.
  const listed = () => page.locator("main li").evaluateAll(rows => rows.map(row => row.querySelector("span").textContent))
  await button("Load latest").click()
  await button("Refresh").waitFor()
  if (!live) {
    await page.getByText("No answer from Quiet lab.").waitFor()
    assert.deepEqual(await listed(), ["Speculative decoding", "Faster serving benchmark", "How we measure agents", "Measuring agents twice"])
    await shot("inbox")
    const resize = page.getByRole("separator", {name:"Source list width"})
    await resize.press("ArrowRight")
    assert.equal(await resize.getAttribute("aria-valuenow"),"36")
    await resize.dblclick()
    assert.equal(await resize.getAttribute("aria-valuenow"),"33")
    await button("Focus on source").click()
    assert.equal(await field("Paper search").isVisible(), false)
    await shot("focused-source")
    await page.keyboard.press("Escape")
    await field("Paper search").waitFor()
    await page.setViewportSize({ width: 390, height: 820 })
    await page.getByRole("button", { name: /^Speculative decoding/ }).click()
    await preview.getByRole("heading", { name: "Speculative decoding" }).waitFor()
    assert.equal(await field("Paper search").isVisible(), false)
    if (screens) await page.screenshot({ path: join(screens, "inbox-390.png") })
    // A preview is a reading surface too. No selection or article download is required for chat.
    const previewText = preview.locator("p.reading-copy")
    await previewText.selectText()
    await assistant.locator("blockquote").filter({ hasText: "Notes from our agent evaluation." }).waitFor()
    await readerShot("preview-selection-390")
    await button("Show in source").click()
    await page.waitForFunction(() => document.querySelector("[data-reader-overview][data-show-passage]") && CSS.highlights.get("reader-passage")?.size === 1)
    await button("Remove passage").click()
    await page.waitForFunction(() => !document.querySelector("[data-show-passage]"))
    await closeAssistant()
    await button("Ask agent").click()
    await page.waitForFunction(() => document.activeElement?.getAttribute("aria-label") === "Ask a question")
    await button("Remove document").click()
    await button("Include post").waitFor()
    await chat.fill("What is a baseline?")
    await chat.press("Shift+Enter")
    assert.equal(await chat.inputValue(), "What is a baseline?\n")
    await chat.evaluate(el => el.dispatchEvent(new KeyboardEvent("keydown", { key: "Enter", isComposing: true, bubbles: true })))
    assert.equal(chats.length, 0)
    // Sending without a recipient should open a picker, not discard the question.
    await chat.press("Enter")
    const readingOptions = page.getByRole("dialog", { name: "Reading options" })
    await readingOptions.waitFor()
    await page.keyboard.press("Escape")
    await readingOptions.waitFor({ state: "hidden" })
    assert.equal(await chat.inputValue(), "What is a baseline?\n")
    assert.equal(chats.length, 0)
    await chooseReviewer("Reading")
    await chat.press("Enter")
    await assistant.getByText("A baseline is a reference result.").waitFor()
    assert.equal(await assistant.getByRole("button", { name: "Save exchange with highlight" }).count(), 0)
    await previewText.selectText()
    await button("Use new selection").click()
    await assistant.locator("blockquote").filter({ hasText: "Notes from our agent evaluation." }).waitFor()
    assert.equal(await assistant.getByText("A baseline is a reference result.").count(), 0)
    await button("Remove passage").click()
    await chat.fill("How do I use one?")
    await send.click()
    await assistant.getByText("Compare both versions on the same cases.").waitFor()
    const recipient = { agent: "reviewer", model: null, effort: null }
    assert.deepEqual(chats, [
      { ...recipient, quote: null, question: "What is a baseline?", history: [] },
      { ...recipient, quote: null, question: "How do I use one?", history: [{ question: "What is a baseline?", answer: "A baseline is a reference result." }] },
    ])
    assert.equal(questions.length, 0)
    assert.ok(!calls.includes("/api/read_post"))
    await readerShot("reader-chat-390")
    await chat.press("Escape")
    await assistant.waitFor({ state: "hidden" })
    await button("List").click()
    await page.setViewportSize({ width: 1250, height: 820 })
    await page.keyboard.press("j")
    await preview.getByRole("heading", { name: "Faster serving benchmark" }).waitFor()
    await button("Ask agent").click()
    await chat.waitFor()
    assert.equal(await assistant.locator("[data-exchange]").count(), 0, "A different source starts a fresh conversation")
    await chat.fill("Explain the main result.")
    await assistant.getByText("Title & abstract", { exact: true }).click()
    await assistant.locator('[aria-label="Document preview"]').getByText(/evaluation and reliability/).waitFor()
    await button("Remove document").click()
    await button("Include paper").click()
    assert.equal(await chat.inputValue(), "Explain the main result.")
    assert.equal(documents.length, 0)
    await closeAssistant()
    await button("Dismiss from inbox").click()
    await button("Dismissed · 1").click()
    assert.deepEqual(await listed(), ["Faster serving benchmark"])
    await button("Restore to inbox").click()
    await see("No dismissed items match.")
    await button("Back to inbox").click()
    await page.getByRole("button", { name: /^Faster serving benchmark/ }).click()
    await capture(preview.locator("p.reading-copy"), true)
    await tab("Questions")
    await reopen("Abstract", "evaluation and reliability")
    await button("Back").click()
    await tab("Inbox")
    await button("Evaluation").click()
    assert.deepEqual(await listed(), ["Faster serving benchmark", "How we measure agents", "Measuring agents twice"])
    await page.getByRole("radio", { name: "Blogs" }).click()
    assert.deepEqual(await listed(), ["How we measure agents", "Measuring agents twice"])
    await capture(preview.locator("p.reading-copy"))
    await tab("Questions")
    await reopen("Blog summary", "Notes from our agent")
    assert.ok(!calls.includes("/api/read_post"))
    await button("Back").click()
    await tab("Inbox")
    const leads = link => link.evaluate(a => [a.getAttribute("href"), a.target, a.rel])
    assert.deepEqual(await leads(page.getByRole("link", { name: "Open the original of How we measure agents" })), ["https://lab.example/3", "_blank", "noreferrer"])
    await button("For you").click()
    await page.getByText(/^Save papers and posts that interest you/).waitFor()

    await button("Evaluation").click()
    // A captioned chart is enough for a short post. Only a link to an image
    // gets a separate local viewer, even if another URL mentions a .png.
    await page.getByRole("button", { name: /^Measuring agents twice/ }).click()
    await button("Open reader").click()
    await see("Compare versions on the same tasks.")
    const linked = button("Enlarge Accuracy by version")
    await linked.press("Space")
    const chartPreview = page.getByRole("dialog", { name: "Accuracy by version" })
    await chartPreview.waitFor()
    await page.keyboard.press("Escape")
    await chartPreview.waitFor({ state: "hidden" })
    await page.waitForFunction(el => document.activeElement === el, await linked.elementHandle())
    await page.keyboard.press("Tab")
    const originalImage = page.getByRole("link", { name: "Open original image" })
    assert.ok(await originalImage.evaluate(el => document.activeElement === el))
    assert.deepEqual(await leads(originalImage), ["https://lab.example/full.PNG?size=large", "_blank", "noreferrer"])
    assert.deepEqual(await leads(page.getByRole("link", { name: "Read report" })), ["https://lab.example/report?file=graph.png", "_blank", "noreferrer"])
    await button("Back").click()

    // A post is read in the window, with all its text and pictures. Its page can neither run anything nor change the window.
    await page.getByRole("button", { name: /^How we measure agents/ }).click()
    await button("Open reader").click()
    const post = page.locator(".post"), sideways = () => page.getByRole("region", { name: "How we measure agents" }).evaluate(box => box.scrollWidth - box.clientWidth)
    await post.getByRole("heading", { name: "Results" }).waitFor()
    await checkMissingPicture()
    assert.equal(await post.locator("script, style, form, input, iframe, svg, [style], [class], [onclick], [onload], [srcset]").count(), 0)
    assert.equal(await page.evaluate(() => window.active), undefined)
    assert.equal(await page.evaluate(() => document.getElementById("root").contains(document.querySelector("aside"))), true)
    assert.equal(await page.evaluate(() => document.activeElement.getAttribute("aria-label")), "How we measure agents") // the keys scroll the post
    await button("Ask agent").click()
    await chat.waitFor()
    await readerShot("post-direct-chat")
    await button("Summarize post").click()
    assert.ok(await chat.inputValue())
    assert.equal(documents.length, 0, "Suggested questions only fill the draft")
    await assistant.locator("summary").filter({ hasText: "Title & summary" }).click()
    await assistant.locator('[aria-label="Document preview"]').getByText(/Agents are measured on the same tasks/).waitFor()
    await chat.fill("What does the judge know?")
    await assistant.locator('[aria-label="Document preview"]').getByText(/The judge does not know/).waitFor()
    await chooseReviewer("Reading")
    await chat.press("Enter")
    await assistant.getByText(/How we measure agents — The judge/).waitFor()
    assert.equal(documents[0].document.kind, "post")
    assert.equal(documents[0].document.summary, "Notes from our agent evaluation.")
    assert.equal(documents[0].document.title, "How we measure agents")
    assert.match(documents[0].document.passages[0].text, /The judge does not know/)
    await button("Remove document").click()
    await chat.fill("What is a baseline?")
    await send.click()
    await assistant.getByText("A baseline is a reference result.").waitFor()
    assert.deepEqual(chats[2], { ...recipient, quote: null, question: "What is a baseline?", history: [] })
    await clearChat()
    await button("Include post").click()
    await closeAssistant()
    await post.getByRole("heading", { name: "Social tasks shared by two agents" }).waitFor()
    assert.equal(await post.getByText("The judge does not know").count(), 1)
    assert.equal(await post.getByText("Scores rise in Figure").textContent(), "Scores rise in Figure 1 and stay in Table 2.")
    assert.equal(await post.getByText("Scores rise in Figure").locator("a").first().getAttribute("href"), "#fig-1")
    await post.locator("img").evaluateAll(images => Promise.all(images.map(image => image.decode())))
    assert.ok(await post.locator('img[alt="Scores"]').evaluate(el => el.naturalWidth === 1 && el.width <= 1 && el.getAttribute("src").startsWith("/posts/")))
    const checkPostImages = async () => {
      const column = await post.boundingBox()
      const height = await page.locator(".reading-scroll").evaluate(el => el.clientHeight)
      for (const alt of ["Accuracy comparison", "Breakdown", "Full run log"]) {
        const image = post.locator('img[alt="' + alt + '"]')
        const box = await image.boundingBox()
        const [w, h] = await image.evaluate(el => [el.naturalWidth, el.naturalHeight])
        assert.ok(box.width <= Math.min(column.width, w) + 1 && box.height <= height, alt + " fits the reading area")
        assert.ok(Math.abs(box.width - box.height * w / h) < 1, alt + " preserves aspect ratio")
        assert.ok(Math.abs(box.x + box.width / 2 - column.x - column.width / 2) < 1, alt + " is centered")
        if (w > h) assert.ok(box.width > .8 * Math.min(column.width, w), alt + " uses available space")
      }
      assert.ok(await post.locator('img[alt="Status"]').evaluate(el => {
        const line = el.closest("p")
        return el.width > 0 && el.width <= el.naturalWidth && el.tabIndex < 0 &&
          line.getBoundingClientRect().height <= parseFloat(getComputedStyle(line).lineHeight) + 1
      }), "An inline badge stays on its line without becoming a full-size figure")
    }
    await checkPostImages()
    assert.deepEqual(await post.locator("math").evaluateAll(all => all.map(m => m.childElementCount > 0 && m.getBoundingClientRect().width > 2)), Array(5).fill(true))
    for (const [name, href] of [["the other post", "https://lab.example/other"], ["the paper", "https://paper.example/a"], ["Chart · Score by step", "https://lab.example/3"], ["Open media", "https://video.example/1"]]) assert.deepEqual(await leads(post.getByText(name, { exact: true })), [href, "_blank", "noreferrer"])
    assert.equal(await post.locator('a:not([href^="https://"]):not([href^="#"])').count(), 0)
    assert.equal(await post.getByText("the note", { exact: true }).getAttribute("href"), "#note")
    // A diagram opens in place without fetching the page or the image again.
    const pictureCalls = () => calls.filter(path => path.startsWith("/posts/")).length
    const fetched = pictureCalls()
    const picture = post.getByRole("button", { name: "Enlarge Scores" })
    await picture.press("Enter")
    const enlarged = page.getByRole("dialog", { name: "Scores" })
    const imageWidth = () => enlarged.locator("canvas").evaluate(el => el.clientWidth)
    const initial = await imageWidth()
    assert.ok(initial > 0)
    await button("Zoom in").click()
    const firstZoom = await imageWidth()
    assert.ok(firstZoom > initial)
    const view = enlarged.locator(".reading-image-view")
    const frame = await view.boundingBox()
    const left = () => view.evaluate(el => el.scrollLeft)
    const start = await left()
    await page.mouse.move(frame.x + frame.width / 2, frame.y + frame.height / 2)
    await page.mouse.down()
    await page.mouse.move(frame.x + frame.width / 2 + 80, frame.y + frame.height / 2)
    await page.mouse.up()
    assert.ok(await left() < start - 60, "Drag an enlarged chart to inspect the left axis")
    const focalPoint = () => view.evaluate(el => (el.scrollLeft + el.clientWidth / 2) / el.scrollWidth)
    const focus = await focalPoint()
    await view.press("+")
    assert.ok(await imageWidth() > firstZoom)
    assert.ok(Math.abs(await focalPoint() - focus) < .01, "Keep the inspected detail in view")
    await view.press("-")
    assert.equal(await imageWidth(), firstZoom)
    await button("Fit image").click()
    assert.equal(await imageWidth(), initial)
    await page.setViewportSize({ width: 390, height: 844 })
    for (let i = 0; i < 4; i++) await view.press("+")
    assert.ok(await imageWidth() >= 1600, "Reach full chart resolution in a narrow window")
    await view.press("0")
    assert.ok(await imageWidth() < 390)
    await page.keyboard.press("Escape")
    await enlarged.waitFor({ state: "hidden" })
    await page.waitForFunction(el => document.activeElement === el, await picture.elementHandle())
    const portrait = post.getByRole("button", { name: "Enlarge Full run log" })
    await portrait.press("Enter")
    const log = page.getByRole("dialog", { name: "Full run log" })
    await log.getByRole("button", { name: "Zoom in" }).click()
    assert.ok(await log.locator("canvas").evaluate(el => el.clientWidth >= Math.min(el.width, el.parentElement.clientWidth)
      && el.clientHeight > el.parentElement.clientHeight && el.parentElement.scrollTop === 0), "Tall screenshots zoom to readable width from the top")
    await page.keyboard.press("Escape")
    await log.waitFor({ state: "hidden" })
    await page.waitForFunction(el => document.activeElement === el, await portrait.elementHandle())
    assert.equal(pictureCalls(), fetched)
    // Let the reader record the new scroll anchor before resizing the viewport.
    await page.locator(".reading-scroll").evaluate(el => {
      el.scrollTop = 0
      return new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve)))
    })
    // Reading preferences must affect the article content as well as its wrapper.
    await page.setViewportSize({ width: 1440, height: 900 })
    const measure = () => post.evaluate(el => el.clientWidth)
    const wide = await measure()
    assert.ok(wide > 740, "default reading measure should be wider than the old 604px")
    await button("Reading appearance").click()
    const sheet = page.locator(".reading-scroll")
    const chrome = await paperColor(page.locator("body"))
    assert.ok(await background("Auto").isChecked())
    await background("Paper").click()
    assert.equal(await paperColor(sheet), "rgb(250, 241, 220)")
    if (screens) await page.screenshot({ path: join(screens, "post-background.png"), animations: "disabled" })
    await background("Night").click()
    assert.equal(await paperColor(sheet), "rgb(32, 36, 44)")
    assert.equal(await post.evaluate(el => getComputedStyle(el).color), "rgb(232, 235, 240)")
    await field("Custom background color").fill("#777777")
    assert.equal(await paperColor(sheet), "rgb(119, 119, 119)")
    assert.equal(await post.evaluate(el => getComputedStyle(el).color), "rgb(0, 0, 0)")
    await background("Sage").click()
    assert.equal(await paperColor(page.locator("body")), chrome)
    assert.equal(await measure(), wide)
    const widths = page.getByRole("radiogroup", { name: "Text width" })
    const chooseWidth = async name => {
      await widths.getByRole("radio", { name, exact: true }).click()
      await page.waitForSelector('html[data-reading-width="' + name.toLowerCase() + '"]')
      return measure()
    }
    assert.ok(await widths.getByRole("radio", { name: "Wide" }).isChecked())
    assert.ok(await chooseWidth("Compact") < wide - 100)
    assert.ok(await chooseWidth("Full") > wide + 100)
    assert.equal(await chooseWidth("Wide"), wide)
    const spacing = page.getByRole("radiogroup", { name: "Line spacing" })
    const paragraph = post.locator("p").first()
    const family = () => paragraph.evaluate(el => getComputedStyle(el).fontFamily)
    const appFont = await family()
    await page.getByRole("radio", { name: "Serif" }).click()
    assert.notEqual(await family(), appFont)
    assert.equal(await post.getByRole("heading", { name: "Results" }).evaluate(el => getComputedStyle(el).fontFamily), await family())
    await page.getByRole("radio", { name: "App font" }).click()
    assert.equal(await family(), appFont)
    const leading = () => paragraph.evaluate(el => parseFloat(getComputedStyle(el).lineHeight))
    const normal = await leading()
    await spacing.getByRole("radio", { name: "Relaxed" }).click()
    assert.ok(await leading() > normal)
    await spacing.getByRole("radio", { name: "Tight" }).click()
    assert.ok(await leading() < normal)
    await spacing.getByRole("radio", { name: "Normal" }).click()
    const auto = page.getByRole("switch", { name: "Open assistant on selection" })
    assert.ok(await auto.isChecked())
    await auto.click()
    await page.keyboard.press("Escape")
    await widths.waitFor({ state: "hidden" })
    await post.locator("li").first().selectText()
    await button("Add as evidence").waitFor()
    await page.waitForTimeout(280)
    assert.equal(await assistant.count(), 0)
    assert.equal(await button("Ask agent").getAttribute("title"), "Ask about selection")
    await button("Ask agent").click()
    await assistant.locator("blockquote").filter({ hasText: "Every task" }).waitFor()
    await button("Assistant options").click()
    const onSelection = page.getByRole("menuitemcheckbox", { name: "Open assistant on selection" })
    assert.equal(await onSelection.isChecked(), false)
    await onSelection.click()
    await closeAssistant()
    await page.evaluate(() => document.getSelection().removeAllRanges())
    await page.waitForFunction(() => document.querySelector(".reading-scroll").scrollTop === 0)
    if (screens) await page.screenshot({ path: join(screens, "post-wide.png"), animations: "disabled" })

    // Drag the first sentence. Merely reading or copying a passage must not invoke a provider.
    const selection = await post.locator("p").first().evaluate((p, text) => {
      const range = new Range()
      const start = p.firstChild.textContent.indexOf(text)
      range.setStart(p.firstChild, start)
      range.setEnd(p.firstChild, start + text.length)
      const rect = range.getBoundingClientRect()
      return { x: rect.x + 1, y: rect.y + rect.height / 2, end: rect.right }
    }, passage)
    const startCalls = calls.length
    await page.mouse.move(selection.x, selection.y)
    await page.mouse.down()
    await page.mouse.move(selection.end, selection.y, { steps: 9 })
    assert.equal(await assistant.isVisible(), false)
    await page.mouse.up()
    await assistant.getByText(passage).waitFor()
    assert.equal(await composer.evaluate(input => document.activeElement === input), false)
    assert.ok(!calls.slice(startCalls).some(path => /agents|agent_choices|ask_reading_passage/.test(path)))
    const articleBox = await post.boundingBox()
    assert.ok(articleBox.x + articleBox.width <= (await assistant.boundingBox()).x + 1)
    await readerShot("post-assistant")
    const divider = assistant.getByRole("separator", { name: "Assistant width" })
    await divider.press("ArrowLeft")
    assert.equal(await divider.getAttribute("aria-valuenow"), "34")
    await divider.press("ArrowRight")
    assert.equal(await divider.getAttribute("aria-valuenow"), "32")
    await assistant.getByRole("button", { name: "Explain", exact: true }).click()
    assert.ok((await composer.inputValue()).trim())
    assert.equal(questions.length, 0)
    await chooseReviewer("Reading", "Gemini CLI")
    const request = "Why keep the tasks fixed?"
    await composer.fill(request)
    assert.equal(questions.length, 0)
    const firstRequest = { ...recipient, quote: passage, question: request, history: [] }
    const alert = assistant.getByRole("alert")
    const retry = alert.getByRole("button", { name: "Try again", exact: true })
    const network = { code: "agent_network", error: "Test reviewer couldn’t connect. Check your connection and try again." }
    async function failOnce(problem, expected, submit) {
      const before = questions.length
      const mocked = []
      await page.route(new URL("/api/ask_reading_passage", address).href, async route => {
        expectedFailures.add(route.request())
        mocked.push(route.request().postDataJSON())
        if (!problem.code) return route.fulfill({ response: await route.fetch() })
        return route.fulfill({ status: 400, json: { detail: null, link: null, ...problem } })
      }, { times: 1 })
      await submit()
      await alert.filter({ hasText: problem.error }).waitFor()
      assert.deepEqual(mocked, [expected])
      assert.equal(expectedFailures.size, 0)
      assert.equal(questions.length, before, "A failed request must not be replayed")
      assert.equal(await composer.inputValue(), expected.question)
      assert.equal(await assistant.locator("blockquote").textContent(), expected.quote)
    }
    await failOnce({ error: "Yoomi can’t use this version of Gemini CLI." }, { ...firstRequest, agent: "gemini" }, () => send.click())
    assert.doesNotMatch(await alert.innerText(), /--skip-trust|substring not found|exit code/)
    assert.match(await alert.getByRole("link", { name: "How to update" }).getAttribute("href"), /^https:\/\/geminicli\.com\//)
    await page.emulateMedia({ colorScheme: "dark" })
    await page.waitForSelector("html.dark")
    await readerShot("reader-agent-incompatible")
    await alert.getByText("Technical details").click()
    assert.match(await alert.innerText(), /Unsupported option: --skip-trust/)
    assert.doesNotMatch(await alert.innerText(), /--resume|quota|substring not found|exit code/)
    await page.emulateMedia({ colorScheme: "light" })
    await page.waitForSelector("html:not(.dark)")
    await alert.getByRole("button", { name: "Change agent", exact: true }).click()
    const options = page.getByRole("dialog", { name: "Reading options" })
    const picker = options.getByRole("combobox", { name: "Reading agent", exact: true })
    await picker.click()
    await page.getByRole("option", { name: "Test reviewer" }).click()
    await picker.filter({ hasText: "Test reviewer" }).waitFor()
    await alert.waitFor({ state: "detached" })
    await page.keyboard.press("Escape")
    await options.waitFor({ state: "detached" })
    assert.equal(await composer.inputValue(), request)
    assert.equal(questions.length, 0, "Opening the agent picker must not send the passage")
    await failOnce(network, firstRequest, () => send.click())
    const next = "What counts as a regression?"
    let finish
    const hold = new Promise(resolve => { finish = resolve })
    await page.route("**/api/ask_reading_passage", async route => { await hold; await route.fallback() }, { times: 1 })
    await retry.click()
    const follow = assistant.getByRole("textbox", { name: "Follow-up message" })
    try {
      await follow.fill(next)
      await follow.press("Enter")
      await assistant.getByText("Queued", { exact: true }).waitFor()
      assert.equal(await assistant.getByRole("button", { name: "Steer", exact: true }).count(), 0, "A custom command has no live input")
    } finally { finish() }
    await assistant.getByText(explanation).waitFor()
    assert.deepEqual(questions, [firstRequest])
    assert.equal(await alert.count(), 0)
    assert.equal(await composer.inputValue(), next, "A queued follow-up becomes an editable draft")
    const second = { ...recipient, quote: passage, question: next, history: [{ question: request, answer: explanation }] }
    await failOnce(network, second, () => composer.press("ControlOrMeta+Enter"))
    await assistant.getByText(explanation).waitFor()
    await retry.click()
    await assistant.getByText(followUp).waitFor()
    assert.deepEqual(questions, [firstRequest, second])
    assert.equal(await alert.count(), 0)
    await page.waitForFunction(text => [...(CSS.highlights.get("reader-passage") ?? [])][0]?.toString() === text, passage)
    await page.emulateMedia({ colorScheme: "dark" })
    await page.waitForSelector("html.dark")
    await readerShot("post-assistant-dark")
    await checkAnnotations(page, screens)
    await checkBilingual(page, screens)
    await page.emulateMedia({ colorScheme: "light" })
    await page.waitForSelector("html:not(.dark)")
    await closeAssistant()
    await button("Ask agent").press("Enter")
    await assistant.getByText(followUp).waitFor()
    // Copying a different paragraph must not jump back to a previous question.
    const note = post.locator("#user-content-note")
    await note.scrollIntoViewIfNeeded()
    await note.selectText()
    await button("Keep current").click()
    await assistant.getByText(followUp).waitFor()
    const readingBottom = () => page.locator(".reading-scroll").evaluate(el => el.scrollTop > 500)
    await page.waitForFunction(() => CSS.highlights.has("reader-passage"))
    assert.ok(await readingBottom())
    await closeAssistant()
    await button("Ask agent").click()
    await page.waitForFunction(() => CSS.highlights.has("reader-passage"))
    assert.ok(await readingBottom())
    await button("Show in source").click()
    await page.waitForFunction(() => document.querySelector(".reading-scroll").scrollTop < 100)

    // A fresh selection cannot redirect a draft or share a previous exchange about another passage.
    const draft = "How would you test that?"
    await composer.fill(draft)
    await post.locator("li").filter({ hasText: "The judge" }).selectText()
    await button("Use new selection").waitFor()
    assert.equal(await composer.inputValue(), draft)
    assert.ok(await send.isDisabled())
    await button("Use new selection").click()
    await assistant.locator("blockquote").filter({ hasText: "The judge" }).waitFor()
    assert.equal(await composer.inputValue(), draft)
    assert.equal(await assistant.getByText(followUp).count(), 0)
    assert.equal(await assistant.getByRole("button", { name: "Translate", exact: true }).count(), 0)
    await composer.fill("")
    await assistant.getByRole("button", { name: "Translate", exact: true }).click()
    assert.ok((await composer.inputValue()).trim())
    assert.equal(questions.length, 2)
    await page.setViewportSize({ width: 390, height: 820 })
    await page.waitForFunction(() => {
      const [range] = CSS.highlights.get("reader-passage") ?? []
      const view = document.querySelector(".reading-scroll").getBoundingClientRect()
      const quote = range?.getBoundingClientRect()
      return quote && quote.top >= view.top && quote.bottom <= view.bottom
    })
    await readerShot("post-assistant-390")
    await composer.press("Escape")
    await assistant.waitFor({ state: "hidden" })
    await page.setViewportSize({ width: 1250, height: 820 })
    const before = page.url()
    await post.locator("sup a").first().click()
    await page.waitForFunction(() => { const { top, bottom } = document.getElementById("user-content-note").getBoundingClientRect(); return top > 0 && bottom < innerHeight })
    assert.equal(page.url(), before)
    await button("Back to passage").click()
    await button("Contents").click()
    await page.getByRole("menuitem", { name: "Results", exact: true }).click()
    await shot("post")
    await page.setViewportSize({ width: 390, height: 820 })
    await checkPostImages()
    assert.equal(await sideways(), 0)
    await page.setViewportSize({ width: 1250, height: 820 })
    await capture(post.locator("li").filter({ hasText: "The judge" }))
    await button("Save to library").click()
    await button("Notes").click()
    await field("Private notes").fill("Try the same tasks")
    await button("Back").click()
    await see("Discard unsaved notes?")
    await button("Cancel").click()
    await button("Save notes").click()
    await see("Reading progress saved")
    await shot("post-notes")
    await page.waitForFunction(() => [...document.querySelectorAll("button")].some(b => b.textContent === "Save notes" && b.disabled))
    await button("Back").click()

    // What is close to the saved post comes first. The library has both kinds, and the page is still there.
    await button("For you").click()
    assert.deepEqual((await listed()).sort(), ["Measuring agents again", "Measuring agents twice"])
    // An uncategorized recommendation remains recoverable in Dismissed.
    await page.getByRole("button", { name: /^Measuring agents again/ }).click()
    await button("Dismiss from inbox").click()
    await button("Dismissed · 1").click()
    assert.deepEqual(await listed(), ["Measuring agents again"])
    await button("Restore to inbox").click()
    await see("No dismissed items match.")
    await button("Back to inbox").click()
    await page.getByRole("radio", { name: "Blogs" }).click()
    await button("For you").click()
    await page.getByText("Similar to “How we measure agents”").first().waitFor()
    await page.getByRole("button", { name: /^Measuring agents twice/ }).click()
    await shot("for-you")
    await page.reload()
    await preview.getByRole("heading", { name: "Measuring agents twice" }).waitFor()
    await page.getByRole("radio", { name: "Blogs", checked: true }).waitFor()
    await tab("Questions")
    const imageLoads = calls.filter(x => x.startsWith("/posts/")).length
    await reopen("Blog post", "The judge")
    assert.equal(calls.filter(x => x.startsWith("/posts/")).length, imageLoads)
    // Returning through a short summary must not reset the saved page's progress.
    const savedPost = page.waitForResponse(r => r.url().endsWith("/api/keep_reading_place") &&
      r.request().postDataJSON().kind === "post" && r.request().postDataJSON().position >= 6000)
    await page.locator(".reading-scroll").evaluate(box => { box.scrollTop = (box.scrollHeight - box.clientHeight) * .75 })
    await savedPost
    await button("Back").click()
    await page.reload()
    await tab("Questions")
    await reopen("Blog summary", "Notes from our agent")
    await button("Read full post").click()
    await page.getByText("[Picture not loaded: Costs]").waitFor()
    await page.waitForFunction(() => document.querySelector(".reading-scroll")?.scrollTop > 100)
    errors.length = 0
    await button("Back").click()
    await tab("Library · 1")
    await page.getByText("Unread · Offline page · Notes").waitFor()
    const collection = page.getByRole("radiogroup", {name:"Library collection"})
    for (const name of ["With notes","Offline","All"]) {
      await collection.getByRole("radio", {name, exact:true}).click()
      await page.getByText("Unread · Offline page · Notes").waitFor()
    }
    await page.getByRole("button", { name: /^How we measure agents/ }).click()
    await button("Open reader").click()
    await post.getByRole("heading", { name: "Results" }).waitFor()
    await page.getByText("[Picture not loaded: Costs]").waitFor()
    errors.length = 0
    await button("Notes").click()
    await button("Remove from library").click()
    await button("Remove").click()
    await see("Nothing saved")
    await tab("Inbox")
  }
  await page.mouse.move(400, 50)
  await shot("latest")
  await button("Use agent").click()
  await chooseReviewer("Research")
  await page.getByLabel(/^Research question/).fill("How can we measure agent reliability?")
  await button("Suggest keywords").click()
  await page.waitForFunction(() => document.querySelector('[aria-label="Paper search"]').value === "agent evaluation")
  assert.ok(!calls.includes("/api/search_papers"))
  await button("Search & review").click()
  await see("Agent picks")
  assert.ok(!calls.includes("/api/set_agent_preference"), "discovering papers must not persist a temporary reviewer")
  if (!live) await page.getByRole("heading", { name: "Blog posts" }).waitFor()
  await shot("picks")
  await button("Save picks").click()
  await see("Library · 2")
  await page.locator("main li button").first().click()
  await button("Open reader").click()
  await page.getByRole("heading", { name: /^Reading guide/ }).waitFor()
  await shot("guide")
  await field("Private notes").fill("PRIVATE notes")
  await field("Mark as read").check()
  await button("Save notes").click()
  await see("Reading progress saved")
  await page.waitForFunction(() => [...document.querySelectorAll("button")].some(b => b.textContent === "Save notes" && b.disabled))
  await button("Back").click()
  await go("Monitor")
  await go("Research")
  await see("Agent picks")
  await button("Use agent").click()
  await field("Paper search").fill("https://arxiv.org/abs/2402.03300")
  await button("Look up").click()
  await page.getByRole("button", { name: /^DeepSeekMath/ }).click()
  await button("Open reader").click()
  if (!live) {
    const guide = page.getByText("Create a reading guide with my agent", { exact: true })
    await guide.click()
    await button("Guide agent").waitFor()
    assert.ok(await button("Review abstract").isDisabled(), "a guide does not inherit the Discover reviewer")
    await chooseReviewer("Guide")
    assert.ok(await button("Review abstract").isEnabled())
    await guide.click()
    await button("Guide agent").waitFor({ state: "detached" })
    await guide.click()
    await button("Guide agent").waitFor()
    assert.ok(await button("Review abstract").isDisabled(), "closing the guide clears its recipient")
    await guide.click()
    await button("Read text").click()
    const area = page.locator(".reading-scroll")
    await area.locator("math msup").waitFor({ state: "attached" })
    assert.equal(await paperColor(area), "rgb(227, 239, 229)", "Use the same paper as the blog reader")
    const chart = area.locator("figure img")
    await chart.evaluate(image => image.decode())
    assert.ok(await chart.evaluate(image => image.naturalWidth === 700 &&
      image.getAttribute("src") === "/paper-figures/2402.03300v3/0/0?download=1" &&
      image.closest("figure").nextElementSibling.textContent === "Figure 1. Scores over time."))
    assert.equal(await area.locator("object").count(), 0)
    assert.equal(await page.evaluate(() => window.active), undefined)
    await shot("paper-figure")
    await button("Enlarge Figure 1. Scores over time.").press("Enter")
    const large = page.getByRole("dialog", { name: "Figure 1. Scores over time." })
    const width = await large.locator("canvas").evaluate(canvas => canvas.clientWidth)
    await button("Zoom in").click()
    assert.ok(await large.locator("canvas").evaluate(canvas => canvas.clientWidth) > width)
    await button("Close image").click()
    await large.waitFor({ state: "hidden" })
    assert.equal(calls.filter(path => path.startsWith("/paper-figures/")).length, 1)
    const preview = page.getByRole("dialog", { name: "Citation preview" })
    await area.locator("[data-paper-citation]").first().hover()
    await preview.getByText(/In your library/).waitFor()
    await preview.getByText(/A paper about evaluation/).waitFor()
    if (screens) await page.screenshot({ path: join(screens, "citation-text.png") })
    await page.keyboard.press("Escape")
    await preview.waitFor({ state: "hidden" })
    assert.ok(await area.locator("p.reading-copy").first().evaluate(p => p.clientWidth > 740))
    await button("Contents").click()
    await page.getByRole("menuitem", { name: "Evaluation method" }).click()
    // A long selection still offers an editable draft and a way to ask without sending text.
    await area.locator("[data-reading-text]").selectText()
    await assistant.getByRole("alert").filter({ hasText: "too long" }).waitFor()
    await composer.fill("Keep this question")
    assert.ok(await send.isDisabled())
    await button("Ask without passage").click()
    const direct = assistant.getByRole("textbox", { name: "Ask a question" })
    assert.equal(await direct.inputValue(), "Keep this question")
    await direct.fill("What are the paired observations?")
    await assistant.locator("summary").filter({ hasText: "passages" }).click()
    const matching = assistant.locator('[aria-label="Document preview"]')
    await matching.getByText("Evaluation method", { exact: true }).waitFor()
    await matching.getByText("Limitations", { exact: true }).waitFor()
    await assistant.locator("summary").click()
    await direct.fill("")
    const section = area.getByRole("heading", { name: "Evaluation method" })
    await page.waitForTimeout(180)
    const atHeading = () => section.evaluate(el => el.getBoundingClientRect().top)
    const offset = await atHeading()
    assert.ok(offset > 0 && offset < 180)
    await button("Reading appearance").click()
    await background("Night").click()
    assert.ok(Math.abs((await atHeading()) - offset) < 2)
    if (screens) await page.screenshot({ path: join(screens, "paper-night.png"), animations: "disabled" })
    await button("Increase text size").click()
    await page.getByRole("radio", { name: "Serif" }).click()
    await page.keyboard.press("Escape")
    await page.waitForTimeout(180)
    assert.ok(Math.abs((await atHeading()) - offset) < 5)
    assert.equal(await area.locator("p.reading-copy").first().evaluate(el => getComputedStyle(el).fontSize), "19px")
    const headingSize = await section.evaluate(el => parseFloat(getComputedStyle(el).fontSize))
    assert.ok(headingSize > 19)
    assert.ok(await area.locator(".reading-title").evaluate(el => parseFloat(getComputedStyle(el).fontSize)) > headingSize)
    await page.keyboard.press("ControlOrMeta+f")
    await page.keyboard.type("paired observations")
    await see("1 of 2")
    await page.keyboard.press("Enter")
    await see("2 of 2")
    await page.keyboard.press("Shift+Enter")
    await see("1 of 2")
    await page.keyboard.press("Escape")
    // Every match in one find session shares a single return point.
    await button("Back to passage").click()
    await page.waitForFunction(({ el, offset }) => Math.abs(el.getBoundingClientRect().top - offset) < 6,
      { el: await section.elementHandle(), offset })
    await button("Back to passage").click()
    await page.waitForFunction(() => document.querySelector(".reading-scroll").scrollTop === 0)
    await button("Back to passage").waitFor({ state: "hidden" })
    await button("Contents").click()
    // The closing animation can outlast the selection debounce on a busy machine.
    await page.getByRole("menu").evaluate(menu => menu.style.setProperty("--duration-overlay", "700ms"))
    await page.getByRole("menuitem", { name: "Evaluation method" }).click()
    await area.locator("p").filter({ hasText: "Check the paired" }).first().evaluate(el => {
      const range = document.createRange()
      range.setStart(el.firstChild, 0)
      range.setEnd(el.firstChild, 29)
      const selection = window.getSelection()
      selection.removeAllRanges()
      selection.addRange(range)
    })
    await assistant.getByText("Check the paired observations").waitFor()
    assert.doesNotMatch(await assistant.innerText(), /What counts as a regression/)
    assert.equal(await composer.inputValue(), "")
    await readerShot("reading-assistant")
    await button("Add to notes").click()
    await assistant.waitFor({ state: "hidden" })
    assert.match(await field("Private notes").inputValue(), /Check the paired observations/)
    await button("Close notes").click()
    await button("Ask agent").click()
    await composer.fill("Does this control for task difficulty?")
    await button("Overview").click()
    await button("Read offline text").click()
    await area.locator("math").waitFor()
    assert.equal(await chart.getAttribute("src"), "/paper-figures/2402.03300v3/0/0")
    await button("Ask agent").click()
    await area.evaluate(el => { el.scrollTop = 0 })
    await button("Show in source").click()
    await page.waitForFunction(() => {
      const [range] = CSS.highlights.get("reader-passage") ?? []
      const scroll = document.querySelector(".reading-scroll")
      return scroll.scrollTop > 1000 && range?.startContainer.parentElement.closest("section").querySelector("h2").textContent === "Evaluation method" &&
        range.getBoundingClientRect().top >= scroll.getBoundingClientRect().top && range.getBoundingClientRect().bottom <= scroll.getBoundingClientRect().bottom
    })
    assert.equal(await composer.inputValue(), "Does this control for task difficulty?")
    await closeAssistant()
    await page.waitForFunction(() => document.querySelector(".reading-scroll").scrollTop > 1000)
    await shot("reading")
    // The same paragraph appears in more than one section. Save this occurrence only.
    await capture(area.locator("p").filter({ hasText: "We measure success" }).nth(30))
    assert.equal(calls.filter(path => path === "/api/download_paper").length, 1)
  }
  await button("Read PDF").click()
  const drawn = () => page.locator(".pdfViewer .page canvas").first().waitFor()
  const at = async n => {
    await page.waitForFunction(n => document.querySelector('[aria-label="Page"]')?.value === n, String(n))
  }
  const chooseZoom = async name => {
    await button("Zoom options").click()
    await page.getByRole("menuitemradio", { name, exact: true }).click()
    await page.getByRole("menu").waitFor({ state: "hidden" })
  }
  // Check the paper itself, including after PDF.js replaces a placeholder with a landscape sheet.
  const fitted = (number, whole) => page.waitForFunction(({ number, whole }) => {
    const sheet = document.querySelector('.pdfViewer .page[data-page-number="' + number + '"]')
    if (!sheet?.querySelector("canvas")) return false
    const box = sheet.closest(".pdfViewer").parentElement
    const width = box.clientWidth - sheet.offsetWidth, height = box.clientHeight - sheet.offsetHeight
    if (!whole) return Math.abs(width) <= 2
    const top = sheet.getBoundingClientRect().top - box.getBoundingClientRect().top
    return width >= -1 && Math.min(width, height) <= 2 && top >= -1 && top <= height + 1
  }, { number, whole })
  await drawn()
  await at(1)
  if (!live) {
    const sheet = page.locator(".pdfViewer .page").first()
    assert.equal(await paperColor(sheet), "rgb(32, 36, 44)")
    const canvas = await sheet.locator("canvas").first().elementHandle()
    const zoom = await sheet.boundingBox()
    await button("Reading appearance").click()
    assert.ok(await background("Night").isChecked())
    if (screens) await page.screenshot({ path: join(screens, "pdf-night.png"), animations: "disabled" })
    await background("Paper").click()
    assert.equal(await paperColor(sheet), "rgb(250, 241, 220)")
    await background("Auto").click()
    assert.equal(await paperColor(sheet), "rgb(255, 255, 255)")
    await page.keyboard.press("Escape")
    assert.ok(await canvas.evaluate(el => el.isConnected), "Changing paper should not reload the PDF")
    assert.deepEqual(await sheet.boundingBox(), zoom)
    // The first question needs no selection. A follow-up can cite a different page.
    await button("Ask agent").click()
    await chooseReviewer("Reading")
    const overview = "\u8fd9\u8bba\u6587\u8bb2\u4ec0\u4e48\u5462\uff0c\u4e2d\u6587\u56de\u7b54"
    await chat.fill(overview)
    const scope = assistant.getByRole("combobox", { name: "Reading scope" })
    await assistant.locator("summary").filter({ hasText: "Pages 1, 2" }).waitFor()
    await scope.selectOption("summary")
    await assistant.locator("summary").filter({ hasText: /^Title & abstract$/ }).waitFor()
    await scope.selectOption("page")
    await assistant.locator("summary").filter({ hasText: "Page 1" }).waitFor()
    await scope.selectOption("auto")
    await assistant.locator("summary").filter({ hasText: "Pages 1, 2" }).waitFor()
    await button("Apply to project").click()
    await assistant.getByText("Example reliability, see [1].", { exact: true }).waitFor()
    await assistant.getByRole("combobox", { name: "Evidence passage" }).selectOption("1")
    await assistant.locator("blockquote").filter({ hasText: "Reliability results." }).waitFor()
    await button("Reproduce").click()
    await assistant.getByLabel("Result to reproduce").waitFor()
    if (screens) await page.screenshot({ path: join(screens, "pdf-reproduction.png"), animations: "disabled" })
    await button("Understand").click()
    assert.equal(await chat.inputValue(), overview)
    assert.equal(documents.length, 1, "Preparing a study does not send the draft")
    await chat.press("Enter")
    const abstract = "A paper about evaluation and reliability in agent systems."
    const intro = "DeepSeekMath — Example reliability, see [1]."
    await assistant.getByText(intro).waitFor()
    assert.deepEqual(documents[1], { agent: "reviewer", model: null, effort: null,
      quote: null, question: overview, history: [],
      document: { kind: "paper", title: "DeepSeekMath", summary: abstract, passages: [
        { page: 1, section: "", text: "Example reliability, see [1]." },
        { page: 2, section: "", text: "Reliability results." },
      ] } })
    await chat.fill("What does page 2 say?")
    await assistant.locator("summary").filter({ hasText: "Page 2" }).click()
    await assistant.locator('[aria-label="Document preview"]').getByText("Reliability results.").waitFor()
    await readerShot("pdf-document-context")
    await send.click()
    await assistant.getByText("DeepSeekMath — Reliability results.").waitFor()
    assert.deepEqual(documents[2].history, [{ question: overview, answer: intro }])
    assert.deepEqual(documents[2].document.passages, [{ page: 2, section: "", text: "Reliability results." }])
    await button("Apply to project").click()
    await assistant.getByText("Evidence from last answer").waitFor()
    assert.equal(await assistant.locator("blockquote").innerText(), "Reliability results.")
    await button("Use this page").click()
    await assistant.locator("blockquote").filter({ hasText: "Example reliability" }).waitFor()
    await button("Understand").click()
    await assistant.getByRole("button", { name: "Page 2", exact: true }).last().click()
    await at(2)
    await chat.fill("What is this page about?")
    await assistant.locator("summary").filter({ hasText: "Page 2" }).waitFor()
    await button("Back to page 1").click()
    await at(1)
    await assistant.locator("summary").filter({ hasText: "Page 1" }).waitFor()
    await chat.fill("What is on page 99?")
    await assistant.getByText(/No readable text on page 99/).waitFor()
    await chat.fill("")
    await clearChat()
    await closeAssistant()
  }
  await shot("pdf")
  if (!live) {
    await see("of 3")
    // A citation leads to its reference, and one button leads back.
    await page.locator(".annotationLayer a").hover()
    const preview = page.getByRole("dialog", { name: "Citation preview" })
    await preview.getByText(/Example reference/).waitFor()
    if (screens) await page.screenshot({ path: join(screens, "citation-pdf.png") })
    await page.keyboard.press("Escape")
    await page.locator(".annotationLayer a").click()
    await at(3)
    await page.waitForFunction(() => {
      const sheet = document.querySelector('.page[data-page-number="3"] canvas'), copy = document.createElement("canvas")
      if (!sheet) return false
      Object.assign(copy, { width: 612, height: 792 })
      const pen = copy.getContext("2d")
      pen.drawImage(sheet, 0, 0, 612, 792)
      return String(pen.getImageData(122, 242, 1, 1).data) === "255,0,0,255"
    })
    assert.ok(calls.includes("/pdfjs/standard_fonts/FoxitDingbats.pfb"))
    await button("Contents").click()
    await page.getByRole("menuitem", { name: "Results", exact: true }).click()
    await at(2)
    await button("Back to page 3").click()
    await at(3)
    await button("Back to page 1").click()
    await at(1)
    await page.keyboard.press("ControlOrMeta+f")
    await page.keyboard.type("reliability")
    await see("1 of 2")
    await page.keyboard.press("Enter")
    await see("2 of 2")
    await at(2)
    await page.keyboard.press("Escape")
    assert.equal(await page.locator(".textLayer .highlight").count(), 0)
    await button("Contents").click()
    await page.getByRole("menuitem", { name: "Introduction" }).click()
    await at(1)
    assert.match(await button("Zoom 125%. Fit to the window").innerText(), /125%/)
    await button("Zoom out").click()
    // A redraw of the previously visited landscape page must not take focus back.
    await button("Zoom 110%. Fit to the window").waitFor()
    await page.evaluate(() => new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve))))
    assert.equal(await field("Page").inputValue(), "1", "A redraw must not follow a previous link")
    await button("Zoom 110%. Fit to the window").click()
    await button("Zoom 125%. Fit to the window").waitFor()
    // Navigate and zoom in the same frame, before PDF.js has processed the scroll event.
    await field("Page").fill("2")
    await page.keyboard.press("Enter")
    await at(2)
    await page.evaluate(() => new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve))))
    await field("Page").fill("1")
    await field("Page").evaluate(input => {
      input.form.requestSubmit()
      document.querySelector('button[aria-label="Zoom out"]').click()
    })
    await button("Zoom 110%. Fit to the window").waitFor()
    assert.equal(await field("Page").inputValue(), "1", "Zoom must keep the destination page")
    await button("Zoom 110%. Fit to the window").click()
    await button("Zoom 125%. Fit to the window").waitFor()
    await at(1)
    await chooseZoom("Actual size")
    await button("Zoom 100%. Fit to the window").waitFor()
    await page.keyboard.press("ControlOrMeta+=")
    await button("Zoom 110%. Fit to the window").waitFor()
    await page.keyboard.press("ControlOrMeta+-")
    await button("Zoom 100%. Fit to the window").waitFor()
    await page.keyboard.press("ControlOrMeta+0")
    await button("Zoom 125%. Fit to the window").waitFor()
    await chooseZoom("Fit width")
    await fitted(1, false)
    await button("Notes").click()
    await fitted(1, false)
    await button("Notes").click()
    await fitted(1, false)
    await chooseZoom("Fit page")
    await fitted(1, true)
  }
  await button("Notes").click()
  if (!live) assert.match(await field("Private notes").inputValue(), /paired observations/)
  await field("Private notes").fill("Beside the paper")
  await button("Save notes").click()
  await see("Reading progress saved")
  await shot("pdf-notes")
  await field("Page").fill("2")
  await page.keyboard.press("Enter")
  await at(2)
  if (!live) await fitted(2, true)
  // Another part of the window keeps its own layout, and the paper is where it was.
  await go("Monitor")
  await page.waitForFunction(() => getComputedStyle(document.querySelector("main")).paddingLeft !== "0px")
  await go("Research")
  await drawn()
  await at(2)
  if (!live) {
    await fitted(2, true)
    // Each PDF.js page is itself a region, but only the outer viewer scrolls.
    // Verify the quoted words return to the viewport, not just the page number.
    const returnToQuote = async () => {
      await field("Page").fill("1")
      await page.keyboard.press("Enter")
      await fitted(1, true)
      await button("Show in source").click()
      await page.waitForFunction(() => {
        const [range] = CSS.highlights.get("reader-passage") ?? []
        const box = document.querySelector(".pdfViewer").parentElement.getBoundingClientRect()
        const r = range?.getBoundingClientRect()
        return range?.startContainer.parentElement.closest(".page")?.dataset.pageNumber === "2" &&
          r.height > 0 && r.top >= box.top && r.bottom <= box.bottom && r.left >= box.left && r.right <= box.right
      })
      await at(2)
      // PDF.js fits this page only after the jump. Redrawing its text clears a selection made before that.
      await fitted(2, true)
    }
    const pdfText = page.locator('.pdfViewer .page[data-page-number="2"] .textLayer span').first()
    // Selecting with Notes open must not swallow the request or lose the notes.
    await field("Private notes").fill("Unsaved draft")
    const rect = await pdfText.boundingBox()
    await page.mouse.move(rect.x + 1, rect.y + rect.height / 2)
    await page.mouse.down()
    await page.mouse.move(rect.x + rect.width - 1, rect.y + rect.height / 2, { steps: 8 })
    await page.mouse.up()
    await assistant.getByText("Reliability results.").waitFor()
    await button("Notes").click()
    assert.equal(await field("Private notes").inputValue(), "Unsaved draft")
    await field("Private notes").fill("Beside the paper")
    await button("Close notes").click()
    await fitted(2, true)
    const nextPage = page.locator('.pdfViewer .page[data-page-number="3"] .textLayer span').first()
    await nextPage.waitFor({ state: "attached" })
    await page.evaluate(() => {
      const line = n => document.querySelector(`.pdfViewer [data-page-number="${n}"] .textLayer span`).firstChild
      getSelection().setBaseAndExtent(line(2), 12, line(3), 8)
    })
    await assistant.getByText("Pages 2–3").waitFor()
    assert.match(await assistant.locator("blockquote").textContent(), /results\.\s+\[1\] Exam/)
    assert.equal(await button("Save passage as evidence").count(), 0)
    await readerShot("pdf-cross-page-chat")
    await returnToQuote()
    assert.deepEqual(await page.evaluate(() => [...CSS.highlights.get("reader-passage")].map(range => range.toString())), ["results.", "[1] Exam"])
    await pdfText.selectText()
    await assistant.getByText("Reliability results.").waitFor()
    await fitted(2, true)
    await readerShot("pdf-assistant")
    await composer.fill("Keep this draft")
    await go("Monitor")
    await assistant.waitFor({ state: "hidden" })
    await go("Research")
    await assistant.waitFor()
    await fitted(2, true)
    await returnToQuote()
    assert.equal(await composer.inputValue(), "Keep this draft")
    await composer.fill("")
    await assistant.getByRole("button", { name: "Summarize", exact: true }).click()
    const summary = await composer.inputValue()
    assert.ok(summary.trim())
    assert.equal(questions.length, 2)
    await chooseReviewer("Reading")
    await send.click()
    await assistant.getByText(pdfAnswer).waitFor()
    await assistant.getByRole("button", { name: "Try in project" }).click()
    const experiment = page.getByRole("dialog", { name: "Try in project" })
    await experiment.getByText(/Open a project from the Projects menu/).waitFor()
    await experiment.getByText("Reliability results.", { exact: true }).waitFor()
    await experiment.getByRole("button", { name: "Back to reading" }).click()
    await button("Highlight passage").click()
    await field("Private annotation").fill("Recheck the measurement on this page.")
    await button("Save highlight").click()
    await page.waitForFunction(() => CSS.highlights.get("reader-highlights")?.size)
    await field("Page").fill("1")
    await page.keyboard.press("Enter")
    await fitted(1, true)
    await button("Highlights").click()
    await button("Show highlight").click()
    await at(2)
    await fitted(2, true)
    assert.deepEqual(questions[2], { agent: "reviewer", model: null, effort: null,
      quote: "Reliability results.", question: summary.trim(), history: [] })
    assert.doesNotMatch(JSON.stringify(questions), /Beside the paper|Try the same tasks|PRIVATE|lab.example/)
    const writes = () => calls.filter(path => path === "/api/update_paper").length
    const saved = writes()
    await button("Add exchange to notes").click()
    const notes = field("Private notes")
    const text = await notes.inputValue()
    assert.ok(text.startsWith("Beside the paper\n\nPage 2\n“Reliability results.”"))
    assert.ok(text.includes(summary.trim()) && text.includes("Agent response · Test reviewer") && text.includes(pdfAnswer))
    assert.equal(writes(), saved)
    await notes.fill("z".repeat(20000))
    await button("Ask agent").click()
    await button("Add passage to notes").click()
    await see("This would exceed the 20,000 character limit. Your notes are unchanged.")
    assert.ok(await assistant.isVisible())
    await button("Notes").click()
    assert.equal((await notes.inputValue()).length, 20000)
    await notes.fill("Beside the paper")
    await button("Close notes").click()
    await fitted(2, true)
    await capture(pdfText)
    await button("Zoom options").click()
    assert.equal(await page.getByRole("menuitemradio", { name: "Fit page", exact: true }).isChecked(), true)
    await page.keyboard.press("Escape")
  }
  await button("Back").click()
  if (!live) {
    await tab("Questions")
    await evidence.locator("li").nth(4).waitFor()
    assert.equal(await evidence.locator("li").count(), 5)
    await shot("questions")
    await page.emulateMedia({ colorScheme: "dark" })
    await page.waitForSelector("html.dark")
    await page.waitForTimeout(300)
    await shot("questions-dark")
    await page.emulateMedia({ colorScheme: "light" })
    // Force a slow write. Reopening a PDF excerpt while the previous text view is
    // still saving must not leave the paper in text mode on the next launch.
    let releaseText
    const held = new Promise(resolve => { releaseText = resolve })
    await page.route("**/api/keep_reading_place", async route => {
      if (route.request().postDataJSON().mode === "text") await held
      await route.fallback()
    })
    const savedPdf = page.waitForResponse(r => r.url().endsWith("/api/keep_reading_place") &&
      r.request().postDataJSON().mode === "pdf")
    await reopen("Paper text", "We measure success")
    const selectedIndex = await page.evaluate(() => {
      const node = [...CSS.highlights.get("bluefold-evidence")][0].startContainer.parentElement.closest("p")
      return [...document.querySelectorAll("p")].filter(p => p.textContent.includes("We measure success")).indexOf(node)
    })
    assert.equal(selectedIndex, 30)
    await button("Back").click()
    await reopen("PDF · Page 2", "Reliability results")
    await at(2)
    await page.waitForFunction(() => [...(CSS.highlights.get("reader-highlights") ?? [])].some(r => r.toString() === "Reliability results."))
    await button("Highlights").click()
    await see("Recheck the measurement on this page.")
    await button("Show highlight").click()
    releaseText()
    await savedPdf
    await button("Back").click()
    await button("Start deep research").click()
    await field("Study question").waitFor()
    assert.equal(await field("Study question").inputValue(), topic)
    await field("Select DeepSeekMath").waitFor()
    await button("Review sources").click()
    assert.doesNotMatch(await page.locator("main").innerText(), /The judge|We measure success|Beside the paper|Reliability results/)
    assert.ok(!calls.some(path => /research_plan|research_sources|research_brief/.test(path)))
    assert.equal(await page.getByLabel(/^Link this report/).isChecked(), true)
    if (await button("Choose an agent").isVisible()) await button("Choose an agent").click()
    assert.ok(await button("Create report").isDisabled(), "reports require a separate recipient")
    await chooseReviewer("Report")
    const linked = page.waitForResponse("**/api/link_research_report")
    await button("Create report").click()
    assert.equal((await (await linked).json()).reportIds.length, 1)
    await tab("Questions")
    await button("Open report").waitFor()
  }
  // A paper from an earlier version can have a text copy.
  const older = await page.evaluate(async () => {
    const call = async (name, body) => (await fetch("/api/" + name, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) })).json()
    const paper = (await call("paper_library", {})).find(row => !row.hasPdf)
    await call("download_paper", { id: paper.id })
    return paper.title
  })
  if (live) await page.reload()
  else {
    // Drop both the renderer and the server's in-memory preview cache. Only the
    // local Yoomi home survives, just as when reopening without a connection.
    await page.goto("about:blank")
    await stopServer()
    const before = calls.length
    address = await startServer()
    await page.goto(address)
    await go("Research")
    await tab("Questions")
    await button("Open report").waitFor()
    assert.equal(await evidence.locator("li").count(), 5)
    assert.ok(!calls.slice(before).some(path => /search_papers|lookup_paper|refresh_reading_list|download|research_brief/.test(path)))
  }
  await tab("Library · 3")
  await shot("library")
  if (!live) {
    await field("Search library").fill("reliability in agent systems")
    assert.equal(await page.locator("main li").count(), 3)
  }
  await field("Search library").fill("PRIVATE")
  assert.equal(await page.locator("main li").count(), 1)
  await field("Unread only").check()
  await see("Nothing in the library matches your filters.")
  await field("Search library").fill("")
  await field("Unread only").uncheck()
  await button("Agents").click()
  assert.ok((await listed()).includes(older))
  await button("All topics").click()
  await page.locator("main li").getByText(older, { exact: true }).click()
  await button("Open reader").click()
  await button("Read offline text").click()
  await see("Contents")
  await page.getByRole("heading", { name: "Reading copy" }).waitFor()
  await page.waitForTimeout(200)
  await shot("article")
  if (!live) {
    const body = page.locator("[data-reading-text]")
    const original = await body.textContent()
    await button("Load figures from arXiv").click()
    await button("Retry").waitFor()
    assert.match(errors.pop(), /^\/paper-figures\//)
    assert.equal(await body.textContent(), original)
    await button("Retry").click()
    await body.locator("figure img").evaluate(el => el.decode())
    assert.equal(await body.textContent(), original)
    assert.equal(await button("Load figures from arXiv").count(), 0)
  }
  await button("Back").click()
  // The page is remembered across a restart, and nothing is downloaded twice.
  await page.getByText(/PDF, page 2/).waitFor()
  await page.getByRole("button", { name: /^DeepSeekMath/ }).click()
  await button("Open reader").click()
  await drawn()
  await at(2)
  assert.equal(calls.filter(path => path === "/api/download_pdf").length, 1)
  if (!live) {
    await page.waitForFunction(() => [...(CSS.highlights.get("reader-highlights") ?? [])].some(r => r.toString() === "Reliability results."))
    await button("Read offline text").click()
    await page.waitForFunction(() => document.querySelector(".reading-scroll")?.scrollTop > 1000)
    const cached = page.locator("[data-reading-text] figure img")
    assert.equal(await cached.getAttribute("src"), "/paper-figures/2402.03300v3/0/0")
    await cached.scrollIntoViewIfNeeded()
    await cached.evaluate(el => el.decode())
    await button("Contents").click()
    await page.getByRole("menuitem", { name: "Evaluation method" }).click()
    await page.waitForFunction(() => document.querySelector(".reading-scroll")?.scrollTop > 1000)
    await checkReaderTabs(page, screens, older)
    await button("Read PDF").click()
    await drawn()
    await at(2)
    assert.equal(calls.filter(path => path === "/api/download_pdf").length, 1)
  }
  await button("Notes").click()
  await button("Remove from library").click()
  await button("Remove").click()
  await see("Library · 2")
  if (!live) {
    await tab("Questions")
    await evidence.getByText(/PDF · Page 2/).waitFor()
    assert.equal(await evidence.locator("li").count(), 5, "Excerpts survive removing the paper")
    await evidence.locator("li").filter({ hasText: "PDF · Page 2" }).getByRole("button", { name: "Open passage" }).click()
    await page.getByText(/This version is no longer/).waitFor()
    const before = calls.filter(p => /research_(plan|sources|brief)|agents/.test(p)).length
    await tab("Inbox")
    await button("Save How we measure agents").click()
    await tab("Library · 3")
    await button("Add to study · How we measure agents").click()
    await field("Select How we measure agents").waitFor()
    assert.equal(await field("Select How we measure agents").isChecked(), true)
    await tab("Library · 3")
    await button("Add to study · " + older).click()
    await field("Select " + older).waitFor()
    await field("Study question").fill("How is performance measured?")
    await button("Review sources").click()
    await button("Create report").waitFor()
    assert.doesNotMatch(await page.locator("main").innerText(), /PRIVATE/)
    assert.equal(calls.filter(p => /research_(plan|sources|brief)|agents/.test(p)).length, before)

    // Investigate a saved post alongside a library paper, preserving the draft until confirmation.
    const comparisonCalls = calls.length
    const sourceLookups = []
    page.on("request", request => {
      if (new URL(request.url()).pathname === "/api/research_sources") sourceLookups.push(request.postDataJSON())
    })
    await tab("Library · 3")
    await page.getByRole("button", { name: /^How we measure agents/ }).click()
    await button("Open reader").click()
    await checkMissingPicture()
    await button("Ask agent").click()
    await assistant.getByRole("button", { name: "Investigate" }).click()
    await assistant.getByRole("checkbox", { name: older, exact: true }).check()
    if (screens) await page.screenshot({ path: join(screens, "investigate-library.png"), animations: "disabled" })
    await button("Open Deep research").click()
    await button("Start new study").click()
    await field("Select How we measure agents").waitFor()
    assert.ok(await field("Select How we measure agents").isChecked())
    assert.ok(await field("Select " + older).isChecked())
    assert.deepEqual(sourceLookups, [{ scope: "library", query: "" }])
    assert.deepEqual(calls.slice(comparisonCalls).filter(p => /research_(plan|brief)|ask_reading_passage/.test(p)), [])
  }
  if (live) {
    await tab("Inbox")
    await field("Paper search").fill("agent evaluation")
    await button("Search").click()
    await see("Search results")
    await page.mouse.move(400, 50)
    await shot("results")
  }
  assert.deepEqual(errors, [])
  if (!live) assert.equal(questions.length, 3, "no other reader actions should send a question")
  if (!live) assert.equal(chats.length, 3, "direct chat requires an explicit send")
  if (!live) assert.equal(documents.length, 3, "document questions require an explicit send")
  console.log("Research passed", live ? "(public indexes, stand-in agent)" : "(offline, including highlights, citation previews, bilingual reading, focus and split view)", "latest papers and posts, reading a post, what is close to the library, keywords, recommendations, save, PDF reading, notes, filters, dismissal, five types of evidence, local passage links, report handoff, restart, removal and responsive layouts")
} catch (e) {
  if (page) console.error((await page.locator("body").innerText()).slice(0, 950))
  throw e
} finally {
  await browser?.close()
  await stopServer()
  rmSync(place, { recursive: true, force: true })
}
