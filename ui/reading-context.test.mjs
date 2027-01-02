// Run with node --experimental-strip-types --test ui/reading-context.test.mjs
import assert from "node:assert/strict"
import test from "node:test"
import { needsPassages, pageQuestion, rankPassages } from "./src/lib/reading-context.ts"

const summary = "A method for merging experts."
const page = (page, text) => ({ page, text, section: "" })
const section = (section, text) => ({ page: null, text, section })

test("a relative PDF question follows the visible page unless the reader names a page", () => {
  const parts = [page(1, "Introduction"), page(2, "Measurements")]
  for (const question of ["What is this page about?", "Results on this page?", "Summarize this page", "Explain this page", "Summarize the current page"]) {
    assert.deepEqual(rankPassages(parts, pageQuestion(question, 2), summary), [parts[1]])
  }
  assert.deepEqual(rankPassages(parts, pageQuestion("Compare this page with page 1", 2), summary), [parts[0]])
  assert.equal(pageQuestion("Explain this page"), "Explain this page")
})

test("in paper and summary views, overview questions need just the available summary", () => {
  for (const question of ["What does this paper say?", "Please summarize this article", "What is this paper about?", "Summarize this post"]) {
    assert.equal(needsPassages(question, summary, "Why ablation?"), false)
    assert.deepEqual(rankPassages([page(1, "Not needed")], question, summary, "Why ablation?"), [])
  }
  assert.equal(needsPassages(" ", ""), false)
  assert.deepEqual(rankPassages([page(1, "Not needed")], " ", ""), [])
})

test("full post overviews wait for the body and sample distinct sections beyond the feed teaser", () => {
  const teaser = "Notes from our agent evaluation."
  const article = [
    section("Lead", teaser), section("Intro", "We compare two agents."),
    section("Setup", "Each task is repeated."), section("Results", "Latency fell by 30%."),
    section("Results", "Latency fell by 30%."), section("Limitations", "One platform only."),
    section("Conclusion", "We chose the faster agent."),
  ]
  for (const question of ["What is this post about?", "Summarize this post", "What is this article about?", "Please give me the main points", "Summarise the whole post"]) {
    assert.equal(needsPassages(question, teaser, "Latency?", true), true)
    assert.deepEqual(rankPassages(article, question, teaser, "Latency?", true), [article[1], article[3], article[6]])
    assert.deepEqual(rankPassages([], question, teaser, "", true), [])
  }
  assert.equal(needsPassages(" ", teaser, "", true), false)
  assert.deepEqual(rankPassages(article, "Latency?", teaser, "", true), [article[3]])
  assert.deepEqual(rankPassages(article, "Why?", teaser, "Latency?", true), [article[3]])
})

test("post excerpts group related text, preserve Unicode and respect the document limits", () => {
  const summarize = article => rankPassages(article, "Summarize", "", undefined, true)
  assert.deepEqual(summarize([section("A", "One."), section("A", "Two."), section("B", "Three.")]),
    [section("A", "One.\nTwo."), section("B", "Three.")])
  const long = section("π".repeat(199) + "😀", "β".repeat(1199) + "😀" + "γ".repeat(1198) + "Last finding.\0")
  const hits = summarize([long])
  assert.equal(hits.length, 3)
  assert.ok(hits[1].text.startsWith("😀"))
  assert.equal(hits[2].text, "Last finding.")
  for (const hit of hits) {
    assert.ok(hit.text.length <= 1200)
    assert.equal(hit.section, "π".repeat(199))
    assert.equal(hit.page, null)
    assert.doesNotMatch(hit.text, /[\p{Cc}\p{Cs}]/u)
  }
})

test("without a summary use a readable opening, but never guess an unavailable page", () => {
  const parts = [page(1, " \n\0"), page(2, "Our study"), page(3, "More text")]
  assert.equal(needsPassages("What is this paper about?", ""), true)
  assert.deepEqual(rankPassages(parts, "What is this paper about?", ""), [parts[1]])
  assert.deepEqual(rankPassages(parts, "Any F1 results?", ""), [parts[1]])
  assert.deepEqual(rankPassages(parts, "What is on page 4?", ""), [])
  assert.deepEqual(rankPassages([], "What is this paper about?", ""), [])
})

test("Paper questions find specific evidence deep within English PDF pages", () => {
  const parts = [
    page(1, "Results were promising."),
    page(2, "Context. ".repeat(600) + "Ablation experiments show that accuracy fell by 5%."),
    page(3, "A separate ablation study measured execution time."),
    page(4, "Limitations include the small sample."),
  ]
  assert.equal(needsPassages("Ablation experiment results?", summary), true)
  const hits = rankPassages(parts, "Ablation experiment results?", summary)
  assert.deepEqual(hits.map(hit => hit.page), [2, 3])
  assert.ok(hits[0].text.includes("accuracy fell by 5%"))
  assert.ok(hits[0].text.length <= 1200)
  assert.deepEqual(rankPassages(parts, "What are the limitations?", summary), [parts[3]])
})

test("short follow-ups can reuse the last question, new topics replace it", () => {
  const parts = [page(1, "Ablation study"), page(2, "Latency")]
  for (const question of ["Why?", "What else?", "How so?"]) {
    assert.equal(needsPassages(question, summary, "Ablation?"), true)
    assert.deepEqual(rankPassages(parts, question, summary, "Ablation?"), [parts[0]])
  }
  assert.deepEqual(rankPassages(parts, "Latency?", summary, "Ablation?"), [parts[1]])
})

test("explicit page questions keep the page and exclude competing matches", () => {
  const parts = [page(1, "Our methods"), page(2, "Results"), page(3, "More results")]
  for (const question of ["page 3", "What does page 3 say?", "Results on p. 3?"]) {
    assert.equal(needsPassages(question, summary), true)
    assert.deepEqual(rankPassages(parts, question, summary), [parts[2]])
  }
  assert.deepEqual(rankPassages(parts, "Approach in section 3", summary), [parts[0]])
  const longPage = page(12, "Start of the page. " + "More text. ".repeat(160) + "12 tests")
  const [opening] = rankPassages([longPage], "What does page 12 say?", summary)
  assert.match(opening.text, /^Start of the page/)
})

test("headings count, duplicate excerpts and summary text are skipped, only three hits are sent", () => {
  const parts = [
    section("Intro", summary), section("Latency", "  At\n 10   ms. "), section("Elsewhere", "At 10 ms."),
    section("A", "Latency on CPU"), section("B", "Latency on GPU"), section("C", "Latency on TPU"),
  ]
  assert.deepEqual(rankPassages(parts, "What is the latency?", summary), [
    section("Latency", "At 10 ms."), parts[3], parts[4],
  ])
  assert.deepEqual(rankPassages(parts, "Merging?", summary), [])
  assert.deepEqual(rankPassages([page(1, "F16")], "What is F1?", summary), [])
})

test("control characters are removed and UTF-16 caps preserve whole code points", () => {
  const parts = [section("\0" + "π".repeat(199) + "😀", "\ud800" + "β".repeat(1199) + "😀tail")]
  assert.deepEqual(rankPassages(parts, "Summarize", ""), [section("π".repeat(199), "β".repeat(1199))])
  const [hit] = rankPassages([page(5, "a".repeat(949) + "😀" + "b".repeat(300) + " latency")], "latency?", summary)
  assert.ok(hit.text.includes("latency"))
  assert.doesNotMatch(hit.text, /[\p{Cc}\p{Cs}]/u)
})
