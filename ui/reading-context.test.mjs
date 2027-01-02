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

test("broad paper questions use methods, measured results and limitations beyond the abstract", () => {
  const paper = [
    page(1, "Title Abstract " + summary), page(2, "Related work and earlier results."),
    page(3, "3 Methods. We co-locate agents on a GPU."), page(4, "Evaluation setup and model details."),
    page(8, "5.2 Overall performance. Mean call latency fell by 44% compared with the baseline."),
    page(9, "6 Limitations. All experiments use a single GPU family."),
    page(10, "References [1] Other methods."), page(11, "Results for another paper, 90%."),
  ]
  for (const question of ["What does this paper say?", "Summarize this paper", "What is this paper about?", "Give me a quick overview of the main idea of this paper.",
    "Summarize this article in Simplified Chinese", "\u8fd9\u8bba\u6587\u8bb2\u4ec0\u4e48\u5462\uff0c\u4e2d\u6587\u56de\u7b54", "\u8bf7\u7528\u4e2d\u6587\u6982\u8ff0\u4e00\u4e0b\u8fd9\u7bc7\u8bba\u6587"]) {
    assert.equal(needsPassages(question), true)
    assert.deepEqual(rankPassages(paper, question, summary, "Why ablation?"), [paper[2], paper[4], paper[5]], question)
  }
  assert.deepEqual(rankPassages([page(1, "Intro"), page(2, "Reliability results."), page(3, "[1] Example reference.")],
    "Summarize", summary).map(hit => hit.page), [1, 2])
  assert.deepEqual(rankPassages(paper, "page 11", summary), [paper.at(-1)])
  assert.deepEqual(rankPassages(paper, "Which other methods?", summary), [paper[2]])
  const appendix = page(12, "Paper title Appendix A. Ablation results.")
  assert.deepEqual(rankPassages([...paper, appendix], "Ablation?", summary), [appendix])
})

test("abstract-only requests do not include previously indexed body text", () => {
  for (const question of ["Use only the abstract", "Abstract only", "\u4ec5\u6839\u636e\u6458\u8981\uff0c\u65b9\u6cd5\u662f\u4ec0\u4e48\uff1f", " "]) {
    assert.equal(needsPassages(question), false)
    assert.deepEqual(rankPassages([page(1, "Method")], question, summary), [])
  }
})

test("paper overviews preserve source locations, skip duplicates and find material inside long pages", () => {
  const sections = [section("Abstract", summary), section("Methods", "We build a router."),
    section("Related work", "We build a router."), section("Evaluation", "Latency improved."),
    section("Limitations", "Small sample."), section("References", "Other results.")]
  assert.deepEqual(rankPassages(sections, "Summarize", summary), [sections[1], sections[3], sections[4]])
  const long = page(8, "Topic. ".repeat(600) + "Performance improved by 25%. " + "Details. ".repeat(600))
  const [hit] = rankPassages([long], "Summarize", summary)
  assert.equal(hit.page, 8)
  assert.match(hit.text, /25%/)
  assert.ok(hit.text.length <= 1200)
  assert.deepEqual(rankPassages([page(2, "Only body text."), page(3, "Only body text.")], "Summarize", summary),
    [page(2, "Only body text.")])
})

test("Chinese follow-ups target the requested evidence and honor explicit pages", () => {
  const parts = [
    page(1, "Method introduction."), page(2, "Our scheduling strategy takes cache locality into account."),
    page(8, "Models and hardware. We use two GPUs."), page(9, "Limitations on throughput."),
    page(10, "References [1] Models and hardware."),
  ]
  assert.deepEqual(rankPassages(parts, "\u7528\u4e86\u4ec0\u4e48\u6a21\u578b\u548c\u786c\u4ef6\uff1f\u4e2d\u6587\u56de\u7b54", summary), [parts[2]])
  assert.deepEqual(rankPassages(parts, "\u7f13\u5b58\u8c03\u5ea6\u7b56\u7565\uff1f", summary), [parts[1]])
  assert.deepEqual(rankPassages(parts, "\u4e3a\u4ec0\u4e48\uff1f\u4e2d\u6587\u56de\u7b54", summary, "\u7f13\u5b58\u8c03\u5ea6\u7b56\u7565\uff1f"), [parts[1]])
  assert.deepEqual(rankPassages(parts, "\u7b2c9\u9875\u8bb2\u4ec0\u4e48\u5462\uff1f", summary), [parts[3]])
})

test("look up the numbered caption across languages before unrelated numbers", () => {
  const pages = [page(1, "10 tasks, Figure 100."), page(2, "Table 10: Results."), page(8, "Figure 10. Tail latency.")]
  for (const question of ["Explain Fig. 10", "\u56fe10\u8bf4\u660e\u4ec0\u4e48"]) {
    assert.deepEqual(rankPassages(pages, question, summary), [pages[2]])
  }
  assert.deepEqual(rankPassages(pages, "\u8868 10", summary), [pages[1]])
  const first = page(2, "Figure 1. Prefill overhead.")
  assert.deepEqual(rankPassages([...pages, first], "\u56fe1", summary), [first])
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
    assert.equal(needsPassages(question), true)
    assert.deepEqual(rankPassages(article, question, teaser, "Latency?", true), [article[1], article[3], article[6]])
    assert.deepEqual(rankPassages([], question, teaser, "", true), [])
  }
  assert.equal(needsPassages(" "), false)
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
  assert.equal(needsPassages("What is this paper about?"), true)
  assert.deepEqual(rankPassages(parts, "What is this paper about?", ""), [parts[1], parts[2]])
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
  assert.equal(needsPassages("Ablation experiment results?"), true)
  const hits = rankPassages(parts, "Ablation experiment results?", summary)
  assert.deepEqual(hits.map(hit => hit.page), [2, 3])
  assert.ok(hits[0].text.includes("accuracy fell by 5%"))
  assert.ok(hits[0].text.length <= 1200)
  assert.deepEqual(rankPassages(parts, "What are the limitations?", summary), [parts[3]])
})

test("short follow-ups can reuse the last question, new topics replace it", () => {
  const parts = [page(1, "Ablation study"), page(2, "Latency")]
  for (const question of ["Why?", "What else?", "How so?"]) {
    assert.equal(needsPassages(question), true)
    assert.deepEqual(rankPassages(parts, question, summary, "Ablation?"), [parts[0]])
  }
  assert.deepEqual(rankPassages(parts, "Latency?", summary, "Ablation?"), [parts[1]])
})

test("explicit page questions keep the page and exclude competing matches", () => {
  const parts = [page(1, "Our methods"), page(2, "Results"), page(3, "More results")]
  for (const question of ["page 3", "What does page 3 say?", "Results on p. 3?"]) {
    assert.equal(needsPassages(question), true)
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
