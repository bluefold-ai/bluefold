/** Search the current reader's text locally. Callers supply source text only. */
export type ReadingPassage = { text: string; page: number | null; section: string }

const limit = 1200
const common = new Set(`
  a about abstract an and are article as at author authors be blog briefly by can could did do does else explain for from
  describe discuss gist give how i in is it its key main me more of on or overview page paper please points post say so
  summarize summary takeaways tell that the
  their these they this to us was were what when where which who why with would you
  \u4ec0\u4e48 \u4e3a\u4ec0\u4e48 \u600e\u4e48 \u5982\u4f55 \u8fd9\u4e2a \u8fd9\u7bc7 \u8fd9\u7bc7\u6587\u7ae0 \u8bba\u6587 \u6587\u7ae0 \u535a\u5ba2 \u4f5c\u8005 \u4e3b\u8981 \u6838\u5fc3 \u4e00\u4e0b \u603b\u7ed3 \u6982\u62ec \u4ecb\u7ecd \u89e3\u91ca \u5185\u5bb9 \u4e2d\u6587 \u82f1\u6587
  \u8fd8\u6709 \u4e3a\u4f55 \u600e\u4e48\u8bf4 \u6587\u4e2d \u544a\u8bc9 \u80fd\u4e0d\u80fd \u89c2\u70b9 \u6458\u8981 \u8bf7\u7528 \u8bf4\u8bf4
`.trim().split(/\s+/))
// Small vocabulary for common questions about English-language papers.
const aliases = [
  "\u6d88\u878d ablation", "\u5b9e\u9a8c experiment experimental", "\u7ed3\u679c result", "\u65b9\u6cd5 method approach methodology",
  "\u9650\u5236 \u5c40\u9650 \u5c40\u9650\u6027 limitation", "\u6570\u636e \u6570\u636e\u96c6 dataset", "\u57fa\u7ebf baseline", "\u6307\u6807 metric", "\u7ed3\u8bba conclusion",
  "\u5ef6\u8fdf latency", "\u8bad\u7ec3 training", "\u63a8\u7406 inference", "\u51c6\u786e\u7387 accuracy",
  "\u8868\u683c table", "\u6a21\u578b model", "\u7b97\u6cd5 algorithm", "\u6027\u80fd performance", "\u67b6\u6784 architecture",
  "\u786c\u4ef6 hardware", "\u8bbe\u7f6e \u914d\u7f6e setup configuration", "\u8bc4\u4f30 \u8bc4\u4ef7 evaluation", "\u57fa\u51c6 benchmark",
  "\u7f13\u5b58 cache caching", "\u8c03\u5ea6 scheduler scheduling", "\u541e\u5410 \u541e\u5410\u91cf throughput", "\u89e3\u7801 decode decoding", "\u5f00\u9500 overhead",
].map(group => group.split(" "))
const words = new Intl.Segmenter("zh", { granularity: "word" })

function clean(text: string) {
  return text.replace(/[\p{Cc}\p{Cs}\s]+/gu, " ").trim()
}

function clipped(text: string, length: number) {
  return text.slice(0, length).replace(/[\uD800-\uDBFF]$/, "").trim()
}

const numberedPage = /(?:\bpage\s*|\bp\.\s*)(\d{1,5})\b|\u7b2c\s*(\d{1,5})\s*\u9875/i

// Resolve relative references only for local retrieval. Keep the user's
// original wording in the message and the conversation history.
export function pageQuestion(question: string, current?: number) {
  if (!current || numberedPage.test(question)) return question
  return question.replace(/\b(?:this|current) page\b|\u8fd9(?:\u4e00)?\u9875|\u5f53\u524d\u9875|\u672c\u9875/i, " page " + current + " ")
}

export function query(question: string, previous = "") {
  const page = question.match(numberedPage)
  const terms = new Set<string>()
  // A response-language preference is not a search for the word "Chinese".
  const topic = (page ? question.replace(page[0], " ") : question)
    .replace(/\b(?:in|using)\s+(?:(?:simplified|traditional)\s+)?(?:chinese|english)\b/gi, " ")
    .replace(/(?:\u8bf7)?(?:\u7528|\u4f7f\u7528)?(?:\u7b80\u4f53|\u7e41\u4f53)?(?:\u4e2d\u6587|\u82f1\u6587|\u6c49\u8bed)(?:\u56de\u7b54|\u56de\u590d|\u4f5c\u7b54)?/g, " ")
  for (const { segment } of words.segment(topic.toLowerCase())) {
    if (segment.length < 2 || segment.length > 80 || common.has(segment) || !/^[\p{L}\p{N}]+$/u.test(segment)) continue
    terms.add(segment)
    if (terms.size === 16) break
  }
  if (!terms.size && !page && previous && /^(?:why\b|how so\b|what else\b|and\b|tell me more\b|\u4e3a\u4ec0\u4e48|\u4e3a\u4f55|\u600e\u4e48\u8bf4|\u8fd8\u6709\u5462)/i.test(question.trim())) {
    return query(previous)
  }
  return { terms: [...terms], page: page ? Number(page[1] ?? page[2]) : null }
}

const overviewWords = new Set(`
  brief concise short whole full entire summarise tl dr current respond answer reply plain terms words simple
  contributions contribution insights highlights findings work works quick idea ideas gist study studies nutshell
  \u7814\u7a76 \u662f\u5565 \u5feb\u901f \u6613\u61c2 \u521b\u65b0 \u521b\u65b0\u70b9 \u63d0\u70bc \u5173\u952e
  \u5206\u6790 \u8d21\u732e \u8bb2\u7684 \u8bb2\u89e3 \u89e3\u8bfb \u6982\u8ff0 \u6982\u89c8 \u603b\u89c8 \u5230\u5e95 \u8be6\u7ec6 \u8bb2\u4e86 \u56de\u7b54 \u56de\u590d \u8bf4\u7684 \u8bf4\u660e \u901a\u4fd7 \u7406\u89e3 \u610f\u601d
  \u535a\u6587 \u5168\u6587 \u8981\u70b9 \u5927\u610f \u7b80\u8981 \u7b80\u5355 \u603b\u7ed3\u4e00\u4e0b \u5199\u7684 \u8bb2\u8ff0
`.trim().split(/\s+/))

// A feed description is usually a teaser. For a full post, draw from across
// the article while retaining the section of each excerpt in the preview.
function postOverview(parts: ReadingPassage[], summary: string): ReadingPassage[] {
  const chunks: ReadingPassage[] = []
  const seen = new Set<string>()
  for (const part of parts) {
    const section = clipped(clean(part.section), 200)
    const body = clean(part.text)
    // Pack consecutive short paragraphs from the same section. A post may
    // also arrive as one unbroken block, so retain its middle and ending.
    for (let offset = 0; offset < body.length;) {
      const end = offset + limit
      const next = /[\uDC00-\uDFFF]/.test(body[end]) ? end - 1 : end
      const text = body.slice(offset, next).trim()
      offset = next
      const key = text.toLowerCase()
      if (!text || summary.includes(key) || seen.has(key)) continue
      seen.add(key)
      const last = chunks.at(-1)
      if (last && last.section === section && last.text.length + 1 + text.length <= limit) last.text += "\n" + text
      else chunks.push({ page: null, section, text })
    }
  }
  if (chunks.length <= 3) return chunks
  return [chunks[0], chunks[Math.floor(chunks.length / 2)], chunks[chunks.length - 1]]
}

// Full paper and article views search locally even for broad questions. A
// request to use only the abstract must also work after a previous lookup.
export function needsPassages(question: string) {
  return !!question.trim() && !/\b(?:(?:abstract|summary)[ -]only|only (?:the )?(?:abstract|summary))\b/i.test(question)
    && !/(?:\u53ea|\u4ec5)(?:\u6839\u636e|\u57fa\u4e8e|\u7528|\u770b|\u8bfb|\u4f7f\u7528|\u53c2\u8003)?(?:\u8bba\u6587|\u6587\u7ae0)?\u7684?\u6458\u8981/.test(question)
}

// Avoid filling an answer with citations from the bibliography. A specific
// page or a question about references still has access to the original text.
function* paperBody(parts: ReadingPassage[], summary: string) {
  const references = /^(?:\d+\.?\s*)?(?:references\b|bibliography\b|acknowledg(?:e)?ments?\b|\u53c2\u8003\u6587\u732e|\u81f4\u8c22)/i
  let inReferences = false
  for (const part of parts) {
    let text = clean(part.text)
    const heading = part.section || text
    if (references.test(heading)) inReferences = true
    else if (part.section || /\b(?:appendi(?:x|ces)|supplementary)\b|\u9644\u5f55/i.test(heading.slice(0, 300))) inReferences = false
    if (inReferences || /^\[\d+\]\s/.test(text)) continue
    const start = text.search(/\s(?:references|bibliography|\u53c2\u8003\u6587\u732e)\s+\[\d+\]/i)
    if (start >= 0) {
      text = text.slice(0, start)
      inReferences = true
      if (!/[.!?\u3002]/.test(text)) continue // Running title before the bibliography.
    }
    const lower = text.toLowerCase()
    if (summary.includes(lower)) continue
    const abstract = summary ? lower.indexOf(summary) : -1
    if (abstract >= 0 && (abstract === 0 || /\babstract\s*[:.]?\s*$|\u6458\u8981\s*$/.test(lower.slice(0, abstract)))) {
      text = text.slice(abstract + summary.length).trim()
    }
    if (text) yield { ...part, text }
  }
}

function* windows(body: string) {
  // Overlap so matches near a boundary survive.
  for (let start = 0; start < body.length; start += limit - 250) {
    if (/[\uDC00-\uDFFF]/.test(body[start])) start++
    yield clipped(body.slice(start, start + limit), limit)
    if (start + limit >= body.length) break
  }
}

// One representative passage each for approach, experimental evidence and
// caveats. Prefer section headings, especially on long multi-section pages.
const overviewSignals = [
  /\b(?:methods?|methodology|approach|architecture|implementation|we propose|we introduce)\b|\u65b9\u6cd5|\u67b6\u6784|\u6211\u4eec\u63d0\u51fa/i,
  /\b(?:evaluation|experiments?|results?|(?:overall )?performance|benchmarks?)\b|\u8bc4\u4f30|\u5b9e\u9a8c|\u7ed3\u679c|\u6027\u80fd/i,
  /\b(?:limitations?|threats to validity|failure cases?|conclusions?|future work)\b|\u5c40\u9650|\u7ed3\u8bba|\u672a\u6765\u5de5\u4f5c/i,
]

function paperOverview(parts: Iterable<ReadingPassage>) {
  type Candidate = { hit: ReadingPassage; scores: number[]; source: number }
  const candidates: Candidate[] = []
  for (const part of parts) {
    const section = clipped(clean(part.section), 200)
    const source = part.page ?? candidates.length
    for (const text of windows(part.text)) {
      const scores = overviewSignals.map(signal => {
        if (signal.test(section)) return 3
        const match = signal.exec(text)
        if (!match) return 0
        return !match.index || /\d\.?\s*$/.test(text.slice(0, match.index)) ? 2 : 1
      })
      if (scores[1] && /\d(?:\.\d+)?\s*(?:%|ms\b|x\b|×)/i.test(text)) scores[1] += 2
      candidates.push({ hit: { page: part.page, section, text }, scores, source })
    }
  }

  const picks: Candidate[] = []
  const fresh = (item: Candidate) => !picks.some(p => p.source === item.source || p.hit.text === item.hit.text)
  for (let slot = 0; slot < overviewSignals.length; slot++) {
    let best: Candidate | undefined
    for (const item of candidates) {
      if (item.scores[slot] > (best?.scores[slot] ?? 0) && fresh(item)) best = item
    }
    if (best) picks.push(best)
  }
  // Unstructured text still benefits from a spread across the document.
  for (const index of [0, Math.floor(candidates.length / 2), candidates.length - 1]) {
    const item = candidates[index]
    if (picks.length < 3 && item && fresh(item)) picks.push(item)
  }
  return picks.sort((a, b) => candidates.indexOf(a) - candidates.indexOf(b)).map(p => p.hit)
}

export function rankPassages(parts: ReadingPassage[], question: string, summary: string, previousQuestion?: string, fullPost = false): ReadingPassage[] {
  if (!needsPassages(question)) return []
  const { terms, page } = query(question, previousQuestion)
  const overview = clean(summary).toLowerCase()
  const citation = question.match(/(\bfig(?:ure)?\.?|\btable|\u56fe|\u8868)\s*(\d{1,5})(?!\d)/i)
  if (!citation && page === null && terms.every(word => overviewWords.has(word))) {
    return fullPost ? postOverview(parts, overview) : paperOverview(paperBody(parts, overview))
  }
  const filterBody = !fullPost && page === null && !terms.some(term => /^(?:references?|bibliography|\u53c2\u8003\u6587\u732e)$/.test(term))
  const patterns = terms.map(term => {
    // The term filter admits only letters and numbers, never regex syntax.
    const group = aliases.find(group => group.includes(term) || group.includes(term.replace(/s$/, ""))) ?? [term]
    const regex = new RegExp(group.map(word => /[a-z]/.test(word) ? `\\b${word}s?\\b` : word).join("|"), "iu")
    const weight = group.includes("result") || group.includes("experiment") ? 1 : 3
    return { regex, weight }
  })
  // Numeric tokens alone also match unrelated measurements. Rank the exact
  // caption or cross-reference above those incidental matches, in either language.
  if (citation) {
    const kind = /^(?:table|\u8868)$/i.test(citation[1]) ? "(?:\\btable|\u8868)" : "(?:\\bfig(?:ure)?\\.?|\u56fe)"
    patterns.push({ regex: new RegExp(kind + "\\s*" + citation[2] + "(?!\\d)", "iu"), weight: 20 })
  }
  const best: { hit: ReadingPassage; key: string; score: number }[] = []
  let opening: ReadingPassage | undefined
  for (const part of filterBody ? paperBody(parts, overview) : parts) {
    if (page !== null && page !== part.page) continue
    const body = filterBody ? part.text : clean(part.text)
    if (!body) continue
    const section = clipped(clean(part.section), 200)
    opening ??= { page: part.page, section, text: clipped(body, limit) }
    if (!patterns.length) break
    const heading = patterns.reduce((sum, p) => sum + (p.regex.test(section) ? p.weight : 0), 0)
    let score = -1, excerpt = ""
    // Keep one window per page or paragraph.
    for (const text of windows(body)) {
      let points = heading
      for (const pattern of patterns) if (pattern.regex.test(text)) points += pattern.weight
      if (points > score) { score = points; excerpt = text }
    }
    if (!score || (best.length === 3 && best[2].score >= score)) continue
    const key = excerpt.toLowerCase()
    if (overview.includes(key) || best.some(row => row.key === key)) continue
    best.push({ hit: { page: part.page, section, text: excerpt }, key, score })
    best.sort((a, b) => b.score - a.score)
    if (best.length > 3) best.pop()
  }
  if (!best.length) return (!overview || page !== null) && opening ? [opening] : []
  return best.filter(row => row.score >= best[0].score / 2).map(row => row.hit)
}
