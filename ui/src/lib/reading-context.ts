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
  "\u5ef6\u8fdf latency", "\u541e\u5410\u91cf throughput", "\u8bad\u7ec3 training", "\u63a8\u7406 inference", "\u51c6\u786e\u7387 accuracy",
  "\u8868\u683c table", "\u6a21\u578b model", "\u7b97\u6cd5 algorithm", "\u6027\u80fd performance", "\u67b6\u6784 architecture",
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
  const topic = page ? question.replace(page[0], " ") : question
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

// A feed description is usually a teaser. For a full post, draw from across
// the article while retaining the section of each excerpt in the preview.
const overviewWords = new Set("brief concise short whole full entire summarise tl dr \u535a\u6587 \u5168\u6587 \u8981\u70b9 \u5927\u610f \u7b80\u8981 \u7b80\u5355 \u603b\u7ed3\u4e00\u4e0b \u5199\u7684 \u8bb2\u8ff0".split(" "))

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

export function needsPassages(question: string, summary: string, previousQuestion?: string, fullPost = false) {
  if (!question.trim()) return false
  if (fullPost) return true
  const { terms, page } = query(question, previousQuestion)
  return !clean(summary) || !!terms.length || page !== null
}

export function rankPassages(parts: ReadingPassage[], question: string, summary: string, previousQuestion?: string, fullPost = false): ReadingPassage[] {
  if (!question.trim()) return []
  const { terms, page } = query(question, previousQuestion)
  const overview = clean(summary).toLowerCase()
  if (fullPost && page === null && terms.every(word => overviewWords.has(word))) return postOverview(parts, overview)
  if (overview && !terms.length && page === null) return []
  const patterns = terms.map(term => {
    // The term filter admits only letters and numbers, never regex syntax.
    const group = aliases.find(group => group.includes(term) || group.includes(term.replace(/s$/, ""))) ?? [term]
    const regex = new RegExp(group.map(word => /[a-z]/.test(word) ? `\\b${word}s?\\b` : word).join("|"), "iu")
    const weight = group.includes("result") || group.includes("experiment") ? 1 : 3
    return { regex, weight }
  })
  const best: { hit: ReadingPassage; key: string; score: number }[] = []
  let opening: ReadingPassage | undefined
  for (const part of parts) {
    if (page !== null && page !== part.page) continue
    const body = clean(part.text)
    if (!body) continue
    const section = clipped(clean(part.section), 200)
    opening ??= { page: part.page, section, text: clipped(body, limit) }
    if (!patterns.length) break
    const heading = patterns.reduce((sum, p) => sum + (p.regex.test(section) ? p.weight : 0), 0)
    let score = -1, excerpt = ""
    // Keep one window per page/paragraph. Overlap so matches near a boundary survive.
    for (let start = 0; start < body.length; start += limit - 250) {
      if (/[\uDC00-\uDFFF]/.test(body[start])) start++
      const text = clipped(body.slice(start, start + limit), limit)
      let points = heading
      for (const pattern of patterns) if (pattern.regex.test(text)) points += pattern.weight
      if (points > score) { score = points; excerpt = text }
      if (start + limit >= body.length) break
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
