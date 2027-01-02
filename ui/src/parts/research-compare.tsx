import { useEffect, useLayoutEffect, useRef, useState } from "react"
import { ArrowLeft, BookOpen, Check, History, Plus, Search, SearchCheck, Trash2, X } from "lucide-react"
import { call, useAction, useCall } from "@/api"
import { Button } from "@/components/ui/button"
import { Input } from "@/components/ui/input"
import { Spinner } from "@/components/ui/spinner"
import { wordSuggestions } from "@/lib/completion"
import { Textarea } from "@/components/ui/textarea"
import { count, moment } from "@/lib/words"
import { AgentFields, useTaskAgent } from "@/parts/agent-switcher"
import type { ExcerptInput } from "@/parts/excerpt"
import { ResearchInvestigation, type ResearchSummary } from "@/parts/research-investigation"
import { locationLabel, type Question } from "@/parts/research-questions"
import { ProblemNote } from "@/parts/state"
import { useNativeWindows } from "@/platform"
import type { Saved, SavedPost } from "@/parts/research"

type Hit = { ref: string | null; questionId: string | null; question: string | null; excerpt: ExcerptInput; excerptId?: string | null }
type Results = { hits: Hit[]; sources: number; fullText: number; skippedPdfs: number; total: number; pdfs?: number }
export type Passage = { id: string; title: string; text: string; excerpt: ExcerptInput; saved: boolean }
type Review = { confirmation: string; topic: string; agent: string; model: string | null; effort: string | null; passages: Passage[]; account?: string; accountName?: string }
export type Answer = Omit<Review, "confirmation"> & {
  id: string; createdAt: string; limitations: string[]
  findings: { kind: "agreement" | "conflict" | "finding"; claim: string; evidence: { id: string; quote: string }[] }[]
}
type Props = {
  papers: Saved[]; posts: SavedPost[]; question?: Question; open: (excerpt: ExcerptInput) => void
  save: (excerpt: ExcerptInput) => void; clear: () => void
}
const hint = "text-xs leading-5 text-muted-foreground"
const key = (row: Hit) => row.ref ?? JSON.stringify([row.questionId, row.excerptId, row.excerpt.sourceId, row.excerpt.page, row.excerpt.quote])
const work = (e: ExcerptInput) => e.kind === "paper" ? e.sourceId.replace(/v\d+$/, "") : e.sourceId
const label = { finding: "Finding", agreement: "Agreement", conflict: "Conflicting evidence" }

function PassageRow({ row, pick, picked, disabled, open, save, why }: {
  row: Hit; pick: () => void; picked: boolean; disabled: boolean; why?: string
} & Pick<Props, "open" | "save">) {
  const e = row.excerpt
  return <li className="grid min-w-0 gap-1 py-3">
    <p className={hint}>{locationLabel(e)}{row.question && " · Saved in “" + row.question + "”"}</p>
    <h4 className="font-medium">{e.title}</h4>
    <blockquote className="max-h-40 overflow-auto py-1 text-sm leading-relaxed whitespace-pre-wrap">{e.quote}</blockquote>
    <div className="flex flex-wrap items-center gap-x-3 gap-y-1">
      {!why && <Button size="xs" variant={picked ? "secondary" : "outline"} disabled={disabled} onClick={pick}
        aria-label={(picked ? "Remove from comparison · " : "Compare · ") + e.title} aria-pressed={picked}>
        {picked ? <Check /> : <Plus />}{picked ? "Selected" : "Compare"}
      </Button>}
      <Button variant="link" size="xs" onClick={() => open(e)}>Open passage</Button>
      {!row.questionId && <Button size="xs" variant="link" onClick={() => save(e)}>Add as evidence</Button>}
    </div>
    {why && <span className={hint}>{why}</span>}
  </li>
}

function Findings({ answer, open }: { answer: Answer; open: Props["open"] }) {
  const byId = new Map(answer.passages.map(row => [row.id, row]))
  return <article aria-label="Cited answer" className="grid min-w-0 gap-4">
    <header>
      <p className={hint}>{moment(answer.createdAt)} · {answer.agent}{answer.model && " · " + answer.model}</p>
      <h3 className="mt-1 text-base font-semibold">{answer.topic}</h3>
    </header>
    {answer.findings.map((row, index) => <section key={index} className="grid min-w-0 gap-2 border-t border-border pt-3">
      <h4 className="text-xs font-semibold">{label[row.kind]}</h4>
      <p className="text-sm leading-relaxed">{row.claim}</p>
      {row.evidence.map(({ id, quote }, i) => {
        const source = byId.get(id)!
        return <div key={i} className="grid gap-1 border-l-2 border-border pl-3">
          <button type="button" onClick={() => open(source.excerpt)} className="text-left font-medium underline underline-offset-2 focus-ring">{id} · {source.title}</button>
          <p className={hint}>{locationLabel(source.excerpt)}</p>
          <blockquote className="whitespace-pre-wrap">{quote}</blockquote>
        </div>
      })}
    </section>)}
    {!!answer.limitations.length && <section className="grid gap-1"><h4 className="font-medium">Limitations</h4>
      {answer.limitations.map((text, index) => <p key={index}>{text}</p>)}</section>}
    {!!answer.findings.length && <p className={hint}>Quotes match the passages you shared. Check the interpretation against the originals.</p>}
    {!!answer.passages.length && <details><summary className="w-fit cursor-pointer focus-ring">Passages used</summary>
      {answer.passages.map(p => <div key={p.id} className="mt-3"><p className="font-medium">{p.id} · {p.title}</p><p className={hint}>{locationLabel(p.excerpt)}</p><p>{p.text}</p></div>)}
    </details>}
  </article>
}

export default function Compare({ question, papers, posts, open, save, clear }: Props) {
  const [query, setQuery] = useState("")
  const [topic, setTopic] = useState(question?.topic ?? "")
  const [results, setResults] = useState<Results>()
  const [selected, setSelected] = useState<Hit[]>([])
  const [review, setReview] = useState<Review>()
  const [answer, setAnswer] = useState<Answer>()
  const [history, showHistory] = useState(false)
  const [investigation, showInvestigation] = useState<"review" | "history">()
  const [deleting, setDeleting] = useState(false)
  const [asking, setAsking] = useState(false)
  const [scanning, setScanning] = useState(false)
  const pending = useRef<AbortController | null>(null)
  const search = useAction(), action = useAction()
  const windows = useNativeWindows()
  const task = useTaskAgent()
  const { active, ask } = task
  const saved = useCall<Pick<Answer, "topic" | "id" | "createdAt" | "agent">[]>("research_answers", { question_id: question?.id })
  const runs = useCall<ResearchSummary[]>(windows ? null : "list_research_runs", {},
    rows => investigation !== "review" && rows?.[0]?.state === "running" ? 1500 : undefined)
  const running = runs.data?.[0]?.state === "running"
  const excerpts: Hit[] = question?.excerpts.map(({id, createdAt: _, ...excerpt}) =>
    ({ ref: null, question: question.topic, questionId: question.id, excerptId: id, excerpt })) ?? []
  const bound = question?.id ?? selected.find(p => p.questionId)?.questionId
  const args = {
    topic: topic.trim(), question_id: bound, refs: selected.flatMap(p => p.ref ? [p.ref] : []),
    excerpt_ids: selected.flatMap(p => p.excerptId ? [p.excerptId] : []),
  }
  const usable = new Set(selected.map(p => work(p.excerpt))).size >= 2
  const profile = task.selected?.profile
  const approved = review && active && active.agent === review.agent && active.model === review.model && active.effort === review.effort && profile?.id === review.account
  useEffect(() => () => pending.current?.abort(), [])
  // A hidden Research pane must never retain consent to send passages.
  useLayoutEffect(() => () => showInvestigation(undefined), [])

  function closeInvestigation() {
    showInvestigation(undefined)
    runs.reload()
  }

  function lookup() {
    if (!query.trim() || search.going) return
    const controller = new AbortController()
    pending.current = controller
    void search.run(async () => {
      const rows = await call<Results>("search_research", { query: query.trim() })
      setResults(rows)
      if (!rows.skippedPdfs || controller.signal.aborted) return
      setScanning(true)
      try {
        const { searchPdfs } = await import("@/parts/research-pdf-search")
        const pdf = await searchPdfs(query.trim(), papers, controller.signal)
        setResults({ ...rows, total: rows.total + pdf.total, hits: [...rows.hits, ...pdf.hits], pdfs: pdf.searched, skippedPdfs: pdf.skipped })
      } finally { setScanning(false) }
    })
  }

  function resetReview() {
    setReview(undefined)
    setAnswer(undefined)
    setDeleting(false)
    showHistory(false)
    action.clear()
  }
  const list = (hits: Hit[]) => <ul className="min-w-0 divide-y divide-border">{hits.map(row => {
    const picked = selected.some(p => key(p) === key(row))
    const why = !row.ref && !row.excerptId ? "Save this passage to a question to include it in an agent review."
      : row.questionId && bound && row.questionId !== bound ? "Choose excerpts from one question at a time."
      : row.excerpt.quote.trim().length < 12 ? "Select a longer passage for review." : undefined
    return <PassageRow key={key(row)} row={row} open={open} save={save} picked={picked} why={why}
      disabled={action.going || !picked && selected.length >= 8} pick={() => {
        resetReview()
        setSelected(picked ? selected.filter(p => key(p) !== key(row)) : [...selected, row])
      }} />
  })}</ul>
  return <div className="grid min-w-0 items-start gap-6 text-xm [overflow-wrap:anywhere] @[54rem]/research:grid-cols-2">
    <section aria-label="Local search" className="grid min-w-0 gap-3">
      <h2 className="reading-heading">Search full text</h2>
      <form className="flex min-w-0 gap-2" onSubmit={e => { e.preventDefault(); lookup() }}>
        <Input type="search" size="sm" aria-label="Search full text" placeholder="Words or a phrase" maxLength={500}
          suggestions={() => [
            ...[...excerpts, ...results?.hits ?? []].flatMap(({ excerpt }) => [excerpt.title, ...wordSuggestions(excerpt.quote, query)]),
            ...[...papers, ...posts].flatMap(p => [p.title, ...wordSuggestions("ref" in p ? p.abstract : p.summary, query)]),
          ]}
          value={query} disabled={search.going} onChange={e => setQuery(e.target.value)} />
        {scanning ? <Button size="sm" variant="outline" type="button" onClick={() => pending.current?.abort()}>Stop PDF search</Button>
          : <Button type="submit" size="sm" loading={search.going} disabled={!query.trim() || search.going}><Search />Search locally</Button>}
      </form>
      <p className={hint}>Search saved papers, posts, PDF text and excerpts on this device. Private notes are excluded.</p>
      <ProblemNote problem={search.problem} />
      {question && <div className="flex min-w-0 items-center justify-between gap-2 border-t border-border pt-3">
        <p className="font-medium">{question.topic}</p>
        <Button size="xs" variant="ghost" disabled={action.going} onClick={clear}>All questions</Button></div>}
      {results && <div aria-live="polite">
        <p className="font-medium">{results.hits.length} of {count(results.total, "match", "matches")}</p>
        <p className={hint}>{count(results.sources, "source")} · {results.fullText} with article text · {scanning ? "Searching PDFs…" :
          count(results.pdfs ?? 0, "PDF") + " searched" + (results.skippedPdfs ? " · " + results.skippedPdfs + " skipped" : "")}</p>
        {list(results.hits)}
      </div>}
      {!!excerpts.length && <section><h3 className="font-medium">Saved excerpts</h3>{list(excerpts)}</section>}
      {!results && !excerpts.length && <p className="border-t border-border py-4 text-muted-foreground">Search for a method or metric, then select passages to compare. Open a saved question to start from its evidence.</p>}
    </section>
    <section aria-label="Compare evidence" className="grid min-w-0 gap-3 border-t border-border pt-4 @[54rem]/research:border-t-0 @[54rem]/research:border-l @[54rem]/research:pt-0 @[54rem]/research:pl-6">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h2 className="reading-heading">Compare evidence</h2>
        <div className="flex flex-wrap gap-1">
          {history || answer ? <Button size="xs" variant="ghost" disabled={action.going} onClick={resetReview}><ArrowLeft />Comparison</Button>
            : <Button size="xs" variant="ghost" disabled={action.going} onClick={() => { resetReview(); saved.reload(); showHistory(true) }}><History />Answers · {saved.data?.length ?? 0}</Button>}
          {!windows && <Button size="xs" variant="ghost" aria-haspopup="dialog" disabled={action.going} onClick={() => { runs.reload(); showInvestigation("history") }}>
            {running ? <Spinner aria-hidden /> : <SearchCheck />}Investigations · {runs.data?.length ?? 0}
          </Button>}
        </div>
      </div>
      {investigation && <ResearchInvestigation initial={investigation} args={args} task={task} runs={runs} close={closeInvestigation}>
        {result => <Findings answer={result} open={excerpt => { closeInvestigation(); open(excerpt) }} />}
      </ResearchInvestigation>}
      <ProblemNote problem={action.problem ?? saved.problem} />
      {answer ? <>
        <Findings answer={answer} open={open} />
        {deleting ? <div className="flex flex-wrap items-center gap-2">
          <span>Delete this answer and its copies of the passages?</span>
          <Button size="xs" variant="destructive" disabled={action.going} onClick={() => void action.run(async () => {
            await call("remove_research_answer", { id: answer.id }); resetReview(); saved.reload(); showHistory(true)
          })}>Delete</Button>
          <Button size="xs" variant="ghost" onClick={() => setDeleting(false)}>Cancel</Button>
        </div> : <Button size="xs" variant="ghost" className="justify-self-start" onClick={() => setDeleting(true)}><Trash2 />Delete answer</Button>}
      </> : history ? <>
        {!saved.data?.length && <p className={hint}>No answers saved yet.</p>}
        {saved.data?.map(row => <button type="button" key={row.id} className="grid gap-1 border-t border-border pt-3 text-left focus-ring" disabled={action.going}
          onClick={() => void action.run(async () => setAnswer(await call<Answer>("research_answer_detail", { id: row.id })))}>
          <span className="font-medium">{row.topic}</span><span className={hint}>{moment(row.createdAt)} · {row.agent}</span></button>)}
      </> : review ? <>
        <h3 className="font-medium">Review what you’ll send to {[review.agent, review.accountName, review.model].filter(Boolean).join(" · ")}</h3>
        <p className="whitespace-pre-wrap">{review.topic}</p>
        {review.passages.map(p => <div key={p.id} className="grid gap-1 border-t border-border pt-3">
          <p className="font-medium">{p.id} · {p.title}</p><p className={hint}>{locationLabel(p.excerpt)}{p.saved && " · Saved excerpt"}</p>
          <p className="whitespace-pre-wrap">{p.text}</p>
        </div>)}
        <p className={hint}>Nothing sent yet. The agent receives the question, passage IDs, titles and text above. Charges may apply. Yoomi saves the answer and passages locally.</p>
        {!approved && <p role="alert">Agent settings changed. Preview the request again.</p>}
        <div className="flex flex-wrap gap-2">
          <Button size="sm" disabled={!approved || action.going} loading={action.going} onClick={() => void action.run(async () => {
            try {
              const result = await ask<Answer>("research_answer", { ...args, confirmation: review.confirmation })
              setAnswer(result)
              saved.reload()
            } finally { setReview(undefined) }
          })}>Send selected passages</Button>
          <Button size="sm" variant="outline" disabled={action.going} onClick={resetReview}>Back</Button>
        </div>
      </> : <>
        <p className={hint}>Select up to eight passages. Compare versions here or ask an agent about two or more distinct works.</p>
        {selected.map((row, i) => <div key={key(row)} className="grid gap-1 border-t border-border pt-3">
          <div className="flex items-center justify-between gap-1">
            <button type="button" className="flex min-w-0 items-start gap-2 text-left font-medium focus-ring" onClick={() => open(row.excerpt)}>
              <BookOpen className="mt-0.5 size-4 shrink-0" />{i + 1} · {row.excerpt.title}</button>
            <Button size="icon-sm" variant="ghost" aria-label={"Remove passage " + (i+1)} disabled={action.going}
              onClick={() => setSelected(selected.filter(p => p !== row))}><X /></Button>
          </div>
          <p className={hint}>{locationLabel(row.excerpt)}</p><blockquote className="whitespace-pre-wrap">{row.excerpt.quote}</blockquote>
        </div>)}
        {!windows && !!selected.length && <div className="grid gap-3 border-t border-border pt-3">
          <label className="grid gap-2 font-medium">Ask across sources
            <Textarea value={topic} maxLength={500} placeholder="Where do these results disagree, and what changed between tests?" onChange={e => setTopic(e.target.value)} disabled={action.going} /></label>
          {asking ? <>
            <AgentFields task={task} label="Comparison" disabled={action.going} />
            <div className="flex flex-wrap gap-2">
              <Button size="sm" disabled={!usable || !topic.trim() || !active || action.going} loading={action.going}
                onClick={() => void action.run(async () => {
                  if (!active) return
                  const { agent, model, effort } = active
                  const result = await call<Review>("research_answer_preview", { ...args, agent, model, effort, _account: profile?.id })
                  setReview({ ...result, account: profile?.id, accountName: profile && profile.count > 1 ? profile.name : undefined })
                })}>Preview question</Button>
              <Button size="sm" variant="outline" aria-haspopup="dialog" disabled={!usable || !topic.trim() || action.going || running}
                onClick={() => showInvestigation("review")}><SearchCheck />Investigate</Button>
            </div>
            <p className={hint}>{running ? "Open Investigations above to view or stop the current investigation."
              : "Preview one question or let the agent read selected passages over multiple requests."}</p>
          </> : <Button size="sm" variant="outline" className="justify-self-start" disabled={!usable} onClick={() => setAsking(true)}>Choose comparison agent</Button>}
          {!usable && <p className={hint}>Select another paper or post to ask across sources.</p>}
        </div>}
      </>}
    </section>
  </div>
}
