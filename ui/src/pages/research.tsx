import { ReadingReuse } from "@/parts/reading-reuse"
import { ProjectResearch } from "@/parts/project-research"
import type { ExcerptInput } from "@/parts/excerpt"
import { CaseQuestion } from "@/parts/research-cases"
import { ReadingDesk, useReadingTabs } from "@/parts/reading-desk"
import { useReadingView } from "@/parts/reading-view"
import { ResearchBrowser, type SourceGroup } from "@/parts/research-browser"
import { QuestionWorkspace, ClipDialog, type Question, type QuestionSummary } from "@/parts/research-questions"
import { cn } from "@/lib/utils"
import { usePreferences } from "@/parts/preferences"
import { Activity, lazy, Suspense, useEffect, useLayoutEffect, useRef, useState } from "react"
import { X, Archive, Bot, ChevronDown, ChevronRight, Inbox, RefreshCw, Search } from "lucide-react"
import { call, useAction, useCall } from "@/api"
import { Button } from "@/components/ui/button"
import { DropdownMenu, DropdownMenuContent, DropdownMenuItem, DropdownMenuTrigger } from "@/components/ui/dropdown-menu"
import { Input } from "@/components/ui/input"
import { wordSuggestions } from "@/lib/completion"
import { PageHeader, SectionHeader } from "@/components/ui/page-header"
import { SegmentedControl, SegmentedControlItem } from "@/components/ui/segmented-control"
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs"
import { toast } from "@/components/ui/toast"
import { AgentFields, useTaskAgent } from "@/parts/agent-switcher"
import { ago, count } from "@/lib/words"
import { ResearchNotice, FOR_YOU, PostReader, Reader, Topics, type Paper, type Post, type ReadingList, type Saved, type SavedPost } from "@/parts/research"
import type { ResearchLaunch } from "@/parts/assistance"
import { ChangePlan } from "@/parts/change-plan"
import type { Trace } from "@/parts/trace"
import { at, go, useRoute } from "@/route"
import { InvestigateReading } from "@/lib/reader-study"
import type { StudyRequest } from "@/parts/deep-research"
import type { SearchLog, StudySource } from "@/parts/research-report"
import { ProblemNote } from "@/parts/state"
import { useNativeWindows } from "@/platform"

const Compare = lazy(() => import("@/parts/research-compare"))
const DeepResearch = lazy(() => import("@/parts/deep-research"))

const examples = [
  ["τ-bench", "2406.12045", "Tool use and repeated trials"],
  ["AI Agents That Matter", "2407.01502", "Accuracy and cost"],
  ["Direct Preference Optimization", "2305.18290", "Training on preference pairs"],
]
const STEP = 30
/** Hugging Face gives an ID without a version, which stands for every version of the paper. */
const base = (id: string) => id.replace(/v\d+$/, "")
const same = (a: string, b: string) => a === b || base(a) === b || a === base(b)
const needsLookup = (text: string) => /^(?:[a-z]+:\/\/|arxiv:|www\.|arxiv\.org\/|\d{4}\.\d+)/i.test(text.trim())

export default function ResearchPage({ project, intent, passage, consumed }: {
  project: string | null; intent?: ResearchLaunch; passage?: ExcerptInput; consumed: () => void
}) {
  const last = useRef<ResearchLaunch | undefined>(undefined)
  const inProject = useRef(project)
  const [proposal, setProposal] = useState<Saved>()
  const trace = useCall<Trace>(project && proposal && intent?.caseId ? "trace" : null, { project, id: intent?.caseId })
  const windows = useNativeWindows()
  const { data, reload, problem } = useCall<Saved[]>("paper_library")
  const saved = data ?? []
  const byId = new Map(saved.map(row => [row.id, row]))
  const mine = (paper: Paper) => byId.get(paper.id) ?? saved.find(row => same(row.id, paper.id))
  const { data: savedPosts, reload: reloadPosts, problem: postsProblem } = useCall<SavedPost[]>("saved_posts")
  const posts = savedPosts ?? []
  const mineToo = (post: Post) => posts.find(row => row.id === post.id)
  const { data: latest, reload: reloadLatest, problem: listProblem } = useCall<ReadingList>("reading_list")
  const topics = latest?.topics ?? []
  const { prefs } = usePreferences()
  const [tab, setTab] = useState<string>(prefs.researchTab)
  const [studying, setStudying] = useState(tab === "deep")
  const [caseVersion, setCaseVersion] = useState(0)
  const [linkingCase, setLinkingCase] = useState(false)
  const [comparison, setComparison] = useState<Question>()
  const [comparing, setComparing] = useState(tab === "compare")
  const [focus, setFocus] = useState("")
  const [excluded, setExcluded] = useState(false)
  const [request, setRequest] = useState<StudyRequest>()
  const [page, detail, reportId] = useRoute()
  const searchField = useRef<HTMLInputElement>(null)
  const [query, setQuery] = useState("")
  const [goal, setGoal] = useState("")
  const [guidedProject, setGuidedProject] = useState<string | null>()
  const enabled = !windows && guidedProject === project
  // Discover stays mounted while a paper, study or another workspace is open.
  const task = useTaskAgent(project ?? undefined)
  const { active: agent, ask, reset: resetAgent } = task
  const [results, setResults] = useState<Paper[]>()
  const [review, setReview] = useState<Paper[]>()
  const [searched, setSearched] = useState("")
  const library = tab === "library"
  const browsing = library || tab === "discover"
  const reading = useReadingView(library ? "library" : "discover")
  const { topic, kind, unread, item } = reading.view
  const [showDismissed, setShowDismissed] = useState(false)
  const [resultId, setResultId] = useState("")
  const [clip, setClip] = useState<ExcerptInput>()
  const [selected, select] = useState<string>()
  const questions = useCall<QuestionSummary[]>("research_questions")
  // A comparison survives tab changes. Drop a deleted question and refresh edited evidence.
  const current = questions.data?.find(q => q.id === comparison?.id)
  const updated = useCall<Question>(current && current.updatedAt !== comparison?.updatedAt ? "research_question" : null, { id: current?.id })
  useEffect(() => {
    if (comparison && questions.data && !current) setComparison(undefined)
    else if (updated.data && updated.data.id === current?.id) setComparison(updated.data)
  }, [comparison, questions.data, current, updated.data])
  const recent = questions.data?.find(q => q.id === selected) ?? questions.data?.[0]
  const [filter, setFilter] = useState("")
  const [collection, setCollection] = useState("all")
  const [length, setLength] = useState(STEP)
  const desk = useReadingTabs()
  const { opened, open: setOpened } = desk
  const height = useRef(0)
  const [step, setStep] = useState("")
  const action = useAction()
  const guided = enabled && !!agent
  const lookup = needsLookup(query)
  const text = query.trim()
  const picks = review ?? []
  const other = results?.filter(p => !picks.some(r => r.id === p.id)) ?? []
  const missing = picks.filter(p => byId.get(p.id)?.ref !== p.ref)
  const about = (ids: string[]) => topics.filter(t => ids.includes(t.id)).map(t => t.name).join(", ")
  // A paper without a topic is only shown when it is close to the library.
  const forYou = topic === FOR_YOU
  const profile = forYou && !library ? questions.data?.find(q => q.id === focus) : undefined
  const ratings = useCall<Record<string, { score: number; title: string; vote: number }>>(
    profile ? "research_recommendations" : null, { id: profile?.id })
  const excludedCount = Object.values(ratings.data ?? {}).filter(r => r.vote < 0).length
  const hiddenCount = [...latest?.papers ?? [], ...latest?.posts ?? []].filter(p => reading.dismissed(p.id)).length
  const everything = [...kind === "blogs" ? [] : latest?.papers ?? [], ...kind === "papers" ? [] : latest?.posts ?? []]
    .filter(p => reading.dismissed(p.id) === showDismissed)
  const feed = profile ? everything.map(row => ({ ...row, near: ratings.data?.[row.id] }))
    .filter(row => row.near && (row.near.vote < 0) === excluded)
    .sort((a,b) => b.near!.score - a.near!.score)
    : forYou ? everything.filter(row => row.near && !("ref" in row ? mine(row) : mineToo(row))).sort((a, b) => b.near!.score - a.near!.score)
    : everything.filter(row => topic ? row.topics.includes(topic) : showDismissed || row.topics.length).sort((a, b) => b.published.localeCompare(a.published))
  const terms = searched.toLowerCase().split(/\s+/).filter(Boolean)
  const matches = results && !needsLookup(searched) ? latest?.posts.filter(p => terms.every(word => [p.title, p.summary, p.source].join(" ").toLowerCase().includes(word))) ?? [] : []
  const visible = [...saved, ...posts].sort((a, b) => b.savedAt.localeCompare(a.savedAt))
    .filter(p => collection === "all" || (collection === "notes" ? !!p.notes.trim() : "hasPage" in p ? p.hasPage : p.hasText || p.hasPdf))
    .filter(p => (!unread || !p.read) && (!topic || p.topics.includes(topic)) && [p.title, p.source, ...("ref" in p ? [...p.authors, p.abstract] : [p.summary]), p.id, p.notes].join(" ").toLowerCase().includes(filter.trim().toLowerCase()))

  // Match only metadata already on this device. Never propose private notes,
  // case data, or questions for a search that could go to a public index.
  function searchTerms(scope: SearchLog["scope"]) {
    if (scope === "library") return [...saved, ...posts].flatMap(p => [p.title, p.id, p.source])
    return [
      ...results ? [searched] : [],
      ...topics.map(t => t.name), ...examples.flatMap(([title, id]) => [title, id]),
      ...[...results ?? [], ...saved, ...feed].flatMap(p => "ref" in p ? [p.title, p.id, ...p.authors] : [p.title, p.source]),
    ]
  }

  // The reader survives navigation. An earlier handoff must not seed the next project's agent request.
  useLayoutEffect(() => {
    if (inProject.current === project) return
    inProject.current = project
    setLinkingCase(false)
    last.current = undefined
    setProposal(undefined)
    setGuidedProject(undefined)
    setGoal("")
    setQuery("")
    setResults(undefined)
    setReview(undefined)
    setRequest(undefined)
    action.clear()
  }, [project, action.clear])

  useEffect(() => {
    if (!intent || intent === last.current || action.going || (intent.paperId && !data)) return
    if (opened) {
      if (intent.back.startsWith("#/home")) desk.browse()
      return
    }
    last.current = intent
    resetAgent()
    setProposal(undefined)
    if (intent.paperId) {
      const item = data?.find(p => p.id === intent.paperId)
      if (item) { setOpened(item); return }
    }
    if (intent.linkCase && intent.caseId) {
      setGuidedProject(undefined)
      setQuery("")
      setGoal("")
      setResults(undefined)
      setReview(undefined)
      setTab("questions")
      setLinkingCase(true)
      return
    }
    const deep = prefs.researchTab === "deep"
    setTab(deep ? "deep" : "discover")
    if (deep) setStudying(true)
    setGuidedProject(intent.guided ? project : undefined)
    setQuery(intent.keywords)
    setGoal(intent.question)
    setResults(undefined)
    setReview(undefined)
    action.clear()
  }, [intent, action.going, action.clear, opened, data, project, prefs.researchTab, resetAgent])

  function study(next: StudyRequest) {
    setRequest(next)
    setStudying(true)
    setTab("deep")
    setProposal(undefined)
    window.scrollTo(0, 0)
  }

  useEffect(() => {
    if (page !== "research" || detail !== "arxiv" || !/^\d{4}\.\d{4,5}(v[1-9]\d{0,3})?$/.test(reportId ?? "") || action.going) return
    // A local library selection only seeds the form. No public lookup or agent call until submission.
    desk.browse()
    setGuidedProject(undefined)
    setProposal(undefined)
    setGoal("")
    setQuery(reportId)
    setResults(undefined)
    setReview(undefined)
    setTab("discover")
    action.clear()
    location.replace(at("research"))
  }, [page, detail, reportId, action.going, action.clear])

  useEffect(() => {
    if (page !== "research" || !reportId || (detail !== "paper" && detail !== "post")) return
    const entries = detail === "paper" ? data : savedPosts
    if (!entries && !(detail === "paper" ? problem : postsProblem)) return
    // Resolve locally only. Other open documents and unsaved notes stay in their tabs.
    const source = entries?.find(row => row.id === reportId)
    if (source && "hasPage" in source && !source.hasPage) {
      height.current = window.scrollY
      setOpened(source, { kind: "post", sourceId: source.id, title: source.title, mode: "summary",
        url: source.url, quote: source.summary, section: "Summary", page: null, context: "" })
    } else if (source) open(source)
    else toast.error("This source is no longer available in the local library.")
    location.replace(at("research"))
  }, [page, detail, reportId, data, savedPosts, problem, postsProblem])

  useEffect(() => {
    if (page !== "research" || detail !== "deep") return
    // Open the existing tab, preserving any draft or report already in this desk.
    if (opened) desk.browse()
    setStudying(true)
    setTab("deep")
    location.replace(at("research"))
  }, [page, detail, opened])

  useEffect(() => {
    if (page !== "research" || !reportId || (detail !== "report" && detail !== "question")) return
    if (opened) {
      toast.info("Return from the reader to open the selected " + detail + ".")
      return
    }
    if (detail === "question") {
      questions.reload()
      showQuestion(reportId)
    } else study({ reportId })
    // Consume the link once. Back from a paper or a tab switch must not reopen the report.
    location.replace(at("research"))
  }, [page, detail, reportId, opened])

  // The list is where it was when a paper is closed again.
  useLayoutEffect(() => { window.scrollTo(0, opened ? 0 : height.current) }, [opened])

  function run(label: string, work: () => Promise<void>) {
    setStep(label)
    void action.run(work)
  }
  function search() {
    run(lookup ? "Looking up this paper…" : "Searching recent papers…", async () => {
      setResults(undefined)
      setReview(undefined)
      const rows = lookup ? [await call<Paper>("lookup_paper", { identifier: text.replace(/^(?:www\.)?arxiv\.org\//i, "https://arxiv.org/") })] : await call<Paper[]>("search_papers", { query: text })
      if (inProject.current !== project) return
      setResultId("")
      setResults(rows)
      setSearched(text)
      if (!rows.length || !guided) return
      setStep("Reviewing abstracts with your agent…")
      const suggestions = await ask<Paper[]>("recommend_papers", {
        topic: goal.trim() || (lookup ? "Practical uses in agent evaluation and post-training" : text),
        refs: rows.map(p => p.ref),
      })
      if (inProject.current === project) setReview(suggestions)
    })
  }
  function changed() {
    reload()
    reloadPosts()
    reloadLatest() // what is close to the library depends on what is in it
  }
  async function save(rows: Paper[]) {
    await call("save_papers", { refs: rows.map(p => p.ref) })
    changed()
    toast.success(rows.length === 1 ? "Saved to library" : `Saved ${rows.length} papers`)
  }
  async function savePost(post: Post) {
    await call("save_post", { id: post.id })
    changed()
    toast.success("Saved to library")
  }
  function refresh(source?: string) {
    run(source ? "Refreshing " + source + "…" : "Reading the blogs and today’s papers…", async () => {
      const next = await call<ReadingList>("refresh_reading_list", { source })
      if (source && !next.failed.includes(source)) toast.success("Updated " + source)
      reloadLatest()
      ratings.reload()
    })
  }
  function open(row: Paper | Post) {
    height.current = window.scrollY
    setOpened(!("ref" in row) || byId.get(row.id) || row.guide ? row : mine(row) ?? row)
  }
  function localSource(excerpt: ExcerptInput) {
    const row = excerpt.kind === "paper"
      ? byId.get(excerpt.sourceId) ?? [...latest?.papers ?? [], ...results ?? []].find(p => p.id === excerpt.sourceId)
      : [...posts, ...latest?.posts ?? []].find(p => p.id === excerpt.sourceId)
    if (!row || row.title !== excerpt.title || (excerpt.kind === "post" && (!("url" in row) || row.url !== excerpt.url))) return
    if (excerpt.mode === "abstract" || excerpt.mode === "summary") {
      const text = "ref" in row ? row.abstract : row.summary
      if (!text.replace(/\s+/g, " ").includes(excerpt.quote.replace(/\s+/g, " "))) return
    }
    return row
  }
  function startStudy(topic: string, id: string, excerpts: ExcerptInput[]) {
    // Re-resolve public records locally. Never turn the selected passage or a note into agent input.
    const refs = new Set<string>(), seen = new Set<string>()
    for (const excerpt of excerpts) {
      const row = localSource(excerpt)
      seen.add(excerpt.sourceId)
      if (row && "ref" in row) refs.add(row.ref)
      else if (row && mineToo(row) && row.summary.trim().length >= 12) refs.add("post:" + row.id)
    }
    study({ topic, id, refs: [...refs].slice(0, 8), missing: seen.size - Math.min(refs.size, 8) })
  }
  function openSource(excerpt: ExcerptInput) {
    const row = localSource(excerpt)
    if (!row) {
      toast.error("This version is no longer available here. The saved excerpt is still here.")
      return
    }
    height.current = window.scrollY
    setOpened(row, excerpt)
  }
  // Carry the location in memory only. A retained reader can already have other tabs open.
  useEffect(() => {
    if (!passage || page !== "research") return
    const loading = passage.kind === "paper" ? !data && !problem : !savedPosts && !postsProblem
    if (!localSource(passage) && (loading || (!latest && !listProblem))) return
    openSource(passage)
    consumed()
  }, [passage, page, data, problem, savedPosts, postsProblem, latest, listProblem, consumed])
  function showQuestion(id: string) {
    select(id)
    setTab("questions")
    window.scrollTo(0, 0)
  }
  const searching = !library && !!results
  const groups: SourceGroup[] = library ? [{ rows: visible }] : !results ? [{ rows: feed.slice(0, Math.max(length, feed.findIndex(row => row.id === item) + 1)) }] : [
    { name: "Agent picks", rows: picks, action: missing.length ? <Button size="sm" variant="outline" disabled={action.going} onClick={() => run("Saving picks…", () => save(missing))}>Save picks</Button> : null },
    { name: picks.length ? "Other results" : "Search results", rows: other },
    { name: "Blog posts", rows: matches },
  ].filter(group => group.rows.length)
  const hasLibrary = saved.length + posts.length > 0
  const showFeed = !library && !searching && !!latest?.updatedAt
  const activeList = library ? hasLibrary : searching || showFeed
  const filterTopic = (next: string) => { reading.update({ topic: next, item: "" }); setLength(STEP) }
  const searchForm = (
      <form className="grid min-w-0 gap-1.5" onSubmit={e => { e.preventDefault(); if (text && !action.going && (!enabled || agent)) search() }}>
        <div className="flex flex-wrap justify-between gap-2">
          <Input ref={searchField} type="search" size="sm" className="min-w-40 flex-1 max-sm:basis-full" autoComplete="off" aria-label="Paper search" aria-describedby="paper-search-help" maxLength={180}
            suggestions={() => searchTerms("public")}
            placeholder="Keywords, arXiv ID or link" value={query} disabled={action.going} onChange={e => setQuery(e.target.value)} />
          {!windows && <div className="flex min-w-0 max-w-full items-center gap-1">
            {enabled && <AgentFields label="Research" task={task} disabled={action.going} />}
            <Button type="button" size={enabled ? "icon-sm" : "sm"} variant="ghost" aria-pressed={enabled} aria-label="Use agent"
              title={enabled ? "Turn off agent reviews" : "Use agent"} disabled={action.going}
              onClick={() => { resetAgent(); setGuidedProject(enabled ? undefined : project) }}>
              {enabled ? <X aria-hidden="true" /> : <><Bot aria-hidden="true" />Use agent</>}
            </Button>
          </div>}
          <Button type="submit" size="sm" disabled={!text || action.going || enabled && !agent}>
            <Search aria-hidden="true" />{guided ? lookup ? "Find & review" : "Search & review" : lookup ? "Look up" : "Search"}
          </Button>
        </div>
        <p id="paper-search-help" className="text-xs leading-5 text-muted-foreground">Search sends {lookup ? "only the paper ID" : "keywords"} to arXiv, or to Hugging Face Papers if unavailable. {windows && "Use WSL 2 for agent reviews. "}
          <a href={at("tools", "zotero", "agent")} className="underline underline-offset-2 focus-ring">Browse Zotero</a></p>
        {enabled && <div className="grid min-w-0 gap-3 border-y border-border py-4 text-xm">
          <ResearchNotice local={agent?.local} />
          <label htmlFor="research-goal" className="text-xm font-medium">Research question <span className="font-normal text-muted-foreground">· Optional, shared with your agent</span></label>
          <div className="flex flex-wrap gap-2">
            <Input size="sm" id="research-goal" className="min-w-44 flex-1" maxLength={500} value={goal} disabled={action.going}
              placeholder="What change could improve task success at a fixed cost?" onChange={e => setGoal(e.target.value)} />
            <Button size="sm" type="button" variant="outline" disabled={action.going || !agent || !goal.trim()} onClick={() => run("Asking for keywords…", async () => {
              const keywords = await ask<string>("paper_query", { topic: goal.trim() })
              if (inProject.current !== project) return
              setQuery(keywords)
              toast.success("Check the keywords before searching")
            })}>Suggest keywords</Button>
          </div>
          <p className="text-xs text-muted-foreground">Check the keywords before searching. Your agent can suggest a test for up to four papers.</p>
        </div>}
      </form>
  )
  const welcome = !activeList && !library && latest && !action.going && <div className="mx-auto grid w-full max-w-2xl gap-7 px-5 py-8 sm:py-12">
    <section className="grid justify-items-start gap-3">
      <Inbox className="size-6 text-muted-foreground" />
      <h2 className="text-lg font-semibold tracking-tight">Your research inbox</h2>
      <p className="max-w-[56ch] text-sm leading-6 text-muted-foreground">Read recent papers from Hugging Face and posts from {latest.blogs} engineering blogs. Refresh when you want new articles.</p>
      <Button size="sm" onClick={() => refresh()}><RefreshCw />Load latest</Button>
    </section>
    <section className="min-w-0 border-t border-border pt-5">
      <SectionHeader inlineDescription title="Starting points" description="Choose a paper to fill in its arXiv ID." />
      <ul className="@container mt-2">
        {examples.map(([title, id, reason]) => <li key={id}>
          <button className="group flex w-full items-center gap-3 rounded-sm py-2.5 text-left focus-ring hover:bg-control-hover" onClick={() => { setQuery(id); setGoal(""); action.clear(); searchField.current?.focus() }}>
            <span className="grid min-w-0 flex-1 gap-y-0.5 text-xm @[36rem]:grid-cols-[16rem_minmax(0,1fr)]"><span className="font-medium group-hover:underline">{title}</span><span className="text-muted-foreground">{reason}</span></span>
            <span className="text-xs text-muted-foreground tabular-nums">{id}</span>
          </button>
        </li>)}
      </ul>
    </section>
  </div>
  return <InvestigateReading.Provider value={next => {
    if (opened) {
      height.current = 0
      desk.browse()
    }
    study(next)
  }}>
  {!!desk.tabs.length && <ReadingDesk desk={desk} render={({ id, source, anchor }, tabClose) => {
    const common = { project, anchor, tabClose, refresh: changed, back: () => desk.close(id), onClip: setClip }
    return "ref" in source ? <Reader {...common} paper={source} saved={byId.get(source.id)} save={save} />
      : <PostReader {...common} post={source} saved={mineToo(source)} save={savePost} />
  }} />}
  {linkingCase && project && intent?.caseId && <CaseQuestion key={project + intent.caseId} project={project} source={intent.caseId}
    questions={questions.data ?? []} initial={intent.question} close={() => setLinkingCase(false)}
    done={id => { setCaseVersion(value => value + 1); setLinkingCase(false); questions.reload(); showQuestion(id) }} />}
  {clip && <ClipDialog excerpt={clip} questions={questions.data ?? []} selected={selected} close={() => setClip(undefined)} saved={id => {
    setClip(undefined)
    select(id)
    questions.reload()
    toast.success("Evidence saved", !opened ? { action: { label: "Open question", onClick: () => showQuestion(id) } } : undefined)
  }} />}
  <Activity mode={opened ? "hidden" : "visible"}>
  <Tabs data-pane="full" value={tab} onValueChange={next => {
    setTab(next)
    if (next === "deep") setStudying(true)
    if (next === "compare") setComparing(true)
    if (next === "questions") questions.reload()
    action.clear()
    window.scrollTo(0, 0)
  }} className={cn("research-desk min-w-0 gap-0", browsing && activeList && "h-[calc(100dvh-var(--bar-height))] min-h-[33rem]")}>
    <PageHeader title="Research" className="shrink-0 items-center gap-y-1 border-b border-border px-4 py-3 sm:px-6 [&>div:first-child]:basis-auto" actions={<>
      <TabsList aria-label="Research" className="max-w-full flex-wrap gap-0.5">
        <TabsTrigger value="discover">Inbox</TabsTrigger>
        <TabsTrigger value="library">Library · {saved.length + posts.length}</TabsTrigger>
        <TabsTrigger value="questions">Questions{questions.data?.length ? " · " + questions.data.length : ""}</TabsTrigger>
        <TabsTrigger value="compare">Search &amp; compare</TabsTrigger>
        <TabsTrigger value="deep">Deep research</TabsTrigger>
      </TabsList>
      <ProjectResearch project={project} openSource={openSource} />
      <ReadingReuse project={project} />
      {intent && <Button variant="ghost" size="sm" asChild><a href={intent.back}>Return to {intent.back.startsWith("#/home") ? "Home" : intent.back.startsWith("#/eval") ? "case" : "cycle"}</a></Button>}
    </>} />
    {browsing && <TabsContent key={tab} value={tab} className="flex min-h-0 min-w-0 flex-col">
      <div className={cn(!proposal && !action.going && !action.problem && "source-filters", "grid shrink-0 gap-2 overflow-y-auto border-b border-border px-4 py-3 sm:px-6", activeList ? "max-h-[44%]" : "mx-auto w-full max-w-2xl border-none sm:pt-7")}>
        {intent?.caseId && !intent.linkCase && <div className="flex flex-wrap items-center gap-2 text-xs text-muted-foreground">
          <Button size="xs" variant="outline" onClick={() => setLinkingCase(true)}>Research this case</Button>
          <span>Private case data stays out of the search.</span>
        </div>}
        {intent?.question && !intent.linkCase && !enabled && <p className="text-xm text-muted-foreground">{intent.question}</p>}
        <ProblemNote problem={trace.problem ?? problem ?? postsProblem ?? reading.problem ?? action.problem ?? listProblem} />
        {proposal && trace.data && project && (trace.data.changeKind
          ? <p className="text-xm">This case has a plan. <a className="underline" href={at("eval", trace.data.id, "plan")}>Edit the plan</a> to choose a saved paper.</p>
          : <ChangePlan project={project} trace={trace.data} close={() => setProposal(undefined)} reload={() => go("eval", trace.data!.id)}
              suggestion={{ kind: "prompt", note: proposal.guide?.experiment ?? "", target: "", metric: "correctness", paper: { id: proposal.id, title: proposal.title } }} />)}
        {!library ? searchForm : hasLibrary && <div className="flex flex-wrap items-center gap-3">
          <Input size="sm" type="search" aria-label="Search library" className="min-w-40 flex-1" value={filter} onChange={e => setFilter(e.target.value)}
            suggestions={() => visible.flatMap(p => [p.title, p.id, p.source, ..."ref" in p ? p.authors : [],
              ...wordSuggestions("ref" in p ? p.abstract : p.summary, filter), ...wordSuggestions(p.notes, filter)])}
            placeholder="Search titles, authors, summaries and notes" />
          <SegmentedControl aria-label="Library collection" value={collection} onValueChange={setCollection}>
            <SegmentedControlItem value="all">All</SegmentedControlItem>
            <SegmentedControlItem value="notes">With notes</SegmentedControlItem>
            <SegmentedControlItem value="offline">Offline</SegmentedControlItem>
          </SegmentedControl>
          <label className="flex items-center gap-2 text-xm"><input type="checkbox" checked={unread} onChange={e => reading.update({ unread: e.target.checked, item: "" })} />Unread only</label>
        </div>}
        {action.going && <p className="text-xm text-muted-foreground" role="status">{step}</p>}
        {searching && <div className="flex flex-wrap items-center justify-between gap-2 text-xm text-muted-foreground">
          <span className="[overflow-wrap:anywhere]">{count(results!.length, "result")} for “{searched}”</span>
          <Button size="xs" variant="ghost" disabled={action.going} onClick={() => { setResults(undefined); setReview(undefined); action.clear(); setGoal(""); setQuery("") }}>Clear results</Button>
        </div>}
        {searching && review && !picks.length && <p className="text-xm text-muted-foreground">Your agent found no strong match. The original results are below.</p>}
        {activeList && !searching && <Topics topics={topics} value={topic} onChange={filterTopic} forYou={!library && !showDismissed} />}
        {!library && forYou && showFeed && !!questions.data?.length && <div className="flex min-w-0 flex-wrap items-center gap-2 text-xs">
          <label htmlFor="reading-profile">Recommend for</label>
          <select id="reading-profile" className="h-7 min-w-0 max-w-full flex-1 truncate rounded-md border border-input bg-background px-2"
            value={profile?.id ?? ""} onChange={e => { setFocus(e.target.value); setExcluded(false); setLength(STEP) }}>
            <option value="">My library</option>
            {questions.data.map(q => <option key={q.id} value={q.id}>{q.topic}</option>)}
          </select>
          {profile && <Button size="xs" variant="link" onClick={() => showQuestion(profile.id)}>Open question</Button>}
          {profile && (excluded || !!excludedCount) && <Button size="xs" variant="ghost" onClick={() => {
            setExcluded(!excluded); reading.update({ kind: "all", item: "" })
          }}>{excluded ? "Back to recommendations" : "Excluded · " + excludedCount}</Button>}
          <ProblemNote problem={ratings.problem} />
        </div>}
        {!library && recent && !(profile && showFeed) && <button type="button" className="flex min-w-0 max-w-full items-center gap-1 justify-self-start rounded-sm text-xs text-muted-foreground focus-ring hover:text-foreground" onClick={() => showQuestion(recent.id)}>
          <span className="shrink-0">Continue question</span><ChevronRight className="size-3.5 shrink-0" /><span className="truncate font-medium text-foreground">{recent.topic}</span>
        </button>}
      </div>
      {welcome}
      {library && !hasLibrary && data && <div className="mx-auto grid w-full max-w-2xl justify-items-start gap-2 px-5 py-8">
        <SectionHeader title="Nothing saved" description="Save papers and posts from Inbox. All projects on this computer share your library." />
        <Button variant="link" onClick={() => setTab("discover")}>Find papers and posts</Button>
      </div>}
      {activeList && reading.ready && <ResearchBrowser key={searching ? "results" : tab} project={project} groups={groups} disabled={action.going} library={library}
        item={searching ? resultId : item} select={id => searching ? setResultId(id) : reading.update({ item: id })}
        topics={about} forYou={showFeed && forYou} mine={source => "ref" in source ? mine(source) : mineToo(source)}
        open={open} clip={setClip} save={source => run("Saving…", () => "ref" in source ? save([source]) : savePost(source))}
        ratings={ratings.data} rate={profile && showFeed ? (source, vote) => run("Updating recommendations…", async () => {
          await call("rate_research_source", { id: profile.id, source, vote })
          if (excluded && excludedCount === 1) setExcluded(false)
          ratings.reload()
        }) : undefined}
        plan={project && intent?.caseId ? setProposal : undefined}
        add={row => run("Adding source…", async () => {
          const source = await call<StudySource>("research_source", { ref: "ref" in row ? row.ref : "post:" + row.id })
          study({ source, from: library ? "Library" : "Inbox" })
        })}
        dismiss={showFeed ? id => run("Updating inbox…", () => reading.dismiss(id, !showDismissed)) : undefined} dismissed={showDismissed}
        controls={showFeed && latest && <div className="grid shrink-0 gap-1.5 border-b border-border px-4 py-2">
          <div className="flex flex-wrap items-center justify-between gap-1">
            <SegmentedControl aria-label="Show" value={kind} onValueChange={next => { reading.update({ kind: next, item: "" }); setLength(STEP) }}>
              <SegmentedControlItem value="all">All</SegmentedControlItem>
              <SegmentedControlItem value="papers">Papers</SegmentedControlItem>
              <SegmentedControlItem value="blogs">Blogs</SegmentedControlItem>
            </SegmentedControl>
            <div className="flex items-center">
              <Button size="icon-sm" variant="ghost" aria-label="Refresh" title="Refresh all sources" disabled={action.going} onClick={() => refresh()}><RefreshCw /></Button>
              <DropdownMenu>
                <DropdownMenuTrigger asChild>
                  <Button size="icon-sm" variant="ghost" aria-label="Refresh one source" title="Refresh one source" disabled={action.going}><ChevronDown /></Button>
                </DropdownMenuTrigger>
                <DropdownMenuContent align="end" className="max-h-72">
                  {latest.sources.map(name => <DropdownMenuItem key={name} onSelect={() => refresh(name)}>{name}</DropdownMenuItem>)}
                </DropdownMenuContent>
              </DropdownMenu>
            </div>
          </div>
          <div className="flex flex-wrap items-center justify-between gap-1 text-xs text-muted-foreground">
            <span>All feeds · {ago(latest.updatedAt!)}</span>
            {(hiddenCount > 0 || showDismissed) && <Button size="xs" variant="ghost" aria-pressed={showDismissed} onClick={() => {
              setShowDismissed(!showDismissed); reading.update({ kind: "all", topic: "", item: "" }); setLength(STEP)
            }}><Archive />{showDismissed ? "Back to inbox" : "Dismissed · " + hiddenCount}</Button>}
          </div>
          {latest.failed.length > 0 && <p className="max-h-14 overflow-y-auto text-xs leading-5 text-muted-foreground">No answer from {latest.failed.join(", ")}. Earlier entries stay in the list.</p>}
        </div>}
        more={<>
          {!groups.some(group => group.rows.length) && <p className="p-4 text-xm leading-relaxed text-muted-foreground">{library ? "Nothing in the library matches your filters."
            : searching ? "No matches. Try fewer keywords or paste an arXiv ID." : showDismissed ? "No dismissed items match." : !forYou ? "No articles match these filters."
            : profile ? !ratings.data ? "Comparing sources…" : excluded ? "No excluded sources." : "No matches for this question yet. Try another topic or add evidence."
            : hasLibrary ? "Nothing new is close to your library yet." : "Save papers and posts that interest you. New ones close to them then appear here. The comparison runs on this computer."}</p>}
          {library && !visible.length && <Button size="sm" variant="outline" className="mx-4 mb-4" onClick={() => {
            setCollection("all"); setFilter(""); reading.update({ unread: false, topic: "", item: "" })
          }}>Clear library filters</Button>}
          {showFeed && !feed.length && (topic || kind !== "all") && <Button size="sm" variant="outline" className="mx-4 mb-4" onClick={() => {
            reading.update({ topic: "", kind: "all", item: "" }); setLength(STEP)
          }}>Clear filters</Button>}
          {showFeed && feed.length > groups[0].rows.length && <Button size="sm" variant="outline" className="m-4" onClick={() => setLength(groups[0].rows.length + STEP)}>Show more</Button>}
        </>} />}
    </TabsContent>}
    {comparing && <TabsContent value="compare" forceMount className="mx-auto w-full min-w-0 max-w-6xl p-4 data-[state=inactive]:hidden sm:p-6">
      <Activity mode={tab === "compare" ? "visible" : "hidden"}>
        <Suspense fallback={<p role="status">Opening search…</p>}>
          <Compare key={comparison?.id ?? "all"} papers={saved} posts={posts} question={comparison} save={setClip} open={openSource} clear={() => setComparison(undefined)} />
        </Suspense>
      </Activity>
    </TabsContent>}
    <TabsContent value="questions" className="mx-auto w-full max-w-6xl p-4 sm:p-6">
      <ProblemNote problem={questions.problem} />
      {questions.data && <QuestionWorkspace key={caseVersion} questions={questions.data} selected={selected} select={select} reload={questions.reload}
        compare={question => { setComparison(question); setComparing(true); setTab("compare"); window.scrollTo(0, 0) }}
        recommendations={id => {
          setFocus(id); setExcluded(false); setLength(STEP); setTab("discover"); setResults(undefined); setReview(undefined); setShowDismissed(false)
          reading.update({ topic: FOR_YOU, kind: "all", item: "" }); ratings.reload()
        }}
        project={project} openSource={openSource} openReport={id => study({ reportId: id })}
        startStudy={startStudy} read={() => { setTab("discover"); setResults(undefined); setReview(undefined); setShowDismissed(false) }} />}
    </TabsContent>
    {studying && <TabsContent value="deep" forceMount className="mx-auto w-full min-w-0 max-w-3xl p-4 data-[state=inactive]:hidden sm:p-6">
      <Activity mode={tab === "deep" ? "visible" : "hidden"}>
        <Suspense fallback={<p role="status" className="text-xm text-muted-foreground">Opening research…</p>}>
          <DeepResearch key={JSON.stringify([project, intent?.caseId, intent?.question, intent?.keywords])} project={project} caseId={intent?.caseId}
            searchTerms={searchTerms} request={request} consumed={() => setRequest(undefined)} questionsChanged={questions.reload} showQuestion={showQuestion}
            openPaper={paper => { height.current = window.scrollY; setOpened(paper) }}
            question={intent?.linkCase ? "" : intent?.question ?? ""} keywords={intent?.keywords ?? ""} papers={saved} refresh={changed} />
        </Suspense>
      </Activity>
    </TabsContent>}
  </Tabs>
  </Activity>
  </InvestigateReading.Provider>
}
