import "@/styles/bilingual.css"
import { useEffect, useEffectEvent, useLayoutEffect, useMemo, useRef, useState, type RefObject } from "react"
import { ChevronLeft, ChevronRight, Languages, RefreshCw, X } from "lucide-react"
import { Problem, useAction } from "@/api"
import { Button } from "@/components/ui/button"
import { CopyButton } from "@/components/ui/copy-button"
import { SegmentedControl, SegmentedControlItem } from "@/components/ui/segmented-control"
import { AgentFields, type useTaskAgent } from "@/parts/agent-switcher"
import { captureExcerpt, type ExcerptInput } from "@/parts/excerpt"
import { activePane } from "@/parts/reading-desk"
import type { Paper, Post } from "@/parts/research"
import { ReadingProblem } from "@/parts/reading-problem"

type Props = {
  source: Paper | Post
  container: RefObject<HTMLElement | null>
  mode: ExcerptInput["mode"]
  task: ReturnType<typeof useTaskAgent>
  open: boolean
  close: () => void
  excerpt?: ExcerptInput
}
type Passage = { text: string; literals: Element[]; page?: number | null }
type Translation = { text: string; by: string }

export function BilingualButton({ open, toggle }: { open: boolean; toggle: () => void }) {
  return <Button variant="ghost" size="icon-sm" aria-label="Bilingual reading" title="Bilingual reading"
    aria-pressed={open} onMouseDown={event => event.preventDefault()} onClick={toggle}><Languages /></Button>
}

// Keep typeset formulae and inline code on this computer. The model gets a numbered
// placeholder in each position. Only local, already sanitized math is typeset below.
function paragraph(block: HTMLElement, range?: Range): Passage {
  const literals: Element[] = []
  function read(node: Node): string {
    if (range && !range.intersectsNode(node)) return ""
    if (node.nodeType === Node.TEXT_NODE) {
      const text = node.textContent ?? ""
      return text.slice(node === range?.startContainer ? range.startOffset : 0, node === range?.endContainer ? range.endOffset : undefined)
    }
    if (!(node instanceof Element) || node.matches("[hidden], [aria-hidden=true], script, style")) return ""
    if (node.matches("br")) return "\n"
    if (node.matches("math, code, sub, sup") && (!range || (!node.contains(range.startContainer) && !node.contains(range.endContainer)))) {
      return "⟦" + literals.push(node) + "⟧"
    }
    return Array.from(node.childNodes, read).join("")
  }
  if (block.textContent?.includes("⟦")) return { text: (range?.toString() ?? block.innerText).trim(), literals: [] }
  const text = read(block).trim()
  return { text, literals }
}

const tokens = /⟦(\d+)⟧/g
function plain({ text, literals }: Passage) {
  return text.replace(tokens, (label, index) => {
    const node = literals[Number(index) - 1]
    return node?.closest(".reading-math")?.getAttribute("title") ?? node?.textContent ?? label
  })
}

function Typeset({ text, literals }: Passage) {
  if (!literals.length) return text
  return text.split(tokens).map((chunk, i) => {
    if (i % 2 === 0) return chunk
    const node = literals[Number(chunk) - 1]
    if (node.localName !== "math") {
      const Tag = node.localName as "code" | "sub" | "sup"
      return <Tag key={i}>{node.textContent}</Tag>
    }
    return <span key={i} className="reading-math" ref={target => {
      if (!target) return
      const copy = node.cloneNode(true) as Element
      copy.removeAttribute("id")
      for (const el of copy.querySelectorAll("[id]")) el.removeAttribute("id")
      target.replaceChildren(copy)
    }} />
  })
}

function paragraphs(root: HTMLElement, mode: Props["mode"]) {
  if (mode === "abstract" || mode === "summary") return [root]
  const body = root.querySelector(mode === "post" ? ".post" : "[data-reading-text]")
  if (!body) return []
  return Array.from(body.querySelectorAll<HTMLElement>("p, figcaption, li:not(:has(p,li)), blockquote:not(:has(p))"))
    .filter(el => el.getClientRects().length && el.textContent?.trim())
}

export function BilingualPanel({ source, mode, container, task, open, close, excerpt }: Props) {
  const [blocks, setBlocks] = useState<HTMLElement[]>([])
  const [index, setIndex] = useState(-1)
  const [selection, setSelection] = useState<Passage>()
  const [target, setTarget] = useState<string>()
  const [pairs, setPairs] = useState(new Map<string, Translation>())
  const log = useRef<HTMLDivElement>(null)
  const picker = useRef<HTMLButtonElement>(null)
  const result = useRef<HTMLElement>(null)
  const { run, going, problem, clear } = useAction()
  const block = blocks[index]
  const passage = useMemo(() => open ? selection ?? (block && paragraph(block)) : undefined, [open, selection, block])
  const language = target ?? "en"
  const key = passage && JSON.stringify([language, passage.text, plain(passage)])
  const pair = key ? pairs.get(key) : undefined

  const readSelection = useEffectEvent((available: HTMLElement[]) => {
    const picked = captureExcerpt(container.current, source, mode)
    if (!picked) return false
    const range = document.getSelection()!.getRangeAt(0)
    const i = available.findIndex(el => el.contains(range.startContainer))
    setIndex(i)
    const whole = available[i]
    const inside = whole && whole.contains(range.endContainer)
    const full = inside && whole.textContent?.trim() === range.toString().trim()
    const clipped = inside && !full ? paragraph(whole, range) : undefined
    if (full) setSelection(undefined)
    else setSelection(clipped?.literals.length ? clipped : { text: picked.quote, page: picked.page, literals: [] })
    clear()
    return true
  })

  const start = useEffectEvent((root: HTMLElement, available: HTMLElement[]) => {
    setBlocks(available)
    if (readSelection(available)) return
    if (mode === "pdf") {
      if (!selection && excerpt?.page) setSelection({ text: excerpt.quote, literals: [], page: excerpt.page })
      return
    }
    const top = root.querySelector(".reading-scroll")?.getBoundingClientRect().top ?? 0
    const first = available.findIndex(el => el.getBoundingClientRect().bottom > top + 20)
    if (block === available[index] && block && block.getBoundingClientRect().bottom > top && block.getBoundingClientRect().top < innerHeight) return
    setIndex(first < 0 ? available.length - 1 : first)
    setSelection(undefined)
    clear()
  })

  useLayoutEffect(() => {
    const root = container.current
    if (!open || !root) return
    // The downloaded article may appear after its toolbar.
    const observer = new MutationObserver(scan)
    function scan() {
      if (!root) return
      const available = mode === "pdf" ? [] : paragraphs(root, mode)
      if (available.length || mode === "pdf") {
        observer.disconnect()
        start(root, available)
      }
    }
    observer.observe(root, { childList: true, subtree: true })
    scan()
    return () => observer.disconnect()
  }, [open, container, mode])

  const dismiss = useEffectEvent(close)
  useEffect(() => {
    if (!open) return
    let timer: ReturnType<typeof setTimeout>
    function changed() {
      clearTimeout(timer)
      if (!going && !document.getSelection()?.isCollapsed) timer = setTimeout(() => readSelection(blocks), 160)
    }
    function escape(event: KeyboardEvent) {
      if (event.key !== "Escape" || !activePane(container.current) || event.defaultPrevented || event.isComposing ||
          document.querySelector('[role="dialog"],[role="alertdialog"],[role="menu"],[role="listbox"]') ||
          event.target instanceof HTMLInputElement) return
      event.preventDefault()
      dismiss()
    }
    document.addEventListener("selectionchange", changed)
    window.addEventListener("keydown", escape)
    return () => {
      clearTimeout(timer)
      document.removeEventListener("selectionchange", changed)
      window.removeEventListener("keydown", escape)
    }
  }, [open, blocks, going, container])

  useLayoutEffect(() => {
    if (!open || !block || selection) return
    block.setAttribute("data-bilingual-current", "")
    return () => block.removeAttribute("data-bilingual-current")
  }, [open, block, selection])

  useLayoutEffect(() => {
    const box = log.current
    if (!box) return
    if (problem) box.scrollTop = box.scrollHeight
    else box.scrollTop = result.current ? result.current.offsetTop - 12 : 0
  }, [key, pair, problem])

  if (!open) return null
  const tooLong = passage && Math.max(plain(passage).length, passage.text.length) > 4000
  const enabled = !!passage?.text && !tooLong && !!task.active && !going

  function move(to: number) {
    const next = blocks[to]
    if (!next) return
    document.getSelection()?.removeAllRanges()
    setSelection(undefined)
    setIndex(to)
    clear()
    next.scrollIntoView({ block: "center" })
  }

  function translate() {
    if (!enabled || !passage || !key) return
    const by = [task.title, task.names.model].filter(Boolean).join(" · ")
    const question = "Translate this passage into " + (language === "zh" ? "Simplified Chinese" : "English") +
      ". Return only the translation. Keep technical terms in their original language alongside the translation. Preserve all numbers, citations, code and equations." +
      (passage.literals.length ? " Copy every placeholder such as ⟦1⟧ exactly once in the original order." : "")
    void run(async () => {
      const { answer } = await task.ask<{ answer: string }>("ask_reading_passage", { quote: passage.text, question, history: [] })
      if (passage.literals.length && answer.match(tokens)?.join() !== passage.text.match(tokens)?.join()) {
        throw new Problem("The agent changed a formula or code marker. Try again or choose another agent.", "agent_reply", null, null)
      }
      setPairs(old => {
        const next = new Map(old)
        if (next.size >= 100 && !next.has(key)) next.delete(next.keys().next().value!)
        return next.set(key, { text: answer, by })
      })
    })
  }

  return <aside aria-label="Bilingual reading" className="reading-assistant bilingual-panel">
    <header className="flex shrink-0 items-center gap-2 border-b px-3 py-2">
      <Languages aria-hidden className="size-4 text-muted-foreground" />
      <h2 className="mr-auto text-sm font-semibold">Bilingual reading</h2>
      <Button variant="ghost" size="icon-sm" aria-label="Close bilingual reading" title="Close bilingual reading" onClick={close}><X /></Button>
    </header>
    <div className="flex min-w-0 flex-wrap items-center justify-between gap-1 px-3 pt-2">
      <div className="flex items-center gap-1 text-xs tabular-nums text-muted-foreground">
        {blocks.length > 1 && <Button variant="ghost" size="icon-xs" aria-label="Previous paragraph" disabled={going || index <= 0} onClick={() => move(index - 1)}><ChevronLeft /></Button>}
        <span>{selection?.page ? "Page " + selection.page : selection ? "Selection" : index < 0 ? "Original" : `${index + 1} / ${blocks.length}`}</span>
        {blocks.length > 1 && <Button variant="ghost" size="icon-xs" aria-label="Next paragraph" disabled={going || index + 1 >= blocks.length} onClick={() => move(index + 1)}><ChevronRight /></Button>}
      </div>
      <SegmentedControl aria-label="Translate into" disabled={going} value={language} onValueChange={value => { clear(); setTarget(value) }}>
        <SegmentedControlItem value="en">English</SegmentedControlItem>
        <SegmentedControlItem value="zh">Chinese</SegmentedControlItem>
      </SegmentedControl>
    </div>
    <div className="assistant-log bilingual-text" ref={log}>
      {!passage ? <p className="text-sm text-muted-foreground">{mode === "pdf" ? "Select text on one PDF page to translate it." : "Select a passage to translate it."}</p> : <>
        {selection && block && <Button variant="ghost" size="xs" className="mb-2" disabled={going} onClick={() => move(index)}>Use full paragraph</Button>}
        <blockquote className="assistant-quote" dir="auto"><Typeset {...passage} /></blockquote>
        {tooLong && <p role="alert" className="mt-3 text-sm text-warning">Select up to 4,000 characters to translate.</p>}
        {pair && <section ref={result} className="mt-4 border-t pt-3" aria-label="Translation" aria-live="polite">
          <div className="mb-2 flex items-center gap-1 text-xs text-muted-foreground">
            <span className="mr-auto truncate">{pair.by}</span>
            <CopyButton label="Copy translation" size="icon-xs" value={() => plain({ ...passage, text: pair.text })} />
          </div>
          <p lang={language === "zh" ? "zh-Hans" : "en"} className="whitespace-pre-wrap"><Typeset {...passage} text={pair.text} /></p>
        </section>}
        {problem && <ReadingProblem problem={problem} task={task} picker={picker} retry={enabled ? translate : undefined} clear={clear} />}
      </>}
    </div>
    <div className="assistant-footer border-t">
      <div className="flex min-w-0 items-center justify-between gap-1">
        <AgentFields triggerRef={picker} task={task} label="Translation" disabled={going} defer />
        <Button size="sm" disabled={!enabled} loading={going} onClick={translate}>
          {pair ? <><RefreshCw />Translate again</> : "Translate passage"}
        </Button>
      </div>
      <p className="mt-1 text-xs leading-4 text-muted-foreground">Sends only the passage above. {task.active?.local ? "Local model." : "Usage charges may apply."}</p>
    </div>
  </aside>
}
