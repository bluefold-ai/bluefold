import { useEffect, useId, useRef, useState, type RefObject } from "react"
import { ArrowUp, FileCode2, MessageSquareText, Paperclip, X } from "lucide-react"
import { Button } from "@/components/ui/button"
import { cn } from "@/lib/utils"
import { plainTab } from "@/lib/completion"
import { count } from "@/lib/words"
import { useAgentChoice } from "@/parts/agent-switcher"

export type Feedback = { path: string; line: number; side: "old" | "new"; text: string }
export const locationOf = (item: Feedback) => item.path + ":" + item.line + (item.side === "old" ? " (original)" : " (draft)")
export function requestText(text: string, feedback: Feedback[]) {
  return [text.trim(), ...feedback.map(item => locationOf(item) + " — " + item.text.trim())].filter(Boolean).join("\n\n")
}

export function CodeComposer({ files, selected, toggle, view, instruction, change, feedback, edit, remove, revision, busy, launch, prepare, input }: {
  files: string[]; selected: string[]; toggle: (path: string) => void; view: (path: string) => void
  instruction: string; change: (value: string) => void; feedback: Feedback[]; edit: (index: number, text: string) => void; remove: (index: number) => void
  revision: boolean; busy: boolean; launch: boolean; prepare: () => void; input: RefObject<HTMLTextAreaElement | null>
}) {
  const { title, names } = useAgentChoice()
  const [mention, setMention] = useState<{ from: number; to: number; query: string }>()
  const [index, setIndex] = useState(0)
  const id = useId()
  const list = useRef<HTMLDivElement>(null)
  const available = revision || selected.length >= 8 ? [] : files.filter(path => !selected.includes(path))
  const matches = mention ? available.filter(path => path.toLowerCase().includes(mention.query)).slice(0, 30) : []
  const length = requestText(instruction, feedback).length
  const excess = Math.max(length, instruction.length) - 8000
  const canPrepare = !busy && feedback.every(item => item.text.trim()) && (launch || selected.length > 0) && length > 0 && excess <= 0
  useEffect(() => { list.current?.children[index]?.scrollIntoView({ block: "nearest" }) }, [index, mention])

  function complete(path: string) {
    if (!mention) return
    // Keep inline references meaningful when the request names several different files.
    const token = mention.from !== mention.to ? "@" + path + " " : ""
    const caret = mention.from + token.length
    toggle(path)
    change(instruction.slice(0, mention.from) + token + instruction.slice(mention.to))
    setMention(undefined)
    input.current?.focus()
    requestAnimationFrame(() => input.current?.setSelectionRange(caret, caret))
  }

  return <form className="relative min-w-0 rounded-2xl border border-outline-border bg-field-surface p-2 shadow-sm focus-within:border-input-focus"
    onSubmit={event => { event.preventDefault(); if (canPrepare) { setMention(undefined); prepare() } }}
    onBlur={event => { if (!event.currentTarget.contains(event.relatedTarget)) setMention(undefined) }}>
    {mention && <div className="absolute inset-x-0 bottom-full z-10 mb-2 overflow-hidden rounded-xl border bg-background shadow-lg"
      onMouseDown={e => e.preventDefault()}>
      <div className="px-3 pt-2 pb-1 text-xs text-muted-foreground">Attach a file · {selected.length}/8</div>
      <div role="listbox" id={id} aria-label="File suggestions" ref={list} className="max-h-[min(15rem,28dvh)] overflow-y-auto p-1">
        {matches.map((path, i) => <button type="button" tabIndex={-1} key={path} id={id + "-" + i} role="option"
          aria-selected={index === i} className="flex w-full items-center gap-2 rounded-md px-2 py-1.5 text-left aria-selected:bg-muted"
          onMouseMove={() => setIndex(i)} onClick={() => complete(path)}>
          <FileCode2 className="size-4 shrink-0 text-muted-foreground" /><span className="truncate font-mono text-xs" title={path}>{path}</span>
        </button>)}
      </div>
      {!matches.length && <p className="px-3 pb-3 text-muted-foreground">No matching files</p>}
    </div>}
    {!!(selected.length || feedback.length) && <div className="flex max-h-[16dvh] @max-[740px]/panes:max-h-[9dvh] flex-wrap gap-1.5 overflow-y-auto p-1">
      {selected.map(path => <div key={path} className="flex min-w-0 max-w-full items-center rounded-md border bg-background text-xs">
        <button type="button" className="flex min-w-0 items-center gap-1.5 rounded-md px-2 py-1 focus-ring-inset hover:bg-control-hover"
          title={path} aria-label={"View source " + path} onClick={() => view(path)}>
          <FileCode2 className="size-3.5 shrink-0 text-muted-foreground" /><span className="truncate">{path}</span>
        </button>
        {!revision && <Button type="button" size="icon-xs" variant="ghost" disabled={busy} aria-label={"Remove " + path}
          onClick={() => { setMention(undefined); toggle(path) }}><X /></Button>}
      </div>)}
      {feedback.map((item, i) => <div key={i} className="flex min-w-0 basis-full items-start gap-1.5 rounded-md bg-muted px-2 py-1 text-xs leading-5">
        <MessageSquareText className="mt-1 size-3.5 shrink-0 text-muted-foreground" />
        <div className="min-w-0 flex-1">
          <span className="font-medium [overflow-wrap:anywhere]">{locationOf(item)}</span>
          <textarea rows={1} aria-label={"Feedback on " + locationOf(item)} value={item.text} disabled={busy} maxLength={2000}
            className="block field-sizing-content min-h-5 w-full resize-none rounded-sm bg-transparent focus-ring"
            onChange={e => edit(i, e.target.value)} placeholder="Enter feedback or remove this comment" />
        </div>
        <Button type="button" size="icon-xs" variant="ghost" disabled={busy} aria-label={"Remove comment on " + locationOf(item)} onClick={() => remove(i)}><X /></Button>
      </div>)}
    </div>}
    <textarea ref={input} aria-label={revision ? "Refine this draft" : "Describe a change"} disabled={busy} maxLength={8000}
      aria-controls={mention && id} aria-autocomplete="list" aria-activedescendant={matches[index] && id + "-" + index}
      className="block field-sizing-content max-h-[24dvh] min-h-16 @max-[740px]/panes:max-h-[11dvh] @max-[740px]/panes:min-h-12 w-full resize-none bg-transparent px-1.5 py-2 text-sm leading-relaxed outline-none placeholder:text-muted-foreground"
      placeholder={revision ? "Ask for a revision or comment on a line…" : "Describe a change, or type @ to attach files…"}
      value={instruction} onChange={e => {
        const { value, selectionStart: to } = e.target
        change(value)
        const match = available.length && value.slice(0, to).match(/(?:^|\s)@([^\s@]*)$/)
        setMention(match ? { from: to - match[1].length - 1, to, query: match[1].toLowerCase() } : undefined)
        setIndex(0)
      }} onClick={() => setMention(undefined)} onKeyDown={e => {
        if (e.nativeEvent.isComposing) return
        if ((e.metaKey || e.ctrlKey) && e.key === "Enter") {
          e.preventDefault()
          e.currentTarget.form?.requestSubmit()
        } else if (mention) {
          if (matches.length && ["ArrowDown", "ArrowUp"].includes(e.key)) {
            e.preventDefault()
            setIndex((index + (e.key === "ArrowDown" ? 1 : -1) + matches.length) % matches.length)
          } else if (matches[index] && (e.key === "Enter" || plainTab(e))) {
            e.preventDefault()
            complete(matches[index])
          } else if (["Escape", "ArrowLeft", "ArrowRight", "Home", "End"].includes(e.key)) setMention(undefined)
        }
      }} />
    {excess > 0 && <p role="alert" className="p-1 text-xs text-destructive">Shorten the request by {count(excess, "character")}, including comments.</p>}
    <div className="flex items-center gap-1.5">
      {!revision && <Button type="button" variant="ghost" size="icon-sm" aria-label="Attach file" title="Attach file (@)"
        disabled={busy || !available.length} onClick={() => {
          input.current?.focus()
          const caret = input.current?.selectionStart ?? instruction.length
          setIndex(0)
          setMention(mention ? undefined : { from: caret, to: caret, query: "" })
        }}><Paperclip /></Button>}
      <span className={cn("min-w-0 flex-1 truncate text-xs text-muted-foreground", revision && "pl-1.5")}>{launch ? "Local project" : [title, names.model, names.effort].filter(Boolean).join(" · ")}</span>
      <Button type="submit" size="sm" className="rounded-lg" title={launch ? "Run" : "Preview request (⌘/Ctrl + Enter)"} disabled={!canPrepare}>{launch ? "Run" : "Preview request"}<ArrowUp /></Button>
    </div>
  </form>
}
