import { FileList, useAttachments, type Attachment } from "./home-files"
import { type ReactNode, useId, useLayoutEffect, useRef, useState, type RefObject } from "react"
import { ArrowUp, Bot, Gauge, Layers, ListPlus, Paperclip, SquareSlash, X } from "lucide-react"
import { Popover } from "radix-ui"
import { type Run } from "@/api"
import { Button } from "@/components/ui/button"
import { Textarea } from "@/components/ui/textarea"
import { menuPanel, menuRow } from "@/components/ui/menu-styles"
import { cn } from "@/lib/utils"
import { AgentFields, type useTaskAgent } from "./agent-switcher"
import { AttachRun, inferenceExample, trainingExample, useHomeSources, type Source } from "./home-evidence"
import type { Workspace } from "./workspaces"

export const starters = [
  { command: "lora", label: "Compare LoRA runs", icon: Layers, source: trainingExample, text: "Which LoRA run should I keep?" },
  { command: "recipe", label: "Draft a training recipe", icon: Layers, text: "Draft a LoRA recipe for Qwen/Qwen3-4B with template qwen3." },
  { command: "benchmark", label: "Compare inference results", icon: Gauge, source: inferenceExample, text: "Can I speed up inference without losing accuracy?" },
  { command: "latency", label: "Plan a latency test", icon: Gauge, text: "Plan a latency test at concurrency 1, 2 and 4." },
  { command: "agent", label: "Investigate a missed tool call", icon: Bot, text: "How do I catch a missed tool call?" },
  { command: "regression", label: "Check a prompt fix", icon: Bot, text: "How can I test a prompt fix for regressions?" },
]

const placeholders = {
  training: "What would you like to fine-tune or compare?",
  inference: "What should run faster or cost less?",
  agent: "Describe an agent failure or a change you want to test…",
}

type Props = {
  files: Attachment[]; setFiles: (items: Attachment[]) => void; drafts?: ReactNode; saveControl?: ReactNode
  input: RefObject<HTMLTextAreaElement | null>
  workspace: Workspace; project: string | null; runs?: Run[]; panel?: string
  task: ReturnType<typeof useTaskAgent>; disabled: boolean; pending: boolean; full: boolean; editingQueue: boolean
  question: string; source?: Source; prompts: string[]; launch: boolean; inspect?: () => void
  edit: (text: string) => void; choose: (source?: Source, draft?: string) => boolean; submit: () => void
}

export function HomeComposer({ input, workspace, project, runs, panel, task, disabled, pending, full, editingQueue,
  question, source, prompts, edit, choose, submit, files, setFiles, drafts, saveControl, launch, inspect }: Props) {
  const submitLabel = pending ? "Queue follow-up" : launch ? "Run project" : inspect ? "Send" : "Preview request"
  const { picker, paste } = useAttachments(files, setFiles, disabled || pending)
  const id = useId()
  const [selected, select] = useState(0)
  const [manual, show] = useState(false)
  const [dismissed, dismiss] = useState(false)
  const [recall, setRecall] = useState(0)
  const [caret, setCaret] = useState(0)
  const [placement, setPlacement] = useState<{ position: number }>()
  const composing = useRef(false)
  const context = !pending && !dismissed && !manual && /(?:^|\s)@([^\s@]*)$/.exec(question.slice(0, caret))
  const actions = !pending && !launch && !dismissed && (manual || /^\/[a-z]*$/i.test(question))
  const query = (manual ? "" : context ? context[1] : question.slice(1)).toLowerCase()
  const { training, benchmarks, problem } = useHomeSources(project, runs, !!context)
  const saved = workspace === "inference" ? [...(benchmarks ?? []), ...training, inferenceExample, trainingExample]
    : [...training, ...(benchmarks ?? []), trainingExample, inferenceExample]
  function close() {
    dismiss(true)
    show(false)
    select(0)
  }
  function apply(text: string, target?: Source, position = text.length) {
    close()
    setRecall(0)
    if (choose(target, text)) setPlacement({ position })
  }
  // Place the caret as React commits the draft, before the next selection or paste.
  useLayoutEffect(() => {
    if (!placement) return
    input.current?.focus({ preventScroll: true })
    input.current?.setSelectionRange(placement.position, placement.position)
  }, [input, placement])
  const options = context ? saved.filter(s => (s.label + " " + s.source).toLowerCase().includes(query)).slice(0, 32)
    .map(s => ({ label: s.label, hint: s.source === "training" ? "Training" : "Inference", icon: Paperclip,
      use: () => {
        const start = caret - context[1].length - 1
        apply(question.slice(0, start) + question.slice(caret), s, start)
      } }))
    : starters.filter(s => s.command.includes(query)).map(s => ({
      label: s.label, hint: "/" + s.command, icon: s.icon,
      use: () => apply(s.text, s.source),
    }))
  const open = !!(context || actions) && !disabled
  const index = Math.min(selected, options.length - 1)
  const value = question.trim()
  const length = Array.from(value).length
  const tooLong = length > 1200
  const blocked = !pending && editingQueue
  const follow = prompts.length > 0
  const placeholder = pending ? "Write a follow-up while you wait…" : follow ? "Ask a follow-up…" :
    panel === "research" ? "What would you like to investigate?" : panel === "shortcuts" ? placeholders[workspace] :
      "Ask a question, type / for prompts or @ for context"
  useLayoutEffect(() => {
    if (open && index >= 0) document.getElementById(id + "-" + index)?.scrollIntoView({ block: "nearest" })
  }, [open, id, index])
  // Keep pasted text intact even on webviews without field-sizing support.
  useLayoutEffect(() => {
    const box = input.current
    if (!box || CSS.supports("field-sizing", "content")) return
    box.style.height = "auto"
    box.style.height = box.scrollHeight + "px"
  }, [question, input])

  return <div className="min-w-0 rounded-2xl border border-input bg-card p-2.5 shadow-xs transition-colors hover:border-input-hover focus-within:border-input-focus/60 focus-within:hover:border-input-focus/60">
    <FileList files={files} remove={disabled ? undefined : i => setFiles(files.filter((_, n) => n !== i))} />
    {source && <div className="mx-1 mb-1 inline-flex max-w-[calc(100%-0.5rem)] items-center gap-1.5 rounded-md bg-control-pressed py-0.5 pr-0.5 pl-2 text-xs">
      <Paperclip className="size-3.5 shrink-0 text-action-ink" aria-hidden />
      <span className="truncate" title={source.label}>{source.label}</span>
      <Button size="icon-xs" variant="ghost" aria-label="Remove context" title="Remove context" disabled={disabled || pending}
        onClick={() => apply(question)}><X /></Button>
    </div>}
    <Popover.Root open={open} onOpenChange={v => { if (!v) close() }}>
      <Popover.Anchor asChild>
        <Textarea ref={input} value={question} rows={2} dir="auto" aria-label="Message for Yoomi" disabled={disabled}
          aria-invalid={tooLong || undefined} aria-describedby={length >= 1050 ? id + "-limit" : undefined}
          aria-autocomplete="list" aria-controls={open ? id : undefined}
          aria-activedescendant={open && index >= 0 ? id + "-" + index : undefined}
          className={cn("max-h-[min(12rem,26dvh)] resize-none rounded-none border-0 bg-transparent px-1.5 pt-1 pb-2 text-[0.9375rem] leading-relaxed placeholder:text-muted-foreground hover:bg-transparent focus-visible:ring-0 md:text-[0.9375rem]",
            follow || pending ? "min-h-11" : "min-h-[4.25rem]")}
          placeholder={placeholder}
          onPaste={paste}
          onCompositionStart={() => { composing.current = true }}
          onCompositionEnd={() => { composing.current = false }}
          onChange={e => {
            setRecall(0); select(0); dismiss(false); show(false)
            setCaret(e.target.selectionStart)
            edit(e.target.value)
          }}
          onSelect={e => setCaret(e.currentTarget.selectionStart)}
          onKeyDown={e => {
            if (e.nativeEvent.isComposing || e.keyCode === 229 || composing.current) return
            if (e.repeat && e.key === "Enter") { e.preventDefault(); return }
            if (open) {
              if (e.key === "Escape") { e.preventDefault(); close(); return }
              if (options.length && (e.key === "ArrowUp" || e.key === "ArrowDown")) {
                e.preventDefault()
                select((index + (e.key === "ArrowUp" ? -1 : 1) + options.length) % options.length)
                return
              }
              if (!e.shiftKey && (e.key === "Tab" || e.key === "Enter") && options[index]) {
                e.preventDefault(); options[index].use(); return
              }
            }
            if (!e.shiftKey && !e.ctrlKey && !e.metaKey && !e.altKey && (!question || (recall && question === prompts[prompts.length - recall])) &&
              (e.key === "ArrowUp" || e.key === "ArrowDown") && follow) {
              e.preventDefault()
              const n = Math.min(prompts.length, Math.max(0, recall + (e.key === "ArrowUp" ? 1 : -1)))
              setRecall(n); close(); edit(n ? prompts[prompts.length - n] : "")
            } else if (e.key === "Enter" && !e.shiftKey) {
              e.preventDefault()
              if (!tooLong && value && !full && !blocked) submit()
            }
          }} />
      </Popover.Anchor>
      <Popover.Portal>
        <Popover.Content align={follow ? "start" : "center"} side="top" sideOffset={18} collisionPadding={10}
          onOpenAutoFocus={e => e.preventDefault()} onCloseAutoFocus={e => e.preventDefault()}
          onInteractOutside={e => { if (e.target === input.current) e.preventDefault() }}
          className={cn(menuPanel, "max-h-[min(16rem,var(--radix-popover-content-available-height))] w-[min(25rem,var(--radix-popover-trigger-width))]")}>
          <div role="listbox" id={id} aria-label={context ? "Attach context" : "Prompt shortcuts"}>
            {options.map(({label, hint, icon: Icon, use}, i) =>
              <div key={i} role="option" id={id + "-" + i} aria-selected={index === i}
                className={cn(menuRow, "text-xm aria-selected:bg-control-pressed")}
                onMouseDown={e => e.preventDefault()} onMouseMove={() => select(i)} onClick={use}>
                <Icon className="text-muted-foreground" /><span className="flex-1 truncate">{label}</span>
                <span className="text-xs text-muted-foreground">{hint}</span>
              </div>)}
          </div>
          {!options.length && <p role="status" className="px-3 py-2 text-xm text-muted-foreground">
            {context && project && !benchmarks && !problem ? "Loading benchmarks…" : "No matches. Press Esc to keep typing."}
          </p>}
        </Popover.Content>
      </Popover.Portal>
    </Popover.Root>
    <div className="mt-1 flex min-w-0 items-end gap-2">
      <div className="flex min-w-0 flex-1 flex-wrap items-center gap-0.5 text-muted-foreground">
        {!pending && <>
          <AttachRun workspace={workspace} project={project} runs={runs} source={source} choose={target => apply(question, target)} disabled={disabled} />
          {picker}
          {!disabled && drafts}
          {!question && <Button size="icon-sm" variant="ghost" aria-label="Prompt shortcuts" title="Prompt shortcuts (/)"
            className="text-muted-foreground" disabled={disabled} onClick={() => { input.current?.focus(); dismiss(false); show(true) }}>
            <SquareSlash />
          </Button>}
          <span className="mx-1 hidden h-4 border-l @sm:block" />
          <AgentFields task={task} label="Home" disabled={disabled} defer />
          {value && saveControl}
        </>}
        {pending && <span className="px-1.5 text-xs">{full ? "Queue full" : "Enter to queue for review"}</span>}
        {length >= 1050 && <span id={id + "-limit"} role="status"
          className={cn("ml-auto px-1 text-xs tabular-nums", tooLong && "text-destructive")}>{length} / 1200</span>}
      </div>
      {inspect && value && <Button size="xs" variant="ghost" aria-label="Preview request"
        disabled={disabled || tooLong} onClick={inspect}>Preview</Button>}
      {!pending && !inspect && value && !tooLong && !blocked && <span aria-hidden className="hidden self-center text-xs text-muted-foreground @md:inline">
        {launch ? "Run locally" : "Enter to preview"}
      </span>}
      <Button aria-label={submitLabel} title={inspect ? "Send to " + task.title + " (Enter)" : submitLabel + " (Enter)"} size="icon"
        className="rounded-full disabled:bg-field-surface disabled:text-muted-foreground" disabled={!value || tooLong || full || blocked} loading={disabled} onClick={submit}>
        {pending ? <ListPlus /> : <ArrowUp />}
      </Button>
    </div>
    {blocked && <p role="status" className="px-1.5 pt-1 text-xs text-muted-foreground">Save or cancel the queued edit to preview a new request.</p>}
    <span className="sr-only">Shift and Enter adds a line. Up arrow recalls previous questions in an empty message.</span>
  </div>
}
