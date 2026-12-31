import { useId, useRef } from "react"
import { ChevronDown, ChevronUp, CornerDownLeft, Pencil, X } from "lucide-react"
import { Button } from "@/components/ui/button"
import { Textarea } from "@/components/ui/textarea"

export type QueueEdit = { index: number; draft: string }

export function FollowUps({ queue, disabled, review, update, move, remove, edit, setEdit }: {
  queue: string[]; disabled: boolean; review?: (index: number) => void
  update: (index: number, value: string) => void; remove: (index: number) => void
  move: (index: number, step: -1 | 1) => void
  edit?: QueueEdit; setEdit: (editing?: QueueEdit) => void
}) {
  const list = useRef<HTMLUListElement>(null)
  const composing = useRef(false)
  const limit = useId()
  const value = edit?.draft.trim() ?? ""
  const length = Array.from(value).length
  const invalid = !length || length > 1200
  // Only appends are allowed while editing, so an index still identifies the
  // same draft even if another question is queued or the reply arrives.
  const locked = disabled || !!edit

  function shift(index: number, step: -1 | 1) {
    const target = index + step
    if (locked || target < 0 || target >= queue.length) return
    move(index, step)
    requestAnimationFrame(() => {
      const row = list.current?.children[target]
      const button = row?.querySelector<HTMLButtonElement>(`[data-shift="${step}"]:enabled`)
      const fallback = row?.querySelector<HTMLButtonElement>("[data-shift]:enabled")
      const targetButton = button ?? fallback
      targetButton?.focus()
    })
  }

  function finish(save: boolean) {
    if (!edit || disabled || (save && invalid)) return
    if (save) update(edit.index, value)
    setEdit(undefined)
    requestAnimationFrame(() => list.current?.children[edit.index]?.querySelector<HTMLButtonElement>("[data-edit-queued]")?.focus())
  }

  return <div className="min-w-0 text-xs">
    <div className="mb-1 text-muted-foreground">Queued for review · {queue.length}</div>
    <ul ref={list} aria-label="Queued follow-ups" className={edit
      ? "max-h-[clamp(7rem,22dvh,13rem)] divide-y overflow-y-auto overscroll-contain"
      : "max-h-[16dvh] divide-y overflow-y-auto overscroll-contain"}>
      {queue.map((text, i) => edit?.index === i
        ? <li key={i} className="grid min-w-0 grid-cols-1 gap-1 p-1">
          <Textarea autoFocus aria-label="Queued question" dir="auto" rows={2} value={edit.draft}
            aria-invalid={invalid} aria-describedby={limit} disabled={disabled}
            className="max-h-[clamp(3.5rem,12dvh,7rem)] min-h-12 resize-none px-2 py-1.5 text-sm leading-5"
            onChange={e => setEdit({ index: i, draft: e.target.value })}
            onCompositionStart={() => { composing.current = true }}
            onCompositionEnd={() => { composing.current = false }}
            onKeyDown={e => {
              if (e.nativeEvent.isComposing || e.keyCode === 229 || composing.current) return
              if (e.key === "Escape" || (e.key === "Enter" && (e.metaKey || e.ctrlKey))) {
                e.preventDefault()
                e.stopPropagation()
                finish(e.key === "Enter")
              }
            }} />
          <div className="flex flex-wrap items-center justify-end gap-1">
            <span id={limit} className={invalid ? "mr-auto text-destructive" : "mr-auto tabular-nums text-muted-foreground"}>
              {length ? length + " / 1200" : "Enter a question"}
            </span>
            <Button type="button" size="xs" variant="ghost" disabled={disabled} aria-keyshortcuts="Escape"
              onClick={() => finish(false)}>Cancel</Button>
            <Button type="button" size="xs" variant="secondary" disabled={disabled || invalid} aria-keyshortcuts="Control+Enter Meta+Enter"
              onClick={() => finish(true)}>Save</Button>
          </div>
        </li>
        : <li key={i} className="flex min-w-0 items-center gap-1 py-0.5">
          <span id={limit + "-" + i} className="mr-auto line-clamp-2 min-w-0 [overflow-wrap:anywhere] @md:line-clamp-1" dir="auto" title={text}>{text}</span>
          {queue.length > 1 && ([-1, 1] as const).map(step => {
            if (!queue[i + step]) return null
            const label = step < 0 ? "Move question up" : "Move question down"
            return <Button key={step} type="button" size="icon-xs" variant="ghost" title={label} aria-label={label}
              data-shift={step} aria-describedby={limit + "-" + i} disabled={locked}
              onClick={() => shift(i, step)}>{step < 0 ? <ChevronUp /> : <ChevronDown />}</Button>
          })}
          {review && <Button type="button" aria-describedby={limit + "-" + i} size="xs" variant="outline" disabled={locked} onClick={() => review(i)}>Review<CornerDownLeft className="hidden @md:block" /></Button>}
          <Button type="button" aria-describedby={limit + "-" + i} data-edit-queued size="icon-sm" variant="ghost" aria-label="Edit queued question" title="Edit queued question"
            disabled={locked} onClick={() => {
              composing.current = false
              setEdit({ index: i, draft: text })
            }}><Pencil /></Button>
          <Button type="button" size="icon-sm" variant="ghost" aria-label="Remove queued question" aria-describedby={limit + "-" + i} title="Remove queued question"
            disabled={locked} onClick={() => remove(i)}><X /></Button>
        </li>)}
    </ul>
  </div>
}
