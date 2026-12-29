import { createContext, useContext, type ReactNode } from "react"
import { ExternalLink } from "lucide-react"
import type { ReadingLane } from "@/lib/reading-method"
import { count } from "@/lib/words"
import type { ExcerptInput } from "@/parts/excerpt"

export const OpenReadingSource = createContext<((excerpt: ExcerptInput) => void) | null>(null)

export type MethodInput = ExcerptInput | { reuse: { lane: ReadingLane; value: number } }

// Keep the local save action in view when a long review pushes it below the fold.
export const readingActions = "sticky -bottom-4 z-10 -mb-4 flex flex-wrap items-center justify-end gap-2 border-t bg-background pt-3 pb-4 peer-data-[reviewing=true]/advisor:hidden sm:-bottom-6 sm:-mb-6 sm:pb-6"

export type ReadingLaneProps = {
  project: string
  excerpt: MethodInput
  preset?: number
  initialBaseline?: string
  close: () => void
  setBusy: (busy: boolean) => void
  onSaved: () => void
}

export type ReadingSource = {
  excerpt: MethodInput
  version: string
  count: number
  passes: number
  protected: string[]
  stamp: string
}

function original(url: string) {
  try {
    const link = new URL(url)
    if (link.protocol === "https:" && !link.username && !link.password) return link
  } catch { /* A missing link should not hide the saved passage. */ }
}

// The project keeps the passage that informed the plan, even if the library copy changes.
export function MethodSource({ excerpt, children }: { excerpt: MethodInput; children?: ReactNode }) {
  const open = useContext(OpenReadingSource)
  if ("reuse" in excerpt) {
    const { lane, value } = excerpt.reuse
    const label = { agent: "Max retries", inference: "Concurrency", training: "Training steps" }[lane]
    return <div className="grid gap-1 text-xm">
      <p>Reused method · {label} {value}</p>
      <p className="text-xs text-muted-foreground">Verify this setting on the current project’s own baseline.</p>
      {children}
    </div>
  }
  const link = original(excerpt.url)
  const label = excerpt.kind === "paper" ? "arXiv " + excerpt.sourceId : link?.hostname ?? "Blog post"
  const location = excerpt.page ? "PDF · Page " + excerpt.page : excerpt.section
  return <details className="group/method min-w-0 text-xm [overflow-wrap:anywhere]">
    <summary title={excerpt.title} className="cursor-pointer truncate rounded-sm text-muted-foreground focus-ring hover:text-foreground group-open/method:whitespace-normal">
      Reading method · <bdi className="text-foreground">{excerpt.title}</bdi>
    </summary>
    <div className="mt-2 grid min-w-0 gap-2 border-l-2 border-border pl-3">
      <div className="flex flex-wrap items-center gap-x-2 text-xs text-muted-foreground">
        {open && <button type="button" onClick={() => open(excerpt)} className="text-action-ink underline underline-offset-2 focus-ring">Open in reader</button>}
        {link ? <a href={link.href} target="_blank" rel="noreferrer" className="underline underline-offset-2 focus-ring">
          {label} <ExternalLink className="inline size-3" />
        </a> : label}
        {location && <bdi>{location}</bdi>}
      </div>
      <blockquote dir="auto" className="max-h-36 overflow-auto whitespace-pre-wrap leading-relaxed">{excerpt.quote}</blockquote>
      {children}
    </div>
  </details>
}

export function ReadingMethod({ source }: { source: Omit<ReadingSource, "protected"> & { protected?: string[] } }) {
  const { excerpt, version, passes } = source
  return <MethodSource excerpt={excerpt}>
    <p className="text-xs leading-5 text-muted-foreground">
      Baseline at planning · {version} · {count(source.count, "regression case")} · {count(passes, "previous pass", "previous passes")}
    </p>
    {!!source.protected?.length && <details className="text-xs text-muted-foreground">
      <summary className="w-fit cursor-pointer focus-ring">Cases to protect</summary>
      <ul className="mt-1 max-h-28 list-inside list-disc overflow-auto leading-5">
        {source.protected.map((name, i) => <li key={i}><bdi>{name}</bdi></li>)}
      </ul>
    </details>}
  </MethodSource>
}
