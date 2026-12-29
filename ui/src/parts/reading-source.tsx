import { createContext, useContext, type ReactNode } from "react"
import { ExternalLink } from "lucide-react"
import { count } from "@/lib/words"
import type { ExcerptInput } from "@/parts/excerpt"

export const OpenReadingSource = createContext<((excerpt: ExcerptInput) => void) | null>(null)

export type ReadingLaneProps = {
  project: string
  excerpt: ExcerptInput
  close: () => void
  setBusy: (busy: boolean) => void
  onSaved: () => void
}

export type ReadingSource = {
  excerpt: ExcerptInput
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
export function MethodSource({ excerpt, children }: { excerpt: ExcerptInput; children?: ReactNode }) {
  const open = useContext(OpenReadingSource)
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
