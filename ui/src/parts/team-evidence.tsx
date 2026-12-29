import { useEffect, useState } from "react"
import { ArrowUpRight, ChevronRight, RefreshCw } from "lucide-react"
import { useCall } from "@/api"
import { Button } from "@/components/ui/button"
import { Input } from "@/components/ui/input"
import type { Area, Brief } from "@/lib/team"
import { ProblemNote } from "@/parts/state"
import type { TeamIntent } from "@/parts/team-launch"
import { at } from "@/route"

export type Evidence = Brief & { id: string; stamp: string; detail: string; route: string[] }
const kinds = { agent: "Agent", inference: "Inference", training: "Model", research: "Research", memory: "Memory" }

export function Briefing({ items }: { items?: Brief[] }) {
  if (!items?.length) return null
  return <section className="grid min-w-0 gap-2 border-t pt-2 [overflow-wrap:anywhere]">
    <h3 className="font-medium">Evidence shared with agents</h3>
    {items.map((entry, i) => <div key={i} className="border-l-2 border-action pl-3">
      <p className="font-medium">{kinds[entry.kind]} · {entry.title}</p>
      <p className="mt-1 text-xs whitespace-pre-wrap text-muted-foreground">{entry.context}</p>
    </div>)}
  </section>
}

export function EvidencePicker({ project, area, intent, value, change }: {
  project: string; area: Area; intent?: TeamIntent; value: Evidence[]; change: (next: Evidence[]) => void
}) {
  const [open, setOpen] = useState(!!intent)
  const [query, setQuery] = useState(intent?.query ?? "")
  const [search, setSearch] = useState(query)
  const [seed, setSeed] = useState(intent?.sourceId)
  const { data: initial, problem: missing } = useCall<Evidence[]>(seed ? "team_evidence" : null, { project, area, query: seed })
  const { data, problem, reload } = useCall<Evidence[]>(open ? "team_evidence" : null, { project, area, query: search })
  useEffect(() => {
    const timer = setTimeout(() => setSearch(query), 180)
    return () => clearTimeout(timer)
  }, [query])
  useEffect(() => {
    const found = seed && initial?.find(row => row.id === seed)
    if (found) {
      if (!value.some(row => row.id === seed) && value.length < 4) change([...value, found])
      setSeed(undefined)
    }
  }, [initial, seed, value, change])
  const items = [...value, ...(data ?? []).filter(row => !value.some(saved => saved.id === row.id))]
  return <details open={open} onToggle={e => setOpen(e.currentTarget.open)} className="group min-w-0 border-t pt-3">
    <summary className="flex cursor-pointer items-center gap-1 rounded-sm font-medium focus-ring">
      <ChevronRight className="size-4 group-open:rotate-90" />Project evidence
      <span className="ml-auto text-xs text-muted-foreground">{value.length} / 4</span>
    </summary>
    <p className="my-2 text-xs text-muted-foreground">Choose sources for every assignment. Review the excerpts before sending.</p>
    <div className="flex items-center gap-1">
      <Input size="sm" aria-label="Find evidence" placeholder="Search papers, failures and runs" maxLength={180}
        value={query} onChange={e => setQuery(e.target.value)} suggestions={data?.map(r => r.title) ?? []} />
      <Button size="icon-sm" variant="ghost" aria-label="Refresh evidence" onClick={reload}><RefreshCw /></Button>
    </div>
    <ProblemNote problem={missing || problem} />
    {seed && initial && !initial.some(v => v.id === seed) && <p className="mt-2 text-xs text-warning">The original record is unavailable. Choose another source or continue with the goal.</p>}
    <div className="mt-2 max-h-72 divide-y overflow-y-auto">
      {items.map(card => {
        const checked = value.some(v => v.id === card.id)
        return <div key={card.id} className="grid gap-1 py-2 pr-1 [overflow-wrap:anywhere]">
          <label className="flex cursor-pointer items-start gap-2">
            <input type="checkbox" checked={checked} className="mt-0.5" aria-label={"Include evidence " + card.title}
              disabled={!checked && value.length >= 4} onChange={() => change(checked ? value.filter(v => v.id !== card.id) : [...value, card])} />
            <span className="min-w-0"><span className="text-muted-foreground">{kinds[card.kind]} · </span>{card.title}</span>
          </label>
          <p className="pl-5 text-xs text-muted-foreground">{card.detail}</p>
          <details className="pl-5 text-xs">
            <summary className="cursor-pointer rounded-sm text-action-ink focus-ring">Preview context</summary>
            <p className="my-2 whitespace-pre-wrap">{card.context}</p>
            {card.route.length > 0 && <a href={at(...card.route)} className="inline-flex items-center gap-1 text-action-ink hover:underline">Open source <ArrowUpRight className="size-3" /></a>}
          </details>
        </div>
      })}
      {data && !items.length && <p className="py-2 text-xs text-muted-foreground">{query ? "No matching evidence." : "Save research or run an evaluation to include it here."}</p>}
    </div>
  </details>
}
