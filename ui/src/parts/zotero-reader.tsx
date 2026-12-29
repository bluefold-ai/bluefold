import { useState } from "react"
import { call, useAction } from "@/api"
import { Button } from "@/components/ui/button"
import { SectionHeader } from "@/components/ui/page-header"
import { at } from "@/route"
import { ProblemNote } from "./state"

type Entry = { key: string; label: string }
type Result = { items: Entry[]; omitted: number; next: number | null }

export function ZoteroReader() {
  const action = useAction()
  const [collection, select] = useState<Entry>()
  const [collections, setCollections] = useState<Result>()
  const [papers, setPapers] = useState<Result>()
  const data = collection ? papers : collections
  function load(entry?: Entry, start = 0) {
    if (action.going) return
    if (!start) {
      select(entry)
      setPapers(undefined)
      if (!entry) setCollections(undefined)
    }
    void action.run(async () => {
      const page = await call<Result>("zotero_library", { collection: entry?.key, start, approved: true })
      const update = entry ? setPapers : setCollections
      update(old => {
        if (!old || !start) return page
        const items = new Map([...old.items, ...page.items].map(row => [row.key, row]))
        return { ...page, items: [...items.values()], omitted: old.omitted + page.omitted }
      })
    })
  }
  return <section className="grid min-w-0 gap-3 text-xm" aria-label="Zotero">
    <SectionHeader title="Zotero" description="Read collections from Zotero on this computer. Select an arXiv paper to fill in Research without starting a search."
      actions={<Button size="sm" variant="outline" disabled={action.going} onClick={() => load()}>
        {collections ? "Reload collections" : "Load collections"}
      </Button>} />
    {!collections && <p className="max-w-2xl text-xs leading-5 text-muted-foreground">
      In Zotero, open Settings → Advanced and allow other applications on this computer to communicate with Zotero. Loopomi reads your personal library over loopback on port 23119.
    </p>}
    {collections && <div className="flex min-w-0 flex-wrap items-center gap-2">
      {collection && <Button size="xs" variant="outline" disabled={action.going} onClick={() => {
        select(undefined); setPapers(undefined); action.clear()
      }}>All collections</Button>}
      <h3 className="min-w-0 font-medium [overflow-wrap:anywhere]">{collection?.label ?? "Personal collections"}</h3>
    </div>}
    {action.going && <p role="status">Reading Zotero…</p>}
    <ProblemNote problem={action.problem} />
    {data && <>
      {data.items.length ? <ul className="grid min-w-0 divide-y border-y">{data.items.map(item =>
        <li key={item.key} className="flex min-w-0 flex-wrap items-center justify-between gap-2 py-2">
          <div className="min-w-0 flex-1 basis-52 [overflow-wrap:anywhere]">
            <p>{item.label}</p>
            {collection && <p className="text-xs text-muted-foreground">arXiv · {item.key}</p>}
          </div>
          {collection ? <Button asChild size="sm" variant="outline"><a href={at("research", "arxiv", item.key)}>Open in Research</a></Button> :
            <Button size="sm" variant="outline" disabled={action.going} onClick={() => load(item)}>Read collection</Button>}
        </li>)}</ul> : <p role="status">{collection ? "No supported arXiv references on this page." : "No collections found."}</p>}
      {data.next != null && <Button size="sm" variant="outline" className="justify-self-start" disabled={action.going}
        onClick={() => load(collection, data.next!)}>Load more</Button>}
      {data.omitted > 0 && <p className="text-xs text-muted-foreground">{data.omitted} unsupported or duplicate items omitted.</p>}
    </>}
    <p className="text-xs leading-5 text-muted-foreground">
      Notes, annotations and attachments stay out of Research. Choosing Look up in Research sends the paper ID to a public index.
    </p>
  </section>
}
