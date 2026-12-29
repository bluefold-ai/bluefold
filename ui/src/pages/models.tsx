import { useEffect, useState } from "react"
import { ChevronDown, Download, FolderOpen, FolderPlus, HardDrive } from "lucide-react"
import { call, ended, useAction, useCall, type Model, type ModelInfo, type Task } from "@/api"
import { Button } from "@/components/ui/button"
import { CopyButton } from "@/components/ui/copy-button"
import { Field, FieldDescription, FieldLabel } from "@/components/ui/field"
import { HubSearch } from "@/parts/hub-search"
import { Input } from "@/components/ui/input"
import { PageHeader, SectionHeader } from "@/components/ui/page-header"
import { matchesQuery, NoResources, ResourceSearch } from "@/parts/resource-controls"
import { count, size } from "@/lib/words"
import { ProblemNote, TaskLine } from "@/parts/state"

const places: Record<string, string> = { downloaded: "Downloaded here", cache: "Hugging Face cache", folder: "Your folder" }

export function ModelsPage() {
  const { data: models, problem, reload } = useCall<Model[]>("models")
  const { data: tasks, problem: taskProblem, reload: again } = useCall<Task[]>("tasks", { kind: "download" }, all => all?.some(t => !ended(t.state)) ? 700 : undefined)
  const [query, search] = useState("")
  const [sort, setSort] = useState("name")
  const pick = window.bluefoldChooseAgentFolder
  const fields = (m: Model) => [m.name, m.revision, m.folder, places[m.from]]
  const visible = models?.filter(m => matchesQuery(query, fields(m)))
    .sort((a, b) => sort === "size" ? b.size - a.size : sort === "memory" ?
      Number(b.chatTemplate) - Number(a.chatTemplate) || a.trainingMemory - b.trainingMemory : a.name.localeCompare(b.name)) ?? []
  const [name, setName] = useState("")
  const [found, setFound] = useState<ModelInfo | null>(null)
  const [folder, setFolder] = useState("")
  const look = useAction(), add = useAction()
  const done = tasks?.filter(t => ended(t.state)).length ?? 0
  useEffect(() => { if (done) reload() }, [done, reload])
  const live = tasks?.filter(t => !ended(t.state)) ?? []
  const downloading = found && live.some(t => t.about.model === found.name)
  const ready = found && (found.ready || models?.some(m => m.name === found.name && m.revision === found.revision))
  const failed = found && !ready && !downloading && tasks?.find(t => t.state === "failed" && t.about.model === found.name)

  return (
    <div className="mx-auto grid min-w-0 max-w-workspace gap-5">
      <PageHeader title="Models" description="Loopomi reuses models in your local Hugging Face cache." />
      <ProblemNote problem={problem ?? taskProblem} />
      {live.map(t => <TaskLine key={t.id} task={t} onCancel={again} className="rounded-(--radius-panel) border border-border p-panel" />)}
      {!!models?.length && <section aria-label="Local models" className="grid min-w-0 gap-2.5">
        <ResourceSearch label="Find models by name, revision or folder" query={query} suggestions={() => visible.flatMap(fields)} search={search}>
          <div className="relative max-w-full">
            <select aria-label="Sort models" className="settings-select focus-ring" value={sort} onChange={e => setSort(e.target.value)}>
              <option value="name">Name A–Z</option>
              <option value="size">Largest first</option>
              <option value="memory">Least training memory</option>
            </select>
            <ChevronDown className="pointer-events-none absolute top-1/2 right-2 size-3.5 -translate-y-1/2 text-muted-foreground" />
          </div>
        </ResourceSearch>
        {visible.length ? <>
          <p role="status" className="text-xs text-muted-foreground">{count(visible.length, "model")} · {size(visible.reduce((n, m) => n + m.size, 0))} combined</p>
          <ul className="min-w-0 divide-y border-t">
            {visible.map(m => <li key={JSON.stringify([m.name, m.revision, m.folder])} className="flex min-w-0 items-start gap-2 py-2.5 text-xm">
              <HardDrive className="mt-1 size-4 shrink-0 text-muted-foreground" />
              <details className="min-w-0 flex-1 [overflow-wrap:anywhere]">
                <summary className="cursor-pointer rounded-sm focus-ring">
                  <span className="font-medium">{m.name}</span>
                  <span className="ml-2 font-mono text-xs text-muted-foreground">{m.revision.slice(0, 12)}</span>
                </summary>
                <p className="mt-2 font-mono text-xs text-muted-foreground">{m.folder}</p>
                <p className="font-mono text-xs text-muted-foreground">{m.revision}</p>
              </details>
              <div className="max-w-[38%] text-right text-xs text-muted-foreground tabular-nums">
                <p>{places[m.from] ?? m.from} · {size(m.size)}</p>
                <p>{m.chatTemplate ? size(m.trainingMemory) + " to train" : "No chat template"}</p>
              </div>
              <CopyButton value={m.folder} label={"Copy folder for " + m.name} size="icon-sm" />
            </li>)}
          </ul>
        </> : <NoResources reset={() => search("")} />}
      </section>}
      <div className="grid min-w-0 divide-y divide-border border-t border-border">
        <section className="grid gap-x-6 gap-y-3 py-4 lg:grid-cols-2">
          <SectionHeader title="Download a model" description="Find a model by name or ID. Loopomi verifies each file." />
          <div className="grid min-w-0 gap-3">
            <HubSearch id="name" name={name} change={setName} action={look} found={setFound} />
            {found && (
              <div className="grid gap-3 text-sm">
                <dl className="grid grid-cols-[auto_1fr] gap-x-6 gap-y-1"><dt className="text-muted-foreground">Download</dt><dd className="tabular-nums">{ready ? "Available locally" : size(found.left)}</dd><dt className="text-muted-foreground">Memory to train</dt><dd className="tabular-nums">about {size(found.trainingMemory)}</dd><dt className="text-muted-foreground">Licence</dt><dd>{found.license ?? "not stated"}</dd></dl>
                {found.needsPermission && <p className="text-pretty">Its owner has to let you in first. Ask on <a href={found.link} target="_blank" rel="noreferrer" className="underline underline-offset-2">its page</a>, and sign in to Hugging Face on this computer.</p>}
                {!ready && <Button type="button" disabled={!!downloading || look.going} className="w-fit" loading={look.going} onClick={() => look.run(async () => { await call("download", { name: found.name, revision: found.revision }); again() })}><Download aria-hidden="true" />{downloading ? "Downloading…" : "Download"}</Button>}
              </div>
            )}
            <ProblemNote problem={look.problem ?? (failed ? { message: failed.reason, detail: failed.detail, link: failed.link } : null)} />
          </div>
        </section>
        <section className="grid gap-x-6 gap-y-3 py-4 lg:grid-cols-2">
          <SectionHeader title="Use a folder" description="Use a local Hugging Face model with safetensors files in place." />
          <form className="grid min-w-0 gap-4" onSubmit={e => { e.preventDefault(); void add.run(async () => { await call("add_model", { folder: folder.trim() }); setFolder(""); search(""); reload() }) }}>
            <Field><FieldLabel htmlFor="folder" className="sr-only">Folder</FieldLabel><div className="flex gap-2"><Input id="folder" disabled={add.going} autoComplete="off" spellCheck={false} value={folder} onChange={e => { add.clear(); setFolder(e.target.value) }} placeholder="~/models/my-model" />
            {pick && <Button type="button" size="icon" aria-label="Choose model folder" title="Choose model folder" disabled={add.going}
              variant="ghost" className="h-field" onClick={() => void add.run(async () => {
                const selected = await pick()
                if (selected) setFolder(selected)
              })}><FolderOpen /></Button>}
            <Button type="submit" variant="outline" className="h-field" loading={add.going} disabled={!folder.trim()}><FolderPlus aria-hidden="true" />Add</Button></div><FieldDescription>Enter a full path or start with ~</FieldDescription></Field>
            <ProblemNote problem={add.problem} />
          </form>
        </section>
      </div>
    </div>
  )
}
