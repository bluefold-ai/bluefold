import { useState } from "react"
import { Plus, RotateCw, Server } from "lucide-react"
import { call, useAction, useCall, type Computer } from "@/api"
import { Badge } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"
import { Field, FieldDescription, FieldLabel } from "@/components/ui/field"
import { Input } from "@/components/ui/input"
import { PageHeader, SectionHeader } from "@/components/ui/page-header"
import { ago, size } from "@/lib/words"
import { CopyButton } from "@/components/ui/copy-button"
import { ForgetResource, matchesQuery, NoResources, ResourceSearch, StatusFilter } from "@/parts/resource-controls"
import { ProblemNote } from "@/parts/state"
import { at } from "@/route"

function Row({ c, onChange }: { c: Computer; onChange: () => void }) {
  const act = useAction()
  return (
    <li className="grid gap-x-6 gap-y-3 py-4 sm:grid-cols-[minmax(0,1fr)_auto]">
      <div className="min-w-0 [overflow-wrap:anywhere]">
        <div className="flex flex-wrap items-center gap-2"><Server className="size-4 text-muted-foreground" /><h2 className="text-sm font-medium">{c.name}</h2><span className="font-mono text-xs text-muted-foreground">{c.host}</span><CopyButton value={c.host} label={"Copy address for " + c.name} size="icon-xs" />{c.trouble ? <Badge variant="warning">Not ready</Badge> : <Badge variant="success">Ready</Badge>}</div>
        <p className="mt-1 text-sm text-pretty">{c.cards.length ? c.cards.map(x => `${x.name}, ${size(x.memory * 1048576)}`).join("; ") : "No NVIDIA card found"}</p>
        <p className="mt-0.5 text-xs text-muted-foreground">{[c.system, c.free !== null && `${size(c.free)} free`, `seen ${ago(c.seenAt)}`].filter(Boolean).join(", ")}</p>
        {c.trouble && <p className="mt-1.5 max-w-[72ch] text-sm text-pretty text-warning">{c.trouble}. {c.link && <a href={c.link} target="_blank" rel="noreferrer" className="underline underline-offset-2">How to do that</a>}</p>}
        <ProblemNote problem={act.problem} className="mt-3" />
      </div>
      <div className="flex items-start gap-2">
        <Button size="sm" variant="ghost" loading={act.going} onClick={() => act.run(async () => { await call("look_at_computer", { name: c.name }); onChange() })}><RotateCw aria-hidden="true" />Refresh</Button>
        <ForgetResource name={c.name} disabled={act.going} loading={false}
          description="Remove the saved SSH connection from Loopomi. Files on the remote computer will stay in place."
          forget={() => void act.run(async () => { await call("forget_computer", { name: c.name }); onChange() })} />
      </div>
    </li>
  )
}

export function ComputersPage() {
  const { data: computers, problem, reload } = useCall<Computer[]>("computers")
  const [query, search] = useState("")
  const [status, filter] = useState("All")
  const ready = computers?.filter(c => !c.trouble).length ?? 0
  const fields = (c: Computer) => [c.name, c.host, c.system, ...c.cards.map(x => x.name)]
  const rows = computers?.filter(c => (status === "All" || (status === "Ready") === !c.trouble) &&
    matchesQuery(query, fields(c))) ?? []
  function reset() { filter("All"); search("") }
  const [name, setName] = useState("")
  const [host, setHost] = useState("")
  const act = useAction()
  return (
    <div className="mx-auto grid min-w-0 max-w-workspace gap-6">
      <PageHeader title="Computers" description={<>Train on a remote GPU over SSH. For inference, <a href={at("agents")} className="underline underline-offset-2 focus-ring">add a model server in Agents</a>.</>}
        actions={<Button asChild variant="outline" size="sm"><a href={at("tools", "jobs", "training")}>Remote jobs</a></Button>} />
      <ProblemNote problem={problem} />
      {!!computers?.length && <div className="grid min-w-0 gap-3">
        <ResourceSearch label="Find computers by name, host or GPU" query={query} suggestions={() => rows.flatMap(fields)} search={search}>
          <StatusFilter value={status} change={filter} label="Computer status"
            options={[["All", computers.length], ["Ready", ready], ["Not ready", computers.length - ready]]} />
        </ResourceSearch>
        {rows.length ? <ul className="min-w-0 divide-y divide-border border-y border-border">{rows.map(c => <Row key={c.name} c={c} onChange={reload} />)}</ul>
          : <NoResources reset={reset} />}
      </div>}
      <section className="grid min-w-0 gap-4">
        <SectionHeader title="Connect a computer" description="Loopomi uses your SSH keys and settings. Make sure you can connect without a password." />
        <form className="grid gap-4" onSubmit={e => { e.preventDefault(); void act.run(async () => { await call("add_computer", { name: name.trim(), host: host.trim() }); setName(""); setHost(""); reset(); reload() }) }}>
          <div className="grid gap-4 sm:grid-cols-2">
            <Field><FieldLabel htmlFor="host">Address</FieldLabel><Input id="host" disabled={act.going} aria-describedby="host-help" autoComplete="off" spellCheck={false} autoCapitalize="none" value={host} onChange={e => setHost(e.target.value)} placeholder="user@192.168.1.20" /><FieldDescription id="host-help">Or an SSH alias</FieldDescription></Field>
            <Field><FieldLabel htmlFor="called">Name</FieldLabel><Input id="called" disabled={act.going} aria-describedby="name-help" autoComplete="off" spellCheck={false} value={name} onChange={e => setName(e.target.value)} placeholder="workstation" /><FieldDescription id="name-help">Letters, digits, dots and dashes</FieldDescription></Field>
          </div>
          <ProblemNote problem={act.problem} />
          <Button type="submit" className="w-fit" loading={act.going} disabled={!name.trim() || !host.trim()}><Plus aria-hidden="true" />Connect</Button>
        </form>
      </section>
      <section className="grid gap-1 border-t border-border pt-4 text-xm leading-5 text-muted-foreground">
        <h2 className="font-medium text-foreground">What the remote computer receives</h2>
        <p>Training sends settings, training data and practice questions to <code>~/.bluefold</code>. Test questions go only during a final check.</p>
        <p>The remote computer downloads the model and keeps training if you disconnect. Results sync when you reconnect.</p>
      </section>
    </div>
  )
}
