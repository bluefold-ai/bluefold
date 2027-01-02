import { useState } from "react"
import { DropdownMenu, DropdownMenuContent, DropdownMenuItem, DropdownMenuLabel, DropdownMenuTrigger } from "@/components/ui/dropdown-menu"
import { Plus, RotateCw } from "lucide-react"
import { useCall, type Agent, type Questions } from "@/api"
import { Button } from "@/components/ui/button"
import { CodeBlock } from "@/components/ui/code-block"
import { PageHeader, SectionHeader } from "@/components/ui/page-header"
import { Spinner } from "@/components/ui/spinner"
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table"
import { ago, uses } from "@/lib/words"
import { named } from "@/parts/agent-choice"
import { ChatGPTConnection } from "@/parts/chatgpt"
import { RoutingEvaluation } from "@/parts/routing-evaluation"
import { RoutingSettings } from "@/parts/agent-routing"
import { AgentRow } from "@/parts/agent-row"
import { readyAgent, useAgentChoice } from "@/parts/agent-switcher"
import { matchesQuery, NoResources, ResourceSearch, StatusFilter } from "@/parts/resource-controls"
import { RemoteGPU } from "@/parts/remote-gpu"
import { ProblemNote } from "@/parts/state"

const example = `{
  "my-agent": { "name": "My agent", "command": ["my-agent", "--print"] },
  "my-server": { "name": "My server", "address": "https://gpu.example.org/v1", "model": "my-model", "key": "MY_SERVER_KEY" }
}`

export default function AgentsPage({ project }: { project: string | null }) {
  const selection = useAgentChoice(true)
  const { agents, discover, error: problem, busy, looking, readings, preference, title, choose } = selection
  const { data: questions, reload } = useCall<Questions>("agent_questions")
  const [query, search] = useState("")
  const [status, filter] = useState("All")
  // Switching logins may move the expanded row between Available and Needs setup.
  const [expanded, expand] = useState<Record<string, boolean>>({})
  const row = (a: Agent) => <AgentRow key={a.id} a={a} onAsked={reload} open={!!expanded[a.id]}
    setOpen={open => expand(previous => ({ ...previous, [a.id]: open }))} />
  const all = agents?.filter(a => a.kind !== "plan") ?? []
  const [connecting, connect] = useState(false)
  const [addServer, setAddServer] = useState(false)
  function reveal(item: Agent | "chatgpt" | "server") {
    search("")
    filter("All")
    if (item === "chatgpt") connect(true)
    if (item === "server") setAddServer(true)
    else if (item !== "chatgpt") expand(previous => ({ ...previous, [item.id]: true }))
    requestAnimationFrame(() => {
      const panel = document.getElementById(item === "server" ? "server-name" : item === "chatgpt" ? "connect-chatgpt" : "provider-" + item.id)
      panel?.scrollIntoView({ block: "nearest" })
      panel?.focus({ preventScroll: true })
    })
  }
  const programs = all.filter(a => a.kind === "program")
  const serversToStart = all.filter(a => a.kind === "server" && !a.managed && !a.chatgpt)
  const ready = all.filter(readyAgent).length
  const fields = (a: Agent) => [a.name, a.name.toLowerCase().includes(a.id.toLowerCase()) ? null : a.id, a.maker, a.account, a.address, a.offline ? "local" : "",
    ...(a.models ?? []), ...(readings[a.id]?.data?.models.flatMap(m => [m.name, m.id]) ?? [])]
  const matches = all.filter(a => (status === "All" || (status === "Available") === readyAgent(a)) &&
    matchesQuery(query, fields(a)))
  const providers = matches.filter(a => !a.managed)
  const saved = providers.find(a => a.id === preference?.agent)
  const servers = matches.filter(a => a.managed)
  const remoteDefault = servers.some(a => a.id === preference?.agent)
  const remote = <RemoteGPU key="servers" adding={addServer} setAdding={setAddServer} servers={servers} onAsked={reload} onAdded={() => { filter("All"); search("") }} />
  const missing = agents && preference && !agents.some(a => a.id === preference.agent && a.kind !== "plan")
  const others = providers.filter(a => a !== saved)
  const available = others.filter(readyAgent)
  const setup = others.filter(a => !readyAgent(a))
  return (
    <div className="mx-auto grid min-w-0 max-w-workspace gap-6">
      <PageHeader title="Agents" description="Choose a default for new requests. Running jobs keep their agent." actions={
        <>
          <DropdownMenu>
            <DropdownMenuTrigger asChild>
              <Button size="sm" variant="outline" disabled={!agents}><Plus aria-hidden="true" />Connect agent</Button>
            </DropdownMenuTrigger>
            <DropdownMenuContent align="end" className="w-64 max-h-[70vh] overflow-y-auto">
              <DropdownMenuLabel>Browser sign-in</DropdownMenuLabel>
              <DropdownMenuItem onSelect={() => reveal("chatgpt")}>ChatGPT</DropdownMenuItem>
              {programs.length > 0 && <DropdownMenuLabel>Command line</DropdownMenuLabel>}
              {programs.map(a => <DropdownMenuItem key={a.id} onSelect={() => reveal(a)}>
                {a.name}<span className="ml-auto text-xs text-muted-foreground">{readyAgent(a) ? "Available" : a.installed ? "Sign in" : "Install"}</span>
              </DropdownMenuItem>)}
              <DropdownMenuLabel>Model servers</DropdownMenuLabel>
              {serversToStart.map(a => <DropdownMenuItem key={a.id} onSelect={() => reveal(a)}>{a.name}</DropdownMenuItem>)}
              <DropdownMenuItem onSelect={() => reveal("server")}>Add model server…</DropdownMenuItem>
            </DropdownMenuContent>
          </DropdownMenu>
          <Button size="sm" variant="ghost" disabled={busy} onClick={() => discover(true)}><RotateCw aria-hidden="true" className={looking ? "motion-safe:animate-spin" : undefined} />Refresh agents</Button>
        </>
      } />
      <ProblemNote problem={problem} />
      {agents && <RoutingSettings selection={selection} evaluation={<RoutingEvaluation selection={selection} project={project} refresh={reload} />} />}
      {agents && (connecting || agents.some(a => a.chatgpt)) && <div id="connect-chatgpt" tabIndex={-1} className="outline-none">
        <ChatGPTConnection agents={agents} discover={discover} />
      </div>}
      {!agents && !problem && <p className="flex items-center gap-2 text-sm text-muted-foreground"><Spinner />Checking agents and models…</p>}
      {all.length > 0 && <ResourceSearch label="Find agents, servers or models" query={query} suggestions={() => matches.flatMap(fields)} search={search}>
        <StatusFilter label="Agent availability" value={status} change={filter}
          options={[["All", all.length], ["Available", ready], ["Needs setup", all.length - ready]]} />
      </ResourceSearch>}
      {all.length > 0 && !matches.length && <NoResources reset={() => { filter("All"); search("") }} />}
      {saved && <ul aria-label="Default agent">{row(saved)}</ul>}
      {remoteDefault && remote}
      {missing && <div className="flex min-w-0 flex-wrap items-center justify-between gap-2 rounded-(--radius-panel) border border-border px-4 py-3">
        <p role="status" className="text-xm text-warning [overflow-wrap:anywhere]">{title} is unavailable. Choose a new default or refresh agents.</p>
        <Button size="sm" variant="outline" disabled={busy} onClick={() => choose(null)}>Clear default</Button>
      </div>}
      {available.length > 0 && <section className="grid min-w-0 gap-2">
        <SectionHeader title={saved || remoteDefault ? "Other available agents" : "Available agents"} />
        <ul className="min-w-0 divide-y divide-border border-y border-border">{available.map(row)}</ul>
      </section>}
      {setup.length > 0 && <section className="grid min-w-0 gap-2">
        <SectionHeader title="Needs setup" description={!available.length && !saved && !remoteDefault ? "Sign in to an agent or start a model server to get started." : undefined} />
        <ul className="min-w-0 divide-y divide-border border-y border-border">{setup.map(row)}</ul>
      </section>}
      {!remoteDefault && remote}
      {questions && questions.agents.length > 0 && <section className="grid gap-2">
        <SectionHeader title="Requests from Yoomi" description={`Last ${questions.days} days on this computer. Your provider may count other usage.`} />
        <Table>
          <TableHeader><TableRow><TableHead>Agent</TableHead><TableHead>Model</TableHead><TableHead className="text-right">Requests</TableHead><TableHead className="text-right">Tokens in</TableHead><TableHead className="text-right">Tokens out</TableHead></TableRow></TableHeader>
          <TableBody>
            {questions.agents.flatMap(a => a.models.map((m, i) => <TableRow key={a.agent + m.model}>
              <TableCell className="align-top font-medium">{i === 0 && <>{a.name}<span className="block text-xs font-normal text-muted-foreground">{a.uses.map(u => `${uses[u.use ?? "other"]} ${u.questions.toLocaleString("en")}`).join(", ")}, last {ago(a.lastAt)}</span></>}</TableCell>
              <TableCell className="align-top">{m.model === null ? "Default model" : named({ model: m.model, effort: null }, readings[a.agent]?.data?.models).model}</TableCell>
              <TableCell className="text-right align-top tabular-nums">{m.questions.toLocaleString("en")}</TableCell>
              {m.questions === m.uncounted ? <TableCell colSpan={2} className="text-right align-top text-muted-foreground">Not counted by the agent</TableCell>
                : <><TableCell className="text-right align-top tabular-nums">{m.inputTokens.toLocaleString("en")}</TableCell><TableCell className="text-right align-top tabular-nums">{m.outputTokens.toLocaleString("en")}</TableCell></>}
            </TableRow>))}
          </TableBody>
        </Table>
      </section>}
      <div className="min-w-0 divide-y divide-border border-t border-border">
        {all.some(a => !a.managed) && <details>
          <summary className="cursor-pointer py-3 text-xm font-medium focus-ring">Tested versions</summary>
          <dl className="grid gap-2 pb-4 text-xs">
            {all.filter(a => !a.managed).map(a => <div key={a.id} className="flex flex-wrap justify-between gap-2 [overflow-wrap:anywhere]">
              <dt>{a.name}{a.maker !== a.name && ` · ${a.maker}`}</dt><dd className="text-muted-foreground">{a.tested ?? "Untested"}</dd>
            </div>)}
          </dl>
        </details>}
        <details>
          <summary className="cursor-pointer py-3 text-xm font-medium focus-ring">Add a custom command or server</summary>
          <p className="mb-3 max-w-[72ch] text-xm text-muted-foreground">Edit <code>~/.bluefold/agents.json</code>. Commands read from standard input and print one JSON object. Servers must support OpenAI chat completions. For <code>key</code>, enter the environment variable name. Never paste the secret.</p>
          <CodeBlock title="agents.json" label="Example" code={example} />
        </details>
      </div>
    </div>
  )
}
