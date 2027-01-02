import { useRef, useState, type FormEvent } from "react"
import { Plus, PlugZap, Server } from "lucide-react"
import { call, useAction, type Agent } from "@/api"
import { Button } from "@/components/ui/button"
import { Field, FieldDescription, FieldLabel } from "@/components/ui/field"
import { Input } from "@/components/ui/input"
import { SectionHeader } from "@/components/ui/page-header"
import { readyAgent, useAgentChoice } from "@/parts/agent-switcher"
import { CopyButton } from "@/components/ui/copy-button"
import { ForgetResource } from "@/parts/resource-controls"
import { ProblemNote } from "@/parts/state"
import { at } from "@/route"

function ServerForm({ close, onAdded }: { close: () => void; onAdded: () => void }) {
  const { busy, discover } = useAgentChoice()
  const save = useAction()
  function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    if (save.going || busy) return
    const fields = new FormData(event.currentTarget)
    const field = (name: string) => String(fields.get(name) ?? "").trim()
    void save.run(async () => {
      await call("add_model_server", { name: field("name"), address: field("address"), model: field("model"), key_env: field("key_env") || null })
      onAdded()
      close()
      discover(true)
    })
  }
  return (
    <form id="server-form" aria-label="Add model server" onSubmit={submit} autoComplete="off" className="grid min-w-0 gap-4 rounded-(--radius-panel) border border-border bg-card p-panel">
      <fieldset disabled={save.going} className="grid min-w-0 gap-4 sm:grid-cols-2">
        <Field>
          <FieldLabel htmlFor="server-name">Server name</FieldLabel>
          <Input id="server-name" name="name" autoFocus required maxLength={80} placeholder="Research cluster" />
        </Field>
        <Field>
          <FieldLabel htmlFor="server-address">Base URL</FieldLabel>
          <Input id="server-address" name="address" type="url" required spellCheck={false} autoCapitalize="none" aria-describedby="server-url-help" placeholder="https://gpu.example.org/v1" />
          <FieldDescription id="server-url-help">Use HTTPS or an SSH tunnel such as <code className="break-all">http://127.0.0.1:8000/v1</code>. Leave credentials out of the URL.</FieldDescription>
        </Field>
        <Field>
          <FieldLabel htmlFor="server-model">Model ID</FieldLabel>
          <Input id="server-model" name="model" required maxLength={256} spellCheck={false} autoCapitalize="none" aria-describedby="server-model-help" placeholder="team/model" />
          <FieldDescription id="server-model-help">Use the exact model ID served by the endpoint.</FieldDescription>
        </Field>
        <Field>
          <FieldLabel htmlFor="server-key">Key environment variable</FieldLabel>
          <Input id="server-key" name="key_env" maxLength={128} pattern="(?:YOOMI|BLUEFOLD|POMI|LOOPOMI)_GPU_[A-Z0-9_]+" title="Start with YOOMI_GPU_ and use uppercase letters, digits or underscores." spellCheck={false} autoCapitalize="none" aria-describedby="server-key-help" placeholder="YOOMI_GPU_KEY" />
          <FieldDescription id="server-key-help">Optional. Set the variable before starting Yoomi. Enter only its name, beginning with <code>YOOMI_GPU_</code>. Never paste the secret.</FieldDescription>
        </Field>
      </fieldset>
      <ProblemNote problem={save.problem} />
      <div className="flex flex-wrap items-center gap-2">
        <Button type="submit" loading={save.going} disabled={busy}>Save server</Button>
        <Button type="button" variant="ghost" disabled={save.going} onClick={close}>Cancel</Button>
        <span className="text-xs text-muted-foreground">Saving stores the settings locally. Choose Test it to send a request.</span>
      </div>
    </form>
  )
}

function ServerRow({ server, onAsked }: { server: Agent; onAsked: () => void }) {
  const { ask, busy, choose, discover, preference } = useAgentChoice()
  const test = useAction(), forget = useAction()
  const [seconds, setSeconds] = useState<number | null>(null)
  // A saved selection must still be removable when its environment variable is missing.
  const selected = preference?.agent === server.id
  const ready = readyAgent(server)
  const model = server.models?.[0] ?? null
  function sendTest() {
    setSeconds(null)
    void test.run(async () => {
      const answer = await ask<{ seconds: number }>("test_agent", {}, { agent: server.id, model, effort: null })
      setSeconds(answer.seconds)
    }).then(onAsked)
  }
  return (
    <li className="grid min-w-0 gap-x-5 gap-y-2 py-3 sm:grid-cols-[minmax(0,1fr)_auto]">
      <div className="min-w-0 [overflow-wrap:anywhere]">
        <div className="flex flex-wrap items-center gap-2"><Server className="size-4 text-muted-foreground" /><h3 className="text-sm font-medium">{server.name}</h3><span className="text-xs text-muted-foreground">· {ready ? "Configured" : "Missing key"}{selected && " · Selected"}</span></div>
        <div className="mt-1 flex flex-wrap items-center gap-x-1.5 text-xs text-muted-foreground">
          <code>{model}</code>{model && <CopyButton value={model} label={"Copy model ID for " + server.name} size="icon-xs" />}
          <span>{server.address}</span>{server.keyEnv && <code>· {server.keyEnv}</code>}
        </div>
        {server.note && <p className="mt-1 text-xm text-warning">{server.note}</p>}
        {seconds !== null && <p role="status" className="mt-1 text-sm text-success">Server answered in {seconds.toFixed(1)} s.</p>}
        {selected && <p className="mt-1 text-xs text-muted-foreground">Deselect this server before removing it.</p>}
        <ProblemNote problem={test.problem ?? forget.problem} className="mt-3" />
      </div>
      <div className="flex flex-wrap items-start gap-2">
        <Button size="sm" variant="outline" disabled={busy || forget.going || (!selected && !ready)} onClick={() => choose(selected ? null : server)}>{selected ? "Deselect" : "Select"}</Button>
        <Button size="sm" variant="ghost" disabled={!ready || forget.going} loading={test.going} onClick={sendTest}><PlugZap aria-hidden="true" />Test it</Button>
        <ForgetResource name={server.name} disabled={selected || busy || test.going} loading={forget.going}
          description="This removes the saved connection from Yoomi. The server will keep running."
          forget={() => void forget.run(async () => {
            await call("forget_model_server", { agent: server.id })
            discover(true)
          })} />
      </div>
    </li>
  )
}

export function RemoteGPU({ servers, onAsked, onAdded, adding, setAdding }: {
  servers: Agent[]; onAsked: () => void; onAdded: () => void; adding: boolean; setAdding: (value: boolean) => void
}) {
  const trigger = useRef<HTMLButtonElement>(null)
  return (
    <section className="grid min-w-0 gap-3" aria-labelledby="remote-gpu">
      <SectionHeader title="Remote GPU" titleId="remote-gpu"
        description={<>Use an OpenAI-compatible model server for inference. Prompts travel to the server even through an SSH tunnel. Test requests may incur charges. For remote training, <a href={at("computers")} className="underline underline-offset-2 focus-ring">connect a computer</a>.</>}
        actions={<Button ref={trigger} size="sm" variant="outline" aria-expanded={adding} aria-controls={adding ? "server-form" : undefined} onClick={() => adding ? document.getElementById("server-name")?.focus() : setAdding(true)}><Plus aria-hidden="true" />Add model server</Button>} />
      {adding && <ServerForm onAdded={onAdded} close={() => { setAdding(false); trigger.current?.focus() }} />}
      {servers.length > 0 && <ul className="min-w-0 divide-y divide-border border-y border-border">
        {servers.map(server => <ServerRow key={server.id} server={server} onAsked={onAsked} />)}
      </ul>}
    </section>
  )
}
