import { useState } from "react"
import { ArrowLeft, ArrowRight, ExternalLink, Library, Trash2 } from "lucide-react"
import { call, useAction, useCall } from "@/api"
import { Button } from "@/components/ui/button"
import { Dialog, DialogContent, DialogDescription, DialogHeader, DialogTitle, DialogTrigger } from "@/components/ui/dialog"
import type { ReadingLane } from "@/lib/reading-method"
import { count } from "@/lib/words"
import { at } from "@/route"
import { ReadingRetry } from "./reading-retry"
import { ReadingInference } from "./reading-inference"
import { ReadingTraining } from "./reading-training"
import { ProblemNote } from "./state"

type Method = { lane: ReadingLane; value: number }
type Result = Method & { id: string; detail: string; route: string[]; stamp: string; shared: boolean }
type Methods = { available: Method[]; verified: Result[] }
const forms = { agent: ReadingRetry, inference: ReadingInference, training: ReadingTraining }
const small = "text-xs leading-5 text-muted-foreground"

function label({ lane, value }: Method) {
  if (lane === "agent") return "Agent · " + count(value, "retry", "retries")
  if (lane === "inference") return "Inference · " + count(value, "concurrent request")
  return "Post-training · " + count(value, "training step")
}

function LibraryView({ project, close, busy, setBusy }: {
  project: string; close: () => void; busy: boolean; setBusy: (value: boolean) => void
}) {
  const { data, problem, reload } = useCall<Methods>("reading_methods", { project })
  const action = useAction()
  const [confirm, ask] = useState<Result | Method>()
  const [preset, choose] = useState<Method>()
  const [saved, done] = useState(false)
  function update(method: Method | Result) {
    setBusy(true)
    void action.run(async () => {
      if ("stamp" in method) {
        await call("share_reading_method", { project, lane: method.lane, id: method.id, stamp: method.stamp, approved: true })
      } else {
        await call("remove_reading_method", { ...method, approved: true })
      }
      ask(undefined)
      reload()
    }).finally(() => setBusy(false))
  }
  if (preset) {
    const Lane = forms[preset.lane]
    return <>
      <DialogHeader>
        <DialogTitle>{saved ? "Experiment saved" : label(preset)}</DialogTitle>
        <DialogDescription>{saved ? "Nothing has started." : "Choose a baseline in this project. Check the setting again on your own data."}</DialogDescription>
      </DialogHeader>
      <Lane project={project} close={close} setBusy={setBusy} onSaved={() => done(true)}
        preset={preset.value} excerpt={{ reuse: preset }} />
      {!saved && <Button variant="ghost" className="justify-self-start" disabled={busy} onClick={() => choose(undefined)}>
        <ArrowLeft />All methods
      </Button>}
    </>
  }
  if (confirm) {
    const sharing = "stamp" in confirm
    return <>
      <DialogHeader>
        <DialogTitle>{sharing ? "Share this setting?" : "Remove this setting?"}</DialogTitle>
        <DialogDescription>{sharing ? "Other projects on this device will see only the setting below. Source text, project details and results stay here." :
          "This removes the setting from the shared list on this device. Existing drafts and results stay in their projects."}</DialogDescription>
      </DialogHeader>
      <p className="font-medium">{label(confirm)}</p>
      <ProblemNote problem={action.problem} />
      <div className="flex justify-end gap-2">
        <Button variant="outline" disabled={busy} onClick={() => { action.clear(); ask(undefined); reload() }}>Cancel</Button>
        <Button loading={action.going} onClick={() => update(confirm)}>{sharing ? "Share setting" : "Remove setting"}</Button>
      </div>
    </>
  }
  return <>
    <DialogHeader>
      <DialogTitle>Reusable methods</DialogTitle>
      <DialogDescription>Share a setting after it improves a result. Each project tests it independently.</DialogDescription>
    </DialogHeader>
    <ProblemNote problem={problem}><Button variant="outline" size="sm" onClick={reload}>Retry</Button></ProblemNote>
    {!data && !problem && <p role="status" className={small}>Checking local evidence…</p>}
    {data && <>
      <section aria-label="Shared on this device" className="grid gap-1">
        <h3 className="font-medium">Shared on this device</h3>
        {!data.available.length && <p className={small}>Share a verified setting below to try it in other projects.</p>}
        <ul className="divide-y">{data.available.map(row =>
          <li key={row.lane + row.value} className="flex flex-wrap items-center gap-1 py-2">
            <span className="mr-auto">{label(row)}</span>
            <Button size="sm" variant="outline" onClick={() => choose(row)}>Try here<ArrowRight /></Button>
            <Button size="icon-sm" variant="ghost" aria-label={"Remove " + label(row)} onClick={() => ask(row)}><Trash2 /></Button>
          </li>)}</ul>
      </section>
      <section aria-label="Verified in this project" className="grid gap-1 border-t pt-3">
        <h3 className="font-medium">Verified in this project</h3>
        {!data.verified.length && <p className={small}>Complete a reading experiment on your own data. A kept retry fix, a faster paired benchmark or a training run that fixes practice cases can qualify. New regressions block sharing.</p>}
        <ul className="divide-y">{data.verified.map(row =>
          <li key={row.id} className="flex flex-wrap items-center gap-2 py-2">
            <div className="mr-auto grid gap-1">
              <a href={at(...row.route)} onClick={close} className="w-fit rounded-sm underline underline-offset-2 focus-ring">
                {label(row)} <ExternalLink className="inline size-3" />
              </a>
              <span className={small}>{row.detail}</span>
            </div>
            {row.shared ? <span className={small}>Shared</span> :
              <Button size="sm" variant="outline" onClick={() => ask(row)}>Share setting</Button>}
          </li>)}</ul>
      </section>
    </>}
  </>
}

export function ReadingReuse({ project }: { project: string | null }) {
  const [open, show] = useState(false)
  const [busy, setBusy] = useState(false)
  if (!project) return null
  return <Dialog open={open} onOpenChange={next => { if (!busy) show(next) }}>
    <DialogTrigger asChild><Button variant="ghost" size="sm"><Library />Reusable methods</Button></DialogTrigger>
    <DialogContent showCloseButton={!busy} className="grid-cols-[minmax(0,1fr)] text-xm [overflow-wrap:anywhere] sm:max-w-xl">
      {open && <LibraryView key={project} project={project} busy={busy} setBusy={setBusy} close={() => show(false)} />}
    </DialogContent>
  </Dialog>
}
