import { useState } from "react"
import { ArrowRight } from "lucide-react"
import { call, useAction, useCall } from "@/api"
import { Button } from "@/components/ui/button"
import { count } from "@/lib/words"
import { PatchDetails } from "@/parts/harness-patch"
import { readingActions, type ReadingLaneProps } from "@/parts/reading-source"
import { MissingBaseline, ReadingAnalysis } from "@/parts/reading-analysis"
import { ReadingSuggestion, useReadingPlan } from "@/parts/reading-advisor"
import { ProblemNote } from "@/parts/state"
import type { HarnessPatch, Trace } from "@/parts/trace"
import { useNativeWindows } from "@/platform"
import { at } from "@/route"

type Case = Pick<Trace, "id" | "revision" | "name" | "version" | "example"> & { evidence: string }
type Preview = {
  stamp: string; count: number; passes: number; target: string; patch: HarnessPatch
  successfulRetries: number; recoveryCases: { name: string }[]
}
const small = "text-xs leading-5 text-muted-foreground"
const select = "h-control-md min-w-0 w-full truncate rounded-md border border-input bg-field-surface px-2 font-normal focus-ring"

export function ReadingRetry({ project, excerpt, preset, initialBaseline, close, setBusy, onSaved }: ReadingLaneProps) {
  const windows = useNativeWindows()
  const [selected, choose] = useState(initialBaseline)
  const [choice, limit] = useState<number>()
  const [saved, setSaved] = useState<Trace>()
  const action = useAction()
  const options = useCall<Case[]>(saved ? null : "reading_retry_options", { project })
  const row = selected ? options.data?.find(item => item.id === selected) : options.data?.[0]
  const local = useReadingPlan(project, "agent", row?.id, excerpt)
  const value = preset ?? choice ?? local.data?.value ?? 1
  const args = { project, id: row?.id, revision: row?.revision, excerpt, value }
  const preview = useCall<Preview>(row && !local.loading ? "preview_reading_retry" : null, args)
  const plan = preview.data
  const problem = options.problem ?? preview.problem ?? action.problem
  function save() {
    if (!plan || !row || problem || action.going) return
    setBusy(true)
    void action.run(async () => {
      setSaved(await call<Trace>("save_reading_retry", { ...args, stamp: plan.stamp }))
      onSaved()
    }).finally(() => setBusy(false))
  }

  if (saved) {
    const manual = windows || (saved.changeReading?.count ?? 0) > 12
    return <section className="grid min-w-0 gap-3">
      <p role="status">Saved for {saved.name} · {saved.version}. No tests have started.</p>
      {manual && <p className={small}>{windows ? "Local workflows require WSL 2 on Windows." : "Local workflows support up to 12 cases."} Copy the patch into your test adapter, then import the results to verify the change.</p>}
      {saved.changeHarness && <PatchDetails patch={saved.changeHarness.patch} />}
      <div className="flex flex-wrap justify-end gap-2">
        <Button variant="outline" asChild><a href={at("cycle", "verify", saved.id)} onClick={close}>Review plan</a></Button>
        <Button asChild><a href={manual ? at("regression", "case-" + saved.id) : at("cycle", "workflow", saved.id)} onClick={close}>
          {manual ? "Verify change" : "Review workflow"}<ArrowRight />
        </a></Button>
      </div>
    </section>
  }

  if (!row && options.data?.length) return <MissingBaseline
    rows={options.data.map(t => ({ key: t.id, label: t.name + " · " + t.version }))} choose={key => { choose(key); action.clear() }} />

  return <section aria-label="Retry experiment" className="grid min-w-0 gap-3">
    {!options.data && !problem && <p role="status">Checking for failed cases with retries…</p>}
    {!row && options.data && !problem && <>
      <p>No unplanned regression failures with a recorded retry. Import a trace where the same tool ran again with the same arguments after an error, then label the case for regression.</p>
      <div className="flex flex-wrap gap-2">
        <Button size="sm" variant="outline" asChild><a href={at("import")} onClick={close}>Import trace</a></Button>
        <Button size="sm" variant="ghost" asChild><a href={at("eval")} onClick={close}>Review cases<ArrowRight /></a></Button>
      </div>
    </>}
    {row && <>
      <fieldset className="grid min-w-0 grid-cols-[minmax(0,1fr)_8rem] gap-3 font-medium" disabled={action.going}>
        <label className="grid min-w-0 gap-1.5">Failed baseline case
          <select className={select} value={row.id} onChange={e => { choose(e.target.value); limit(undefined); action.clear() }}>
            {options.data?.map(item => <option value={item.id} key={item.id}>{item.name} · {item.version}{item.example && " · Sample"}</option>)}
          </select>
        </label>
        <label className="grid min-w-0 gap-1.5">Max retries
          <select className={select} disabled={preset != null} value={value} onChange={e => { limit(Number(e.target.value)); action.clear() }}>
            {[0, 1, 2, 3].map(n => <option key={n} value={n}>{n === 0 ? "0 · No retries" : n}</option>)}
          </select>
        </label>
      </fieldset>
      <p className={small}>{row.evidence} Current limit unknown.</p>
      <ReadingSuggestion project={project} lane="agent" baseline={row.id} excerpt={excerpt} local={local}
        current={value} apply={n => { limit(n); action.clear() }} />
      {!plan && !problem && <p role="status">Checking the regression suite…</p>}
      {plan && <div className="grid min-w-0 gap-2 border-y py-3">
        <p>{value === 0 ? "Disable retries on eligible reads." : "Allow up to " + count(value, "retry", "retries") + " after a transient read error."} Keep the first attempt, fallback and all writes unchanged.</p>
        {!!plan.successfulRetries && <p className={value === 0 ? "text-xs leading-5 text-warning" : small}>
          {count(plan.successfulRetries, "successful retry", "successful retries")} in this baseline · {plan.recoveryCases.map(item => item.name).join(", ")}.
          {value === 0 && " Disabling retries may break these cases."}
        </p>}
        <p>{plan.target}</p>
        <details className={small}>
          <summary className="w-fit cursor-pointer focus-ring">View patch · {plan.passes} of {plan.count} baseline cases passed</summary>
          <PatchDetails patch={plan.patch} />
        </details>
      </div>}
      <ReadingAnalysis project={project} lane="agent" baseline={row.id} value={value} enabled={!!plan} busy={action.going} close={close} />
      <div className={readingActions}>
        <p className={small + " mr-auto"}>Save locally. Running requires approval.</p>
        <Button disabled={!plan || !!problem || action.going} loading={action.going} onClick={save}>Save retry experiment</Button>
      </div>
    </>}
    <ProblemNote problem={problem}>
      <Button variant="link" size="xs" onClick={() => { action.clear(); options.reload(); preview.reload() }}>Reload cases</Button>
    </ProblemNote>
  </section>
}
