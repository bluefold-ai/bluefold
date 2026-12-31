import { useEffect, useRef, useState } from "react"
import { call, useAction, useCall } from "@/api"
import { compareWindow, type Measure, type Stream, type VerificationPlan } from "@/lib/investigation"
import type { Observation } from "@/lib/observation-memory"

// A check belongs to the active workload rather than its transient dialog.
// Closing a page stops polling normally. Reopening it restores only local data.
export function useObservations(scope: string | null, visible: boolean, readStreams: () => Stream[], interval?: number,
  failed = false) {
  const [choice, select] = useState<{ scope: string | null; stage: string; key: Measure; minimum: string }>()
  const [completed, done] = useState<{ scope: string; row: Observation }>()
  const [expanded, expand] = useState(false)
  const [retry, refresh] = useState(0)
  const saving = useRef<string | null>(null)
  const action = useAction()
  const { run } = action
  const pending = useCall<VerificationPlan | null>(scope ? "verification_plan" : null, { scope })
  const check = pending.data
  const { data, problem, reload } = useCall<Observation[]>(scope && visible ? "observation_history" : null, { scope })
  const streams = visible || check ? readStreams() : []
  const progress = check && (check.interval === interval ? compareWindow(check, streams, interval) : { invalid: true })
  const last = check && streams.find(s => s.key === check.metric && s.source === check.source)?.points.at(-1)
  const latest = completed?.scope === scope ? completed.row : undefined
  const refreshPlan = pending.reload

  useEffect(() => {
    if (!check || !scope || !progress?.record || saving.current === check.id) return
    saving.current = check.id
    const record = { ...progress.record, failed: failed || progress.record.failed }
    void run(async () => {
      try {
        const rows = await call<Observation[]>("observation_history", { scope, record, plan: check.id })
        done({ scope, row: rows[0] })
        reload()
      } finally {
        refreshPlan()
      }
    })
  }, [progress, check, run, scope, reload, refreshPlan, failed, retry])

  function update(args: object) {
    if (!scope || action.going) return
    void run(async () => {
      try {
        await call("verification_plan", { scope, ...args })
        done(undefined)
      } finally {
        refreshPlan()
      }
    })
  }
  async function append(record: object) {
    if (!scope) return
    await call("observation_history", { scope, record })
    reload()
  }
  function target(stage: string, baseline: Stream[]) {
    const selected = choice?.scope === scope && choice.stage === stage ? choice : undefined
    const stream = baseline.find(s => selected?.key === s.key) ?? baseline[0]
    const minimum = selected && stream?.key === selected.key ? selected.minimum : "0"
    const goal = Number(minimum)
    return {
      stream, minimum, goal: minimum.trim() && Number.isFinite(goal) && goal >= 0 && goal <= 100 ? goal : undefined,
      choose: (key: Measure) => select({ scope, stage, key, minimum: "0" }),
      edit: (value: string) => select({ scope, stage, key: stream.key, minimum: value }),
    }
  }
  const status = !check ? undefined : action.problem ? "Check needs attention" : progress?.saved ? "Baseline saved" :
    progress?.waiting ? "Waiting for deployment" : progress?.invalid ? "Check interrupted" :
    progress?.record ? "Saving observation" : (progress?.count ?? 0) + " of 3 new readings"
  function retrySave() {
    saving.current = null
    refresh(n => n + 1)
    refreshPlan()
    action.clear()
  }
  return { check, update, latest, last, progress, data, problem: pending.problem ?? problem, action, expanded, expand,
    streams, scope, append, interval, target, status, retrySave }
}

export type Observations = ReturnType<typeof useObservations>
