import { lazy, Suspense, useState, type ReactNode } from "react"
import type { Turn } from "@/lib/inference-agent"
import { Bot } from "lucide-react"
import { Button } from "@/components/ui/button"
import { useAction } from "@/api"
import { ProblemNote } from "./state"
import type { Evidence, Investigation } from "@/lib/inference-agent-evidence"
import { useNativeWindows } from "@/platform"

const Session = lazy(() => import("./inference-agent-session"))

export type Handoff = (turn: Turn, goal: string) => ReactNode

export function FlowAgent({ origin, snapshot, pause, locate, sourceId, handoff }: {
  origin: object | string; snapshot: () => Investigation | Promise<Investigation>; pause?: () => void; handoff?: Handoff
  locate: (row: Evidence) => void; sourceId?: string
}) {
  const windows = useNativeWindows()
  const [start, setStart] = useState<{ origin: typeof origin; data: Investigation; seq: number; status: string; handoff?: Handoff }>()
  const [open, show] = useState(false)
  const prepare = useAction()
  if (start && start.origin !== origin) {
    setStart(undefined)
    show(false)
  }
  if (windows) return null
  function begin() {
    if (prepare.going) return
    pause?.()
    void prepare.run(async () => {
      // Keep the draft's baseline and approval stamp tied to the same snapshot as the evidence.
      const data = await snapshot()
      setStart({ origin, data, handoff, seq: (start?.seq ?? 0) + 1, status: "Resume investigation" })
      if (!start) show(true)
    })
  }
  return <>
    <Button size="sm" variant="outline" loading={prepare.going} onClick={() => {
      if (!start) return begin()
      pause?.()
      show(true)
    }}><Bot />{start?.status ?? "Investigate with agent"}</Button>
    {!open && <ProblemNote problem={prepare.problem} />}
    {start && <Suspense fallback={<span role="status">Opening investigation…</span>}>
      <Session key={start.seq} data={start.data} open={open} show={show} restart={begin}
        status={status => setStart(current => current?.data === start.data ? { ...current, status } : current)}
        sourceId={sourceId} handoff={start.handoff} locate={row => { show(false); locate(row) }} preparation={prepare} />
    </Suspense>}
  </>
}
