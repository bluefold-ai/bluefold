import { lazy, Suspense, useState } from "react"
import { Bot } from "lucide-react"
import { Button } from "@/components/ui/button"
import type { Evidence, Investigation } from "@/lib/inference-agent-evidence"
import { useNativeWindows } from "@/platform"

const Session = lazy(() => import("./inference-agent-session"))

export function FlowAgent({ origin, snapshot, pause, locate, sourceId }: {
  origin: object; snapshot: () => Investigation; pause?: () => void
  locate: (row: Evidence) => void; sourceId?: string
}) {
  const windows = useNativeWindows()
  const [start, setStart] = useState<{ origin: object; data: Investigation; seq: number; status: string }>()
  const [open, show] = useState(false)
  if (start && start.origin !== origin) {
    setStart(undefined)
    show(false)
  }
  if (windows) return null
  function begin() {
    pause?.()
    setStart({ origin, data: snapshot(), seq: (start?.seq ?? 0) + 1, status: "Resume investigation" })
    show(true)
  }
  return <>
    <Button size="sm" variant="outline" onClick={() => {
      if (!start) return begin()
      pause?.()
      show(true)
    }}><Bot />{start?.status ?? "Investigate with agent"}</Button>
    {start && <Suspense fallback={<span role="status">Opening investigation…</span>}>
      <Session key={start.seq} data={start.data} open={open} show={show} restart={begin}
        status={status => setStart(current => current?.data === start.data ? { ...current, status } : current)}
        sourceId={sourceId} locate={row => { show(false); locate(row) }} />
    </Suspense>}
  </>
}
