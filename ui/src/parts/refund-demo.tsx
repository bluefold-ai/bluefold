import { useState } from "react"
import { call, useAction } from "@/api"
import { Button } from "@/components/ui/button"
import { Dialog, DialogContent, DialogDescription, DialogFooter, DialogHeader, DialogTitle } from "@/components/ui/dialog"
import { ProblemNote } from "@/parts/state"
import type { Trace } from "@/parts/trace"
import { go } from "@/route"

const rules = [
  ["retry", "Retry once", "A second timeout makes the agent assume the refund settled."],
  ["unknown", "Return unknown", "Leave the status unresolved when the receipt is unavailable."],
]

export function RefundDemo({ project, trace }: { project: string; trace: Trace }) {
  const [open, show] = useState(false)
  const [policy, choose] = useState("retry")
  const action = useAction()
  return <>
    <Button size="sm" onClick={() => show(true)}>Try a fix</Button>
    <Dialog open={open} onOpenChange={show}>
      <DialogContent>
        <DialogHeader>
          <DialogTitle>What if the lookup fails?</DialogTitle>
          <DialogDescription>RF-018 was marked settled without a receipt. Try a different rule across the eight sample tasks.</DialogDescription>
        </DialogHeader>
        <fieldset className="grid gap-4 text-xm" disabled={action.going}>
          <legend className="sr-only">Refund policy</legend>
          {rules.map(([id, label, detail]) => <label key={id} className="flex items-start gap-3">
            <input className="mt-1" type="radio" name="policy" value={id} checked={policy === id} onChange={() => choose(id)} />
            <span className="grid gap-1"><span className="font-medium">{label}</span><span className="text-muted-foreground">{detail}</span></span>
          </label>)}
        </fieldset>
        <p className="border-t border-border pt-3 text-xm text-muted-foreground">Loopomi saves the rule as a sample plan and simulates three rounds offline. Round two includes a second timeout. No account, external tools or charges.</p>
        <ProblemNote problem={action.problem} />
        <DialogFooter>
          <Button variant="ghost" disabled={action.going} onClick={() => show(false)}>Cancel</Button>
          <Button loading={action.going} disabled={action.going} onClick={() => void action.run(async () => {
            const result = await call<{ version: string }>("try_refund_fix", { project, id: trace.id, revision: trace.revision, policy })
            go("regression", "case-" + trace.id, result.version)
          })}>Run sample</Button>
        </DialogFooter>
      </DialogContent>
    </Dialog>
  </>
}
