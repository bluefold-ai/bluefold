import { createContext, useContext } from "react"
import { CodeXml } from "lucide-react"
import type { ServingRun } from "@/lib/serving-results"
import type { Kernel } from "@/lib/nsight"
import type { TrainingBaseline } from "@/parts/training-code-comparison"
import { Button } from "@/components/ui/button"
import { useNativeWindows } from "@/platform"
import type { Trace } from "@/parts/trace"

// Measurements are local to this task. Only the editable instruction reaches code_preview.
export type CodeExperiment = { name: string; instruction: string } & (
  | { workspace: "agent" }
  | { workspace: "inference"; kernel?: Kernel; serving?: ServingRun }
  | { workspace: "training"; baseline?: TrainingBaseline; rollouts?: boolean }
)
export type CodeIntent = { setting?: { path: string; instruction: string }; experiment?: CodeExperiment; source?: string; previewFile?: string; plan?: { id: string; name: string; instruction: string; regression: boolean } }

// Keep source paths and private change plans out of the URL.
export const CodeLaunch = createContext<(intent: CodeIntent) => void>(() => {})
export const useCodeLaunch = () => useContext(CodeLaunch)

export function EditExperiment({ label, experiment }: { label: string; experiment: CodeExperiment }) {
  const launch = useCodeLaunch()
  if (useNativeWindows()) return null
  return <Button type="button" size="sm" variant="outline" onClick={() => launch({ experiment })}><CodeXml />{label}</Button>
}

export function EditPlan({ trace }: { trace: Trace }) {
  const launch = useCodeLaunch()
  const windows = useNativeWindows()
  const instruction = trace.changeNote
  if (windows || !instruction) return null
  return <Button size="sm" variant="outline" onClick={() => launch({ plan: {
    id: trace.id, name: trace.name, instruction, regression: trace.use === "regression"
  } })}>Edit code</Button>
}
