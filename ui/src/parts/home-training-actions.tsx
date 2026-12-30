import { useState } from "react"
import { FlaskConical } from "lucide-react"
import { call, Problem, useAction } from "@/api"
import { Button } from "@/components/ui/button"
import { ProblemNote } from "./state"
import { TrainingRecipe } from "./training-recipe"
import type { NewTrial, TrainingReport } from "./training-workflow"

type Change = { setting: string; value: number }
type Result = {
  recipe?: { model: string; method: string; tuning: string; template: string }
  change?: Change
  settings?: Record<string, number>
}

function ReviewTrial({ project, run, change, settings, recheck }: {
  project: string; run: string; change: Change; settings: Record<string, number>; recheck: () => Promise<void>
}) {
  const action = useAction()
  const [review, show] = useState<{ Trial: typeof NewTrial; options: NonNullable<TrainingReport["trialOptions"]> }>()
  const { setting, value } = change
  const open = () => action.run(async () => {
    await recheck()
    const [{ trialOptions: options }, { NewTrial }] = await Promise.all([
      call<TrainingReport>("training_workflow", { project, run }), import("./training-workflow"),
    ])
    if (!options || !Object.hasOwn(options.values, setting) || Object.keys(settings).length !== Object.keys(options.values).length ||
        Object.entries(options.values).some(([key, before]) => settings[key] !== before)) {
      throw new Problem("The run or its settings changed. Ask Yoomi to review the latest run.", "changed", null, null)
    }
    show({ Trial: NewTrial, options })
  })
  return <>
    <Button type="button" size="sm" variant="outline" loading={action.going} onClick={() => void open()}>
      <FlaskConical />Review proposed trial
    </Button>
    <ProblemNote problem={action.problem} />
    {review && <review.Trial source={{ project, run }} options={review.options} trial={null}
      preset={{ setting, before: settings[setting], after: value }} onClose={() => show(undefined)} />}
  </>
}

export function HomeTrainingActions({ result, project, run, recheck }: {
  result?: Result | null; project: string | null; run?: string; recheck: () => Promise<void>
}) {
  if (result?.recipe) return <TrainingRecipe {...result.recipe} label="Review recipe" />
  if (!project || !run || run === "example" || !result?.change || !result.settings) return null
  const { settings, change } = result
  return <ReviewTrial key={JSON.stringify([project, run, change, settings])}
    project={project} run={run} change={change} settings={settings} recheck={recheck} />
}
