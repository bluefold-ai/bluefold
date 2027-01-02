import { useEffect, useRef, useState } from "react"
import { ChevronRight, RefreshCw } from "lucide-react"
import { call, useCall } from "@/api"
import { Button } from "@/components/ui/button"
import { CopyButton } from "@/components/ui/copy-button"
import { Input } from "@/components/ui/input"
import { Textarea } from "@/components/ui/textarea"
import type { Area } from "@/lib/team"
import { cn } from "@/lib/utils"
import { ProblemNote } from "@/parts/state"
import { areas, Review, selectStyle, type TaskProps } from "@/parts/team-common"

export type MemoryRef = { id: string; stamp: string }
type Text = { title: string; context: string }
type Local = MemoryRef & Text & {
  external: false; result: Exclude<keyof typeof outcomes, "hypothesis">
  head: string; at: string; detail: string; note: string; shared: boolean; template: Text | null
}
type Lesson = Local | (MemoryRef & Text & { external: true; result: "hypothesis" })
type PickerProps = { project: string; area: Area; value: MemoryRef[]; onChange: (value: MemoryRef[]) => void }
const outcomes = {
  improved: "Confirmed improvement", regression: "Regression", worse: "Metric worsened", failed: "Check failed", passed: "Check passed",
  unchanged: "No gain", inconclusive: "Inconclusive", hypothesis: "Shared hypothesis",
}
const actions = {
  share: { title: "Share this method?", confirm: "Share method", text: "Other projects on this device will see only the hypothesis below. Each project needs to run its own comparison." },
  revoke: { title: "Withdraw this method?", confirm: "Revoke", text: "This stops new uses of this shared method. Existing conversations will keep their copies." },
  forget: { title: "Forget this lesson?", confirm: "Forget", text: "This deletes the memory and its note and withdraws any shared method. Saved team sessions keep their original results." },
  note: { title: "Edit project note", confirm: "Save note", text: "Notes stay in this project. An agent receives your note only when you include the lesson in a reviewed plan." },
}
type Edit = { lesson: Local; action: keyof typeof actions }

function ChangeLesson({ edit, project, close, reload }: { edit: Edit; project: string; close: () => void; reload: () => void }) {
  const { lesson, action } = edit
  const { id, stamp } = lesson
  const [note, setNote] = useState(lesson.note)
  const { title, text, confirm } = actions[action]
  const preview = action === "share" || action === "revoke" ? lesson.template : null
  return <Review title={title} description={text} confirm={confirm} danger={action === "forget"} cancel={close}
    submit={async () => {
      await call("team_memory_action", { project, id, stamp, action, approved: true, ...(action === "note" && { note }) })
      close()
      reload()
    }}>
    <p className="font-medium">{preview?.title ?? lesson.title}</p>
    <p>{preview?.context ?? lesson.detail}</p>
    {action === "note" && <Textarea aria-label="Project note" placeholder="What should the next attempt keep or avoid?"
      value={note} onChange={e => setNote(e.target.value)} maxLength={1000} />}
  </Review>
}

function Stamp({ lesson }: { lesson: Lesson }) {
  return <span className="flex flex-wrap items-baseline gap-x-2 text-xs text-muted-foreground">
    <span className={cn(lesson.result === "improved" && "text-success",
      ["regression", "worse", "failed"].includes(lesson.result) && "text-warning", lesson.external && "text-action-ink")}>
      {outcomes[lesson.result]}
    </span>
    {!lesson.external && <>
      <time dateTime={lesson.at}>{new Date(lesson.at).toLocaleDateString("en-US")}</time>
      <code>{lesson.head.slice(0, 8)}</code>
      {lesson.shared && <span>Shared</span>}
    </>}
  </span>
}

const filters = {
  all: "All lessons", improved: "Confirmed improvements", failed: "Failures and regressions",
  received: "Shared with this project", sent: "Shared by this project",
}

function matchesFilter(item: Lesson, group: string) {
  if (group === "received") return item.external
  if (group === "sent") return !item.external && item.shared
  if (group === "failed") return ["failed", "regression", "worse"].includes(item.result)
  return group === "all" || group === item.result
}

function MemoryList({ project, area, picker, active }: { project: string; area: Area; picker?: PickerProps; active?: boolean }) {
  const [query, setQuery] = useState("")
  const [edit, setEdit] = useState<Edit>()
  const [group, setGroup] = useState("all")
  const wasActive = useRef(active)
  const { data, problem, reload } = useCall<Lesson[]>("team_memory", { project, area, query }, active ? 3000 : undefined)
  useEffect(() => {
    if (!active && wasActive.current) reload()
    wasActive.current = active
  }, [active, reload])
  const visible = data?.filter(item => matchesFilter(item, group))
  return <div className="grid min-w-0 content-start gap-2 text-xm [overflow-wrap:anywhere]">
    <div className="flex items-center gap-1">
      <Input aria-label="Search memory" size="sm" value={query} placeholder="Search memory" maxLength={256}
        onChange={e => setQuery(e.target.value)} suggestions={data?.map(item => item.title) ?? []} />
      <Button variant="ghost" size="icon-sm" aria-label="Refresh memory" onClick={reload}><RefreshCw /></Button>
    </div>
    {(group !== "all" || data && data.length > 1) && <select aria-label="Filter lessons" className={selectStyle}
      value={group} onChange={e => setGroup(e.target.value)}>
      {Object.entries(filters).map(([key, label]) => <option key={key} value={key}>{label}</option>)}
    </select>}
    {picker && <div className="flex flex-wrap items-center gap-1 text-xs text-muted-foreground">
      <span className="mr-auto">{picker.value.length} of 3 selected</span>
      {!!picker.value.length && <Button size="xs" variant="link" onClick={() => picker.onChange([])}>Clear selection</Button>}
    </div>}
    <ProblemNote problem={problem} />
    {!data && !problem && <p role="status" className="text-muted-foreground">Loading memory…</p>}
    {visible && !visible.length && <p className="text-muted-foreground">{query || group !== "all" ? "No lessons match these filters."
      : "No lessons yet. Compare two versions or run an experiment to save a result."}</p>}
    <div className={cn("min-w-0 divide-y", picker && "max-h-72 overflow-auto")}>
      {visible?.map(lesson => {
        const selected = picker?.value.find(item => item.id === lesson.id)
        const stale = selected && selected.stamp !== lesson.stamp
        return <article key={lesson.id} className="min-w-0 py-3">
          {picker ? <label className="flex cursor-pointer items-start gap-2">
            <input type="checkbox" aria-label={"Include " + lesson.title} checked={!!selected}
              disabled={!selected && picker.value.length >= 3} className="mt-0.5 shrink-0"
              onChange={e => picker.onChange(e.target.checked ? [...picker.value, { id: lesson.id, stamp: lesson.stamp }]
                : picker.value.filter(ref => ref.id !== lesson.id))} />
            <span className="min-w-0">
              <Stamp lesson={lesson} />
              <span className="line-clamp-2 font-medium" title={lesson.title}>{lesson.title}</span>
              {stale && <span className="text-xs text-warning">Lesson changed. Deselect and review again.</span>}
            </span>
          </label> : <div className="flex items-start gap-2">
            <div className="min-w-0 flex-1">
              <Stamp lesson={lesson} />
              <h3 className="mt-1 font-medium">{lesson.title}</h3>
            </div>
            <CopyButton label="Copy lesson" value={lesson.context} />
          </div>}
          {picker ? <details className="mt-1 ml-5 text-xs">
            <summary className="cursor-pointer rounded-sm text-action-ink focus-ring">Preview context</summary>
            <p className="mt-1 whitespace-pre-wrap">{lesson.context}</p>
          </details> : <>
            <p className="mt-1.5 text-muted-foreground">{lesson.external ? lesson.context : lesson.detail}</p>
            {!lesson.external && <>
              {lesson.note && <p className="mt-2 border-l-2 pl-2 whitespace-pre-wrap">{lesson.note}</p>}
              <div className="mt-2 flex flex-wrap items-center gap-1">
                {lesson.template && <Button size="xs" variant="outline" onClick={() => setEdit({ lesson, action: lesson.shared ? "revoke" : "share" })}>
                  {lesson.shared ? "Revoke" : "Share method"}
                </Button>}
                <Button variant="ghost" size="xs" onClick={() => setEdit({ lesson, action: "note" })}>Edit note</Button>
                <Button variant="ghost" size="xs" className="ml-auto text-muted-foreground"
                  onClick={() => setEdit({ lesson, action: "forget" })}>Forget</Button>
              </div>
            </>}
          </>}
        </article>
      })}
    </div>
    {data && data.length >= 100 && <p className="text-xs text-muted-foreground">Showing recent results. Search by goal, date or commit to find older lessons.</p>}
    {edit && <ChangeLesson project={project} edit={edit} close={() => setEdit(undefined)} reload={reload} />}
  </div>
}

export function MemoryPicker(props: PickerProps) {
  const [open, setOpen] = useState(false)
  return <details className="group min-w-0 border-t pt-3" onToggle={e => setOpen(e.currentTarget.open)}>
    <summary className="flex cursor-pointer items-center gap-1 rounded-sm font-medium focus-ring">
      <ChevronRight className="size-4 group-open:rotate-90" />Project memory
      {!!props.value.length && <span className="ml-auto text-xs text-muted-foreground">{props.value.length} selected</span>}
    </summary>
    {open && <div className="mt-2 grid min-w-0 gap-2">
      <p className="text-xs text-muted-foreground">Include earlier results or shared hypotheses in the plan. Recheck them on this project.</p>
      <MemoryList project={props.project} area={props.area} picker={props} />
    </div>}
  </details>
}

export function TeamMemory({ team, project }: TaskProps) {
  return <MemoryLibrary project={project} area={team.area} active={team.active > 0} />
}

export function MemoryLibrary({ project, area: initial, active }: { project: string; area: Area; active?: boolean }) {
  const [area, setArea] = useState<Area>(initial)
  return <section className="min-h-0 min-w-0 flex-1 overflow-auto p-4 text-xm">
    <header className="mb-3 grid gap-2">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h2 className="font-medium">Project memory</h2>
        <select aria-label="Memory area" value={area} className={cn(selectStyle, "w-auto")}
          onChange={e => setArea(e.target.value as Area)}>
          {Object.entries(areas).map(([key, label]) => <option key={key} value={key}>{label}</option>)}
        </select>
      </div>
      <p className="text-xs text-muted-foreground">These lessons survive team deletion. Include them when planning a new goal. Only confirmed improvements can be shared.</p>
    </header>
    <MemoryList key={area} project={project} area={area} active={active} />
  </section>
}
