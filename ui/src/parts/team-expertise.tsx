import { ChevronRight } from "lucide-react"
import type { RoleExpertise, TeamExpertise, WorkerSpec } from "@/lib/team"

const state = { pending: "Pending", running: "Checking", passed: "Passed", failed: "Failed", interrupted: "Interrupted" }

function Measurements({ values }: { values: Record<string, unknown> }) {
  return <dl className="mt-1 grid grid-cols-[minmax(0,1fr)_minmax(0,1.4fr)] gap-x-2 gap-y-0.5 tabular-nums">
    {Object.entries(values).map(([label, value]) => <div className="contents" key={label}>
      <dt>{label.replace(/([a-z])([A-Z])/g, "$1 $2")}</dt>
      <dd className="text-foreground">{value && typeof value === "object"
        ? Object.entries(value).map(([key, item]) => key + " " + item).join(" · ") || "—" : String(value)}</dd>
    </div>)}
  </dl>
}

function Specialty({ name, role, preview }: { name: string; role: RoleExpertise; preview: boolean }) {
  return <details className="group/role min-w-0 border-l pl-3">
    <summary className="flex cursor-pointer flex-wrap items-center gap-x-1 rounded-sm focus-ring">
      <ChevronRight className="size-3.5 shrink-0 group-open/role:rotate-90"/>
      <span className="font-medium">{name}</span>
      <span className="text-muted-foreground">· {role.skill.name}</span>
      {!preview && <span className={role.status === "failed" ? "ml-auto text-destructive" : "ml-auto text-muted-foreground"}>
        {state[role.status]}{role.score != null && " " + role.score + "/5"}
      </span>}
    </summary>
    <div className="mt-2 grid gap-2 pl-4 text-muted-foreground">
      <p><strong className="font-medium text-foreground">Skill</strong> · {role.skill.description}</p>
      <p>{role.skill.instructions}</p>
      <div>
        <p><strong className="font-medium text-foreground">Role check</strong> · {role.case.title}</p>
        <span className="font-mono">{role.case.source}</span>
        <details className="mt-1">
          <summary className="cursor-pointer text-action-ink">View exercise</summary>
          <Measurements values={role.case.measurements}/>
          <p className="mt-2">Check each requirement and decide whether all three hold.</p>
          <ol className="list-decimal pl-4">{role.case.requirements.map(rule => <li key={rule}>{rule}</li>)}</ol>
          <p className="mt-2">Choose a next action.</p>
          <ol className="list-[upper-alpha] pl-4">{Object.values(role.case.actions).map(text => <li key={text}>{text}</li>)}</ol>
        </details>
      </div>
      {role.knowledge.map(card => <div key={card.title}>
        <p className="font-medium text-foreground">{card.title}</p>
        <p>{card.text}</p>
        <span className="font-mono">{card.source}</span>
      </div>)}
      {!!role.experience.length && <div className="grid gap-1">
        <p className="font-medium text-foreground">Prior experiments</p>
        {role.experience.map(row => <p key={row.outcome + row.detail}>{row.outcome} · {row.detail}</p>)}
      </div>}
      {role.tools.map(tool => <div key={tool.name}>
        <p className="font-medium text-foreground">{tool.name} · MCP · {tool.access}</p>
        <Measurements values={tool.result}/>
      </div>)}
    </div>
  </details>
}

export function RolePreparation({ expertise, workers, preview = false }: {
  expertise: TeamExpertise; workers: WorkerSpec[]; preview?: boolean
}) {
  const { members, manager, unavailable } = expertise
  const roles = manager ? [...members, manager] : members
  const tools = new Set(roles.flatMap(role => role.tools.map(tool => tool.name)))
  const trials = new Set(roles.flatMap(role => role.experience.map(row => row.outcome + row.detail)))
  return <section className="grid min-w-0 gap-1.5 text-xs [overflow-wrap:anywhere]">
    {preview && <p className="text-muted-foreground">Each role must pass a case based on real results before receiving its first assignment.</p>}
    <details className="group/prep">
      <summary className="flex cursor-pointer flex-wrap items-center gap-x-1 rounded-sm focus-ring">
        <ChevronRight className="size-4 group-open/prep:rotate-90"/>
        <span className="font-medium">Role preparation</span>
        <span className="text-muted-foreground">
          {preview ? "· Skills and sources" : "· " + roles.filter(role => role.status === "passed").length + " passed"}
          {!!trials.size && " · " + trials.size + (trials.size === 1 ? " prior result" : " prior results")}
          {!!tools.size && " · " + tools.size + (tools.size === 1 ? " MCP summary" : " MCP summaries")}
        </span>
      </summary>
      <div className="mt-2 grid gap-2">
        {manager && <Specialty name="Yoomi Manager" role={manager} preview={preview}/>}
        {members.map((role, i) => <Specialty key={i} name={"#" + (i + 1) + " " + workers[i].role} role={role} preview={preview}/>)}
      </div>
    </details>
    {!!unavailable.length && <p className="text-warning">Unavailable sources · {unavailable.join(", ")}</p>}
  </section>
}
