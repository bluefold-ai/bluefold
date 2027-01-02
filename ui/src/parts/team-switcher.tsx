import {
  Activity, BookOpen, Bot, ChartColumnIncreasing, Check, CheckCheck, ChevronDown, CircleAlert, ClipboardCheck,
  Clock3, CodeXml, Compass, FileSearch, FlaskConical, Gauge, GitCompareArrows, GraduationCap, Layers,
  Lightbulb, ListChecks, LoaderCircle, Pause, Plug, Puzzle, Rocket, ShieldCheck, Square, UserRound, type LucideIcon,
} from "lucide-react"
import { Button } from "@/components/ui/button"
import { DropdownMenu, DropdownMenuContent, DropdownMenuRadioGroup, DropdownMenuRadioItem, DropdownMenuTrigger } from "@/components/ui/dropdown-menu"
import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip"
import { teammateName } from "@/lib/team-roster"
import { patchWarning, phase } from "@/lib/team-activity"
import type { Worker } from "@/lib/team"
import { cn } from "@/lib/utils"
import { provider, working } from "./team-common"

const roleIcons = new Map<string, LucideIcon>([
  ["inference engineer", Gauge], ["benchmark reviewer", ChartColumnIncreasing],
  ["agent engineer", Bot], ["regression reviewer", GitCompareArrows],
  ["model engineer", Layers], ["training reviewer", GraduationCap],
  ["project guide", BookOpen], ["startup guide", Rocket],
  ["test engineer", FlaskConical], ["correctness reviewer", ListChecks],
  ["performance engineer", Activity], ["reliability reviewer", ShieldCheck],
  ["integration engineer", Plug], ["evidence reviewer", FileSearch],
  ["engineer", CodeXml], ["reviewer", ClipboardCheck],
])

// Custom roles keep their place in the roster even as tasks change state.
const customIcons = [UserRound, Compass, Lightbulb, Puzzle]

function agentStatus(worker: Worker) {
  const last = worker.events.at(-1)
  const approval = last?.type === "tool" && last.state === "pending" && worker.state === "running"
  const busy = working(worker) || worker.terminal?.running
  const failed = !busy && worker.state === "failed"
  const status = worker.terminal?.running ? worker.terminal.loop ? "Optimizing" : "Testing"
    : worker.state === "running" || worker.state === "waiting" ? phase(worker)
    : worker.applied ? "Applied" : worker.state[0].toUpperCase() + worker.state.slice(1)
  const warning = busy ? undefined : patchWarning(worker)
  const detail = [status, warning, worker.queueHold && "Queue paused", worker.pending.length > 0 && "Steer pending",
    provider[worker.agent], worker.account !== "default" && worker.accountName].filter(Boolean).join(" · ")
  const label = approval ? "Review" : failed ? "Failed" : warning ?? (worker.queueHold ? "Queue paused"
    : worker.pending.length ? "Steer pending" : "")
  const Icon = worker.deferred ? Clock3 : approval ? Clock3 : failed || warning ? CircleAlert : worker.pending.length ? Clock3 : busy ? LoaderCircle
    : worker.state === "paused" ? Pause : worker.state === "stopped" ? Square : worker.applied ? CheckCheck : Check
  const tone = failed ? "text-destructive" : approval || warning || worker.queueHold ? "text-warning" :
    busy ? "text-action-ink" : worker.state === "done" ? "text-success" : "text-muted-foreground"
  const statusIcon = <Icon aria-hidden className={cn("size-3.5 shrink-0", tone, Icon === LoaderCircle && "motion-safe:animate-spin")}/>
  return { worker, detail, statusIcon, label, tone, approval, failed, warning }
}

export function TeamSwitcher({ workers, selected, choose, managerSelected }: {
  workers: Worker[]; selected: Worker; managerSelected?: boolean; choose: (worker: Worker, approval: boolean) => void
}) {
  const agents = workers.map((worker, index) => {
    const RoleIcon = roleIcons.get(worker.role.trim().toLowerCase()) ?? customIcons[index % customIcons.length]
    const roleIcon = <RoleIcon aria-hidden className="size-4 shrink-0" />
    return { ...agentStatus(worker), name: teammateName(workers, worker), roleIcon }
  })
  const current = agents.find(a => a.worker.id === selected.id) ?? agents[0]
  const others = agents.filter(a => a !== current)
  const attention = others.find(a => a.approval) ?? agents.find(a => a.approval)
    ?? others.find(a => a.failed) ?? others.find(a => a.warning)
  function select(agent: typeof current) {
    choose(agent.worker, agent.approval)
  }
  return <nav aria-label="Parallel tasks" className="shrink-0 border-b">
    <div className="hidden items-stretch gap-3 px-3 @2xl:flex">
      {agents.map((agent, index) => {
        const { worker, detail, roleIcon, statusIcon, label, tone } = agent
        return <Tooltip key={worker.id}>
          <TooltipTrigger asChild>
            <button type="button" aria-label={agent.name} aria-description={detail} aria-pressed={!managerSelected && current === agent}
              tabIndex={current === agent ? 0 : -1} onClick={() => select(agent)}
              onKeyDown={event => {
                if (event.altKey || event.metaKey || event.ctrlKey) return
                const next = event.key === "Home" ? 0 : event.key === "End" ? agents.length - 1 :
                  event.key === "ArrowLeft" ? (index + agents.length - 1) % agents.length :
                  event.key === "ArrowRight" ? (index + 1) % agents.length : undefined
                if (next == null) return
                event.preventDefault()
                event.currentTarget.parentElement?.querySelectorAll("button")[next]?.focus()
                select(agents[next])
              }}
              className="flex h-10 min-w-0 items-center gap-1.5 border-b-2 border-transparent px-1 pt-0.5 text-muted-foreground focus-ring-inset hover:text-foreground aria-pressed:border-action aria-pressed:font-medium aria-pressed:text-foreground">
              {roleIcon}
              <span className="truncate">{agent.name}</span>
              {statusIcon}
              {label && <span className={cn("shrink-0 text-xs font-medium", tone)}>{label}</span>}
            </button>
          </TooltipTrigger>
          <TooltipContent side="top" className="[overflow-wrap:anywhere]">
            <p>{agent.name}</p>
            <p className="font-normal">{detail}</p>
          </TooltipContent>
        </Tooltip>
      })}
    </div>
    <div className="flex h-10 items-center gap-2 px-2 @2xl:hidden">
      <DropdownMenu>
        <DropdownMenuTrigger asChild>
          <Button variant="ghost" size="sm" className="min-w-0 shrink" aria-label={managerSelected ? "Switch agent" : "Switch agent, " + current.name}
            aria-description={managerSelected ? undefined : current.detail}>
            {!managerSelected && current.roleIcon}
            <span className="truncate">{managerSelected ? workers.length + " members" : current.name}</span>
            {!managerSelected && current.statusIcon}
            <ChevronDown className="size-3.5 text-muted-foreground"/>
          </Button>
        </DropdownMenuTrigger>
        <DropdownMenuContent align="start" className="w-80 max-w-[calc(100vw-1rem)]">
          <DropdownMenuRadioGroup value={managerSelected ? "" : selected.id} onValueChange={id => {
            const agent = agents.find(a => a.worker.id === id)
            if (agent) select(agent)
          }}>
            {agents.map(({ worker, name, roleIcon, statusIcon, detail }) => <DropdownMenuRadioItem key={worker.id} value={worker.id}
              textValue={name} className="h-auto py-2">
              {roleIcon}
              <div className="min-w-0 flex-1 [overflow-wrap:anywhere]">
                <p className="text-xm font-medium">{name}</p>
                <p className="text-xs text-muted-foreground">{detail}</p>
              </div>
              {statusIcon}
            </DropdownMenuRadioItem>)}
          </DropdownMenuRadioGroup>
        </DropdownMenuContent>
      </DropdownMenu>
      {!attention && current.label && <span className={cn("ml-auto shrink-0 pr-2 text-xs", current.tone)}>{current.label}</span>}
      {attention && <Button className={cn("ml-auto", attention.tone)} variant="ghost" size="sm"
        aria-label={(attention.approval ? "Review command" : "Show " + attention.label.toLowerCase()) + " for " + attention.name}
        onClick={() => select(attention)}>
        {attention.statusIcon}{attention.label}
      </Button>}
    </div>
  </nav>
}
