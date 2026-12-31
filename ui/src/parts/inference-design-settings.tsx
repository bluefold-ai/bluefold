import { FileCode2 } from "lucide-react"
import { Button } from "@/components/ui/button"
import type { Setting } from "@/lib/inference-codesign"
import type { FlowSnapshot } from "@/lib/inference-flow-types"
import type { ProjectOverview } from "@/lib/project-overview"
import type { Location } from "./project-reader"

export function DesignSettings({ s, settings, report, read }: {
  s: FlowSnapshot; settings: Setting[]; report?: ProjectOverview | null; read: (place: Location) => void
}) {
  const live = s.source === "live"
  const linked = live && report?.modules && report.source.kind !== "service"
  const others = Object.entries(s.config).filter(([key, v]) => !settings.some(item => item.key === key) && v != null)
  return <div className="cd-body">
    <h3>{linked ? "Project and runtime" : "Capture settings"}</h3>
    {live && <p className="cd-muted">{linked ?
      report.name + " · Check that this repository matches the deployment. Generic serving files are unverified. Conflicting declarations are kept separate." :
      "To compare launch settings, import a source project and start the monitor from its overview."}</p>}
    {!settings.length && !others.length && <p>No engine configuration was captured. Check the framework and the metadata endpoint.</p>}
    {settings.length > 0 && <table className="cd-table cd-settings">
      <thead><tr><th>Parameter</th>{linked && <th>Declared</th>}<th>{live ? "Runtime" : "Capture"}</th></tr></thead>
      {settings.map(r => <tbody key={r.key}>
        <tr><th scope="row">{r.label}</th>{linked && <td>{Array.from(new Set(r.declarations.map(d => d.value))).join(" / ") || "—"}</td>}
          <td className={r.status === "Different" ? "text-warning" : ""}>{r.runtime ?? "—"}</td></tr>
        {!!r.declarations.length && <tr><td colSpan={3}>
          <div className="cd-locations">
            <span className={["Multiple", "Different"].includes(r.status) ? "text-warning" : "text-muted-foreground"}>{r.status}</span>
            {r.declarations.map((d, i) => <Button key={i} size="xs" variant="outline" className="min-w-0 max-w-full"
              title={d.component + " · " + d.path + ":" + d.line} aria-label={r.label + " in " + d.path + ":" + d.line} onClick={() => read(d)}>
              <FileCode2 /><span className="truncate">{d.path}</span>L{d.line}{r.declarations.length > 1 && " · " + d.value}
            </Button>)}
          </div>
        </td></tr>}
      </tbody>)}
    </table>}
    {others.length > 0 && <dl className="cd-more">{others.map(([k, v]) =>
      <div key={k}><dt>{k === "kvHeads" ? "KV heads" : k.replace(/([a-z])([A-Z])/g, "$1 $2").replace(/^./, c => c.toUpperCase())}</dt><dd>{String(v)}</dd></div>)}</dl>}
    {linked && !settings.some(s => s.declarations.length) && <p>No matching literal settings. Dynamic flags and environment overrides may be missing. Re-scan older projects to collect line references.</p>}
    {linked && <p className="cd-muted">Reading a source file does not attach it to an agent request.</p>}
  </div>
}
