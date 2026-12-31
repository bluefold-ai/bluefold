import { Activity, useRef, useState, type ReactNode } from "react"
import { ArrowLeft, Check, FileCode2, Paperclip, RotateCw } from "lucide-react"
import { useCall } from "@/api"
import { Button } from "@/components/ui/button"
import { CodeBlock } from "@/components/ui/code-block"
import { cn } from "@/lib/utils"
import { CodeDivider } from "@/parts/code-divider"
import { CodeSource } from "@/parts/code-source"
import { ProblemNote } from "@/parts/state"

export type Preview = { id: string; role: string; prompt: string }

export function CodePanes({ conversation, panel, wide, visible }: {
  conversation: ReactNode; panel: ReactNode; wide: boolean; visible: boolean
}) {
  const ref = useRef<HTMLDivElement>(null)
  const [size, resize] = useState({ files: 34, review: 55 })
  const key = wide ? "review" : "files"
  const move = (value: number) => resize(old => ({ ...old, [key]: value }))
  return <div ref={ref} className="@container/panes relative flex min-h-0 min-w-0 flex-1">
    <div className="flex min-w-0 flex-1 flex-col-reverse @min-[740px]/panes:flex-row">
      <div className="flex min-h-0 min-w-0 flex-1 flex-col">{conversation}</div>
      <Activity mode={visible ? "visible" : "hidden"}>
        <div className="relative z-1 hidden w-px shrink-0 bg-border @min-[740px]/panes:block">
          <CodeDivider container={ref} size={size[key]} initial={wide ? 55 : 34} move={move} />
        </div>
        <section aria-label="Code panel" style={{ width: size[key] + "%" }}
          className="flex h-[53%] min-h-0 min-w-0 shrink-0 flex-col overflow-hidden border-b bg-muted/20 @max-[740px]/panes:w-full! @min-[740px]/panes:h-auto @min-[740px]/panes:max-w-[calc(100%-20rem)] @min-[740px]/panes:min-w-72 @min-[740px]/panes:border-b-0">
          {panel}
        </section>
      </Activity>
    </div>
  </div>
}

export function LocalSource({ root, path, attached, toggle, disabled, back }: {
  root: string; path: string; attached: boolean; toggle?: () => void; disabled: boolean; back: () => void
}) {
  const { data, problem, reload } = useCall<{ content: string }>("code_file", { root, path })
  return <>
    <div className="flex items-center gap-1 border-b px-2 py-1.5">
      <Button size="icon-sm" variant="ghost" aria-label="Back to files" title="Back to files" onClick={back}><ArrowLeft /></Button>
      <span className="min-w-0 flex-1 truncate font-mono text-xs" title={path}>{path}</span>
      <Button variant="ghost" size="icon-sm" aria-label="Reload source" title="Reload source" onClick={reload}><RotateCw /></Button>
      {toggle ? <Button variant={attached ? "secondary" : "outline"} size="sm" onClick={toggle} disabled={disabled || (!data && !attached)}>
        {attached ? <><Check />Detach</> : <><Paperclip />Attach</>}
      </Button> : <span className="text-xs text-muted-foreground">On disk</span>}
    </div>
    {problem ? <ProblemNote problem={problem} className="m-3" /> : data ?
      <CodeSource path={path} content={data.content} /> : <p className="p-3 text-muted-foreground" role="status">Opening file…</p>}
  </>
}

export function ReviewRequest({ preview }: { preview: Preview }) {
  const [{ files, requests }] = useState(() => JSON.parse(preview.prompt) as { files: Record<string, string>; requests: string[] })
  const [active, setActive] = useState(Object.keys(files)[0])
  return <>
    <div className="max-h-[47%] shrink-0 space-y-2 overflow-auto border-b p-3">
      <div className="flex flex-wrap items-baseline justify-between gap-1">
        <h2 className="font-medium">Review request</h2>
        <span className="text-xs text-muted-foreground">Check for secrets before sending.</span>
      </div>
      {requests.map((text, i) => <p key={i} className="whitespace-pre-wrap [overflow-wrap:anywhere]">{text}</p>)}
      <details>
        <summary className="cursor-pointer text-xs text-muted-foreground focus-ring">Full prompt and instructions</summary>
        <CodeBlock className="mt-2" title="Agent request" label="Agent request" wrap code={preview.role + "\n\n" + preview.prompt} />
      </details>
    </div>
    <div className="flex shrink-0 overflow-x-auto border-b">
      {Object.keys(files).map(path => <button key={path} aria-pressed={active === path} title={path} onClick={() => setActive(path)}
        className={cn("flex h-9 max-w-[90%] shrink-0 items-center gap-1.5 border-b-2 px-3 text-xs focus-ring-inset hover:bg-control-hover",
          path === active ? "border-foreground font-medium" : "border-transparent text-muted-foreground")}>
        <FileCode2 className="size-3.5 shrink-0" /><span className="truncate">{path}</span>
      </button>)}
    </div>
    <CodeSource key={active} path={active} content={files[active]} />
  </>
}
