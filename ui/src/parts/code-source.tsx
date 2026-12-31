import { useEffect, useLayoutEffect, useMemo, useRef, useState, type ReactNode, type RefObject } from "react"
import { ChevronDown, ChevronUp, Search, WrapText, X } from "lucide-react"
import { Button } from "@/components/ui/button"
import { CopyButton } from "@/components/ui/copy-button"
import { Input } from "@/components/ui/input"
import { wordSuggestions } from "@/lib/completion"
import { cn } from "@/lib/utils"
import { count } from "@/lib/words"

const extensions: Record<string, string> = {
  py: "Python", pyi: "Python", js: "JavaScript", jsx: "JavaScript", mjs: "JavaScript", cjs: "JavaScript",
  ts: "TypeScript", tsx: "TypeScript", json: "JSON", jsonc: "JSON",
  cu: "CUDA", cuh: "CUDA", yaml: "YAML", yml: "YAML", toml: "TOML",
}

// Line-local highlighting only. Source is always rendered as React text, including HTML and JSX.
const literals = /"(?:\\.|[^"\\\r\n])*"?|'(?:\\.|[^'\\\r\n])*'?|`(?:\\.|[^`\\\r\n])*`?|\b(?:true|false|null|True|False|None|undefined|\d+(?:\.\d+)?(?:[eE][+-]?\d+)?[fF]?)\b/
const syntax: Record<string, RegExp> = {
  Python: /#.*|\b(?:and|as|assert|async|await|break|class|continue|def|del|elif|else|except|finally|for|from|if|import|in|is|lambda|not|or|pass|raise|return|try|while|with|yield)\b/,
  CUDA: /\/\/.*|\/\*.*?\*\/|\b(?:include|define|pragma|ifdef|ifndef|endif|__(?:global|device|host|shared|constant|restrict|forceinline|launch_bounds)__|__syncthreads|threadIdx|blockIdx|blockDim|gridDim|warpSize|dim3|auto|bool|break|case|char|class|const|constexpr|continue|default|double|else|float|for|half|if|inline|int|long|namespace|nullptr|return|short|size_t|static|struct|switch|template|typename|unsigned|using|void|volatile|while)\b/,
  YAML: /#.*|\b[\w.-]+(?=[ \t]*:(?:\s|$))/,
  TOML: /#.*|^[ \t]*\[\[?[\w.-]+\]\]?|\b[\w.-]+(?=[ \t]*=)/,
}
const script = /\/\/.*|\/\*.*?\*\/|\b(?:as|async|await|break|case|catch|class|const|continue|default|else|export|extends|finally|for|from|function|if|import|in|interface|let|new|of|return|switch|throw|try|type|typeof|var|while|yield)\b/

function highlight(line: string, tokens?: RegExp) {
  if (!tokens || line.length > 2000) return line
  const parts: ReactNode[] = []
  let at = 0
  for (const match of line.matchAll(tokens)) {
    const value = match[0]
    const color = /^[#/]/.test(value) ? "text-code-number italic" : /^["'`]/.test(value) ? "text-success"
      : literals.test(value) ? "text-warning" : "font-semibold text-(--action) dark:text-(--ring)"
    parts.push(line.slice(at, match.index), <span key={match.index} className={color}>{value}</span>)
    at = match.index + value.length
  }
  return parts.length ? [...parts, line.slice(at)] : line
}

export type SourcePosition = { top: number; left: number }
type Props = {
  path: string; content: string; line?: number; defaultWrap?: boolean
  position?: RefObject<SourcePosition | null>
}
export function CodeSource(props: Props) {
  return <Source key={props.path} {...props} />
}

function Source({ path, content, line, position, defaultWrap }: Props) {
  const box = useRef<HTMLPreElement>(null)
  const input = useRef<HTMLInputElement>(null)
  const [wrap, setWrap] = useState(defaultWrap ?? false)
  const [finding, setFinding] = useState(false)
  const [term, setTerm] = useState("")
  const [index, setIndex] = useState(0)
  const language = extensions[path.split(".").pop()!.toLowerCase()]
  const lines = useMemo(() => content.match(/[^\r\n]*(?:\r\n?|\n)|[^\r\n]+$/g) ?? [], [content])
  const largeLine = lines.length > 5000 && line ? line : 0
  const file = useMemo(() => {
    // Avoid thousands of elements for generated files or a dense minified bundle.
    const plain = lines.length > 5000
    const tokens = language && !plain && content.length <= 80_000
      ? new RegExp(literals.source + "|" + (syntax[language] ?? script).source, "g") : undefined
    let start = 0
    const selected = plain && largeLine > 0 && largeLine <= lines.length
    const chunks = !plain ? lines : selected
      ? [lines.slice(0, largeLine - 1).join(""), lines[largeLine - 1], lines.slice(largeLine).join("")] : [content]
    const rows = chunks.map((text, i) => {
      const row = { start, text, body: highlight(text, tokens), number: plain ? selected && i === 1 ? largeLine : 0 : i + 1 }
      start += text.length
      return row
    })
    return { rows, plain, count: lines.length }
  }, [language, content, lines, largeLine])

  const hits = useMemo(() => {
    if (!finding || !term) return []
    const pattern = new RegExp(term.replace(/[.*+?^${}()|[\]\\]/g, "\\$&"), "giu")
    return Array.from(content.matchAll(pattern), m => m.index)
  }, [finding, content, term])
  const active = hits.length ? index % hits.length : 0
  const move = (step: number) => { if (hits.length) setIndex((active + step + hits.length) % hits.length) }
  function find() {
    setFinding(true)
    input.current?.select()
  }
  function close() {
    setFinding(false)
    box.current?.focus({ preventScroll: true })
  }
  useEffect(() => {
    function shortcut(event: KeyboardEvent) {
      if (!(event.metaKey || event.ctrlKey) || event.key.toLowerCase() !== "f" || event.altKey || event.defaultPrevented ||
        !box.current?.getClientRects().length) return
      const overlay = document.querySelector('[role="dialog"]:not([aria-hidden]),[role="alertdialog"]:not([aria-hidden])')
      if (overlay && !overlay.contains(box.current)) return
      event.preventDefault()
      find()
    }
    window.addEventListener("keydown", shortcut)
    return () => window.removeEventListener("keydown", shortcut)
  }, [])
  useLayoutEffect(() => { if (finding) input.current?.select() }, [finding])
  // Keep the surrounding map and the project page stationary when following citations.
  function reveal(selector: string) {
    const pane = box.current
    const target = pane?.querySelector(selector)
    if (!pane || !target) return
    const rect = pane.getBoundingClientRect(), match = target.getBoundingClientRect()
    pane.scrollTop += match.top - rect.top - (rect.height - Math.min(match.height, rect.height)) / 2
    if (match.left < rect.left || match.right > rect.right) pane.scrollLeft += match.left - rect.left - 12
  }
  useLayoutEffect(() => {
    if (hits.length) reveal("mark[aria-current]")
  }, [hits, active, wrap])

  useLayoutEffect(() => {
    const pane = box.current
    if (!pane) return
    if (position?.current) pane.scrollTo(position.current.left, position.current.top)
    else if (line) reveal("[data-evidence-line]")
    return () => {
      if (position) position.current = { top: pane.scrollTop, left: pane.scrollLeft }
    }
  }, [line, content, position])

  // Search the original text across syntax boundaries. For a very common term only
  // mark the active occurrence, but keep every match reachable with Enter.
  let cursor = hits.length > 1000 ? active : 0
  const limit = hits.length > 1000 ? active + 1 : hits.length
  function render({ text, start, body }: typeof file.rows[number]) {
    const parts: ReactNode[] = []
    let pos = 0
    while (cursor < limit && hits[cursor] < start + text.length) {
      const offset = hits[cursor] - start
      const current = cursor === active
      parts.push(text.slice(pos, offset), <mark key={offset} aria-current={current || undefined}
        className={current ? "bg-selection text-selection-foreground outline outline-ring" : "bg-warning-surface text-warning underline"}>
        {text.slice(offset, offset + term.length)}
      </mark>)
      pos = offset + term.length
      cursor++
    }
    return parts.length ? [...parts, text.slice(pos)] : body
  }
  return <div className="flex min-h-0 min-w-0 flex-1 flex-col">
    <div className="flex shrink-0 items-center gap-1 border-b border-border px-2 py-1 text-xs text-muted-foreground">
      {finding ? <>
        <Input ref={input} size="sm" data-source-search="" aria-label="Find in file" placeholder="Find in file" className="flex-1 text-xm md:text-xm"
          suggestions={() => wordSuggestions(content, term)}
          spellCheck={false} autoComplete="off" value={term} onChange={e => { setTerm(e.target.value); setIndex(0) }}
          onKeyDownCapture={e => {
            if (e.key === "Escape" && !e.nativeEvent.isComposing) { e.stopPropagation(); close() }
          }}
          onKeyDown={e => {
            if (e.nativeEvent.isComposing) return
            if (e.key === "Enter") { e.preventDefault(); move(e.shiftKey ? -1 : 1) }
          }} />
        <span role="status" className="shrink-0 px-1 tabular-nums">{term && (hits.length ? (active + 1) + " of " + hits.length : "No match")}</span>
        <Button size="icon-xs" variant="ghost" aria-label="Previous match" title="Previous match (Shift+Enter)" disabled={!hits.length} onClick={() => move(-1)}><ChevronUp /></Button>
        <Button size="icon-xs" variant="ghost" aria-label="Next match" title="Next match (Enter)" disabled={!hits.length} onClick={() => move(1)}><ChevronDown /></Button>
        <Button size="icon-xs" variant="ghost" aria-label="Close search" title="Close search (Esc)" onClick={close}><X /></Button>
      </> : <>
        <span className="mr-auto truncate pl-1">{language && language + " · "}{count(file.count, "line")}</span>
        <Button size="icon-xs" variant="ghost" aria-label="Find in file" title="Find in file" onClick={find}><Search /></Button>
        <Button size="icon-xs" variant="ghost" aria-label="Wrap lines" title="Wrap lines" aria-pressed={wrap} onClick={() => setWrap(!wrap)}><WrapText /></Button>
        <CopyButton label="Copy source" size="icon-xs" value={content} />
      </>}
    </div>
    {line && line > file.count && <p role="status" className="border-b px-3 py-2 text-xs text-muted-foreground">
      This line is outside the current file. Rescan to update the map.
    </p>}
    <pre ref={box} aria-label={"Source of " + path} role="region" tabIndex={0}
      className="min-h-0 min-w-0 flex-1 overflow-auto overscroll-contain py-3 font-mono text-xm leading-5 [tab-size:4] focus-ring-inset">
      <code className={cn("block min-w-full [counter-reset:line]", wrap ? "w-full whitespace-pre-wrap [overflow-wrap:anywhere]" : "w-max")}
        style={{ "--digits": String(file.count).length + "ch" } as React.CSSProperties}>
        {file.rows.map((row, i) => <span key={i} data-evidence-line={line && line === row.number ? row.number : undefined} className={cn("block min-h-5 px-3 data-[evidence-line]:bg-action-ink/10 data-[evidence-line]:shadow-[inset_3px_0_var(--action-ink)]", !file.plain &&
          "relative pl-[calc(var(--digits)+2rem)] [counter-increment:line] before:absolute before:left-3 before:w-(--digits) before:text-right before:text-code-number before:content-[counter(line)]")}>{render(row)}</span>)}
      </code>
    </pre>
  </div>
}
