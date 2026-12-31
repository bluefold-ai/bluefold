import { useEffect, useLayoutEffect, useMemo, useRef, useState, type ReactNode } from "react"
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

type Props = { path: string; content: string; line?: number }
export function CodeSource(props: Props) {
  return <Source key={props.path} {...props} />
}

function Source({ path, content, line }: Props) {
  const box = useRef<HTMLPreElement>(null)
  const input = useRef<HTMLInputElement>(null)
  const [wrap, setWrap] = useState(false)
  const [finding, setFinding] = useState(false)
  const [term, setTerm] = useState("")
  const [index, setIndex] = useState(0)
  const language = extensions[path.split(".").pop()!.toLowerCase()]
  const file = useMemo(() => {
    const lines = content.match(/[^\r\n]*(?:\r\n?|\n)|[^\r\n]+$/g) ?? []
    // Avoid thousands of elements for generated files or a dense minified bundle.
    const plain = lines.length > 5000
    const tokens = language && !plain && content.length <= 80_000
      ? new RegExp(literals.source + "|" + (syntax[language] ?? script).source, "g") : undefined
    let start = 0
    const rows = (plain ? [content] : lines).map(text => {
      const row = { start, text, body: highlight(text, tokens) }
      start += text.length
      return row
    })
    return { rows, plain, count: lines.length }
  }, [language, content])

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
        !box.current?.getClientRects().length || document.querySelector('[role="dialog"],[role="alertdialog"]')) return
      event.preventDefault()
      find()
    }
    window.addEventListener("keydown", shortcut)
    return () => window.removeEventListener("keydown", shortcut)
  }, [])
  useLayoutEffect(() => { if (finding) input.current?.select() }, [finding])
  useLayoutEffect(() => {
    box.current?.querySelector("mark[aria-current]")?.scrollIntoView({ block: "center", inline: "nearest" })
  }, [hits, active, wrap])

  useLayoutEffect(() => {
    if (line) box.current?.querySelector("[data-evidence-line]")?.scrollIntoView({ block: "center" })
  }, [line, content])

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
        <Input ref={input} size="sm" aria-label="Find in file" placeholder="Find in file" className="flex-1 text-xm md:text-xm"
          suggestions={() => wordSuggestions(content, term)}
          spellCheck={false} autoComplete="off" value={term} onChange={e => { setTerm(e.target.value); setIndex(0) }}
          onKeyDown={e => {
            if (e.nativeEvent.isComposing) return
            if (e.key === "Enter") { e.preventDefault(); move(e.shiftKey ? -1 : 1) }
            if (e.key === "Escape") { e.stopPropagation(); close() }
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
    <pre ref={box} aria-label={"Source of " + path} role="region" tabIndex={0}
      className="min-h-0 min-w-0 flex-1 overflow-auto overscroll-contain py-3 font-mono text-xm leading-5 [tab-size:4] focus-ring-inset">
      <code className={cn("block min-w-full [counter-reset:line]", wrap ? "w-full whitespace-pre-wrap [overflow-wrap:anywhere]" : "w-max")}
        style={{ "--digits": String(file.count).length + "ch" } as React.CSSProperties}>
        {file.rows.map((row, i) => <span key={i} data-evidence-line={!file.plain && line === i + 1 ? i + 1 : undefined} className={cn("block min-h-5 px-3 data-[evidence-line]:bg-selection data-[evidence-line]:text-selection-foreground", !file.plain &&
          "relative pl-[calc(var(--digits)+2rem)] [counter-increment:line] before:absolute before:left-3 before:w-(--digits) before:text-right before:text-code-number before:content-[counter(line)]")}>{render(row)}</span>)}
      </code>
    </pre>
  </div>
}
