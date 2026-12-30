import { CopyButton } from "@/components/ui/copy-button"
import { replyBlocks, replySpans } from "@/lib/home-reply-text"

function inline(text: string) {
  return replySpans(text).map((span, i) => {
    if (span.type === "code") return <code key={i} className="rounded bg-muted px-1 py-0.5 font-mono text-[0.92em]">{span.text}</code>
    if (span.type === "strong") return <strong key={i} className="font-semibold">{span.text}</strong>
    if (span.type === "em") return <em key={i}>{span.text}</em>
    return span.text
  })
}

export function HomeReplyText({ text, streaming }: { text: string; streaming?: boolean }) {
  return <div className="min-w-0 space-y-2.5 [overflow-wrap:anywhere]">
    {replyBlocks(text).map((block, i) => {
      if (block.type === "heading") return <h3 key={i} className="mt-4 mb-1 font-semibold first:mt-0">{inline(block.text)}</h3>
      if (block.type === "list") {
        const List = block.ordered ? "ol" : "ul"
        return <List key={i} className={block.ordered ? "list-decimal space-y-1 pl-7" : "list-disc space-y-1 pl-5"}>
          {block.items.map((item, j) => <li key={j} value={item.value}>{inline(item.text)}</li>)}
        </List>
      }
      if (block.type === "table") return <div key={i} tabIndex={0} className="overflow-x-auto focus-ring-inset">
        <table className="w-full text-left text-xm tabular-nums [overflow-wrap:normal]">
          <thead><tr>{block.headings.map((cell, j) =>
            <th key={j} scope="col" className="pr-4 pb-1.5 font-medium text-muted-foreground">{inline(cell)}</th>)}</tr></thead>
          <tbody>{block.rows.map((row, j) => <tr key={j} className="border-t">{row.map((cell, k) =>
            <td key={k} className="py-1.5 pr-4 align-top">{inline(cell)}</td>)}</tr>)}</tbody>
        </table>
      </div>
      if (block.type === "code") return <div key={i} className="overflow-hidden rounded-lg border bg-muted/55">
        <div className="flex items-center justify-between gap-3 border-b py-1 pr-1.5 pl-3 text-xs text-muted-foreground">
          <span className="truncate">{block.language || "Code"}</span>
          {!streaming && <CopyButton label="Copy code" value={block.text} />}
        </div>
        <pre tabIndex={0} className="max-h-72 overflow-auto p-3 text-xm leading-5 whitespace-pre focus-ring-inset"><code>{block.text}</code></pre>
      </div>
      return <p key={i} className="whitespace-pre-wrap">{block.type === "literal" ? block.text : inline(block.text)}</p>
    })}
  </div>
}
