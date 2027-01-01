import { useRef } from "react"
import { Bot, FileCode2, Reply, X } from "lucide-react"
import { Button } from "@/components/ui/button"
import { CopyButton } from "@/components/ui/copy-button"
import type { OpenTeamFile } from "@/lib/team"
import { excerpt } from "@/lib/team-composer"
import { HomeReplyText } from "./home-reply-text"

export type Quote = { text: string; jump: () => void }
export type ReplyActions = { reply?: (quote: Quote) => void; openFile: OpenTeamFile; disconnected: boolean }

export function TeamReply({ text, agent, files, reply, openFile, disconnected }: ReplyActions & {
  text: string; agent: string; files?: string[]
}) {
  const body = useRef<HTMLDivElement>(null)
  function quote() {
    const selection = window.getSelection()
    const selected = selection && body.current?.contains(selection.anchorNode) && body.current.contains(selection.focusNode)
      ? selection.toString().trim() : ""
    reply?.({ text: excerpt(selected || text), jump: () => body.current?.scrollIntoView({ block: "center" }) })
  }
  return <div>
    <div className="mb-1 flex items-center gap-1.5 text-xs text-muted-foreground">
      <Bot className="size-4" />{agent}<CopyButton size="icon-xs" label="Copy response" value={text}/>
      {reply && <Button variant="ghost" size="xs" title="Quote this reply or the selected text"
        onMouseDown={e => e.preventDefault()} onClick={quote}><Reply/>Reply</Button>}
    </div>
    <div ref={body}><HomeReplyText text={text}/></div>
    {!!files?.length && <div className="mt-2 flex flex-wrap items-center gap-x-2 gap-y-1 text-xs text-muted-foreground">
      <span>Changed this turn</span>
      {files.map(path => <button key={path} type="button" disabled={disconnected} onClick={() => openFile(path)}
        aria-label={"Open current version of " + path} title="Open the current worktree version"
        className="inline-flex min-w-0 items-center gap-1 rounded-sm py-0.5 text-action-ink focus-ring hover:underline">
        <FileCode2 className="size-3.5 shrink-0"/><code className="truncate">{path}</code>
      </button>)}
    </div>}
  </div>
}

export function QuotedReply({ quote, clear }: { quote: Quote; clear: () => void }) {
  return <div className="mx-3 mt-2 flex items-start gap-2 border-l-2 border-action pl-2 text-xs">
    <button type="button" aria-label="Jump to quoted reply" title={quote.text} onClick={quote.jump}
      className="max-h-16 min-w-0 flex-1 overflow-auto rounded-sm text-left whitespace-pre-wrap text-muted-foreground focus-ring hover:text-foreground [overflow-wrap:anywhere]">
      {quote.text}
    </button>
    <Button variant="ghost" size="icon-xs" aria-label="Remove quote" onClick={clear}><X/></Button>
  </div>
}
