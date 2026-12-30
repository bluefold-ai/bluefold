// Agent output is untrusted plain text. Only recognize a small set of local
// formatting marks. Preserve unsupported syntax, including links and HTML.
type Block =
  | { type: "paragraph" | "heading" | "literal"; text: string }
  | { type: "code"; language: string; text: string }
  | { type: "list"; ordered: boolean; items: { value?: number; text: string }[] }
  | { type: "table"; headings: string[]; rows: string[][] }

function cells(line: string) {
  const row = line.trim()
  if (!row.startsWith("|") || !row.endsWith("|") || row.includes("\\|")) return []
  return row.slice(1, -1).split("|").map(cell => cell.trim())
}

export function replyBlocks(text: string) {
  const blocks: Block[] = []
  const lines = text.replace(/\r\n?/g, "\n").split("\n")
  for (let i = 0; i < lines.length; i++) {
    const line = lines[i]
    if (!line.trim()) continue
    const fence = /^(```|~~~)[ \t]*([\w.+#-]*)$/.exec(line.trim())
    if (fence) {
      let end = i + 1
      while (end < lines.length && lines[end].trim() !== fence[1]) end++
      if (end === lines.length) {
        blocks.push({ type: "literal", text: lines.slice(i).join("\n") })
        break
      }
      blocks.push({ type: "code", language: fence[2], text: lines.slice(i + 1, end).join("\n") })
      i = end
      continue
    }
    const headings = cells(line)
    if (headings.length > 1) {
      const divider = cells(lines[i + 1] ?? "")
      if (divider.length === headings.length && divider.every(cell => /^:?-{3,}:?$/.test(cell))) {
        const rows: string[][] = []
        for (let j = i + 2; j < lines.length; j++) {
          const row = cells(lines[j])
          if (row.length !== headings.length) break
          rows.push(row)
        }
        if (rows.length) {
          blocks.push({ type: "table", headings, rows })
          i += rows.length + 1
          continue
        }
      }
    }
    const heading = /^#{1,6}\s+(.+)$/.exec(line)
    if (heading) {
      blocks.push({ type: "heading", text: heading[1] })
      continue
    }
    const prev = lines[i - 1]?.trim() ? blocks.at(-1) : undefined
    const item = /^(?:[-+*]|(\d{1,3})[.)])\s+(.+)$/.exec(line)
    if (item) {
      const ordered = !!item[1]
      const next = { value: ordered ? Number(item[1]) : undefined, text: item[2] }
      if (prev?.type === "list" && prev.ordered === ordered) prev.items.push(next)
      else blocks.push({ type: "list", ordered, items: [next] })
    } else if (prev?.type === "paragraph") {
      prev.text += "\n" + line
    } else {
      blocks.push({ type: "paragraph", text: line })
    }
  }
  return blocks
}

export function replySpans(text: string) {
  // No nesting. Each match stops at its own delimiter or newline.
  return text.split(/(`[^`\n]+`|\*\*[^*\n]+\*\*|\*[^*\n]+\*)/).map((part, i, parts) => {
    if (i % 2 === 0 || parts[i - 1].endsWith("\\")) return { type: "text", text: part }
    if (part.startsWith("`") && (parts[i - 1].endsWith("`") || parts[i + 1].startsWith("`"))) return { type: "text", text: part }
    if (part.startsWith("`")) return { type: "code", text: part.slice(1, -1) }
    const n = part.startsWith("**") ? 2 : 1
    const inner = part.slice(n, -n)
    // Keep arithmetic and partial markers as written.
    if (inner !== inner.trim() || /[\w*]$/.test(parts[i - 1]) || /^[\w*]/.test(parts[i + 1])) return { type: "text", text: part }
    return { type: n === 2 ? "strong" : "em", text: inner }
  })
}
