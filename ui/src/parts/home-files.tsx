import { useRef, type ClipboardEvent } from "react"
import { FilePlus2, X } from "lucide-react"
import { Button } from "@/components/ui/button"
import { toast } from "@/components/ui/toast"

export type Attachment = { name: string; kind: string; content: string }
const formats = ["image/png", "image/jpeg", "image/webp"]

async function readFile(file: File): Promise<Attachment> {
  const name = file.name
  if (formats.includes(file.type)) {
    if (file.size > 2 * 1024 * 1024) throw Error("Use an image up to 2 MiB.")
    const content = await new Promise<string>((resolve, reject) => {
      const reader = new FileReader()
      reader.onload = () => resolve(String(reader.result).split(",")[1])
      reader.onerror = () => reject(Error("Could not read this image."))
      reader.readAsDataURL(file)
    })
    return { name, kind: file.type, content }
  }
  if (file.size > 64000) throw Error("Select a text excerpt up to 16,000 characters.")
  const content = new TextDecoder("utf-8", { fatal: true }).decode(await file.arrayBuffer())
  if (!content.trim() || content.includes("\0") || Array.from(content).length > 16000) {
    throw Error("Choose a nonempty UTF-8 text file up to 16,000 characters.")
  }
  return { name, kind: "text", content }
}

export function useAttachments(files: Attachment[], change: (files: Attachment[]) => void, disabled: boolean) {
  const field = useRef<HTMLInputElement>(null)
  const reading = useRef(false)
  async function add(items: File[]) {
    if (disabled || reading.current || !items.length) return
    if (items.length + files.length > 4) return toast.error("Attach up to four files.")
    reading.current = true
    try {
      const loaded = await Promise.all(items.map(readFile))
      if (field.current?.isConnected) change([...files, ...loaded])
    } catch (e) {
      toast.error(e instanceof TypeError ? "Choose UTF-8 text, PNG, JPEG or WebP." : String(e))
    } finally {
      reading.current = false
    }
  }
  function paste(event: ClipboardEvent<HTMLTextAreaElement>) {
    if (disabled) return
    const items = Array.from(event.clipboardData.files)
    const text = event.clipboardData.getData("text/plain")
    if (!items.length && Array.from(text).length <= 1200) return
    event.preventDefault()
    void add(items.length ? items : [new File([text], "Pasted text.txt")])
  }
  const picker = <>
    <input type="file" hidden multiple ref={field} onChange={event => {
      void add(Array.from(event.target.files ?? []))
      event.target.value = ""
    }} />
    <Button size="icon-sm" variant="ghost" disabled={disabled} aria-label="Attach files"
      title="Attach images, logs or text files" onClick={() => field.current?.click()}><FilePlus2 /></Button>
  </>
  return { picker, paste }
}

export function FileList({ files, remove }: { files: Attachment[]; remove?: (index: number) => void }) {
  if (!files.length) return null
  return <div className="mb-1 grid max-h-[min(18rem,30dvh)] min-w-0 gap-1 overflow-auto text-xs">
    {files.map(({ name, content, kind }, i) => <div key={i} className="flex min-w-0 items-start gap-1 rounded-md bg-muted px-2 py-1">
      <details className="min-w-0 flex-1 py-1">
        <summary className="cursor-pointer truncate focus-ring">{name} · {kind === "text" ? Array.from(content).length + " characters" : kind}</summary>
        {kind === "text" ? <pre className="mt-2 max-h-40 overflow-auto whitespace-pre-wrap">{content}</pre>
          : <img alt={name} className="mt-2 max-h-48 max-w-full object-contain" src={"data:" + kind + ";base64," + content} />}
      </details>
      {remove && <Button variant="ghost" size="icon-xs" aria-label={"Remove " + name} onClick={() => remove(i)}><X /></Button>}
    </div>)}
    {!remove && <p>These files go to the selected agent for this turn only. Check for private data before sending.</p>}
  </div>
}
