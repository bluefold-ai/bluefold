export type AgentFrame = { type: "delta"; text: string } | { type: "reset" } | { type: "phase"; state: "agent" | "tool" }

type Finished<T> = { type: "result"; value: T } | { type: "error"; value: { error: string; code: string; detail: string | null; link: string | null } }

// Transport chunks may split a UTF-8 sequence or contain multiple lines. The
// terminal frame, never the preview, is the source of the completed turn.
export async function readAgentStream<T>(body: ReadableStream<Uint8Array>, update: (frame: AgentFrame) => void, training = false): Promise<Finished<T>> {
  const reader = body.getReader()
  const decoder = new TextDecoder("utf-8", { fatal: true })
  let buffer = ""
  try {
    for (;;) {
      const { value, done } = await reader.read()
      if (done) throw new Error("Incomplete reply")
      buffer += decoder.decode(value, { stream: true })
      let end
      while ((end = buffer.indexOf("\n")) >= 0) {
        const frame = JSON.parse(buffer.slice(0, end))
        buffer = buffer.slice(end + 1)
        if (frame.type === "result" && (training ? frame.value?.kind === "local-classifier" : typeof frame.value?.answer === "string" && typeof frame.value.tool === "string")) return frame
        if (frame.type === "error" && typeof frame.value?.code === "string" && typeof frame.value.error === "string") return frame
        if (frame.type === "reset" || (frame.type === "delta" && typeof frame.text === "string")
          || (frame.type === "phase" && (frame.state === "agent" || frame.state === "tool"))) update(frame)
        else throw new Error("Unknown reply frame")
      }
      if (buffer.length > (training ? 32_000_000 : 2_000_000)) throw new Error("Oversized reply")
    }
  } finally {
    reader.releaseLock()
  }
}
