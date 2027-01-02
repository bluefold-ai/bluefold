export type AgentFrame = { type: "delta"; text: string; field?: string } | { type: "reset" }
  | { type: "phase"; state: "agent" | "tool" | "thinking"; tokens?: number }

type Finished<T> = { type: "result"; value: T } | { type: "error"; value: { error: string; code: string; detail: string | null; link: string | null } }

// Each call has one shape of completed result, so a frame of another call is never accepted.
const strings = (value: Record<string, unknown> | undefined, ...keys: string[]) => keys.every(key => typeof value?.[key] === "string")
const finished = {
  ask_home_agent: (value: Record<string, unknown> | undefined) => strings(value, "answer", "tool"),
  review_project: (value: Record<string, unknown> | undefined) => strings(value, "observation", "experiment", "verification"),
  train_agent_classifier: (value: Record<string, unknown> | undefined) => value?.kind === "local-classifier",
}
export type StreamCall = keyof typeof finished
const phases = ["agent", "tool", "thinking"]

// Transport chunks may split a UTF-8 sequence or contain multiple lines. The
// terminal frame, never the preview, is the source of the completed turn.
export async function readAgentStream<T>(body: ReadableStream<Uint8Array>, update: (frame: AgentFrame) => void, name: StreamCall = "ask_home_agent"): Promise<Finished<T>> {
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
        if (frame.type === "result" && finished[name](frame.value)) return frame
        if (frame.type === "error" && typeof frame.value?.code === "string" && typeof frame.value.error === "string") return frame
        if (frame.type === "reset" || (frame.type === "delta" && typeof frame.text === "string")
          || (frame.type === "phase" && phases.includes(frame.state))) update(frame)
        else throw new Error("Unknown reply frame")
      }
      if (buffer.length > (name === "train_agent_classifier" ? 32_000_000 : 2_000_000)) throw new Error("Oversized reply")
    }
  } finally {
    reader.releaseLock()
  }
}
