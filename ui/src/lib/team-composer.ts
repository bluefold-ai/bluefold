/** Keep the displayed quote and the text the recipient gets in sync. */
export function excerpt(text: string) {
  const chars = Array.from(text.trim().replace(/\r\n?|[\v\f\x1c-\x1e\x85\u2028\u2029]/g, "\n"))
  return chars.length > 320 ? chars.slice(0, 319).join("") + "…" : chars.join("")
}

export function followUp(draft: string, quote?: string) {
  const message = draft.trim()
  return quote && message ? quote.replace(/^/gm, "> ") + "\n\n" + message : message
}

export function followUpShortcut(running: boolean, canSteer: boolean, event: {
  key: string; metaKey: boolean; ctrlKey: boolean; shiftKey: boolean; altKey: boolean; isComposing: boolean; repeat?: boolean; keyCode?: number
}) {
  if (event.isComposing || event.keyCode === 229 || event.repeat || event.key !== "Enter" || event.altKey) return
  if (!event.ctrlKey && !event.metaKey) return !running && !event.shiftKey ? "send" : undefined
  if (event.shiftKey) return running && canSteer ? "steer" : undefined
  return running ? "queue" : "send"
}
