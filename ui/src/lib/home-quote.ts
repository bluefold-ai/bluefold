/** Keep existing draft text intact and leave the next line outside the quote. */
export function quoteDraft(question: string, selection: string) {
  const text = selection.replace(/\r\n?|[\v\f\x1c-\x1e\x85\u2028\u2029]/g, "\n").replace(/^\n+|\n+$/g, "")
  if (!text.trim()) return
  const gap = !question || question.endsWith("\n\n") ? "" : question.endsWith("\n") ? "\n" : "\n\n"
  const draft = question + gap + text.replace(/^/gm, "> ") + "\n\n"
  // Home sends the trimmed question and counts Unicode code points.
  if (Array.from(draft.trim()).length <= 1200) return draft
}
