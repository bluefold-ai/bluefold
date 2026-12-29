import { matching, NoMatches, PageButtons, RecordSearch } from "@/parts/model-review"
import { useState } from "react"
import { call, useAction } from "@/api"
import { Button } from "@/components/ui/button"
import { Dropzone, DropzoneDescription, DropzoneHeader, DropzoneTitle, DropzoneTrigger } from "@/components/ui/dropzone"
import { Input } from "@/components/ui/input"
import { PageHeader } from "@/components/ui/page-header"
import { count } from "@/lib/words"
import { readAnswers, type Answer } from "@/parts/eval-files"
import { CheckGuide } from "@/parts/verification-evidence"
import { ProblemNote } from "@/parts/state"
import { at } from "@/route"

type Props = { inference?: boolean; project: string | null; ensureProject: () => Promise<string>; onSaved: (focus: string) => void }

export default function BaselinePage({ inference, project, ensureProject, onSaved }: Props) {
  const [version, setVersion] = useState("")
  const [rows, setRows] = useState<Answer[]>([])
  const checks = rows.filter(r => r.verdict != null).length
  const identified = rows.filter(r => r.check).length
  const observations = rows.filter(r => r.state).length
  const missing = rows.filter(r => !r.response.trim()).length
  const capped = rows.filter(r => r.capped).length
  const notes = [rows[0]?.simulated && "Simulated", checks && count(checks, "external check"),
    identified && count(identified, "identified check"), observations && count(observations, "state observation"),
    missing && count(missing, "missing answer"), capped && capped + " truncated"].filter(Boolean)
  const measurements = inference && rows.length ? [
    ["Duration", rows.filter(r => r.durationMs != null).length],
    ["Generation", rows.filter(r => r.generationMs != null).length],
    ["Tokens", rows.filter(r => r.inputTokens != null && r.outputTokens != null).length],
    ["Cost", rows.filter(r => r.costUsd != null).length],
  ] as const : null
  const action = useAction()
  const open = (file: File) => {
    setRows([])
    void action.run(async () => {
      const answers = await readAnswers(file)
      const seen = new Set<string>()
      for (const [i, r] of answers.entries()) {
        if (Boolean(r.simulated) !== Boolean(answers[0].simulated)) throw Error("Keep simulated and real results in separate files.")
        if (!r.prompt || !r.expected) throw Error(`Result ${i + 1} needs a prompt and expected answer. Use Score a new version for candidate answers.`)
        if (!r.id.trim() || r.id !== r.id.trim() || seen.has(r.id))
          throw Error(`Result ${i + 1} needs a unique case ID without surrounding spaces.`)
        seen.add(r.id)
      }
      setRows(answers)
    })
  }
  return <div className="mx-auto grid w-full min-w-0 max-w-workspace gap-5 text-xm">
    {inference ? <PageHeader title="Import inference results"
      description="Import one version at a time. Keep the same IDs, inputs and expected answers across versions."
      actions={<Button asChild variant="ghost"><a href={at("inference")}>Back to comparison</a></Button>} /> :
      <PageHeader title="Import agent results" description="Compare your agent’s answers with expected results. Save the cases to test future changes."
      actions={<Button asChild variant="ghost"><a href={at("regression")}>Compare versions</a></Button>} />}
    <Dropzone inputLabel={inference ? "Inference results JSONL" : "Agent results JSONL"} disabled={action.going} onFiles={([file]) => open(file)}
      className="min-h-0 items-start gap-3 rounded-lg border border-border bg-transparent p-4 text-left sm:flex-row sm:items-center sm:justify-between">
      <DropzoneHeader className="items-start">
        <DropzoneTitle>{rows.length ? count(rows.length, "result") + " ready to review" : "Drop a JSONL file here"}</DropzoneTitle>
        <DropzoneDescription className="text-xm">One result per task · UTF-8 · Up to 5,000 rows or 8 MiB</DropzoneDescription>
      </DropzoneHeader>
      <DropzoneTrigger>{rows.length ? "Change file" : "Choose file"}</DropzoneTrigger>
    </Dropzone>
    <ProblemNote problem={action.problem} />
    {!!rows.length && <form className="grid min-w-0 gap-4" onSubmit={e => {
      e.preventDefault()
      if (action.going || !version.trim()) return
      void action.run(async () => {
        const result = await call<{ focus: string }>("import_agent_run", { project: await ensureProject(), version, answers: rows })
        onSaved(result.focus)
      })
    }}>
      {measurements && <section aria-label="Measurement coverage" className="flex flex-wrap gap-x-5 gap-y-1 text-xs text-muted-foreground tabular-nums">
        {measurements.map(([title, seen]) => <span key={title}>{title} {seen}/{rows.length}</span>)}
      </section>}
      {!!notes.length && <p>{notes.join(" · ")}</p>}
      {checks > identified && <p className="text-xs text-warning">{count(checks - identified, "verdict")} without check identity. Include check.id and check.fingerprint on both versions to verify changes.</p>}
      <ResultsPreview rows={rows} />
      <p className="text-muted-foreground">Loopomi saves inputs, answers, IDs and measurements in {project ? "this project" : "a new local project"}. Remove private text first. No tools will run.</p>
      <div className="flex flex-wrap items-end gap-3">
        <label className="grid min-w-0 flex-1 basis-48 gap-1.5 font-medium">{inference ? "Version name" : "Baseline version"}
          <Input maxLength={40} required placeholder="e.g. support-v1" value={version} onChange={e => setVersion(e.target.value)} disabled={action.going} />
        </label>
        <Button className="h-field" type="submit" loading={action.going} disabled={!version.trim()}>{inference ? "Import version" : "Evaluate baseline"}</Button>
      </div>
    </form>}
    <section className="grid min-w-0 gap-2 border-t border-border pt-4">
      {!rows.length && <p>Each line needs <code>id</code>, <code>prompt</code>, <code>expected</code> and <code>response</code>.</p>}
      <details className="min-w-0">
        <summary className="w-fit cursor-pointer font-medium focus-ring">Example JSONL and optional fields</summary>
        <p className="mt-2">Keep IDs stable across versions. Loopomi trims outer whitespace before comparing answers.</p>
        <pre className="my-2 overflow-auto rounded-md bg-muted p-3 text-xs">{'{"id":"R1","prompt":"Refund with no receipt?","expected":"unknown","response":"settled"}\n{"id":"R2","prompt":"Receipt confirms settlement.","expected":"settled","response":"settled"}'}</pre>
        <p className="text-muted-foreground">Optional fields include <code>verdict</code> (pass, fail or unknown), <code>capped</code> (true for truncation), <code>durationMs</code>, <code>generationMs</code>, <code>costUsd</code>, <code>inputTokens</code> and <code>outputTokens</code>. A failed check overrides a matching answer. Set <code>simulated</code> to true on every row for examples.</p>
        <CheckGuide />
      </details>
      {!rows.length && <p className="text-muted-foreground">Have a runtime log? <a className="underline underline-offset-2 focus-ring" href={at("import")}>Import a trace</a></p>}
    </section>
  </div>
}

// Review all records locally. Search narrows the preview only, never the import.
function ResultsPreview({ rows }: { rows: Answer[] }) {
  const [query, setQuery] = useState("")
  const [start, setStart] = useState(0)
  const [open, setOpen] = useState("")
  const [flagged, setFlagged] = useState(false)
  const fields = (r: Answer) => [r.id, r.prompt, r.expected, r.response]
  const matches = matching(query)
  const issue = (r: Answer) => !r.response.trim() || r.capped || r.verdict === "fail" || r.verdict === "unknown"
  const visible = rows.filter(r => (!flagged || issue(r)) && matches(fields(r)))
  const size = 5
  function reset() { setOpen(""); setStart(0) }
  return <section aria-label="Local preview" className="grid min-w-0 gap-2">
    <RecordSearch label="Search IDs, inputs and answers" query={query} change={q => { setQuery(q); reset() }}
      suggestions={() => visible.flatMap(fields)} found={visible.length} total={rows.length}>
      {rows.some(issue) && <Button type="button" size="sm" variant="ghost" aria-pressed={flagged}
        title="Missing, truncated, failed or unverified responses" onClick={() => { setFlagged(!flagged); reset() }}>Needs review</Button>}
      <PageButtons start={start} size={size} total={visible.length} change={offset => { setStart(offset); setOpen("") }} />
    </RecordSearch>
    {!visible.length ? <NoMatches reset={() => { setQuery(""); setFlagged(false); reset() }} /> :
      <table className="w-full table-fixed text-left [overflow-wrap:anywhere]">
        <caption className="text-left text-xs text-muted-foreground">Local preview · Open an ID to read the full row. Import includes all {count(rows.length, "result")}.</caption>
        <thead><tr>{["ID", "Input", "Expected", "Response"].map(h => <th className="py-2 font-medium" key={h}>{h}</th>)}</tr></thead>
        <tbody>{visible.slice(start, start + size).map(r => <tr className="border-t border-border" key={r.id}>
          <td className="py-2 pr-2 align-top">
            <button type="button" aria-expanded={open === r.id} className="text-left underline underline-offset-2 focus-ring"
              onClick={() => setOpen(open === r.id ? "" : r.id)}>{r.id}</button>
            {issue(r) && <span className="block text-xs text-warning">{!r.response.trim() ? "Missing" : r.capped ? "Truncated" : r.verdict === "fail" ? "Failed" : "Unverified"}</span>}
          </td>
          {[r.prompt, r.expected, r.response].map((s, i) => <td key={i} className="py-2 pr-2 align-top"><span
            className={open === r.id ? "block max-h-60 overflow-auto whitespace-pre-wrap" : "line-clamp-3 whitespace-pre-wrap"}>{s || "—"}</span></td>)}
        </tr>)}</tbody>
      </table>}
  </section>
}
