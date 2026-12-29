import { useState } from "react"
import { call, useAction, type Computer, type Files, type Part, type Run } from "@/api"
import { Button } from "@/components/ui/button"
import { Field, FieldDescription, FieldLabel } from "@/components/ui/field"
import { Input } from "@/components/ui/input"
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select"
import { count, size } from "@/lib/words"
import { type Picked } from "@/parts/file"
import { ProblemNote } from "@/parts/state"
import { at } from "@/route"

export const sources = [
  ["file", "Local file"], ["path", "File path"], ["folder", "Dataset folder"],
  ["run", "Previous run"], ["hub", "Hugging Face"], ["ssh", "SSH computer"],
] as const
export const parts = [
  { id: "train", name: "Training", what: "Fit the model" },
  { id: "practice", name: "Practice", what: "Compare runs" },
  { id: "test", name: "Test", what: "Check the final result" },
] as const
export type Dataset = { name: string; method?: "sft" | "dpo"; detail?: string } & ({ file: string } | { files: Partial<Files> })
type Listing = { revision: string; files: string[]; truncated: boolean }
type Snapshot = Picked & { size: number; revision?: string }

export async function prepareFile(project: string, picked: Picked, part?: Part): Promise<Dataset> {
  const { name, path } = picked
  if (!part && !/\.parquet$/i.test(path)) return { name, file: path }
  const source = part ? { kind: "part", part, path } : { kind: "parquet", path }
  return { ...await call<Dataset>("training_source", { project, source }), name }
}

/** Browsing a source never copies data. Both network actions require a separate click. */
export function TrainingSource({ kind, project, runs, computers, going, part, read }: {
  kind: string; project: string; runs: Run[]; computers?: Computer[]; going: boolean; part?: Part
  read: (load: () => Promise<Dataset>) => void
}) {
  const [paths, setPaths] = useState<Record<string, string>>({})
  const role = part ?? "all"
  const path = paths[role] ?? ""
  const setPath = (value: string) => setPaths(old => ({ ...old, [role]: value }))
  const [run, setRun] = useState("")
  const [computer, setComputer] = useState("")
  const [repo, setRepo] = useState("")
  const [revision, setRevision] = useState("main")
  const [listing, setListing] = useState<Listing>()
  const listingFiles = useAction()
  const disabled = going || listingFiles.going
  const saved = runs.filter(r => r.origin === "made here" && (r.method === "sft" || r.method === "dpo")).reverse()
  const machine = computers?.find(c => c.name === computer)
  const hub = kind === "hub"
  const ssh = kind === "ssh"
  const folder = kind === "folder"
  const location = path.trim()
  const hubReady = !!repo.trim() && !!revision.trim()
  const clearListing = () => { setListing(undefined); setPaths({}); listingFiles.clear() }
  const list = () => listingFiles.run(async () => {
    const result = await call<Listing>("training_hub_files", { repo: repo.trim(), revision: revision.trim(), approved: true })
    setRevision(result.revision)
    setListing(result)
    setPaths({})
  })

  if (kind === "run") return saved.length ? (
    <Field>
      <FieldLabel htmlFor="dataset-run">Source run</FieldLabel>
      <div className="flex flex-wrap gap-2">
        <Select disabled={going} value={run} onValueChange={setRun}>
          <SelectTrigger id="dataset-run" className="min-w-0 flex-1"><SelectValue placeholder="Choose a run" /></SelectTrigger>
          <SelectContent>{saved.map(r => <SelectItem key={r.run} value={r.run}>{r.run} · {r.method!.toUpperCase()}{r.rows?.train ? " · " + count(r.rows.train, "row") : ""}</SelectItem>)}</SelectContent>
        </Select>
        <Button variant="outline" className="h-field" disabled={!run || going} loading={going}
          onClick={() => read(() => call<Dataset>("training_source", { project, source: { kind, run } }))}>Reuse splits</Button>
      </div>
      <FieldDescription>Reuse the original training, practice and test sets for a comparable experiment.</FieldDescription>
    </Field>
  ) : <FieldDescription>This project has no saved SFT or DPO runs with reusable data.</FieldDescription>

  if (ssh && !computers?.length) return <FieldDescription><a href={at("computers")} className="underline underline-offset-2">Connect a computer</a> to copy data over SSH.</FieldDescription>
  const load = async (): Promise<Dataset> => {
    if (folder) return call("training_source", { project, source: { kind, path: location } })
    if (kind === "path") return prepareFile(project, await call<Picked>("find_file", { path: location }), part)
    const source = hub
      ? { kind, repo: repo.trim(), revision: revision.trim(), path: location }
      : { kind, computer, host: machine!.host, path: location }
    const snapshot = await call<Snapshot>("training_fetch", { project, source, approved: true })
    if (snapshot.revision) setRevision(snapshot.revision)
    const origin = hub ? repo.trim() + "@" + snapshot.revision : machine!.host
    const bytes = snapshot.size < 1e6 ? count(snapshot.size, "byte") : size(snapshot.size)
    return { ...await prepareFile(project, snapshot, part), detail: origin + " · " + bytes + " local copy" }
  }
  const heldOut = /(?:^|[\\/])(?:validation|val|practice|test|dev)(?:-\d+-of-\d+)?\.\w+$/i.test(location)
  const canRead = !!location && (!hub || hubReady) && (!ssh || !!machine)
  const action = folder ? "Read folder" : hub ? "Copy to project" : ssh ? "Copy over SSH" : "Read file"
  return <form className="grid min-w-0 gap-3" onSubmit={e => { e.preventDefault(); if (!disabled && canRead) read(load) }}>
    {hub && <>
      <div className="grid min-w-0 gap-3 sm:grid-cols-[minmax(0,3fr)_minmax(0,2fr)]">
        <Field className="min-w-0">
          <FieldLabel htmlFor="dataset-repo">Public dataset</FieldLabel>
          <Input id="dataset-repo" autoComplete="off" spellCheck={false} disabled={disabled} placeholder="owner/dataset" value={repo} onChange={e => { setRepo(e.target.value); clearListing() }} />
        </Field>
        <Field className="min-w-0">
          <FieldLabel htmlFor="dataset-revision">Revision</FieldLabel>
          <Input id="dataset-revision" autoComplete="off" spellCheck={false} disabled={disabled} placeholder="main or commit SHA" value={revision} onChange={e => { setRevision(e.target.value); clearListing() }} />
        </Field>
      </div>
      <div className="flex flex-wrap items-center gap-2">
        <Button type="button" size="sm" variant="outline" disabled={disabled || !hubReady} loading={listingFiles.going} onClick={list}>List public files</Button>
        <FieldDescription className="min-w-0 flex-1 basis-48">Contacts Hugging Face and pins the dataset revision.</FieldDescription>
      </div>
      <ProblemNote problem={listingFiles.problem} />
      {listing && <FieldDescription role="status">{listing.truncated ? "First 500 files" : count(listing.files.length, "supported file")} at {listing.revision.slice(0, 12)}. {listing.files.length ? listing.truncated ? "Pick a file below or enter its path." : "Choose a file below." : "Check that the dataset contains supported files."}</FieldDescription>}
    </>}
    {ssh && <Field>
      <FieldLabel htmlFor="dataset-computer">Source computer</FieldLabel>
      <Select disabled={disabled} value={computer} onValueChange={v => { setComputer(v); setPaths({}) }}>
        <SelectTrigger id="dataset-computer" className="w-full"><SelectValue placeholder="Choose a saved computer" /></SelectTrigger>
        <SelectContent>{computers?.map(c => <SelectItem key={c.name} value={c.name}>{c.name} · {c.host}</SelectItem>)}</SelectContent>
      </Select>
    </Field>}
    <Field className="min-w-0">
      <FieldLabel htmlFor="dataset-path">{folder ? "Local or mounted folder" : hub ? "File in dataset" : ssh ? "Remote file path" : "Local or mounted file"}</FieldLabel>
      <div className="flex min-w-0 flex-wrap gap-2">
        {listing?.files.length && !listing.truncated ? <Select value={path} onValueChange={setPath} disabled={disabled}>
          <SelectTrigger id="dataset-path" className="min-w-0 flex-1 basis-48"><SelectValue placeholder="Choose a dataset file" /></SelectTrigger>
          <SelectContent position="popper" align="start">{listing.files.map(file => <SelectItem key={file} value={file} className="max-w-[75vw] [overflow-wrap:anywhere]">{file}</SelectItem>)}</SelectContent>
        </Select> : <Input id="dataset-path" className="min-w-0 flex-1 basis-48" autoComplete="off" spellCheck={false} disabled={disabled} value={path}
          list={listing ? "dataset-files" : undefined} onChange={e => setPath(e.target.value)}
          placeholder={folder ? "/mnt/data/receipts" : hub ? "data/train.parquet" : ssh ? "/data/train.jsonl" : "~/data/examples.jsonl"} />}
        {listing?.truncated && <datalist id="dataset-files">{listing.files.map(file => <option key={file} value={file} />)}</datalist>}
        <Button type="submit" variant="outline" className="h-field" loading={going} disabled={disabled || !canRead}>{action}</Button>
      </div>
      <FieldDescription>{folder ? "Use train and optional validation or practice files. Add test alongside validation. Numbered shards are supported. A lone train set is split automatically."
        : ssh ? "Copy one file from the selected host into this project (64 MiB max). Choose the training computer separately."
        : hub ? "Copy one public file into this project (64 MiB max). Parquet requires PyArrow."
        : "Read a path on the machine running Loopomi, including mounted storage. Parquet requires PyArrow."}</FieldDescription>
    </Field>
    {!folder && (!part || part === "train") && heldOut && <p role="alert" className="text-xm text-destructive">This file looks like a held-out split. Choose its role under Use separate files to keep it out of training.</p>}
    {!folder && !part && !heldOut && <FieldDescription>Loopomi splits this file into training, practice and test sets. Use separate files for data that already has splits.</FieldDescription>}
  </form>
}
